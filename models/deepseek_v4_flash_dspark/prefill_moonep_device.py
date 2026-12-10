# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Run a DSpark W8A8 prefill MoE layer with MoonEP expert borrowing on A3."""

import pypto.language as pl
import pypto.language.distributed as pld

import config

# The standalone golden builds one gate-sized slab. Embedded callers retain
# their configured gate chunk and may compose several chunks into a slab.
if __name__ == "__main__":
    config.MOE_TOKENS = 512

from moe import (
    D, HC_DIM, HC_MULT, MIX_HC, MOE_INTER, MOE_ROUNDS, N_EXPERTS_GLOBAL,
    N_LOCAL, N_RANKS, PREFILL_MOE_EXPERT_SCALE_PAD as SCALE_PAD, T, TOPK, VOCAB,
    INT8_AMAX_EPS, INT8_SCALE_MAX, PREFILL_ACT_INTER_TILE, PREFILL_D_OUT_ACT_TILE, PREFILL_D_OUT_TILE,
    PREFILL_INTER_K_TILE, PREFILL_K_TILE, PREFILL_MM_INTER_TILE, PREFILL_QUANT_TILE, PREFILL_RECV_TILE,
    PREFILL_W2_ACT_INNER, INT64_PER_CACHE_LINE, PREFILL_INPUT_ID_TILE, PREFILL_LOCAL_T_DYN,
    SWIGLU_LIMIT, _hc_pre_prefill, expert_shared, gate, hc_post, hc_pre,
)
from prefill_moonep_plan import (
    INDEX_WIDTH, SIGNAL_WIDTH, create_resident_slots, exchange_route_histogram, grouped_capacity,
    load_resident_slots, plan_routes,
)
from prefill_moonep_transport import (
    combine_routed_rows, dispatch_token_rows, exchange_ready, retire_transport, zero_tail_scales,
)
from prefill_moonep_weights import (
    publish_weight_wave, push_projection, push_projection_from_slot, stage_slot_projection, wait_weight_wave,
)

PACKED_AUX_BYTES = SCALE_PAD * 4
PACKED_WIDTH = D + PACKED_AUX_BYTES


def _make_moonep_expert_tile(grouped_capacity, width, row_tile, weight_from_nd=False):
    """Specialize both projections for one aligned row tile of a Home or Slot expert."""
    # Small standalone capacities also lower kernels for inactive tile sizes.
    ROW_TILE = row_tile if row_tile <= grouped_capacity else PREFILL_RECV_TILE
    MM_COL_TILE = 128 if row_tile == 192 else PREFILL_MM_INTER_TILE
    OUTPUT_MM_TILE = 128 if row_tile == 192 else PREFILL_D_OUT_TILE
    VEC_ROW_TILE = PREFILL_RECV_TILE
    ACT_TILE = PREFILL_ACT_INTER_TILE
    H_QUANT_TILE = PREFILL_QUANT_TILE
    OUTPUT_ACT_TILE = PREFILL_D_OUT_ACT_TILE
    W2_ACT_INNER = PREFILL_W2_ACT_INNER
    assert D % (W2_ACT_INNER * OUTPUT_ACT_TILE) == 0
    blocks_per_row = D // (W2_ACT_INNER * OUTPUT_ACT_TILE)
    W_LAYOUT = pl.ND if weight_from_nd else pl.NZ

    @pl.jit.inline(auto_scope=False)
    def expert_tile(
        x: pl.Tensor[[grouped_capacity, PACKED_WIDTH], pl.INT8],
        y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        w1_in: pl.Tensor[[width, MOE_INTER, D], pl.INT8, W_LAYOUT], s1: pl.Tensor,
        w3_in: pl.Tensor[[width, MOE_INTER, D], pl.INT8, W_LAYOUT], s3: pl.Tensor,
        w2_in: pl.Tensor[[width, D, MOE_INTER], pl.INT8, W_LAYOUT], s2: pl.Tensor,
        tile_row_start: pl.Scalar[pl.INDEX], expert: pl.Scalar[pl.INDEX], scale_row: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        input_ready: pl.Scalar[pl.TASK_ID], w2_available: pl.Scalar[pl.TASK_ID], y_free: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        w1: pl.Tensor[[width, MOE_INTER, D], pl.INT8, pl.NZ] = w1_in[:, :, :]
        w3: pl.Tensor[[width, MOE_INTER, D], pl.INT8, pl.NZ] = w3_in[:, :, :]
        w2: pl.Tensor[[width, D, MOE_INTER], pl.INT8, pl.NZ] = w2_in[:, :, :]
        w13_tile_i32 = pl.create_tensor([ROW_TILE, 2 * MOE_INTER], dtype=pl.INT32)

        with pl.spmd((2 * MOE_INTER) // MM_COL_TILE, name_hint="prefill_exp_w13_mm", deps=[input_ready]) as w13_tid:
            block = pl.tile.get_block_idx()
            n0 = block * MM_COL_TILE
            if n0 < MOE_INTER:
                w13_acc = pl.create_tensor([1, ROW_TILE, MM_COL_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, D, PREFILL_K_TILE, stage=2):
                    x_chunk = x[tile_row_start : tile_row_start + ROW_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_chunk = w1[expert : expert + 1, n0 : n0 + MM_COL_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_acc = pl.matmul_acc(w13_acc, x_chunk, w13_chunk, b_trans=True, init_cond=k0 == 0)
                w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = pl.reshape(w13_acc, [ROW_TILE, MM_COL_TILE])
            else:
                up_n0 = (block % (MOE_INTER // MM_COL_TILE)) * MM_COL_TILE
                w13_acc = pl.create_tensor([1, ROW_TILE, MM_COL_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, D, PREFILL_K_TILE, stage=2):
                    x_chunk = x[tile_row_start : tile_row_start + ROW_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_chunk = w3[expert : expert + 1, up_n0 : up_n0 + MM_COL_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_acc = pl.matmul_acc(w13_acc, x_chunk, w13_chunk, b_trans=True, init_cond=k0 == 0)
                w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = pl.reshape(w13_acc, [ROW_TILE, MM_COL_TILE])

        h_tile_fp32 = pl.create_tensor([ROW_TILE, MOE_INTER], dtype=pl.FP32)
        h_tile_i8 = pl.create_tensor([ROW_TILE, MOE_INTER], dtype=pl.INT8)
        h_tile_scale_dq = pl.create_tensor([1, ROW_TILE], dtype=pl.FP32)
        with pl.spmd((ROW_TILE // VEC_ROW_TILE), name_hint="prefill_exp_gate_up_quant", deps=[w13_tid]) as w13_done:
            vector_row = pl.tile.get_block_idx() * VEC_ROW_TILE
            vector_flat_row = tile_row_start + vector_row
            vector_valid_rows = pl.min(VEC_ROW_TILE, pl.max(valid_rows - vector_row, 0))
            aux_bytes = pl.load(x, [vector_flat_row, D], [VEC_ROW_TILE, PACKED_AUX_BYTES])
            x_scale_padded = pl.reinterpret_view(aux_bytes, pl.FP32, shape=[VEC_ROW_TILE, SCALE_PAD])
            x_scale_transposed = pl.transpose(x_scale_padded, axis1=0, axis2=1)
            x_scale_tile = pl.reshape(x_scale_transposed[0:1, :], [VEC_ROW_TILE, 1])
            row_amax = pl.tile.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            reduce_tmp = pl.tile.create([VEC_ROW_TILE, ACT_TILE], dtype=pl.FP32)
            for inter0 in pl.pipeline(0, MOE_INTER, ACT_TILE, stage=2):
                gate_i32 = pl.load(w13_tile_i32, [vector_row, inter0], [VEC_ROW_TILE, ACT_TILE])
                up0 = MOE_INTER + inter0
                up_i32 = pl.load(w13_tile_i32, [vector_row, up0], [VEC_ROW_TILE, ACT_TILE])
                gate_fp32 = pl.cast(gate_i32, pl.FP32, mode="none")
                gate_scaled = pl.row_expand_mul(gate_fp32, x_scale_tile)
                gate_weight_scale = pl.load(s1, [scale_row, inter0], [1, ACT_TILE])
                gate_fp32 = pl.col_expand_mul(gate_scaled, gate_weight_scale)
                up_fp32 = pl.cast(up_i32, pl.FP32, mode="none")
                up_scaled = pl.row_expand_mul(up_fp32, x_scale_tile)
                up_weight_scale = pl.load(s3, [scale_row, inter0], [1, ACT_TILE])
                up_fp32 = pl.col_expand_mul(up_scaled, up_weight_scale)
                if SWIGLU_LIMIT > 0.0:
                    gate_fp32 = pl.minimum(gate_fp32, SWIGLU_LIMIT)
                    up_fp32 = pl.maximum(pl.minimum(up_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_fp32)), 1.0))
                activated_chunk = pl.mul(pl.mul(gate_fp32, sigmoid), up_fp32)
                h_valid = pl.set_validshape(activated_chunk, vector_valid_rows, ACT_TILE)
                h_padded = pl.fillpad(h_valid, pad_value=pl.PadValue.zero)
                h_tile_fp32 = pl.store(h_padded, [vector_row, inter0], h_tile_fp32)
                h_abs = pl.maximum(h_padded, pl.neg(h_padded))
                chunk_amax = pl.row_max(h_abs, reduce_tmp)
                row_amax = pl.maximum(row_amax, pl.reshape(chunk_amax, [1, VEC_ROW_TILE]))
            scale_max = pl.tile.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
            quant_scale = pl.div(scale_max, row_amax)
            h_tile_scale_dq = pl.store(pl.recip(quant_scale), [0, vector_row], h_tile_scale_dq)
            quant_scale_col = pl.reshape(quant_scale, [VEC_ROW_TILE, 1])
            for k0 in pl.pipeline(0, MOE_INTER, H_QUANT_TILE, stage=2):
                h_quant_chunk = pl.load(h_tile_fp32, [vector_row, k0], [VEC_ROW_TILE, H_QUANT_TILE])
                h_scaled = pl.row_expand_mul(h_quant_chunk, quant_scale_col)
                h_i32 = pl.cast(h_scaled, target_type=pl.INT32, mode="rint")
                h_fp16 = pl.cast(h_i32, target_type=pl.FP16, mode="round")
                quantized = pl.cast(h_fp16, target_type=pl.INT8, mode="trunc")
                h_tile_i8 = pl.store(quantized, [vector_row, k0], h_tile_i8)

        y_i32 = pl.create_tensor([ROW_TILE, D], dtype=pl.INT32)
        with pl.spmd(
            D // OUTPUT_MM_TILE, name_hint="prefill_exp_w2_mm", deps=[w13_done, w2_available], allow_early_resolve=True,
        ) as w2_tid:
            block = pl.tile.get_block_idx()
            d0 = block * OUTPUT_MM_TILE
            y_acc = pl.create_tensor([1, ROW_TILE, OUTPUT_MM_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, MOE_INTER, PREFILL_INTER_K_TILE, stage=2):
                h_w2_chunk = h_tile_i8[:, k0 : k0 + PREFILL_INTER_K_TILE]
                w2_chunk = w2[expert : expert + 1, d0 : d0 + OUTPUT_MM_TILE, k0 : k0 + PREFILL_INTER_K_TILE]
                y_acc = pl.matmul_acc(y_acc, h_w2_chunk, w2_chunk, b_trans=True, init_cond=k0 == 0)
            y_i32[:, d0 : d0 + OUTPUT_MM_TILE] = pl.reshape(y_acc, [ROW_TILE, OUTPUT_MM_TILE])

        y_tile = y[tile_row_start : tile_row_start + ROW_TILE, :]
        with pl.spmd(
            (ROW_TILE // VEC_ROW_TILE) * blocks_per_row,
            name_hint="prefill_exp_w2_act",
            # The DSL expands this optional home-bank edge at compile time.
            deps=[w2_tid, [y_free for _ in range(1) if not weight_from_nd]],
            allow_early_resolve=False,
        ) as w2_act_tid:
            grid_block = pl.tile.get_block_idx()
            vector_row = (grid_block // blocks_per_row) * VEC_ROW_TILE
            block = grid_block % blocks_per_row
            vector_flat_row = tile_row_start + vector_row
            d_base = block * (W2_ACT_INNER * OUTPUT_ACT_TILE)
            aux_bytes = pl.load(x, [vector_flat_row, D], [VEC_ROW_TILE, PACKED_AUX_BYTES])
            scale_padded = pl.reinterpret_view(aux_bytes, pl.FP32, shape=[VEC_ROW_TILE, SCALE_PAD])
            scale_transposed = pl.transpose(scale_padded, axis1=0, axis2=1)
            weight_col = pl.reshape(scale_transposed[1:2, :], [VEC_ROW_TILE, 1])
            dequant_scale = pl.load(h_tile_scale_dq, [0, vector_row], [1, VEC_ROW_TILE])
            row_scale = pl.mul(pl.reshape(dequant_scale, [VEC_ROW_TILE, 1]), weight_col)
            for inner in pl.pipeline(W2_ACT_INNER, stage=2):
                d0 = d_base + inner * OUTPUT_ACT_TILE
                y_chunk_i32 = pl.load(y_i32, [vector_row, d0], [VEC_ROW_TILE, OUTPUT_ACT_TILE])
                y_fp32 = pl.cast(y_chunk_i32, target_type=pl.FP32, mode="none")
                y_scaled = pl.row_expand_mul(y_fp32, row_scale)
                output_weight_scale = pl.load(s2, [scale_row, d0], [1, OUTPUT_ACT_TILE])
                y_fp32 = pl.col_expand_mul(y_scaled, output_weight_scale)
                y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
                y_tile = pl.store(y_bf16, [vector_row, d0], y_tile)
        return w2_act_tid

    return expert_tile


def make_moonep_expert_bank(grouped_capacity, width, weight_from_nd=False):
    """Execute one bank from the planner's aligned row bases and live counts."""
    if grouped_capacity <= 0 or grouped_capacity % PREFILL_RECV_TILE or width <= 0:
        raise ValueError("expected a positive bank width and a positive, 16-row-aligned capacity")
    tile_capacity = grouped_capacity // 128 + 3
    W_LAYOUT = pl.ND if weight_from_nd else pl.NZ
    expert_m192 = _make_moonep_expert_tile(grouped_capacity, width, 192, weight_from_nd=weight_from_nd)
    expert_m128 = _make_moonep_expert_tile(grouped_capacity, width, 128, weight_from_nd=weight_from_nd)
    expert_m96 = _make_moonep_expert_tile(grouped_capacity, width, 96, weight_from_nd=weight_from_nd)
    expert_m64 = _make_moonep_expert_tile(grouped_capacity, width, 64, weight_from_nd=weight_from_nd)
    expert_m32 = _make_moonep_expert_tile(grouped_capacity, width, 32, weight_from_nd=weight_from_nd)
    expert_m16 = _make_moonep_expert_tile(grouped_capacity, width, 16, weight_from_nd=weight_from_nd)

    @pl.jit.inline(auto_scope=False)
    def run_expert_bank(
        x_window: pl.Tensor, groups: pl.Tensor, y_window: pl.Tensor,
        w1: pl.Tensor[[width, MOE_INTER, D], pl.INT8, W_LAYOUT], s1: pl.Tensor,
        w3: pl.Tensor[[width, MOE_INTER, D], pl.INT8, W_LAYOUT], s3: pl.Tensor,
        w2: pl.Tensor[[width, D, MOE_INTER], pl.INT8, W_LAYOUT], s2: pl.Tensor,
        groups_ready: pl.Scalar[pl.TASK_ID], dispatched: pl.Scalar[pl.TASK_ID],
        x_free: pl.Scalar[pl.TASK_ID], bank_free: pl.Scalar[pl.TASK_ID],
        cold_slot: pl.Scalar[pl.INDEX], slot_base: pl.Scalar[pl.INDEX],
        w13_available: pl.Scalar[pl.TASK_ID], w2_available: pl.Scalar[pl.TASK_ID],
        warm_w13_available: pl.Scalar[pl.TASK_ID], warm_w2_available: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        # Clear padding while dispatch fills live rows of the same groups.
        tail_start = pl.system.task_dummy(deps=[groups_ready, x_free])
        tails_ready = zero_tail_scales(groups, x_window, tail_start, width, D, PACKED_AUX_BYTES)
        if weight_from_nd:
            # Slot weights and scales are reused across waves.
            rows_ready = pl.system.task_dummy(deps=[tails_ready, dispatched, bank_free])
        else:
            # Home weights are immutable. Only the final activation writes the shared Y window.
            rows_ready = pl.system.task_dummy(deps=[tails_ready, dispatched])
        expert_done = pl.array.create(width, pl.TASK_ID)
        for expert in pl.parallel(width):
            # Cold slot waits on HCCS+staging; warm persistent slot waits on early local staging (if any).
            input_ready = rows_ready
            w2_dep = None
            if weight_from_nd:
                if expert == cold_slot:
                    input_ready = pl.system.task_dummy(deps=[rows_ready, w13_available])
                    w2_dep = w2_available
                else:
                    input_ready = pl.system.task_dummy(deps=[rows_ready, warm_w13_available])
                    w2_dep = warm_w2_available
            flat_base = pl.cast(pl.read(groups, [expert, 0]), pl.INDEX)
            n_rows = pl.cast(pl.read(groups, [expert, 1]), pl.INDEX)
            tile192 = pl.cast((n_rows + 15) // 16 * 16 == 192, pl.INDEX)
            main_tiles = n_rows // 128 * (1 - tile192)
            aligned_tail = ((n_rows % 128 + 15) // 16 * 16) * (1 - tile192)
            tail96 = pl.cast(aligned_tail == 96, pl.INDEX)
            remaining = aligned_tail - tail96 * 96
            tail64 = remaining // 64
            tail32 = remaining % 64 // 32
            tail16 = remaining % 32 // 16
            scale_row = slot_base + expert
            tile_done = pl.array.create(tile_capacity, pl.TASK_ID)
            for tile in pl.parallel(tile192):
                offset = tile * 192
                valid = pl.min(n_rows - offset, 192)
                with pl.scope():
                    done = expert_m192(
                        x_window, y_window, w1, s1, w3, s3, w2, s2,
                        flat_base + offset, expert, scale_row, valid, input_ready, w2_dep, bank_free,
                    )
                    tile_done[tile] = done
            for tile in pl.parallel(main_tiles):
                offset = tile * 128
                valid = pl.min(n_rows - offset, 128)
                with pl.scope():
                    done = expert_m128(
                        x_window, y_window, w1, s1, w3, s3, w2, s2,
                        flat_base + offset, expert, scale_row, valid, input_ready, w2_dep, bank_free,
                    )
                    tile_done[tile192 + tile] = done
            for tile in pl.parallel(tail96):
                offset = main_tiles * 128 + tile * 96
                valid = pl.min(n_rows - offset, 96)
                with pl.scope():
                    done = expert_m96(
                        x_window, y_window, w1, s1, w3, s3, w2, s2,
                        flat_base + offset, expert, scale_row, valid, input_ready, w2_dep, bank_free,
                    )
                    tile_done[tile192 + main_tiles + tile] = done
            for tile in pl.parallel(tail64):
                offset = main_tiles * 128 + tail96 * 96 + tile * 64
                valid = pl.min(n_rows - offset, 64)
                with pl.scope():
                    done = expert_m64(
                        x_window, y_window, w1, s1, w3, s3, w2, s2,
                        flat_base + offset, expert, scale_row, valid, input_ready, w2_dep, bank_free,
                    )
                    tile_done[tile192 + main_tiles + tail96 + tile] = done
            for tile in pl.parallel(tail32):
                offset = main_tiles * 128 + tail96 * 96 + tail64 * 64 + tile * 32
                valid = pl.min(n_rows - offset, 32)
                with pl.scope():
                    done = expert_m32(
                        x_window, y_window, w1, s1, w3, s3, w2, s2,
                        flat_base + offset, expert, scale_row, valid, input_ready, w2_dep, bank_free,
                    )
                    tile_done[tile192 + main_tiles + tail96 + tail64 + tile] = done
            for tile in pl.parallel(tail16):
                offset = main_tiles * 128 + tail96 * 96 + tail64 * 64 + tail32 * 32 + tile * 16
                valid = pl.min(n_rows - offset, 16)
                with pl.scope():
                    done = expert_m16(
                        x_window, y_window, w1, s1, w3, s3, w2, s2,
                        flat_base + offset, expert, scale_row, valid, input_ready, w2_dep, bank_free,
                    )
                    tile_done[tile192 + main_tiles + tail96 + tail64 + tail32 + tile] = done
            expert_done[expert] = pl.system.task_dummy(deps=[tile_done])
        completed = pl.system.task_dummy(deps=[expert_done, rows_ready])
        return completed

    return run_expert_bank


@pl.jit.inline(auto_scope=False)
def make_bank_groups(
    allocation: pl.Tensor, bases: pl.Tensor, slot_table: pl.Tensor, groups: pl.Tensor,
    rank: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX], plan_ready: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slot_width: pl.constexpr, width: pl.constexpr, home: pl.constexpr,
):
    """Gather the compact base and row count in physical bank order."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_bank_groups", deps=[plan_ready]) as ready:
        group_tile = pl.tile.full([width, INDEX_WIDTH], dtype=pl.INT32, value=0)
        for index in pl.range(width):
            if home:
                expert = pl.cast(rank * experts_per_rank + index, pl.INT32)
            else:
                expert = pl.read(slot_table, [rank, wave * slot_width + index])
            if expert >= 0:
                owner = pl.cast(expert // experts_per_rank, pl.INDEX)
                local_expert = pl.cast(expert % experts_per_rank, pl.INDEX)
                count = pl.read(allocation, [owner, rank, local_expert])
                if count > 0:
                    expert_index = pl.cast(expert, pl.INDEX)
                    base = pl.read(bases, [rank, expert_index])
                    pl.write(group_tile, [index, 0], base)
                    pl.write(group_tile, [index, 1], count)
        groups = pl.store(group_tile, [0, 0], groups)
    return ready


def make_moonep_prefill_tile(
    capacity, ranks, experts_per_rank, slots=4, workers_per_slot=4, min_copy_rows=0, max_donor_fanout=2, weight_waves=1,
    arrival_rows=0, persist_slots=False, enable_relay=False,
):
    """Specialize both physical expert banks and the direct-address receive windows."""
    if capacity <= 0 or capacity % T:
        raise ValueError("capacity must contain a whole number of DSpark gate chunks")
    if (ranks, experts_per_rank) != (N_RANKS, N_LOCAL):
        raise ValueError("expert geometry must match the configured DSpark gate")
    if not 1 <= slots or not 1 <= workers_per_slot <= min(D, MOE_INTER) or min_copy_rows < 0 or max_donor_fanout < 1:
        raise ValueError("invalid slot count, projection worker count, copy threshold, or donor fanout")
    if weight_waves < 1:
        raise ValueError("weight_waves must be positive")
    if arrival_rows < 0:
        raise ValueError("arrival_rows must be nonnegative")
    grouped_cap = grouped_capacity(ranks, capacity, experts_per_rank, TOPK, min_copy_rows)
    borrowing_enabled = min_copy_rows <= ranks * capacity * TOPK and min_copy_rows < 99999
    use_persist = bool(persist_slots and borrowing_enabled)
    use_relay = bool(enable_relay and borrowing_enabled)
    local_slots = slots if borrowing_enabled else 1
    local_inter = MOE_INTER if borrowing_enabled else 1
    local_dim = D if borrowing_enabled else 1
    slot_width = (slots + 15) // 16 * 16
    expert_width = (ranks * experts_per_rank + 15) // 16 * 16
    owner_width = (experts_per_rank + 15) // 16 * 16
    home_bank = make_moonep_expert_bank(grouped_cap, experts_per_rank)
    if borrowing_enabled:
        slot_bank = make_moonep_expert_bank(grouped_cap, slots, weight_from_nd=True)

        @pl.jit.inline(auto_scope=False)
        def run_slot_wave(
            x_window: pld.DistributedTensor,
            y_window: pld.DistributedTensor,
            allocation: pl.Tensor,
            bases: pl.Tensor,
            slot_table: pl.Tensor,
            cold_slot: pl.Scalar[pl.INDEX],
            warm_mask: pl.Scalar[pl.INT32],
            staged_mask: pl.Scalar[pl.INT32],
            slot_base: pl.Scalar[pl.INDEX],
            slot_w1: pld.DistributedTensor,
            slot_s1: pld.DistributedTensor,
            slot_w3: pld.DistributedTensor,
            slot_s3: pld.DistributedTensor,
            slot_w2: pld.DistributedTensor,
            slot_s2: pld.DistributedTensor,
            local_w1: pl.Tensor[[slots, MOE_INTER, D], pl.INT8],
            local_w3: pl.Tensor[[slots, MOE_INTER, D], pl.INT8],
            local_w2: pl.Tensor[[slots, D, MOE_INTER], pl.INT8],
            rank: pl.Scalar[pl.INDEX],
            wave: pl.Scalar[pl.INDEX],
            slot_ready: pl.Scalar[pl.TASK_ID],
            layout_done: pl.Scalar[pl.TASK_ID],
            dispatched: pl.Scalar[pl.TASK_ID],
            x_free: pl.Scalar[pl.TASK_ID],
            prev_slot: pl.Scalar[pl.TASK_ID],
            w13_ready: pl.Scalar[pl.TASK_ID],
            w2_ready: pl.Scalar[pl.TASK_ID],
        ):
            groups = pl.create_tensor([slots, INDEX_WIDTH], dtype=pl.INT32)
            groups_ready = make_bank_groups(
                allocation, bases, slot_table, groups, rank, wave, layout_done,
                experts_per_rank, slot_width, width=slots, home=False,
            )
            stage_tids = pl.array.create(2, pl.TASK_ID)
            stage_tids[0] = w13_ready
            stage_tids[1] = w2_ready
            warm_tids = pl.array.create(2, pl.TASK_ID)
            warm_tids[0] = slot_ready
            warm_tids[1] = slot_ready
            next_mask = pl.array.create(1, pl.INT32)
            next_mask[0] = staged_mask
            bit_arr = pl.array.create(1, pl.INT32)
            bit_arr[0] = pl.const(1, pl.INT32)
            for s in pl.range(slots):
                bit = bit_arr[0]
                cur_mask = next_mask[0]
                already = ((cur_mask // bit) % pl.const(2, pl.INT32)) != pl.const(0, pl.INT32)
                is_warm = ((warm_mask // bit) % pl.const(2, pl.INT32)) != pl.const(0, pl.INT32)
                if s == cold_slot:
                    w1_staged = stage_slot_projection(
                        slot_w1, local_w1, s, slot_base, w13_ready, MOE_INTER, D, 8, 16,
                    )
                    w3_staged = stage_slot_projection(
                        slot_w3, local_w3, s, slot_base, w13_ready, MOE_INTER, D, 8, 16,
                    )
                    stage_tids[0] = pl.system.task_dummy(deps=[w1_staged, w3_staged])
                    stage_tids[1] = stage_slot_projection(
                        slot_w2, local_w2, s, slot_base, w2_ready, D, MOE_INTER, 8, 32,
                    )
                    if not already:
                        next_mask[0] = cur_mask + bit
                elif use_persist and is_warm and not already:
                    # Persistent cross-step warm hit: stage early at slot_ready (hidden behind dispatch!).
                    ww1 = stage_slot_projection(
                        slot_w1, local_w1, s, slot_base, slot_ready, MOE_INTER, D, 8, 16,
                    )
                    ww3 = stage_slot_projection(
                        slot_w3, local_w3, s, slot_base, slot_ready, MOE_INTER, D, 8, 16,
                    )
                    ww2 = stage_slot_projection(
                        slot_w2, local_w2, s, slot_base, slot_ready, D, MOE_INTER, 8, 32,
                    )
                    prev_w13 = warm_tids[0]
                    prev_w2 = warm_tids[1]
                    warm_tids[0] = pl.system.task_dummy(deps=[prev_w13, ww1, ww3])
                    warm_tids[1] = pl.system.task_dummy(deps=[prev_w2, ww2])
                    next_mask[0] = cur_mask + bit
                bit_arr[0] = bit * pl.const(2, pl.INT32)
            w13_staged = stage_tids[0]
            w2_staged = stage_tids[1]
            warm_w13 = warm_tids[0]
            warm_w2 = warm_tids[1]
            written = slot_bank(
                x_window, groups, y_window, local_w1, slot_s1, local_w3, slot_s3, local_w2, slot_s2,
                groups_ready, dispatched, x_free, prev_slot, cold_slot, slot_base,
                w13_staged, w2_staged, warm_w13, warm_w2,
            )
            updated_mask = next_mask[0]
            return written, updated_mask
    else:
        @pl.jit.inline(auto_scope=False)
        def run_slot_wave(
            x_window: pld.DistributedTensor,
            y_window: pld.DistributedTensor,
            allocation: pl.Tensor,
            bases: pl.Tensor,
            slot_table: pl.Tensor,
            cold_slot: pl.Scalar[pl.INDEX],
            warm_mask: pl.Scalar[pl.INT32],
            staged_mask: pl.Scalar[pl.INT32],
            slot_base: pl.Scalar[pl.INDEX],
            slot_w1: pld.DistributedTensor,
            slot_s1: pld.DistributedTensor,
            slot_w3: pld.DistributedTensor,
            slot_s3: pld.DistributedTensor,
            slot_w2: pld.DistributedTensor,
            slot_s2: pld.DistributedTensor,
            local_w1: pl.Tensor[[1, 1, 1], pl.INT8],
            local_w3: pl.Tensor[[1, 1, 1], pl.INT8],
            local_w2: pl.Tensor[[1, 1, 1], pl.INT8],
            rank: pl.Scalar[pl.INDEX],
            wave: pl.Scalar[pl.INDEX],
            slot_ready: pl.Scalar[pl.TASK_ID],
            layout_done: pl.Scalar[pl.TASK_ID],
            dispatched: pl.Scalar[pl.TASK_ID],
            x_free: pl.Scalar[pl.TASK_ID],
            prev_slot: pl.Scalar[pl.TASK_ID],
            w13_ready: pl.Scalar[pl.TASK_ID],
            w2_ready: pl.Scalar[pl.TASK_ID],
        ):
            return prev_slot, staged_mask

    @pl.jit.inline(auto_scope=False)
    def prefill_moonep_tile(
        x_mixed: pl.Tensor[[capacity, D], pl.BF16],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[capacity], pl.INT64],
        routed_w1: pl.Tensor[[experts_per_rank, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[experts_per_rank, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[experts_per_rank, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[experts_per_rank, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[experts_per_rank, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[experts_per_rank, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        ffn_out: pl.Tensor[[capacity, D], pl.BF16],
        hist: pld.DistributedTensor,
        x_window: pld.DistributedTensor,
        y_window: pld.DistributedTensor,
        hist_signal: pld.DistributedTensor,
        x_signal: pld.DistributedTensor,
        y_signal: pld.DistributedTensor,
        x_retired_signal: pld.DistributedTensor,
        retired_signal: pld.DistributedTensor,
        w13_signal: pld.DistributedTensor,
        w2_signal: pld.DistributedTensor,
        slot_w1: pld.DistributedTensor,
        slot_s1: pld.DistributedTensor,
        slot_w3: pld.DistributedTensor,
        slot_s3: pld.DistributedTensor,
        slot_w2: pld.DistributedTensor,
        slot_s2: pld.DistributedTensor,
        resident_table: pld.DistributedTensor,
        local_w1: pl.Tensor[[local_slots, local_inter, local_dim], pl.INT8],
        local_w3: pl.Tensor[[local_slots, local_inter, local_dim], pl.INT8],
        local_w2: pl.Tensor[[local_slots, local_dim, local_inter], pl.INT8],
        resident_slot: pl.Tensor, layer_id: pl.Scalar[pl.INT32], active_tokens: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INDEX],
        epoch: pl.Scalar[pl.INT32], emit_x_retire: pl.Scalar[pl.INT32], staged_mask: pl.Scalar[pl.INT32],
        hist_free: pl.Scalar[pl.TASK_ID], prev_plan: pl.Scalar[pl.TASK_ID],
        prev_x_retired: pl.Scalar[pl.TASK_ID], prev_y_retired: pl.Scalar[pl.TASK_ID],
    ):
        if use_persist:
            slot_base = pl.cast(layer_id, pl.INDEX) * slots
            layer_row_base = pl.cast(layer_id, pl.INDEX) * ranks
        else:
            slot_base = pl.const(0, pl.INDEX)
            layer_row_base = pl.const(0, pl.INDEX)
        x_norm_i8 = pl.create_tensor([capacity, D], dtype=pl.INT8)
        x_norm_scale = pl.create_tensor([capacity, 1], dtype=pl.FP32)
        indices = pl.create_tensor([capacity, TOPK], dtype=pl.INT32)
        route_weights = pl.create_tensor([capacity, TOPK], dtype=pl.FP32)
        for child in pl.range(capacity // T):
            start = child * T
            active = pl.cast(pl.max(0, pl.min(T, active_tokens - start)), pl.INT32)
            gate(x_mixed[start:start + T], norm_w, gate_w, gate_bias, layer_id, active,
                 tid2eid, input_ids[start:start + T], x_norm_i8[start:start + T], x_norm_scale[start:start + T],
                 indices[start:start + T], route_weights[start:start + T])

        hist_base = pl.cast(epoch % 2, pl.INDEX) * ranks
        ordinals, prefix, prefix_done, hist_done = exchange_route_histogram(
            indices, active_tokens, hist, hist_signal, rank, epoch, ranks, capacity, expert_width, TOPK,
            hist_base, hist_free,
        )

        shared_out = pl.create_tensor([capacity, D], dtype=pl.BF16)
        for child in pl.range(capacity // T):
            start = child * T
            child_shared = pl.slice(shared_out, [T, D], [start, 0])
            expert_shared(
                x_norm_i8[start:start + T], x_norm_scale[start:start + T],
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale, child_shared,
            )
        shared_ready = pl.system.task_dummy(deps=[])

        allocation = pl.create_tensor([ranks, ranks, owner_width], dtype=pl.INT32)
        bases = pl.create_tensor([ranks, expert_width], dtype=pl.INT32)
        slot_table = pl.create_tensor([ranks, weight_waves * slot_width], dtype=pl.INT32)
        slot_transfer = pl.create_tensor([ranks, weight_waves * slot_width], dtype=pl.INT32)
        slot_schedule = pl.create_tensor([ranks, weight_waves, INDEX_WIDTH], dtype=pl.INT32)
        edges = pl.create_tensor([ranks, INDEX_WIDTH], dtype=pl.INT32)
        locations = pl.create_tensor([capacity, INDEX_WIDTH], dtype=pl.INT32)
        home_groups = pl.create_tensor([experts_per_rank, INDEX_WIDTH], dtype=pl.INT32)
        locations, layout_done, locations_ready, edges_ready, slot_ready, wave_limit = plan_routes(
            indices, active_tokens, hist, ordinals, prefix, allocation, bases, slot_table, edges, locations,
            prefix_done, hist_done, rank, ranks, capacity, experts_per_rank, TOPK, slots, expert_width,
            owner_width, weight_waves * slot_width, grouped_cap, min_copy_rows, home_groups, False, max_donor_fanout,
            resident_slot, slot_transfer, weight_waves, slot_schedule, arrival_rows, hist_base, prev_plan,
            resident_table, layer_row_base, use_persist, use_relay,
        )
        dispatched = dispatch_token_rows(
            x_norm_i8, x_norm_scale, route_weights, locations, active_tokens, edges, x_window,
            x_signal, rank, epoch, locations_ready, edges_ready, ranks, grouped_cap, TOPK, D, SCALE_PAD, prev_x_retired,
        )

        home_tids = pl.array.create(1, pl.TASK_ID)
        home_tids[0] = layout_done
        if wave_limit > 0:
            borrowed_home_ready = make_bank_groups(
                allocation, bases, slot_table, home_groups, rank, 0, layout_done,
                experts_per_rank, slot_width, width=experts_per_rank, home=True,
            )
            home_tids[0] = borrowed_home_ready
        home_ready = home_tids[0]
        push_done = pl.array.create(1, pl.TASK_ID)
        push_done[0] = slot_ready
        home_done = pl.array.create(1, pl.TASK_ID)
        home_done[0] = home_ready
        slot_done = pl.array.create(1, pl.TASK_ID)
        slot_done[0] = prev_y_retired
        staged_arr = pl.array.create(1, pl.INT32)
        staged_arr[0] = staged_mask
        reuse = pl.array.create(1, pl.TASK_ID)
        reuse[0] = pl.system.task_dummy(deps=[slot_ready, prev_y_retired])
        # The first iteration also runs Home when there are no Slot waves.
        for wave in pl.range(pl.max(1, wave_limit)):
            with pl.scope():
                ticket = (epoch - 1) * weight_waves + pl.cast(wave, pl.INT32) + 1
                wave_reuse = reuse[0]
                weight_tids = pl.array.create(2, pl.TASK_ID)
                weight_tids[0] = wave_reuse
                weight_tids[1] = wave_reuse
                if wave < wave_limit:
                    for peer in pl.range(ranks):
                        if pl.read(slot_schedule, [peer, wave, 0]) == rank:
                            cold_slot = pl.cast(pl.read(slot_schedule, [peer, wave, 1]), pl.INDEX)
                            src_slot = pl.cast(pl.read(slot_schedule, [peer, wave, 3]), pl.INDEX)
                            if use_relay and src_slot >= 0:
                                sent1 = push_projection_from_slot(
                                    slot_w1, slot_s1, peer, src_slot, cold_slot, slot_base,
                                    wave_reuse, MOE_INTER, D, MOE_INTER, workers_per_slot, 64,
                                )
                                sent3 = push_projection_from_slot(
                                    slot_w3, slot_s3, peer, src_slot, cold_slot, slot_base,
                                    wave_reuse, MOE_INTER, D, MOE_INTER, workers_per_slot, 64,
                                )
                                w13_pushed = pl.system.task_dummy(deps=[sent1, sent3])
                                sent2 = push_projection_from_slot(
                                    slot_w2, slot_s2, peer, src_slot, cold_slot, slot_base,
                                    w13_pushed, D, MOE_INTER, D, workers_per_slot, 64,
                                )
                            else:
                                sent1 = push_projection(
                                    routed_w1, routed_w1_scale, slot_table, slot_w1, slot_s1, peer, wave, cold_slot,
                                    slot_base, wave_reuse, experts_per_rank, slot_width, MOE_INTER, D, MOE_INTER, workers_per_slot, 64,
                                )
                                sent3 = push_projection(
                                    routed_w3, routed_w3_scale, slot_table, slot_w3, slot_s3, peer, wave, cold_slot,
                                    slot_base, wave_reuse, experts_per_rank, slot_width, MOE_INTER, D, MOE_INTER, workers_per_slot, 64,
                                )
                                w13_pushed = pl.system.task_dummy(deps=[sent1, sent3])
                                sent2 = push_projection(
                                    routed_w2, routed_w2_scale, slot_table, slot_w2, slot_s2, peer, wave, cold_slot,
                                    slot_base, w13_pushed, experts_per_rank, slot_width, D, MOE_INTER, D, workers_per_slot, 64,
                                )
                            published = publish_weight_wave(
                                w13_signal, w2_signal, rank, peer, ticket, sent1, sent3, sent2,
                            )
                            prev_push = push_done[0]
                            pushes = pl.system.task_dummy(deps=[prev_push, published])
                            push_done[0] = pushes

                    my_donor = pl.cast(pl.read(slot_schedule, [rank, wave, 0]), pl.INDEX)
                    if my_donor >= 0:
                        arrived13 = wait_weight_wave(w13_signal, my_donor, ticket, wave_reuse)
                        arrived2 = wait_weight_wave(w2_signal, my_donor, ticket, wave_reuse)
                        weight_tids[0] = arrived13
                        weight_tids[1] = arrived2

                if wave == 0:
                    home_written = home_bank(
                        x_window, home_groups, y_window, routed_w1, routed_w1_scale,
                        routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                        home_ready, dispatched, prev_x_retired, prev_y_retired, -1, pl.const(0, pl.INDEX),
                        home_ready, home_ready, home_ready, home_ready,
                    )
                    home_done[0] = home_written

                if wave < wave_limit:
                    if pl.read(slot_schedule, [rank, wave, 2]) != 0:
                        my_cold_slot = pl.cast(pl.read(slot_schedule, [rank, wave, 1]), pl.INDEX)
                        my_warm_mask = pl.read(slot_schedule, [rank, wave, 4])
                        w13_ready = weight_tids[0]
                        w2_ready = weight_tids[1]
                        prev_slot = slot_done[0]
                        cur_staged = staged_arr[0]
                        wave_written, upd_staged = run_slot_wave(
                            x_window, y_window, allocation, bases, slot_table, my_cold_slot, my_warm_mask, cur_staged,
                            slot_base, slot_w1, slot_s1, slot_w3, slot_s3, slot_w2, slot_s2,
                            local_w1, local_w3, local_w2, rank, wave, slot_ready, layout_done, dispatched,
                            prev_x_retired, prev_slot, w13_ready, w2_ready,
                        )
                        slot_done[0] = wave_written
                        staged_arr[0] = upd_staged

                # Every rank retires an inner round before any slot can be overwritten.
                if weight_waves > 1:
                    if wave + 1 < wave_limit:
                        local_read = slot_done[0]
                        local_sent = push_done[0]
                        local_done = pl.system.task_dummy(deps=[local_read, local_sent, wave_reuse])
                        reusable = retire_transport(
                            retired_signal, rank, ticket, local_done, ranks, "moonep_weight_retire_rows", "moonep_weight_retire_wait",
                        )
                        reuse[0] = reusable

        final_home = home_done[0]
        final_slot = slot_done[0]
        all_y_written = pl.system.task_dummy(deps=[final_home, final_slot])
        x_retired = all_y_written
        if emit_x_retire != 0:
            x_retired = retire_transport(
                x_retired_signal, rank, epoch, all_y_written, ranks, "moonep_x_retire_rows", "moonep_x_retire_wait",
            )
        y_ready = exchange_ready(edges, y_signal, rank, epoch, edges_ready, all_y_written, ranks, True)
        ffn_out, combined_done = combine_routed_rows(
            locations, active_tokens, shared_out, ffn_out, y_window, rank, y_ready, locations_ready, shared_ready,
            capacity, grouped_cap, TOPK, D, 4096,
        )
        all_published = push_done[0]
        last_reuse = reuse[0]
        reads_and_puts_done = pl.system.task_dummy(deps=[combined_done, all_published, last_reuse])
        retired = retire_transport(
            retired_signal, rank, epoch * weight_waves, reads_and_puts_done, ranks, "moonep_retire_rows", "moonep_retire_wait",
        )
        final_staged = staged_arr[0]
        return combined_done, x_retired, retired, slot_ready, final_staged

    return prefill_moonep_tile


def make_prefill_moonep_local(
    capacity, ranks, experts_per_rank, slots, workers_per_slot, min_copy_rows, max_donor_fanout=2, weight_waves=1,
    arrival_rows=0, persist_slots=False, enable_relay=False,
):
    """Specialize the MoonEP layer for one local prefill wave capacity."""
    prefill_moonep_tile = make_moonep_prefill_tile(
        capacity, ranks, experts_per_rank, slots, workers_per_slot, min_copy_rows, max_donor_fanout, weight_waves,
        arrival_rows, persist_slots=persist_slots, enable_relay=enable_relay,
    )
    borrowing_enabled = min_copy_rows <= ranks * capacity * TOPK and min_copy_rows < 99999
    use_persist = bool(persist_slots and borrowing_enabled)
    local_slots = slots if borrowing_enabled else 1
    local_inter = MOE_INTER if borrowing_enabled else 1
    local_dim = D if borrowing_enabled else 1
    id_tile = min(capacity, PREFILL_INPUT_ID_TILE)
    id_blocks = (capacity + INT64_PER_CACHE_LINE - 1) // INT64_PER_CACHE_LINE

    @pl.jit.inline(auto_scope=False)
    def prefill_moonep_local(
        attn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids_local: pl.Tensor[[PREFILL_LOCAL_T_DYN], pl.INT64],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        x_hc_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
        x_mixed_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
        post_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT], pl.FP32],
        comb_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT * HC_MULT], pl.FP32],
        ffn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
        hist: pld.DistributedTensor,
        x_window: pld.DistributedTensor,
        y_window: pld.DistributedTensor,
        hist_signal: pld.DistributedTensor,
        x_signal: pld.DistributedTensor,
        y_signal: pld.DistributedTensor,
        x_retired_signal: pld.DistributedTensor,
        retired_signal: pld.DistributedTensor,
        w13_signal: pld.DistributedTensor,
        w2_signal: pld.DistributedTensor,
        slot_w1: pld.DistributedTensor,
        slot_s1: pld.DistributedTensor,
        slot_w3: pld.DistributedTensor,
        slot_s3: pld.DistributedTensor,
        slot_w2: pld.DistributedTensor,
        slot_s2: pld.DistributedTensor,
        resident_table: pld.DistributedTensor,
        stage_token: pl.Tensor[[1], pl.INT32],
        layer_completion: pl.Tensor[[1], pl.INT32],
        layer_id: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        group_tokens: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32]:
        """Run one local prefill layer in fixed-capacity MoonEP waves."""
        with pl.scope():
            x_mixed_step = x_mixed_local
            post_ffn_step = post_ffn_local
            comb_ffn_step = comb_ffn_local
            if group_tokens > 0:
                _hc_pre_prefill(
                    attn_out_local, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                    x_mixed_step, post_ffn_step, comb_ffn_step,
                )

        local_rows = pl.tensor.dim(ffn_out_local, 0)
        # All EP ranks participate in every physical wave.
        num_waves = (local_rows + capacity - 1) // capacity
        num_waves_i32 = pl.cast(num_waves, pl.INT32)
        rank = pl.cast(my_rank, pl.INDEX)
        layer_epoch = pl.create_tensor([1], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_wave_fence") as layer_start:
            previous_epoch = pl.read(stage_token, [0])
            pl.write(layer_epoch, [0], pl.max(previous_epoch, layer_id * num_waves_i32))
        epoch_base = pl.read(layer_epoch, [0])

        hist_page_free = pl.array.create(2, pl.TASK_ID)
        hist_page_free[0] = layer_start
        hist_page_free[1] = layer_start
        plan_done = pl.array.create(1, pl.TASK_ID)
        if use_persist:
            resident_slot, slot_loaded = load_resident_slots(
                resident_table, pl.cast(layer_id, pl.INDEX) * ranks, ranks, slots, layer_start,
            )
            plan_done[0] = slot_loaded
        else:
            resident_slot = create_resident_slots(ranks, slots)
            plan_done[0] = layer_start
        x_free = pl.array.create(1, pl.TASK_ID)
        x_free[0] = layer_start
        y_free = pl.array.create(1, pl.TASK_ID)
        y_free[0] = layer_start
        output_done = pl.array.create(1, pl.TASK_ID)
        output_done[0] = layer_start
        staged_mask_arr = pl.array.create(1, pl.INT32)
        staged_mask_arr[0] = pl.const(0, pl.INT32)
        local_w1 = pl.create_tensor([local_slots, local_inter, local_dim], dtype=pl.INT8, manual_dep=True)
        local_w3 = pl.create_tensor([local_slots, local_inter, local_dim], dtype=pl.INT8, manual_dep=True)
        local_w2 = pl.create_tensor([local_slots, local_dim, local_inter], dtype=pl.INT8, manual_dep=True)
        for wave in pl.range(num_waves):
            wave_i32 = pl.cast(wave, pl.INT32)
            moe_epoch = epoch_base + wave_i32 + pl.const(1, pl.INT32)
            emit_x_retire = pl.cast(wave + 1 < num_waves, pl.INT32)
            page = pl.cast(moe_epoch % 2, pl.INDEX)
            with pl.scope():
                ffn_out_step = ffn_out_local
                local_wave_base = wave * capacity
                wave_rows = pl.min(capacity, local_rows - local_wave_base)
                if group_tokens <= 0:
                    wave_rows = pl.cast(0, pl.INDEX)
                wave_rows_i32 = pl.cast(wave_rows, pl.INT32)

                x_mixed_pad = pl.create_tensor([capacity, D], dtype=pl.BF16)
                if wave_rows == capacity:
                    x_mixed_wave = pl.slice(x_mixed_local, [capacity, D], [local_wave_base, 0])
                else:
                    x_mixed_wave = x_mixed_pad
                    for hidden_row in pl.spmd(capacity, name_hint="moonep_hidden_stage"):
                        if hidden_row < wave_rows:
                            hidden_token = local_wave_base + hidden_row
                            x_mixed_row = x_mixed_local[hidden_token : hidden_token + 1, :]
                            x_mixed_pad[hidden_row : hidden_row + 1, :] = x_mixed_row
                        else:
                            x_mixed_zero = pl.full([1, D], dtype=pl.BF16, value=0.0)
                            x_mixed_pad[hidden_row : hidden_row + 1, :] = x_mixed_zero

                input_id_count = pl.tensor.dim(input_ids_local, 0)
                input_ids_rows = pl.reshape(input_ids_local, [input_id_count, 1])
                input_ids_wave_rows = pl.create_tensor([capacity, 1], dtype=pl.INT64)
                if wave_rows == capacity and capacity % INT64_PER_CACHE_LINE == 0:
                    for id_block in pl.spmd(capacity // id_tile, name_hint="moonep_ids_stage"):
                        token0 = id_block * id_tile
                        source0 = local_wave_base + token0
                        input_id_tile = input_ids_rows[source0 : source0 + id_tile, 0:1]
                        input_ids_wave_rows[token0 : token0 + id_tile, 0:1] = input_id_tile
                else:
                    for tail_block in pl.spmd(id_blocks, name_hint="moonep_ids_stage_tail"):
                        token_begin = tail_block * INT64_PER_CACHE_LINE
                        for token_offset in pl.range(INT64_PER_CACHE_LINE):
                            tail_token = token_begin + token_offset
                            input_id = pl.cast(0, pl.INT64)
                            if tail_token < wave_rows:
                                input_id = pl.read(input_ids_rows, [local_wave_base + tail_token, 0])
                            if tail_token < capacity:
                                pl.write(input_ids_wave_rows, [tail_token, 0], input_id)
                input_ids_wave = pl.reshape(input_ids_wave_rows, [capacity])

                ffn_pad = pl.create_tensor([capacity, D], dtype=pl.BF16)
                if wave_rows == capacity:
                    ffn_wave = pl.slice(ffn_out_step, [capacity, D], [local_wave_base, 0])
                else:
                    ffn_wave = ffn_pad
                prev_plan = plan_done[0]
                prev_x_retired = x_free[0]
                prev_y_retired = y_free[0]
                hist_free = hist_page_free[page]
                cur_staged_mask = staged_mask_arr[0]
                combined_done, x_retired, y_retired, planned, next_staged_mask = prefill_moonep_tile(
                    x_mixed_wave, norm_w, gate_w, gate_bias, tid2eid, input_ids_wave,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                    ffn_wave, hist, x_window, y_window,
                    hist_signal, x_signal, y_signal, x_retired_signal, retired_signal, w13_signal, w2_signal,
                    slot_w1, slot_s1, slot_w3, slot_s3, slot_w2, slot_s2, resident_table,
                    local_w1, local_w3, local_w2,
                    resident_slot, layer_id, wave_rows_i32, rank, moe_epoch, emit_x_retire, cur_staged_mask,
                    hist_free, prev_plan, prev_x_retired, prev_y_retired,
                )
                plan_done[0] = planned
                x_free[0] = x_retired
                y_free[0] = y_retired
                staged_mask_arr[0] = next_staged_mask
                # All peers have finished reading this histogram page at Y retirement.
                hist_page_free[page] = y_retired
                previous_output = output_done[0]
                output_done[0] = combined_done
                if wave_rows < capacity:
                    with pl.spmd(capacity, name_hint="moonep_output_store_tail", deps=[combined_done, previous_output]) as stored:
                        token = pl.tile.get_block_idx()
                        if token < wave_rows:
                            local_token = local_wave_base + token
                            ffn_out_step[local_token : local_token + 1, :] = ffn_wave[token : token + 1, :]
                    output_done[0] = stored

        last_output = output_done[0]
        last_y_retired = y_free[0]
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_layer_publish", deps=[last_output, last_y_retired]):
            pl.write(stage_token, [0], epoch_base + num_waves_i32)
            pl.write(layer_completion, [0], layer_id + pl.const(1, pl.INT32))

        with pl.scope():
            if group_tokens > 0:
                hc_post(
                    ffn_out_local, attn_out_local, post_ffn_local, comb_ffn_local,
                    x_hc_local, pl.const(-1, pl.INT32), T_TILE=16,
                )
        return x_hc_local

    return prefill_moonep_local


@pl.jit.inline(auto_scope=False)
def clear_moonep_signals(
    stage_token: pl.Tensor[[1], pl.INT32],
    hist_signal: pld.DistributedTensor,
    x_signal: pld.DistributedTensor,
    y_signal: pld.DistributedTensor,
    x_retired_signal: pld.DistributedTensor,
    retired_signal: pld.DistributedTensor,
    w13_signal: pld.DistributedTensor,
    w2_signal: pld.DistributedTensor,
    ranks: pl.constexpr,
    clear_x_retired: pl.Scalar[pl.BOOL],
) -> pl.Scalar[pl.TASK_ID]:
    """Clear the local signal windows after the final MoonEP wave retires."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_signal_clear") as cleared_tid:
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            zero = pl.cast(0, pl.INT32)
            for src in pl.range(ranks):
                pl.write(hist_signal, [src, 0], zero)
                pl.write(hist_signal, [ranks + src, 0], zero)
                pl.write(x_signal, [src, 0], zero)
                pl.write(y_signal, [src, 0], zero)
                if clear_x_retired:
                    pl.write(x_retired_signal, [src, 0], zero)
                pl.write(retired_signal, [src, 0], zero)
                pl.write(w13_signal, [src, 0], zero)
                pl.write(w2_signal, [src, 0], zero)
    return cleared_tid


def _make_layer(slots, workers_per_slot, min_copy_rows, max_donor_fanout=2, weight_waves=1, arrival_rows=0):
    ranks = N_RANKS
    expert_width = (N_EXPERTS_GLOBAL + 15) // 16 * 16
    grouped_cap = grouped_capacity(ranks, T, N_LOCAL, TOPK, min_copy_rows)
    borrowing_enabled = min_copy_rows <= ranks * T * TOPK and min_copy_rows < 99999
    local_slots = slots if borrowing_enabled else 1
    local_inter = MOE_INTER if borrowing_enabled else 1
    local_dim = D if borrowing_enabled else 1
    tile = make_moonep_prefill_tile(
        T, ranks, N_LOCAL, slots, workers_per_slot, min_copy_rows, max_donor_fanout, weight_waves, arrival_rows,
    )

    @pl.jit
    def moonep_layer(
        # model inputs
        x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[T], pl.INT64],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        # final output
        x_next: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
        hist: pld.DistributedTensor[[2 * ranks, expert_width], pl.INT32],
        x_window: pld.DistributedTensor[[grouped_cap, PACKED_WIDTH], pl.INT8],
        y_window: pld.DistributedTensor[[grouped_cap, D], pl.BF16],
        hist_signal: pld.DistributedTensor[[2 * ranks, SIGNAL_WIDTH], pl.INT32],
        x_signal: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        y_signal: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        x_retired_signal: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        retired_signal: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        w13_signal: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        w2_signal: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        slot_w1: pld.DistributedTensor[[slots * MOE_INTER, D], pl.INT8],
        slot_s1: pld.DistributedTensor[[slots, MOE_INTER], pl.FP32],
        slot_w3: pld.DistributedTensor[[slots * MOE_INTER, D], pl.INT8],
        slot_s3: pld.DistributedTensor[[slots, MOE_INTER], pl.FP32],
        slot_w2: pld.DistributedTensor[[slots * D, MOE_INTER], pl.INT8],
        slot_s2: pld.DistributedTensor[[slots, D], pl.FP32],
        layer_id: pl.Scalar[pl.INT32], num_tokens: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INDEX],
        epoch: pl.Scalar[pl.INT32],
    ):
        x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
        post = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
        comb = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
        hc_pre(x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, x_mixed, post, comb)
        ffn_out = pl.create_tensor([T, D], dtype=pl.BF16)
        resident_slot = create_resident_slots(ranks, slots)
        local_w1 = pl.create_tensor([local_slots, local_inter, local_dim], dtype=pl.INT8, manual_dep=True)
        local_w3 = pl.create_tensor([local_slots, local_inter, local_dim], dtype=pl.INT8, manual_dep=True)
        local_w2 = pl.create_tensor([local_slots, local_dim, local_inter], dtype=pl.INT8, manual_dep=True)
        inputs_ready = pl.system.task_dummy(deps=[])
        _t_combined, _t_x_ret, _t_y_ret, _t_plan, _t_staged = tile(
            x_mixed, norm_w, gate_w, gate_bias, tid2eid, input_ids,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
            ffn_out, hist, x_window, y_window, hist_signal, x_signal, y_signal, x_retired_signal,
            retired_signal, w13_signal, w2_signal, slot_w1, slot_s1, slot_w3, slot_s3, slot_w2, slot_s2,
            hist_signal, local_w1, local_w3, local_w2, resident_slot, layer_id, num_tokens, rank, epoch,
            pl.const(0, pl.INT32), pl.const(0, pl.INT32),
            inputs_ready, inputs_ready, inputs_ready, inputs_ready,
        )
        hc_post(ffn_out, x_hc, post, comb, x_next, pl.const(-1, pl.INT32), T_TILE=8)
        return x_next

    @pl.jit.host
    def l3_moonep_layer(
        x_hc: pl.Tensor[[MOE_ROUNDS, N_RANKS, T, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[N_RANKS, MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[N_RANKS, 3], pl.FP32],
        hc_ffn_base: pl.Tensor[[N_RANKS, MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[N_RANKS, D], pl.BF16],
        gate_w: pl.Tensor[[N_RANKS, N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_RANKS, N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[N_RANKS, VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[MOE_ROUNDS, N_RANKS, T], pl.INT64],
        routed_w1: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER, D], pl.INT8],
        routed_w1_scale: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER, D], pl.INT8],
        routed_w3_scale: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_RANKS, N_LOCAL, D, MOE_INTER], pl.INT8],
        routed_w2_scale: pl.Tensor[[N_RANKS, N_LOCAL, D], pl.FP32],
        shared_w1: pl.Tensor[[N_RANKS, MOE_INTER, D], pl.INT8],
        shared_w1_scale: pl.Tensor[[N_RANKS, MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[N_RANKS, MOE_INTER, D], pl.INT8],
        shared_w3_scale: pl.Tensor[[N_RANKS, MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[N_RANKS, D, MOE_INTER], pl.INT8],
        shared_w2_scale: pl.Tensor[[N_RANKS, D], pl.FP32],
        x_next: pl.Out[pl.Tensor[[MOE_ROUNDS, N_RANKS, T, HC_MULT, D], pl.FP32]],
        layer_id: pl.Scalar[pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        epoch_base: pl.Scalar[pl.INT32],
    ):
        hist_buf = pld.alloc_window_buffer([2 * ranks, expert_width], dtype=pl.INT32)
        x_window_buf = pld.alloc_window_buffer([grouped_cap, PACKED_WIDTH], dtype=pl.INT8)
        y_window_buf = pld.alloc_window_buffer([grouped_cap, D], dtype=pl.BF16)
        hist_signal_buf = pld.alloc_window_buffer([2 * ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        x_signal_buf = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        y_signal_buf = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        x_retired_signal_buf = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        retired_signal_buf = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        w13_signal_buf = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        w2_signal_buf = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        slot_w1_buf = pld.alloc_window_buffer([slots * MOE_INTER, D], dtype=pl.INT8)
        slot_s1_buf = pld.alloc_window_buffer([slots, MOE_INTER], dtype=pl.FP32)
        slot_w3_buf = pld.alloc_window_buffer([slots * MOE_INTER, D], dtype=pl.INT8)
        slot_s3_buf = pld.alloc_window_buffer([slots, MOE_INTER], dtype=pl.FP32)
        slot_w2_buf = pld.alloc_window_buffer([slots * D, MOE_INTER], dtype=pl.INT8)
        slot_s2_buf = pld.alloc_window_buffer([slots, D], dtype=pl.FP32)
        for round_id in pl.range(MOE_ROUNDS):
            epoch = pl.cast(epoch_base + round_id, pl.INT32)
            for r in pl.range(pld.world_size()):
                hist = pld.window(hist_buf, [2 * ranks, expert_width], dtype=pl.INT32)
                x_window = pld.window(x_window_buf, [grouped_cap, PACKED_WIDTH], dtype=pl.INT8)
                y_window = pld.window(y_window_buf, [grouped_cap, D], dtype=pl.BF16)
                hist_signal = pld.window(hist_signal_buf, [2 * ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                x_signal = pld.window(x_signal_buf, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                y_signal = pld.window(y_signal_buf, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                x_retired_signal = pld.window(x_retired_signal_buf, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                retired_signal = pld.window(retired_signal_buf, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                w13_signal = pld.window(w13_signal_buf, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                w2_signal = pld.window(w2_signal_buf, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
                slot_w1 = pld.window(slot_w1_buf, [slots * MOE_INTER, D], dtype=pl.INT8)
                slot_s1 = pld.window(slot_s1_buf, [slots, MOE_INTER], dtype=pl.FP32)
                slot_w3 = pld.window(slot_w3_buf, [slots * MOE_INTER, D], dtype=pl.INT8)
                slot_s3 = pld.window(slot_s3_buf, [slots, MOE_INTER], dtype=pl.FP32)
                slot_w2 = pld.window(slot_w2_buf, [slots * D, MOE_INTER], dtype=pl.INT8)
                slot_s2 = pld.window(slot_s2_buf, [slots, D], dtype=pl.FP32)
                moonep_layer(
                    x_hc[round_id, r], hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
                    norm_w[r], gate_w[r], gate_bias[r], tid2eid[r], input_ids[round_id, r],
                    routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
                    routed_w2[r], routed_w2_scale[r],
                    shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
                    shared_w2[r], shared_w2_scale[r],
                    x_next[round_id, r],
                    hist, x_window, y_window, hist_signal, x_signal, y_signal, x_retired_signal,
                    retired_signal, w13_signal, w2_signal, slot_w1, slot_s1, slot_w3, slot_s3, slot_w2, slot_s2,
                    layer_id, num_tokens, r, epoch, device=r,
                )
        return x_next

    return l3_moonep_layer


def build_moonep_specs(layer_id, num_tokens, routing):
    """Build the native single-layer fixture with the requested expert load."""
    import torch
    import moe

    hash_layer = layer_id < moe.M.num_hash_layers
    if routing == "uniform" or (hash_layer and routing in ("balanced", "real")):
        return moe.build_rounds_tensor_specs(layer_id, num_tokens, routing)

    specs = moe.build_rounds_tensor_specs(layer_id, num_tokens, "uniform")
    named = {spec.name: spec for spec in specs}
    rounds, ranks, capacity = named["input_ids"].shape
    experts, topk = moe.N_EXPERTS_GLOBAL, moe.TOPK
    token = torch.arange(capacity).view(1, 1, -1)
    stream = torch.arange(rounds * ranks).view(rounds, ranks, 1)
    choice = torch.arange(topk)
    if routing == "balanced":
        routes = ((stream * num_tokens + token).unsqueeze(-1) * topk + choice) % experts
    elif routing == "real":
        routes = torch.zeros(capacity, topk, dtype=torch.int64)
        if num_tokens:
            routes[:num_tokens] = torch.tensor(moe._profile_routes(num_tokens))
        routes = routes.expand(rounds, ranks, -1, -1)
    elif routing == "skewed":
        # The nearest 60% of tokens use all four hot experts on rank zero.
        hot = (3 * num_tokens + 2) // 5
        cold_start = token * topk - 4 * token.clamp(max=hot)
        cold_start = cold_start - 4 * (token < hot)
        cold = 4 + (cold_start.unsqueeze(-1) + choice) % (experts - 4)
        routes = torch.where((token < hot).unsqueeze(-1) & (choice < 4), choice, cold)
        routes = routes.expand(rounds, ranks, -1, -1)
    else:
        raise ValueError(f"Unsupported MoonEP routing profile {routing!r}")

    if hash_layer:
        # All ranks replay the same skewed token stream through the same hash table.
        table_rows = min(capacity, max(num_tokens, 1))

        def route_table():
            rows = torch.arange(moe.VOCAB) % table_rows
            table = routes[0, 0, rows].int()
            return table.expand(ranks, -1, -1).contiguous()

        named["input_ids"].init_value = lambda: (token % table_rows).expand(rounds, ranks, capacity).contiguous()
        named["tid2eid"].init_value = route_table
    else:
        # Gate logits read one feature per expert. Positive HC mixing and RMS scaling preserve their order.
        init_x = named["x_hc"].init_value

        def scored_inputs():
            x = init_x()
            scores = torch.full((*routes.shape[:-1], experts), -0.5)
            levels = (1.75 - 0.125 * choice.float()).expand_as(routes)
            scores.scatter_(-1, routes, levels)
            x[..., :experts] = scores.unsqueeze(-2)
            return x

        def diagonal_gate():
            gate = torch.eye(experts, moe.D)
            return gate.expand(ranks, -1, -1).contiguous()

        named["x_hc"].init_value = scored_inputs
        named["gate_w"].init_value = diagonal_gate
        named["tid2eid"].init_value = 0
    return specs


def main():
    import argparse
    import os
    from statistics import median

    import torch
    from golden import ScalarSpec, ratio_reldiff, run
    from moe import MOE_RING_HEAP, golden_moe_rounds
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("--ep", type=int, choices=(2, 4, 8, 16), default=N_RANKS)
    parser.add_argument("--experts-per-rank", type=int, default=N_LOCAL)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(N_RANKS))))
    parser.add_argument("--layer-id", type=int, choices=range(43), default=0)
    parser.add_argument("--token-capacity", type=int, default=T, help="per-rank slab size (default 512)")
    parser.add_argument("--num-tokens", type=int, default=T)
    parser.add_argument("--routing", choices=("uniform", "balanced", "real", "skewed"), default="uniform")
    parser.add_argument("--min-copy-rows", type=int, default=0)
    parser.add_argument("--moonep-arrival-rows", "--arrival-rows", dest="arrival_rows", type=int,
                        default=os.environ.get("PYPTO_DSPARK_MOONEP_ARRIVAL_ROWS", "0"),
                        help="cold W13 arrival in rows (0 uses min(1024, 2 * min_copy_rows))")
    parser.add_argument("--weight-waves", type=int, default=1, help="maximum weight rounds within a token wave")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--workers-per-slot", type=int, default=2)
    parser.add_argument("--max-donor-fanout", type=int, default=2)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--bench-rounds", type=int, default=0)
    args = parser.parse_args()
    try:
        devices = [int(value) for value in args.device.split(",")]
    except ValueError:
        parser.error("--device requires comma-separated device IDs")
    if len(devices) != N_RANKS or len(set(devices)) != N_RANKS or min(devices) < 0:
        parser.error(f"supply {N_RANKS} distinct nonnegative device IDs")
    if not 0 <= args.num_tokens <= T:
        parser.error("--num-tokens must be within the compiled token capacity")
    if args.bench_rounds < 0 or args.bench_rounds and (args.compile_only or args.sim):
        parser.error("positive --bench-rounds requires device execution")
    os.environ.update(PYPTO_BENCH=str(int(args.bench_rounds > 0)), PYPTO_BENCH_WARMUP="4",
                      PYPTO_BENCH_ROUNDS=str(max(1, args.bench_rounds)))
    torch.manual_seed(42)
    specs = build_moonep_specs(args.layer_id, args.num_tokens, args.routing)
    specs.append(ScalarSpec("epoch_base", torch.int32, 1, compile_runtime=True, benchmark_step=MOE_ROUNDS))
    result = run(
        fn=_make_layer(args.slots, args.workers_per_slot, args.min_copy_rows,
                       args.max_donor_fanout, args.weight_waves, args.arrival_rows),
        specs=specs, golden_fn=golden_moe_rounds, compile_only=args.compile_only,
        compare_fn={"x_next": ratio_reldiff(diff_thd=3e-3, pct_thd=0.05)},
        config=dict(backend_type=args.platform, execution_mode=args.sim, ring_heap=MOE_RING_HEAP,
                    distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)),
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if args.bench_rounds:
        samples = result.bench.per_rank("effective") if result.bench else {}
        if len(samples) != N_RANKS or any(len(v) != args.bench_rounds for v in samples.values()):
            raise SystemExit("Incomplete per-rank benchmark")
        medians = [median(v) for v in samples.values()]
        print(f"EP{N_RANKS} warmup=3 rounds={args.bench_rounds} fastest_rank_median_us={min(medians):.2f} "
              f"slowest_rank_median_us={max(medians):.2f}")


if __name__ == "__main__":
    main()
