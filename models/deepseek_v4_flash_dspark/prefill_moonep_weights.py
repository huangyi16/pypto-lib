# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Exchange one DSpark W8A8 expert per rank and measure MoonEP push or expert compute.

The slot table holds one donor per destination and wave. Its first entry names
that donor, and negative entries mark empty slots. Payload windows hold physical
NZ bytes in 2D ND storage. Scales are ordinary FP32 rows.
"""

from math import gcd

import pypto.language as pl
import pypto.language.distributed as pld

from config import FLASH

# Model dimensions
D = FLASH.hidden_size
INTER = FLASH.moe_intermediate_size

# Two-rank probe dimensions
RANKS = 2
SIGNAL_WIDTH = 16
WEIGHT_BYTES = INTER * D
AUDIT_BYTES = 3 * WEIGHT_BYTES + 4 * (2 * INTER + D)


@pl.jit.inline(auto_scope=False)
def wait_slot_reuse(
    slot_table: pl.Tensor, consumed: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], peer: pl.Scalar[pl.INDEX],
    wave: pl.Scalar[pl.INDEX], ticket: pl.Scalar[pl.INT32], plan_ready: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slot_stride: pl.constexpr,
):
    """Wait for this destination to finish reading the preceding wave."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_wait_slots",
               deps=[plan_ready], allow_early_resolve=False) as reuse_ready:
        reuse_expert = pl.read(slot_table, [peer, wave * slot_stride])
        if wave > 0 and reuse_expert >= 0 and reuse_expert // experts_per_rank == rank:
            previous_ticket = ticket - pl.const(1, pl.INT32)
            pld.system.defer_wait(consumed, [peer, 0], previous_ticket, cmp=pld.WaitCmp.Ge)
    return reuse_ready


@pl.jit.inline(auto_scope=False)
def push_projection(
    payload: pl.Tensor, scale: pl.Tensor, slot_table: pl.Tensor,
    payload_slots: pld.DistributedTensor, scale_slots: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], peer: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX],
    reuse_ready: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slots: pl.constexpr, slot_stride: pl.constexpr,
    payload_rows: pl.constexpr, payload_cols: pl.constexpr, scale_cols: pl.constexpr,
    workers_per_slot: pl.constexpr = 4, chunk_rows: pl.constexpr = 64,
):
    """Send prepacked NZ bytes and their FP32 channel scales for each owned slot.

    The flat ND destination has shape [slots * payload_rows, payload_cols].
    Workers partition physical rows, including a possible remainder. The A3
    staging limit is 64 KiB per ping/pong tile, within its 184 KiB usable UB.
    Supply both constexpr tuning arguments at PyPTO inline call sites.
    """
    # Resolve the staging extent as a Python integer at the inline call boundary.
    copied = _push_stripes(payload, scale, slot_table, payload_slots, scale_slots, rank, peer, wave, reuse_ready,
                           experts_per_rank, slots, slot_stride, payload_rows, payload_cols, scale_cols,
                           workers_per_slot, chunk_rows if chunk_rows * payload_cols <= 65536 else 65536 // payload_cols)
    return copied


@pl.jit.inline(auto_scope=False)
def _push_stripes(
    payload: pl.Tensor, scale: pl.Tensor, slot_table: pl.Tensor,
    payload_slots: pld.DistributedTensor, scale_slots: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], peer: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX],
    reuse_ready: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slots: pl.constexpr, slot_stride: pl.constexpr,
    payload_rows: pl.constexpr, payload_cols: pl.constexpr, scale_cols: pl.constexpr,
    workers_per_slot: pl.constexpr, chunk_rows: pl.constexpr,
):
    pl.static_assert(0 < workers_per_slot <= payload_rows)
    pl.static_assert(chunk_rows > 0)
    flat = pl.reshape(payload, [experts_per_rank * payload_rows * payload_cols])
    raw = pl.tensor.view(flat, [experts_per_rank * payload_rows, payload_cols], layout=pl.ND)
    stripe = payload_rows // workers_per_slot
    with pl.spmd(slots * workers_per_slot, name_hint="moonep_put_projection", deps=[reuse_ready]) as copied:
        worker = pl.tile.get_block_idx()
        slot = worker // workers_per_slot
        sub_id = worker % workers_per_slot
        expert = pl.read(slot_table, [peer, wave * slot_stride + slot])
        if expert >= 0 and expert // experts_per_rank == rank:
            local = pl.cast(expert % experts_per_rank, pl.INDEX)
            src_row = local * payload_rows + sub_id * stripe
            dst_row = slot * payload_rows + sub_id * stripe
            pld.tensor.put(payload_slots, peer, raw, [dst_row, 0], [src_row, 0], [stripe, payload_cols],
                           chunk_rows=chunk_rows, chunk_cols=payload_cols, pipeline=True)
            if sub_id < payload_rows % workers_per_slot:
                tail = stripe * workers_per_slot + sub_id
                pld.tensor.put(payload_slots, peer, raw, [slot * payload_rows + tail, 0], [local * payload_rows + tail, 0],
                               [1, payload_cols], chunk_rows=1, chunk_cols=payload_cols, pipeline=True)
            if sub_id == 0:
                pld.tensor.put(scale_slots, peer, scale, [slot, 0], [local, 0], [1, scale_cols],
                               chunk_rows=1, chunk_cols=scale_cols)
    return copied


@pl.jit.inline(auto_scope=False)
def stage_slot_projection(
    slot_src: pld.DistributedTensor, local_dst: pl.Tensor, slot_table: pl.Tensor,
    rank: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID],
    slots: pl.constexpr, slot_stride: pl.constexpr,
    payload_rows: pl.constexpr, payload_cols: pl.constexpr,
    workers_per_slot: pl.constexpr = 8, chunk_rows: pl.constexpr = 16,
) -> pl.Scalar[pl.TASK_ID]:
    """Copy each occupied slot's physical NZ bytes into local storage."""
    staged = _stage_stripes(
        slot_src, local_dst, slot_table, rank, wave, ready, slots, slot_stride, payload_rows, payload_cols,
        workers_per_slot, chunk_rows if chunk_rows * payload_cols <= 65536 else 65536 // payload_cols,
    )
    return staged


@pl.jit.inline(auto_scope=False)
def _stage_stripes(
    slot_src: pld.DistributedTensor, local_dst: pl.Tensor, slot_table: pl.Tensor,
    rank: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID],
    slots: pl.constexpr, slot_stride: pl.constexpr,
    payload_rows: pl.constexpr, payload_cols: pl.constexpr,
    workers_per_slot: pl.constexpr, chunk_rows: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    pl.static_assert(payload_rows % (workers_per_slot * chunk_rows) == 0)
    stripe = payload_rows // workers_per_slot
    with pl.spmd(slots * workers_per_slot, name_hint="moonep_stage_slot_nz", deps=[ready]) as staged:
        worker = pl.tile.get_block_idx()
        slot = worker // workers_per_slot
        sub_id = worker % workers_per_slot
        expert = pl.read(slot_table, [rank, wave * slot_stride + slot])
        if expert >= 0:
            src_base = slot * payload_rows + sub_id * stripe
            dst_base = sub_id * stripe
            for r0 in pl.pipeline(0, stripe, chunk_rows, stage=2):
                tile = pl.load(slot_src, [src_base + r0, 0], [chunk_rows, payload_cols])
                tile3d = pl.tile.reshape(tile, [1, chunk_rows, payload_cols])
                local_dst = pl.store(tile3d, [slot, dst_base + r0, 0], local_dst)
    return staged


@pl.jit.inline(auto_scope=False)
def publish_weight_wave(
    slot_table: pl.Tensor, w13_signal: pld.DistributedTensor, w2_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], peer: pl.Scalar[pl.INDEX],
    wave: pl.Scalar[pl.INDEX], ticket: pl.Scalar[pl.INT32],
    w1_copied: pl.Scalar[pl.TASK_ID], w3_copied: pl.Scalar[pl.TASK_ID], w2_copied: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slot_stride: pl.constexpr,
):
    """Publish W13 and W2 readiness independently after the corresponding puts finish."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_publish_w13",
               deps=[w1_copied, w3_copied]) as published_w13:
        publish_w13_expert = pl.read(slot_table, [peer, wave * slot_stride])
        if publish_w13_expert >= 0 and publish_w13_expert // experts_per_rank == rank:
            pld.system.notify(w13_signal, peer, [rank, 0], ticket, op=pld.NotifyOp.Set)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_publish_w2", deps=[w2_copied]) as published_w2:
        publish_w2_expert = pl.read(slot_table, [peer, wave * slot_stride])
        if publish_w2_expert >= 0 and publish_w2_expert // experts_per_rank == rank:
            pld.system.notify(w2_signal, peer, [rank, 0], ticket, op=pld.NotifyOp.Set)
    published = pl.system.task_dummy(deps=[published_w13, published_w2])
    return published


@pl.jit.inline(auto_scope=False)
def wait_weight_wave(
    slot_table: pl.Tensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX], ticket: pl.Scalar[pl.INT32],
    plan_ready: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slot_stride: pl.constexpr,
):
    """Wait for the local wave from the destination's single donor."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_wait_weights",
               deps=[plan_ready], allow_early_resolve=False) as weight_ready:
        weight_expert = pl.read(slot_table, [rank, wave * slot_stride])
        if weight_expert >= 0:
            weight_donor = pl.cast(weight_expert // experts_per_rank, pl.INDEX)
            pld.system.defer_wait(signal, [weight_donor, 0], ticket, cmp=pld.WaitCmp.Ge)
    return weight_ready


@pl.jit.inline(auto_scope=False)
def release_weight_wave(
    slot_table: pl.Tensor, consumed: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], wave: pl.Scalar[pl.INDEX], ticket: pl.Scalar[pl.INT32],
    w1_read: pl.Scalar[pl.TASK_ID], w3_read: pl.Scalar[pl.TASK_ID], w2_read: pl.Scalar[pl.TASK_ID],
    experts_per_rank: pl.constexpr, slot_stride: pl.constexpr, wave_count: pl.constexpr,
):
    """Allow the donor to reuse this destination's slots."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_release_slots",
               deps=[w1_read, w3_read, w2_read]) as released:
        if wave + 1 < wave_count:
            release_expert = pl.read(slot_table, [rank, (wave + 1) * slot_stride])
            if release_expert >= 0:
                release_donor = pl.cast(release_expert // experts_per_rank, pl.INDEX)
                pld.system.notify(consumed, release_donor, [rank, 0], ticket, op=pld.NotifyOp.Set)
    return released


@pl.jit.inline(auto_scope=False)
def _snapshot(payload: pl.Tensor, scale: pl.Tensor, output: pl.Tensor,
              ready: pl.Scalar[pl.TASK_ID], rows: pl.constexpr, cols: pl.constexpr,
              payload_offset: pl.constexpr, scale_offset: pl.constexpr):
    """Save a projection's complete wire image on the validation dispatch."""
    with pl.spmd(32, name_hint="moonep_check_bytes", deps=[ready]):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker * 8, rows, 32 * 8):
            data = pl.load(payload, [row, 0], [8, cols])
            flat = pl.tile.reshape(data, [1, 8 * cols])
            pl.store(flat, [0, payload_offset + row * cols], output)
        if worker == 0:
            scales = pl.load(scale, [0, 0], [1, rows])
            scale_bytes = pl.reinterpret_view(scales, pl.INT8, shape=[1, 4 * rows])
            pl.store(scale_bytes, [0, scale_offset], output)


def _make_probe(mode, rows, workers):
    """Build the selected L3 entry with one expert and one receive slot per rank."""
    from moe import PREFILL_MOE_EXPERT_SCALE_PAD as PAD
    from moe import _make_expert_down_proj_tile, _make_expert_gate_up_quant_tile

    capacity = (rows + 15) // 16 * 16
    row_tile = gcd(capacity, 128)
    gate_up = _make_expert_gate_up_quant_tile(capacity, row_tile)
    down = _make_expert_down_proj_tile(capacity, row_tile)

    @pl.jit.inline(auto_scope=False)
    def compute(x: pl.Tensor, aux: pl.Tensor, w1: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ], s1: pl.Tensor,
                w3: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ], s3: pl.Tensor,
                w2: pl.Tensor[[1, D, INTER], pl.INT8, pl.NZ], s2: pl.Tensor, y: pl.Tensor, ready: pl.Scalar[pl.TASK_ID]):
        h = pl.create_tensor([capacity, INTER], dtype=pl.INT8)
        h_scale = pl.create_tensor([capacity, 1], dtype=pl.FP32)
        expert = pl.const(0, pl.INDEX)
        for tile in pl.parallel(capacity // row_tile):
            start = tile * row_tile
            valid = pl.min(row_tile, rows - start)
            gate_up(x, aux, h, h_scale, start, expert, valid, ready, w1, s1, w3, s3)
            down(aux, h, h_scale, start, expert, w2, s2, y)

    if mode == "compute":
        @pl.jit
        def local_expert(
            x: pl.Tensor[[capacity, D], pl.INT8], aux: pl.Tensor[[capacity, PAD], pl.FP32],
            w1: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ], s1: pl.Tensor[[1, INTER], pl.FP32],
            w3: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ], s3: pl.Tensor[[1, INTER], pl.FP32],
            w2: pl.Tensor[[1, D, INTER], pl.INT8, pl.NZ], s2: pl.Tensor[[1, D], pl.FP32],
            out: pl.Out[pl.Tensor[[capacity, D], pl.BF16]],
        ):
            ready = pl.system.task_dummy(deps=[])
            compute(x, aux, w1, s1, w3, s3, w2, s2, out, ready)
            return out

        @pl.jit.host
        def compute_probe(
            x: pl.Tensor[[RANKS, capacity, D], pl.INT8], aux: pl.Tensor[[RANKS, capacity, PAD], pl.FP32],
            w1: pl.Tensor[[RANKS, 1, INTER, D], pl.INT8], s1: pl.Tensor[[RANKS, 1, INTER], pl.FP32],
            w3: pl.Tensor[[RANKS, 1, INTER, D], pl.INT8], s3: pl.Tensor[[RANKS, 1, INTER], pl.FP32],
            w2: pl.Tensor[[RANKS, 1, D, INTER], pl.INT8], s2: pl.Tensor[[RANKS, 1, D], pl.FP32],
            out: pl.Out[pl.Tensor[[RANKS, capacity, D], pl.BF16]],
        ):
            for rank in pl.range(pld.world_size()):
                local_expert(x[rank], aux[rank], w1[rank], s1[rank], w3[rank], s3[rank],
                             w2[rank], s2[rank], out[rank], device=rank)
            return out

        return compute_probe

    full = mode == "full"
    out_shape = (capacity, D) if full else (1, AUDIT_BYTES)
    out_dtype = pl.BF16 if full else pl.INT8
    read13 = (1, INTER, D) if full else (INTER, D)
    read2 = (1, D, INTER) if full else (D, INTER)

    @pl.jit
    def send_weights(
        w1: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ], s1: pl.Tensor[[1, INTER], pl.FP32],
        w3: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ], s3: pl.Tensor[[1, INTER], pl.FP32],
        w2: pl.Tensor[[1, D, INTER], pl.INT8, pl.NZ], s2: pl.Tensor[[1, D], pl.FP32],
        slot1: pld.DistributedTensor[[INTER, D], pl.INT8], scale1: pld.DistributedTensor[[1, INTER], pl.FP32],
        slot3: pld.DistributedTensor[[INTER, D], pl.INT8], scale3: pld.DistributedTensor[[1, INTER], pl.FP32],
        slot2: pld.DistributedTensor[[D, INTER], pl.INT8], scale2: pld.DistributedTensor[[1, D], pl.FP32],
        signal13: pld.DistributedTensor[[RANKS, SIGNAL_WIDTH], pl.INT32],
        signal2: pld.DistributedTensor[[RANKS, SIGNAL_WIDTH], pl.INT32],
        consumed: pld.DistributedTensor[[RANKS, SIGNAL_WIDTH], pl.INT32],
        rank: pl.Scalar[pl.INDEX], ticket: pl.Scalar[pl.INT32],
    ):
        table = pl.create_tensor([RANKS, 1], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_peer_plan") as plan:
            pl.write(table, [0, 0], pl.const(1, pl.INT32))
            pl.write(table, [1, 0], pl.const(0, pl.INT32))
        peer = 1 - rank
        wave = pl.const(0, pl.INDEX)
        reuse = wait_slot_reuse(table, consumed, rank, peer, wave, ticket, plan, 1, 1)
        c1 = push_projection(w1, s1, table, slot1, scale1, rank, peer, wave, reuse, 1, 1, 1, INTER, D, INTER, workers, 64)
        c3 = push_projection(w3, s3, table, slot3, scale3, rank, peer, wave, reuse, 1, 1, 1, INTER, D, INTER, workers, 64)
        c2 = push_projection(w2, s2, table, slot2, scale2, rank, peer, wave, reuse, 1, 1, 1, D, INTER, D, workers, 64)
        _published = publish_weight_wave(table, signal13, signal2, rank, peer, wave, ticket, c1, c3, c2, 1, 1)

    if full:

        @pl.jit.inline(auto_scope=False)
        def consume(x: pl.Tensor, aux: pl.Tensor, local1: pl.Tensor, scale1: pl.Tensor,
                    local3: pl.Tensor, scale3: pl.Tensor, local2: pl.Tensor, scale2: pl.Tensor,
                    out: pl.Tensor, ready: pl.Scalar[pl.TASK_ID], ticket: pl.Scalar[pl.INT32]):
            # Same GM as the put destinations, bound through local ND CHIP parameters.
            nz1: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ] = local1[:, :, :]
            nz3: pl.Tensor[[1, INTER, D], pl.INT8, pl.NZ] = local3[:, :, :]
            nz2: pl.Tensor[[1, D, INTER], pl.INT8, pl.NZ] = local2[:, :, :]
            compute(x, aux, nz1, scale1, nz3, scale3, nz2, scale2, out, ready)
    else:

        @pl.jit.inline(auto_scope=False)
        def consume(x: pl.Tensor, aux: pl.Tensor, local1: pl.Tensor, scale1: pl.Tensor,
                    local3: pl.Tensor, scale3: pl.Tensor, local2: pl.Tensor, scale2: pl.Tensor,
                    out: pl.Tensor, ready: pl.Scalar[pl.TASK_ID], ticket: pl.Scalar[pl.INT32]):
            if ticket == 1:
                _snapshot(local1, scale1, out, ready, INTER, D, 0, 3 * WEIGHT_BYTES)
                _snapshot(local3, scale3, out, ready, INTER, D, WEIGHT_BYTES, 3 * WEIGHT_BYTES + 4 * INTER)
                _snapshot(local2, scale2, out, ready, D, INTER, 2 * WEIGHT_BYTES, 3 * WEIGHT_BYTES + 8 * INTER)

    @pl.jit
    def receive_weights(
        x: pl.Tensor[[capacity, D], pl.INT8], aux: pl.Tensor[[capacity, PAD], pl.FP32],
        local1: pl.Tensor[[*read13], pl.INT8], scale1: pl.Tensor[[1, INTER], pl.FP32],
        local3: pl.Tensor[[*read13], pl.INT8], scale3: pl.Tensor[[1, INTER], pl.FP32],
        local2: pl.Tensor[[*read2], pl.INT8], scale2: pl.Tensor[[1, D], pl.FP32],
        signal13: pld.DistributedTensor[[RANKS, SIGNAL_WIDTH], pl.INT32],
        signal2: pld.DistributedTensor[[RANKS, SIGNAL_WIDTH], pl.INT32],
        out: pl.Out[pl.Tensor[[*out_shape], out_dtype]], rank: pl.Scalar[pl.INDEX], ticket: pl.Scalar[pl.INT32],
    ):
        table = pl.create_tensor([RANKS, 1], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_peer_plan") as plan:
            pl.write(table, [0, 0], pl.const(1, pl.INT32))
            pl.write(table, [1, 0], pl.const(0, pl.INT32))
        wave = pl.const(0, pl.INDEX)
        ready13 = wait_weight_wave(table, signal13, rank, wave, ticket, plan, 1, 1)
        ready2 = wait_weight_wave(table, signal2, rank, wave, ticket, plan, 1, 1)
        ready = pl.system.task_dummy(deps=[ready13, ready2])
        consume(x, aux, local1, scale1, local3, scale3, local2, scale2, out, ready, ticket)
        return out

    @pl.jit.host
    def exchange_probe(
        x: pl.Tensor[[RANKS, capacity, D], pl.INT8], aux: pl.Tensor[[RANKS, capacity, PAD], pl.FP32],
        w1: pl.Tensor[[RANKS, 1, INTER, D], pl.INT8], s1: pl.Tensor[[RANKS, 1, INTER], pl.FP32],
        w3: pl.Tensor[[RANKS, 1, INTER, D], pl.INT8], s3: pl.Tensor[[RANKS, 1, INTER], pl.FP32],
        w2: pl.Tensor[[RANKS, 1, D, INTER], pl.INT8], s2: pl.Tensor[[RANKS, 1, D], pl.FP32],
        out: pl.Out[pl.Tensor[[RANKS, *out_shape], out_dtype]], ticket: pl.Scalar[pl.INT32],
    ):
        b1 = pld.alloc_window_buffer([INTER, D], dtype=pl.INT8)
        b3 = pld.alloc_window_buffer([INTER, D], dtype=pl.INT8)
        b2 = pld.alloc_window_buffer([D, INTER], dtype=pl.INT8)
        bs1 = pld.alloc_window_buffer([1, INTER], dtype=pl.FP32)
        bs3 = pld.alloc_window_buffer([1, INTER], dtype=pl.FP32)
        bs2 = pld.alloc_window_buffer([1, D], dtype=pl.FP32)
        f13 = pld.alloc_window_buffer([RANKS, SIGNAL_WIDTH], dtype=pl.INT32)
        f2 = pld.alloc_window_buffer([RANKS, SIGNAL_WIDTH], dtype=pl.INT32)
        fc = pld.alloc_window_buffer([RANKS, SIGNAL_WIDTH], dtype=pl.INT32)
        for rank in pl.range(pld.world_size()):
            slot1 = pld.window(b1, [INTER, D], dtype=pl.INT8)
            slot3 = pld.window(b3, [INTER, D], dtype=pl.INT8)
            slot2 = pld.window(b2, [D, INTER], dtype=pl.INT8)
            scale1 = pld.window(bs1, [1, INTER], dtype=pl.FP32)
            scale3 = pld.window(bs3, [1, INTER], dtype=pl.FP32)
            scale2 = pld.window(bs2, [1, D], dtype=pl.FP32)
            signal13 = pld.window(f13, [RANKS, SIGNAL_WIDTH], dtype=pl.INT32)
            signal2 = pld.window(f2, [RANKS, SIGNAL_WIDTH], dtype=pl.INT32)
            consumed = pld.window(fc, [RANKS, SIGNAL_WIDTH], dtype=pl.INT32)
            send_weights(w1[rank], s1[rank], w3[rank], s3[rank], w2[rank], s2[rank],
                         slot1, scale1, slot3, scale3, slot2, scale2, signal13, signal2, consumed,
                         rank, ticket, device=rank)
            # The next CHIP dispatch binds the same buffers once as local inputs.
            # A full-range NZ slice then gives the Cube kernels their blocked layout.
            local1 = pld.window(b1, read13, dtype=pl.INT8)
            local3 = pld.window(b3, read13, dtype=pl.INT8)
            local2 = pld.window(b2, read2, dtype=pl.INT8)
            receive_weights(x[rank], aux[rank], local1, scale1, local3, scale3, local2, scale2,
                            signal13, signal2, out[rank], rank, ticket, device=rank)
        return out

    return exchange_probe


def _specs(mode, rows):
    import torch
    from golden import ScalarSpec, TensorSpec
    from moe import PREFILL_MOE_EXPERT_SCALE_PAD
    from utils import pack_nz

    capacity = (rows + 15) // 16 * 16
    rng = torch.Generator().manual_seed(2412)

    def stacked(name, shape, dtype, init=None):
        return TensorSpec(name, [RANKS, *shape], dtype, init_value=init, resident="stacked")

    def tokens():
        x = torch.zeros(RANKS, capacity, D, dtype=torch.int8)
        columns = torch.randint(D, (RANKS, rows, 1), generator=rng)
        x[:, :rows].scatter_(2, columns, 1)
        return x

    def aux():
        data = torch.zeros(RANKS, capacity, PREFILL_MOE_EXPERT_SCALE_PAD)
        data[:, :rows, 0] = 2.0 ** torch.randint(3, (RANKS, rows), generator=rng).float()
        data[:, :rows, 1] = 2.0 ** -torch.randint(3, (RANKS, rows), generator=rng).float()
        return data

    specs = [stacked("x", (capacity, D), torch.int8, tokens),
             stacked("aux", (capacity, PREFILL_MOE_EXPERT_SCALE_PAD), torch.float32, aux)]
    for name, n, k in (("1", INTER, D), ("3", INTER, D), ("2", D, INTER)):
        scales = 2.0 ** -torch.randint(1, 5, (RANKS, 1, n), generator=rng).float()

        def weight(projection=name, channels=n, width=k, channel_scales=scales):
            shape = (RANKS, 1, channels, width)
            # One-hot inputs select rank-specific columns. Quantization covers
            # several signed levels, with bounded magnitudes away from half ties.
            if projection == "2":
                codes = torch.randint(-3, 4, shape, dtype=torch.int8, generator=rng)
            else:
                if projection == "1":
                    levels = 4 * torch.randint(2, shape, dtype=torch.int8, generator=rng)
                else:
                    levels = torch.randint(-3, 4, shape, dtype=torch.int8, generator=rng)
                codes = levels * channel_scales.reciprocal().to(torch.int8).unsqueeze(-1)
            return pack_nz(codes)

        specs.extend([stacked("w" + name, (1, n, k), torch.int8, weight),
                      stacked("s" + name, (1, n), torch.float32, scales)])
    if mode == "push":
        specs.append(stacked("out", (1, AUDIT_BYTES), torch.int8))
    else:
        specs.append(stacked("out", (capacity, D), torch.bfloat16))
    if mode != "compute":
        specs.append(ScalarSpec("ticket", torch.int32, 1, compile_runtime=True, benchmark_step=1))
    return specs


def _golden(tensors, mode):
    import torch
    from utils import int8_quant_per_row, unpack_nz

    for rank in range(RANKS):
        owner = rank if mode == "compute" else 1 - rank
        if mode == "push":
            parts = [tensors[key][owner].view(torch.int8).flatten() for key in ("w1", "w3", "w2", "s1", "s3", "s2")]
            tensors["out"][rank, 0].copy_(torch.cat(parts))
            continue

        aux = tensors["aux"][rank]

        def project(x, row_scale, index):
            w = unpack_nz(tensors[f"w{index}"][owner, 0])
            # The fixture's integer dot products fit exactly in FP32.
            acc = x.float() @ w.float().T
            return (acc * row_scale) * tensors[f"s{index}"][owner]

        x = tensors["x"][rank]
        gate = project(x, aux[:, :1], 1)
        up = project(x, aux[:, :1], 3)
        if FLASH.swiglu_limit > 0:
            gate = gate.clamp(max=FLASH.swiglu_limit)
            up = up.clamp(-FLASH.swiglu_limit, FLASH.swiglu_limit)
        hidden = (gate * (1 + (-gate).exp()).reciprocal()) * up
        q, dq = int8_quant_per_row(hidden)
        tensors["out"][rank].copy_(project(q, dq * aux[:, 1:2], 2).bfloat16())


if __name__ == "__main__":
    import argparse
    import os
    from functools import partial
    from statistics import median

    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", default="0,1")
    parser.add_argument("--mode", choices=("full", "push", "compute"), default="full",
                        help="full exchanges and computes, push measures transport, compute uses local weights")
    parser.add_argument("--workers-per-slot", type=int, default=4)
    parser.add_argument("--rows", type=int, default=128, help="active tokens per expert (default 128)")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--bench-rounds", type=int, default=0,
                        help="timed device rounds after exact validation and three warmups (default 0)")
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    try:
        devices = [int(value) for value in args.device.split(",")]
    except ValueError:
        parser.error("--device takes two comma-separated device IDs")
    if len(devices) != RANKS or len(set(devices)) != RANKS or min(devices) < 0:
        parser.error("supply two distinct nonnegative device IDs")
    if not 1 <= args.workers_per_slot <= min(INTER, D):
        parser.error("--workers-per-slot must be between one and the smaller projection row count")
    if args.rows <= 0 or args.bench_rounds < 0:
        parser.error("--rows must be positive and --bench-rounds must be nonnegative")
    if args.bench_rounds and (args.compile_only or args.sim):
        parser.error("--bench-rounds requires device execution")

    # The resident runner counts its correctness dispatch as the first discarded launch.
    os.environ.update(PYPTO_BENCH=str(int(args.bench_rounds > 0)), PYPTO_BENCH_WARMUP=str(1 + 3),
                      PYPTO_BENCH_ROUNDS=str(max(1, args.bench_rounds)))
    result = run(
        fn=_make_probe(args.mode, args.rows, args.workers_per_slot), specs=_specs(args.mode, args.rows),
        golden_fn=partial(_golden, mode=args.mode), atol=0, rtol=0, compile_only=args.compile_only,
        config=dict(backend_type=args.platform, execution_mode=args.sim,
                    distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)),
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if args.bench_rounds:
        if result.bench is None:
            raise SystemExit("No device benchmark samples were captured")
        rank_samples = result.bench.per_rank("effective")
        host_samples = result.bench.per_round("union")
        if len(host_samples) != args.bench_rounds or len(rank_samples) != RANKS:
            raise SystemExit("Incomplete two-rank benchmark")
        if any(len(samples) != args.bench_rounds for samples in rank_samples.values()):
            raise SystemExit("Incomplete per-rank device timing")
        fastest = min(median(samples) for samples in rank_samples.values())
        print(f"{args.mode} rows={args.rows} workers_per_slot={args.workers_per_slot} warmup=3 rounds={args.bench_rounds} "
              f"fastest_rank_summed_device_median_us={fastest:.2f} host_union_median_us={median(host_samples):.2f}")
