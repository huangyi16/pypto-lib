# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Dispatch W8A8 prefill token rows to expert windows and combine the routed BF16 results."""

import pypto.language as pl
import pypto.language.distributed as pld

from prefill_moonep_plan import specialize_route_guards

ROW_WORKERS = 48
ROW_ALIGNMENT = 16


@pl.jit.inline(auto_scope=False)
def exchange_ready(
    edges: pl.Tensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], epoch: pl.Scalar[pl.INT32],
    edges_done: pl.Scalar[pl.TASK_ID], data_done: pl.Scalar[pl.TASK_ID],
    ranks: pl.constexpr, reverse: pl.constexpr,
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_rows_notify", deps=[edges_done, data_done]) as published:
        for peer in pl.range(ranks):
            if reverse:
                count = pl.read(edges, [peer, rank])
            else:
                count = pl.read(edges, [rank, peer])
            if peer != rank and count > 0:
                pld.system.notify(signal, peer, [rank, 0], epoch, op=pld.NotifyOp.Set)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_rows_wait", deps=[published],
               allow_early_resolve=False) as received:
        # Collect incoming edges before registering deferred waits.
        mask = pl.const(0, pl.INT32)
        for source in pl.range(ranks):
            if reverse:
                incoming = pl.read(edges, [rank, source])
            else:
                incoming = pl.read(edges, [source, rank])
            mask = mask * pl.const(2, pl.INT32)
            if source != rank and incoming > 0:
                mask = mask + pl.const(1, pl.INT32)
        for bit in pl.range(ranks):
            if mask % pl.const(2, pl.INT32) != 0:
                pld.system.defer_wait(signal, [ranks - 1 - bit, 0], epoch, cmp=pld.WaitCmp.Ge)
            mask = mask // pl.const(2, pl.INT32)
    return received


@pl.jit.inline(auto_scope=False)
@specialize_route_guards
def dispatch_token_rows(
    x_norm_i8: pl.Tensor, x_norm_scale: pl.Tensor, route_weights: pl.Tensor, locations: pl.Tensor,
    active_tokens: pl.Scalar[pl.INT32], edges: pl.Tensor,
    x_window: pld.DistributedTensor, x_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], epoch: pl.Scalar[pl.INT32],
    locations_done: pl.Scalar[pl.TASK_ID], edges_done: pl.Scalar[pl.TASK_ID],
    ranks: pl.constexpr, grouped_cap: pl.constexpr, topk: pl.constexpr, hidden: pl.constexpr, scale_pad: pl.constexpr,
    prev_x_retired: pl.Scalar[pl.TASK_ID],
    sparse: pl.constexpr = False,
):
    with pl.spmd(ROW_WORKERS, name_hint="moonep_dispatch_tokens", deps=[locations_done, prev_x_retired]) as sent:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, pl.cast(active_tokens, pl.INDEX), ROW_WORKERS):
            x = pl.load(x_norm_i8, [token, 0], [1, hidden])
            x_scale = pl.read(x_norm_scale, [token, 0])
            weights = pl.load(route_weights, [token, 0], [1, ((topk + 7) // 8) * 8], valid_shape=[1, topk])
            addresses = pl.load(locations, [token, 0], [1, ((topk + 7) // 8) * 8], valid_shape=[1, topk])
            payload = pl.tile.create([1, hidden + scale_pad * 4], dtype=pl.INT8)
            payload = pl.tile.assemble(payload, x, [0, 0])
            aux = pl.tile.full([1, scale_pad], dtype=pl.FP32, value=0.0)
            pl.write(aux, [0, 0], x_scale)
            for k in pl.range(topk):
                if not sparse or pl.read(addresses, [0, k]) >= 0:
                    address = pl.cast(pl.read(addresses, [0, k]), pl.INDEX)
                    peer = address // grouped_cap
                    row = address % grouped_cap
                    pl.write(aux, [0, 1], pl.read(weights, [0, k]))
                    aux_bytes = pl.reinterpret_view(aux, pl.INT8, shape=[1, scale_pad * 4])
                    record = pl.tile.assemble(payload, aux_bytes, [0, hidden])
                    if peer == rank:
                        x_window = pl.store(record, [row, 0], x_window)
                    else:
                        pld.tile.remote_store(record, x_window, peer, [row, 0])
    ready = exchange_ready(edges, x_signal, rank, epoch, edges_done, sent, ranks=ranks, reverse=False)
    return ready


@pl.jit.inline(auto_scope=False)
def zero_tail_scales(
    groups: pl.Tensor, x_window: pld.DistributedTensor, ready: pl.Scalar[pl.TASK_ID],
    width: pl.constexpr, hidden: pl.constexpr, aux_bytes: pl.constexpr,
):
    with pl.spmd(width, name_hint="moonep_zero_tail_scales", deps=[ready]) as cleared:
        expert = pl.tile.get_block_idx()
        count = pl.cast(pl.read(groups, [expert, 1]), pl.INDEX)
        if count > 0:
            base = pl.cast(pl.read(groups, [expert, 0]), pl.INDEX)
            end = ((count + ROW_ALIGNMENT - 1) // ROW_ALIGNMENT) * ROW_ALIGNMENT
            zero_words = pl.tile.full([1, aux_bytes // 4], dtype=pl.INT32, value=0)
            zero_aux = pl.reinterpret_view(zero_words, pl.INT8, shape=[1, aux_bytes])
            for offset in pl.range(count, end):
                x_window = pl.store(zero_aux, [base + offset, hidden], x_window)
    return cleared


@pl.jit.inline(auto_scope=False)
@specialize_route_guards
def combine_routed_rows(
    locations: pl.Tensor, active_tokens: pl.Scalar[pl.INT32], shared_out: pl.Tensor, ffn_out: pl.Tensor,
    y_window: pld.DistributedTensor, rank: pl.Scalar[pl.INDEX],
    y_ready: pl.Scalar[pl.TASK_ID], locations_done: pl.Scalar[pl.TASK_ID], shared_ready: pl.Scalar[pl.TASK_ID],
    capacity: pl.constexpr, grouped_cap: pl.constexpr, topk: pl.constexpr,
    hidden: pl.constexpr, column_tile: pl.constexpr = 4096,
    sparse: pl.constexpr = False,
):
    pl.static_assert(column_tile > 0 and hidden % column_tile == 0)
    with pl.spmd(ROW_WORKERS, name_hint="moonep_combine_rows", deps=[y_ready, locations_done, shared_ready]) as combined:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, capacity, ROW_WORKERS):
            if token < pl.cast(active_tokens, pl.INDEX):
                addresses = pl.load(locations, [token, 0], [1, ((topk + 7) // 8) * 8], valid_shape=[1, topk])
                for col in pl.range(0, hidden, column_tile):
                    shared = pl.load(shared_out, [token, col], [1, column_tile])
                    total = pl.cast(shared, pl.FP32)
                    for k in pl.range(topk):
                        if not sparse or pl.read(addresses, [0, k]) >= 0:
                            address = pl.cast(pl.read(addresses, [0, k]), pl.INDEX)
                            peer = address // grouped_cap
                            row = address % grouped_cap
                            if peer == rank:
                                value = pl.load(y_window, [row, col], [1, column_tile])
                            else:
                                value = pld.tile.remote_load(y_window, peer, [row, col], [1, column_tile])
                            total = pl.add(total, pl.cast(value, pl.FP32))
                    result = pl.cast(total, pl.BF16, mode="rint")
                    ffn_out = pl.store(result, [token, col], ffn_out)
            else:
                for col in pl.range(0, hidden, column_tile):
                    shared = pl.load(shared_out, [token, col], [1, column_tile])
                    ffn_out = pl.store(shared, [token, col], ffn_out)
    return ffn_out, combined


@pl.jit.inline(auto_scope=False)
def retire_transport(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INDEX], epoch: pl.Scalar[pl.INT32],
    read_done: pl.Scalar[pl.TASK_ID], ranks: pl.constexpr,
    notify_name: pl.constexpr, wait_name: pl.constexpr,
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint=notify_name, deps=[read_done]) as published:
        for peer in pl.range(ranks):
            if peer != rank:
                pld.system.notify(signal, peer, [rank, 0], epoch, op=pld.NotifyOp.Set)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint=wait_name, deps=[published],
               allow_early_resolve=False) as retired:
        for source in pl.range(ranks):
            if source != rank:
                pld.system.defer_wait(signal, [source, 0], epoch, cmp=pld.WaitCmp.Ge)
    return retired


TEST_RANKS = 2
TEST_CAPACITY = 8
TEST_TOPK = 6
TEST_HIDDEN = 4096
TEST_SCALE_PAD = 16
TEST_AUX_BYTES = TEST_SCALE_PAD * 4
TEST_PACKED_WIDTH = TEST_HIDDEN + TEST_AUX_BYTES
TEST_GROUPS = 3
TEST_GROUPED_CAP = 64
TEST_FLAGS = 128


@pl.jit
def _transport_chip(
    x: pl.Tensor[[TEST_CAPACITY, TEST_HIDDEN], pl.INT8],
    scales: pl.Tensor[[TEST_CAPACITY, 1], pl.FP32],
    weights: pl.Tensor[[TEST_CAPACITY, TEST_TOPK], pl.FP32],
    shared: pl.Tensor[[TEST_CAPACITY, TEST_HIDDEN], pl.BF16],
    locations: pl.Tensor[[TEST_CAPACITY, TEST_TOPK], pl.INT32],
    edges: pl.Tensor[[TEST_RANKS, 8], pl.INT32],
    groups: pl.Tensor[[TEST_GROUPS, 8], pl.INT32],
    y_seed: pl.Tensor[[TEST_GROUPED_CAP, TEST_HIDDEN], pl.BF16],
    received_x: pl.Out[pl.Tensor[[TEST_GROUPED_CAP, TEST_HIDDEN], pl.INT8]],
    received_aux: pl.Out[pl.Tensor[[TEST_GROUPED_CAP, TEST_SCALE_PAD], pl.FP32]],
    combined: pl.Out[pl.Tensor[[TEST_CAPACITY, TEST_HIDDEN], pl.BF16]],
    x_window: pld.DistributedTensor[[TEST_GROUPED_CAP, TEST_PACKED_WIDTH], pl.INT8],
    y_window: pld.DistributedTensor[[TEST_GROUPED_CAP, TEST_HIDDEN], pl.BF16],
    x_signal: pld.DistributedTensor[[TEST_RANKS, TEST_FLAGS], pl.INT32],
    y_signal: pld.DistributedTensor[[TEST_RANKS, TEST_FLAGS], pl.INT32],
    retired_signal: pld.DistributedTensor[[TEST_RANKS, TEST_FLAGS], pl.INT32],
    rank: pl.Scalar[pl.INDEX],
):
    epoch = pl.const(1, pl.INT32)
    active = pl.cast(5 - 2 * rank, pl.INT32)
    start = pl.system.task_dummy(deps=[])
    dispatched = dispatch_token_rows(
        x, scales, weights, locations, active, edges, x_window, x_signal, rank, epoch, start, start,
        ranks=TEST_RANKS, grouped_cap=TEST_GROUPED_CAP, topk=TEST_TOPK, hidden=TEST_HIDDEN, scale_pad=TEST_SCALE_PAD,
        prev_x_retired=start,
    )
    # Poison just the padding, then check every store of the production tail kernel.
    with pl.spmd(TEST_GROUPS, name_hint="test_poison_tail", deps=[dispatched]) as poisoned:
        group = pl.tile.get_block_idx()
        base = pl.cast(pl.read(groups, [group, 0]), pl.INDEX)
        rows = pl.cast(pl.read(groups, [group, 1]), pl.INDEX)
        end = ((rows + 15) // 16) * 16
        poison_words = pl.tile.full([1, TEST_SCALE_PAD], dtype=pl.INT32, value=0x55555555)
        sentinel = pl.reinterpret_view(poison_words, pl.INT8, shape=[1, TEST_AUX_BYTES])
        for offset in pl.range(rows, end):
            x_window = pl.store(sentinel, [base + offset, TEST_HIDDEN], x_window)
    cleared = zero_tail_scales(groups, x_window, poisoned, TEST_GROUPS, TEST_HIDDEN, TEST_AUX_BYTES)
    with pl.spmd(TEST_GROUPED_CAP, name_hint="test_audit_windows", deps=[cleared]) as y_written:
        row = pl.tile.get_block_idx()
        valid = pl.const(0, pl.INT32)
        allocated = pl.const(0, pl.INT32)
        for i in pl.range(TEST_GROUPS):
            first = pl.cast(pl.read(groups, [i, 0]), pl.INDEX)
            count = pl.cast(pl.read(groups, [i, 1]), pl.INDEX)
            if row >= first and row < first + count:
                valid = pl.const(1, pl.INT32)
            if row >= first and row < first + ((count + 15) // 16) * 16:
                allocated = pl.const(1, pl.INT32)
        if valid > 0:
            activation = pl.load(x_window, [row, 0], [1, TEST_HIDDEN])
        else:
            zero_words = pl.tile.full([1, TEST_HIDDEN // 4], dtype=pl.INT32, value=0)
            activation = pl.reinterpret_view(zero_words, pl.INT8, shape=[1, TEST_HIDDEN])
        if allocated > 0:
            aux_bytes = pl.load(x_window, [row, TEST_HIDDEN], [1, TEST_AUX_BYTES])
            aux = pl.reinterpret_view(aux_bytes, pl.FP32, shape=[1, TEST_SCALE_PAD])
        else:
            aux = pl.tile.full([1, TEST_SCALE_PAD], dtype=pl.FP32, value=0.0)
        received_x = pl.store(activation, [row, 0], received_x)
        received_aux = pl.store(aux, [row, 0], received_aux)
        y = pl.load(y_seed, [row, 0], [1, TEST_HIDDEN])
        y_window = pl.store(y, [row, 0], y_window)
    ready = exchange_ready(edges, y_signal, rank, epoch, start, y_written, ranks=TEST_RANKS, reverse=True)
    combined, done = combine_routed_rows(
        locations, active, shared, combined, y_window, rank, ready, start, start,
        capacity=TEST_CAPACITY, grouped_cap=TEST_GROUPED_CAP, topk=TEST_TOPK, hidden=TEST_HIDDEN, column_tile=4096,
    )
    retire_transport(retired_signal, rank, epoch, done, TEST_RANKS, "moonep_retire_rows", "moonep_retire_wait")
    return combined


@pl.jit.host
def _transport_test(
    x: pl.Tensor[[TEST_RANKS, TEST_CAPACITY, TEST_HIDDEN], pl.INT8],
    scales: pl.Tensor[[TEST_RANKS, TEST_CAPACITY, 1], pl.FP32],
    weights: pl.Tensor[[TEST_RANKS, TEST_CAPACITY, TEST_TOPK], pl.FP32],
    shared: pl.Tensor[[TEST_RANKS, TEST_CAPACITY, TEST_HIDDEN], pl.BF16],
    locations: pl.Tensor[[TEST_RANKS, TEST_CAPACITY, TEST_TOPK], pl.INT32],
    edges: pl.Tensor[[TEST_RANKS, 8], pl.INT32],
    groups: pl.Tensor[[TEST_RANKS, TEST_GROUPS, 8], pl.INT32],
    y_seed: pl.Tensor[[TEST_RANKS, TEST_GROUPED_CAP, TEST_HIDDEN], pl.BF16],
    received_x: pl.Out[pl.Tensor[[TEST_RANKS, TEST_GROUPED_CAP, TEST_HIDDEN], pl.INT8]],
    received_aux: pl.Out[pl.Tensor[[TEST_RANKS, TEST_GROUPED_CAP, TEST_SCALE_PAD], pl.FP32]],
    combined: pl.Out[pl.Tensor[[TEST_RANKS, TEST_CAPACITY, TEST_HIDDEN], pl.BF16]],
):
    x_buf = pld.alloc_window_buffer([TEST_GROUPED_CAP, TEST_PACKED_WIDTH], dtype=pl.INT8)
    y_buf = pld.alloc_window_buffer([TEST_GROUPED_CAP, TEST_HIDDEN], dtype=pl.BF16)
    x_flags = pld.alloc_window_buffer([TEST_RANKS, TEST_FLAGS], dtype=pl.INT32)
    y_flags = pld.alloc_window_buffer([TEST_RANKS, TEST_FLAGS], dtype=pl.INT32)
    retired_flags = pld.alloc_window_buffer([TEST_RANKS, TEST_FLAGS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        x_window = pld.window(x_buf, [TEST_GROUPED_CAP, TEST_PACKED_WIDTH], dtype=pl.INT8)
        y_window = pld.window(y_buf, [TEST_GROUPED_CAP, TEST_HIDDEN], dtype=pl.BF16)
        x_signal = pld.window(x_flags, [TEST_RANKS, TEST_FLAGS], dtype=pl.INT32)
        y_signal = pld.window(y_flags, [TEST_RANKS, TEST_FLAGS], dtype=pl.INT32)
        retired_signal = pld.window(retired_flags, [TEST_RANKS, TEST_FLAGS], dtype=pl.INT32)
        _transport_chip(
            x[rank], scales[rank], weights[rank], shared[rank], locations[rank], edges, groups[rank], y_seed[rank],
            received_x[rank], received_aux[rank], combined[rank], x_window, y_window,
            x_signal, y_signal, retired_signal, rank, device=rank,
        )
    return combined


def _specs():
    import torch
    from golden import TensorSpec

    rng = torch.Generator().manual_seed(2412)
    shape = (TEST_RANKS, TEST_CAPACITY)
    x = torch.randint(-128, 128, (*shape, TEST_HIDDEN), dtype=torch.int8, generator=rng)
    scales = torch.rand((*shape, 1), generator=rng)
    weights = torch.rand((*shape, TEST_TOPK), generator=rng)
    # Distinct FP32 bit patterns travel on both local and peer routes.
    scales.view(torch.int32)[0, 0, 0] = 0x00800001
    weights.view(torch.int32)[0, 0, :3] = torch.tensor([-0x80000000, 0x3F7FFFFF, 0x00010203])
    shared = torch.randn((*shape, TEST_HIDDEN), generator=rng).bfloat16()
    locations = torch.full((*shape, TEST_TOPK), -1, dtype=torch.int32)
    edges = torch.zeros(TEST_RANKS, 8, dtype=torch.int32)
    groups = torch.zeros(TEST_RANKS, TEST_GROUPS, 8, dtype=torch.int32)
    y_seed = torch.randn((TEST_RANKS, TEST_GROUPED_CAP, TEST_HIDDEN), generator=rng).bfloat16()

    # Rank 0 sends to both peers. Rank 1 sends only to itself. Each destination has an empty group.
    for src, count in enumerate((5, 3)):
        for token in range(count):
            for k in range(TEST_TOPK):
                dst = 1 if src == 1 or k % 3 == 1 else 0
                bank = (k + token) % 2
                groups[dst, bank, 0] = 32 * bank
                row = int(groups[dst, bank, 1]) + 32 * bank
                groups[dst, bank, 1] += 1
                edges[src, dst] += 1
                locations[src, token, k] = dst * TEST_GROUPED_CAP + row
                # The cancellation in column zero makes top-k summation order observable.
                y_seed[dst, row, 0] = (2.0**36, 1.0, -(2.0**36), 2.0, 4.0, 8.0)[k]

    inputs = dict(x=x, scales=scales, weights=weights, shared=shared, locations=locations,
                  edges=edges, groups=groups, y_seed=y_seed)
    return [
        *(TensorSpec(n, list(t.shape), t.dtype, init_value=t) for n, t in inputs.items()),
        TensorSpec("received_x", list(y_seed.shape), torch.int8),
        TensorSpec("received_aux", [TEST_RANKS, TEST_GROUPED_CAP, TEST_SCALE_PAD], torch.float32),
        TensorSpec("combined", list(shared.shape), torch.bfloat16),
    ]


def _golden(tensors):
    import torch

    tensors["received_x"].zero_()
    tensors["received_aux"].zero_()
    total = tensors["shared"].float()
    for src, count in enumerate((5, 3)):
        for token in range(count):
            for k, address in enumerate(tensors["locations"][src, token].tolist()):
                if address < 0:
                    continue
                dst, row = divmod(address, TEST_GROUPED_CAP)
                tensors["received_x"][dst, row] = tensors["x"][src, token]
                tensors["received_aux"][dst, row, 0] = tensors["scales"][src, token, 0]
                tensors["received_aux"][dst, row, 1] = tensors["weights"][src, token, k]
                total[src, token] += tensors["y_seed"][dst, row].float()
    tensors["combined"].copy_(total.to(torch.bfloat16))


def _compare_aux_bits(actual, expected, **_kwargs):
    import torch

    return torch.equal(actual.view(torch.int32), expected.view(torch.int32)), "dispatched FP32 bit patterns differ"


if __name__ == "__main__":
    import argparse
    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", default="0,1")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) != TEST_RANKS or len(set(devices)) != TEST_RANKS or min(devices) < 0:
        parser.error("supply two distinct nonnegative device IDs")
    result = run(
        fn=_transport_test, specs=_specs(), golden_fn=_golden, atol=0, rtol=0,
        compare_fn={"received_aux": _compare_aux_bits}, compile_only=args.compile_only,
        config=dict(backend_type=args.platform, execution_mode=args.sim,
                    distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)),
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
