# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Four-epoch EP2 Golden for host, peer and local MoonEP expert supply."""

import argparse
import math

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from golden import ratio_reldiff
from golden.runner import normalize_config
from prefill_moonep_device import PACKED_WIDTH, SCALE_PAD, _make_moonep_expert_tile
from prefill_moonep_weights import (
    AUDIT_BYTES, D, INTER, SIGNAL_WIDTH, WEIGHT_BYTES, _golden, _snapshot,
    publish_weight_wave, push_projection_from_slot, wait_weight_wave,
)
from pypto.ir import DistributedConfig
from pypto.runtime import StackedDeviceTensor
from utils import pack_nz

# Model configuration
EP = 2
SLOTS = 2
ROWS = 64
FIELDS = ("w1", "s1", "w3", "s3", "w2", "s2")

# One key per dispatch. The host takes a fresh owner snapshot after each run fence.
IDLE, LOCAL, PEER, HOST = range(4)


def _copy_tiling(rows, cols, element_bytes):
    elements = rows * cols
    tile = min(elements, 65536 // element_bytes)
    tiles = elements // tile
    blocks = min(16, tiles)
    if tile % cols or elements % tile or tiles % blocks:
        raise ValueError("Expert field must divide evenly into the copy tiles")
    return tile // cols, blocks, tiles // blocks


@pl.jit.inline(auto_scope=False)
def _copy_field(
    source: pl.Tensor, destination: pld.DistributedTensor, slot: pl.Scalar[pl.INDEX],
    planned: pl.Scalar[pl.TASK_ID], rows: pl.constexpr, cols: pl.constexpr, tiling: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Copy a single physical NZ image or FP32 scale row into a 2D window."""
    workers = pl.min(pl.cast(tiling[1], pl.INT32), pl.system.available_aiv_count())
    with pl.spmd(workers, deps=[planned], allow_early_resolve=False, name_hint="expert_field_copy") as ready:
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for block in pl.range(worker, tiling[1], stride):
            if tiling[2] > 1:
                for tile in pl.pipeline(tiling[2], stage=2):
                    offset = (block * tiling[2] + tile) * tiling[0]
                    data = pl.load(source, [offset, 0], [tiling[0], cols])
                    pl.store(data, [slot * rows + offset, 0], destination)
            else:
                offset = block * tiling[0]
                data = pl.load(source, [offset, 0], [tiling[0], cols])
                pl.store(data, [slot * rows + offset, 0], destination)
    return ready


def _make_virtual():
    expert = _make_moonep_expert_tile(ROWS, SLOTS, ROWS, weight_from_nd=True)
    wt13 = _copy_tiling(INTER, D, 1)
    wt2 = _copy_tiling(D, INTER, 1)
    st13 = _copy_tiling(1, INTER, 4)
    st2 = _copy_tiling(1, D, 4)

    @pl.jit.inline(auto_scope=False)
    def fill(
        w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
        slot_w1: pld.DistributedTensor, slot_s1: pld.DistributedTensor,
        slot_w3: pld.DistributedTensor, slot_s3: pld.DistributedTensor,
        slot_w2: pld.DistributedTensor, slot_s2: pld.DistributedTensor,
        slot: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID],
    ):
        copy_w1 = _copy_field(w1, slot_w1, slot, ready, INTER, D, wt13)
        copy_s1 = _copy_field(s1, slot_s1, slot, ready, 1, INTER, st13)
        copy_w3 = _copy_field(w3, slot_w3, slot, ready, INTER, D, wt13)
        copy_s3 = _copy_field(s3, slot_s3, slot, ready, 1, INTER, st13)
        copy_w2 = _copy_field(w2, slot_w2, slot, ready, D, INTER, wt2)
        copy_s2 = _copy_field(s2, slot_s2, slot, ready, 1, D, st2)
        ready13 = pl.system.task_dummy(deps=[copy_w1, copy_s1, copy_w3, copy_s3])
        ready2 = pl.system.task_dummy(deps=[copy_w2, copy_s2])
        return ready13, ready2

    @pl.jit
    def virtual_rank(
        x: pl.Tensor[[ROWS, PACKED_WIDTH], pl.INT8], plan: pl.Tensor[[1, 8], pl.INT32],
        w1: pl.Tensor[[INTER, D], pl.INT8], s1: pl.Tensor[[1, INTER], pl.FP32],
        w3: pl.Tensor[[INTER, D], pl.INT8], s3: pl.Tensor[[1, INTER], pl.FP32],
        w2: pl.Tensor[[D, INTER], pl.INT8], s2: pl.Tensor[[1, D], pl.FP32],
        slot_w1: pld.DistributedTensor[[SLOTS * INTER, D], pl.INT8],
        slot_s1: pld.DistributedTensor[[SLOTS, INTER], pl.FP32],
        slot_w3: pld.DistributedTensor[[SLOTS * INTER, D], pl.INT8],
        slot_s3: pld.DistributedTensor[[SLOTS, INTER], pl.FP32],
        slot_w2: pld.DistributedTensor[[SLOTS * D, INTER], pl.INT8],
        slot_s2: pld.DistributedTensor[[SLOTS, D], pl.FP32],
        signal13: pld.DistributedTensor[[EP, SIGNAL_WIDTH], pl.INT32],
        signal2: pld.DistributedTensor[[EP, SIGNAL_WIDTH], pl.INT32],
        slot_dir: pl.InOut[pl.Tensor[[SLOTS, 4], pl.INT32]],
        tier_stats: pl.InOut[pl.Tensor[[4], pl.INT32]],
        y: pl.InOut[pl.Tensor[[ROWS, D], pl.BF16]],
        audit: pl.InOut[pl.Tensor[[1, AUDIT_BYTES], pl.INT8]],
        rank: pl.Scalar[pl.INDEX],
    ):
        tier = pl.read(plan, [0, 0])
        slot = pl.cast(pl.read(plan, [0, 1]), pl.INDEX)
        dst = pl.cast(pl.read(plan, [0, 2]), pl.INDEX)
        compute = pl.read(plan, [0, 3])
        ticket = pl.read(plan, [0, 4])
        peer = 1 - rank
        zero = pl.const(0, pl.INDEX)
        ready = pl.system.task_dummy(deps=[])
        tasks = pl.array.create(4, pl.TASK_ID)
        for i in pl.range(4):
            tasks[i] = ready
        if tier == HOST:
            with pl.manual_scope():
                host13, host2 = fill(
                    w1, s1, w3, s3, w2, s2, slot_w1, slot_s1, slot_w3, slot_s3, slot_w2, slot_s2,
                    slot, ready,
                )
                tasks[0] = host13
                tasks[1] = host2
        if tier == PEER:
            arrived13 = wait_weight_wave(signal13, peer, ticket, ready)
            arrived2 = wait_weight_wave(signal2, peer, ticket, ready)
            tasks[0] = arrived13
            tasks[1] = arrived2

        ready13 = tasks[0]
        ready2 = tasks[1]
        if dst >= 0:
            sent1 = push_projection_from_slot(slot_w1, slot_s1, peer, slot, dst, zero, ready13, INTER, D, INTER, 4, 64)
            sent3 = push_projection_from_slot(slot_w3, slot_s3, peer, slot, dst, zero, ready13, INTER, D, INTER, 4, 64)
            sent2 = push_projection_from_slot(slot_w2, slot_s2, peer, slot, dst, zero, ready2, D, INTER, D, 4, 64)
            published = publish_weight_wave(signal13, signal2, rank, peer, ticket, sent1, sent3, sent2)
            tasks[2] = published

        # Select one packed image before binding the tile's 2D NZ operands.
        a1 = pl.slice(slot_w1, [INTER, D], [slot * INTER, 0])
        a3 = pl.slice(slot_w3, [INTER, D], [slot * INTER, 0])
        a2 = pl.slice(slot_w2, [D, INTER], [slot * D, 0])
        if compute != 0:
            done = expert(
                x, y, a1, slot_s1, a3, slot_s3, a2, slot_s2,
                zero, zero, slot, pl.const(ROWS, pl.INDEX), ready13, ready2, ready,
            )
            tasks[3] = done

        retired = pl.system.task_dummy(deps=[tasks])
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="virtual_commit", deps=[retired]):
            one = pl.const(1, pl.INT32)
            if tier != IDLE:
                column = pl.cast(tier - 1, pl.INDEX)
                pl.write(tier_stats, [column], pl.read(tier_stats, [column]) + one)
                if tier != LOCAL:
                    generation = pl.read(slot_dir, [slot, 2]) + one
                    pl.write(slot_dir, [slot, 0], pl.read(plan, [0, 5]))
                    pl.write(slot_dir, [slot, 1], pl.read(plan, [0, 6]))
                    pl.write(slot_dir, [slot, 2], generation)
                pl.write(slot_dir, [slot, 3], ticket)
            if dst >= 0:
                pl.write(tier_stats, [3], pl.read(tier_stats, [3]) + one)

        # Audit only new writes, after compute. No snapshot tasks on a warm hit.
        if tier >= PEER:
            r1 = pl.slice(slot_s1, [1, INTER], [slot, 0])
            r3 = pl.slice(slot_s3, [1, INTER], [slot, 0])
            r2 = pl.slice(slot_s2, [1, D], [slot, 0])
            _snapshot(a1, r1, audit, retired, INTER, D, 0, 3 * WEIGHT_BYTES)
            _snapshot(a3, r3, audit, retired, INTER, D, WEIGHT_BYTES, 3 * WEIGHT_BYTES + 4 * INTER)
            _snapshot(a2, r2, audit, retired, D, INTER, 2 * WEIGHT_BYTES, 3 * WEIGHT_BYTES + 8 * INTER)
        return slot_dir, tier_stats, y, audit

    @pl.jit.host
    def virtual_round(
        x: pl.Tensor[[EP, ROWS, PACKED_WIDTH], pl.INT8], plan: pl.Tensor[[EP, 1, 8], pl.INT32],
        w1: pl.Tensor[[EP, INTER, D], pl.INT8], s1: pl.Tensor[[EP, 1, INTER], pl.FP32],
        w3: pl.Tensor[[EP, INTER, D], pl.INT8], s3: pl.Tensor[[EP, 1, INTER], pl.FP32],
        w2: pl.Tensor[[EP, D, INTER], pl.INT8], s2: pl.Tensor[[EP, 1, D], pl.FP32],
        slot_dir: pl.InOut[pl.Tensor[[EP, SLOTS, 4], pl.INT32]],
        tier_stats: pl.InOut[pl.Tensor[[EP, 4], pl.INT32]],
        y: pl.InOut[pl.Tensor[[EP, ROWS, D], pl.BF16]],
        audit: pl.InOut[pl.Tensor[[EP, 1, AUDIT_BYTES], pl.INT8]],
    ):
        b1 = pld.alloc_window_buffer([SLOTS * INTER, D], dtype=pl.INT8)
        bs1 = pld.alloc_window_buffer([SLOTS, INTER], dtype=pl.FP32)
        b3 = pld.alloc_window_buffer([SLOTS * INTER, D], dtype=pl.INT8)
        bs3 = pld.alloc_window_buffer([SLOTS, INTER], dtype=pl.FP32)
        b2 = pld.alloc_window_buffer([SLOTS * D, INTER], dtype=pl.INT8)
        bs2 = pld.alloc_window_buffer([SLOTS, D], dtype=pl.FP32)
        f13 = pld.alloc_window_buffer([EP, SIGNAL_WIDTH], dtype=pl.INT32)
        f2 = pld.alloc_window_buffer([EP, SIGNAL_WIDTH], dtype=pl.INT32)
        for rank in pl.range(pld.world_size()):
            slot_w1 = pld.window(b1, [SLOTS * INTER, D], dtype=pl.INT8)
            slot_s1 = pld.window(bs1, [SLOTS, INTER], dtype=pl.FP32)
            slot_w3 = pld.window(b3, [SLOTS * INTER, D], dtype=pl.INT8)
            slot_s3 = pld.window(bs3, [SLOTS, INTER], dtype=pl.FP32)
            slot_w2 = pld.window(b2, [SLOTS * D, INTER], dtype=pl.INT8)
            slot_s2 = pld.window(bs2, [SLOTS, D], dtype=pl.FP32)
            signal13 = pld.window(f13, [EP, SIGNAL_WIDTH], dtype=pl.INT32)
            signal2 = pld.window(f2, [EP, SIGNAL_WIDTH], dtype=pl.INT32)
            virtual_rank(
                x[rank], plan[rank], w1[rank], s1[rank], w3[rank], s3[rank], w2[rank], s2[rank],
                slot_w1, slot_s1, slot_w3, slot_s3, slot_w2, slot_s2, signal13, signal2,
                slot_dir[rank], tier_stats[rank], y[rank], audit[rank], rank, device=rank,
            )
        return slot_dir, tier_stats, y, audit

    return virtual_round


def _arguments():
    def tensor(rows, cols, dtype=torch.int8):
        return torch.empty((EP, rows, cols), dtype=dtype, device="meta")

    return (
        tensor(ROWS, PACKED_WIDTH), tensor(1, 8, torch.int32),
        tensor(INTER, D), tensor(1, INTER, torch.float32),
        tensor(INTER, D), tensor(1, INTER, torch.float32),
        tensor(D, INTER), tensor(1, D, torch.float32),
        tensor(SLOTS, 4, torch.int32), torch.empty((EP, 4), dtype=torch.int32, device="meta"),
        tensor(ROWS, D, torch.bfloat16), tensor(1, AUDIT_BYTES),
    )


def _plan(slot_dir, key, requesters, ticket, experts_per_rank):
    """Plan one key against committed owner rows. Heat is the last use ticket."""
    layer, expert = key
    plan = torch.zeros((EP, 1, 8), dtype=torch.int32)
    actions = plan[:, 0]
    # Tier, local slot, relay destination (-1 for none), compute, ticket, layer, expert, padding.
    actions[:, 2] = -1
    actions[:, 4:7] = torch.tensor([ticket, layer, expert])
    holders = {}
    for rank, slots in enumerate(slot_dir.tolist()):
        for slot, entry in enumerate(slots):
            if tuple(entry[:2]) == key:
                holders[rank] = slot
                if rank in requesters:
                    actions[rank, 0] = LOCAL
                actions[rank, 1] = slot
        actions[rank, 3] = int(rank in requesters)

    missing = set(requesters) - holders.keys()
    if not missing:
        return plan
    leader = min(holders) if holders else expert // experts_per_rank
    if not holders:
        actions[leader, 0] = HOST
        actions[leader, 1] = slot_dir[leader, :, 3].argmin()
        missing.discard(leader)
    for rank in missing:
        victim = slot_dir[rank, :, 3].argmin()
        actions[rank, 0] = PEER
        actions[rank, 1] = victim
        actions[leader, 2] = victim
    return plan


def _backing(key):
    """Generate six immutable host fields with different codes and scales for each key."""
    layer, expert = key
    rng = torch.Generator().manual_seed(2412 + 256 * layer + expert)
    fields = {}
    for name, n, k in (("1", INTER, D), ("3", INTER, D), ("2", D, INTER)):
        scales = 2.0 ** -torch.randint(1, 5, (1, n), generator=rng).float()
        if name == "1":
            codes = 4 * torch.randint(2, (n, k), dtype=torch.int8, generator=rng)
        else:
            codes = torch.randint(-3, 4, (n, k), dtype=torch.int8, generator=rng)
        if name != "2":
            codes *= scales.T.reciprocal().to(torch.int8)
        # Token zero activates just channel zero. Its analytic result identifies the layer.
        if name == "2":
            codes[:, 0] = 1 + 3 * layer + expert
            scales[0, 0] = 0.25
        else:
            codes[:, 0] = 0
            scales[0, 0] = 0.5
            codes[0, 0] = 8 if name == "1" else 2
        fields["w" + name] = pack_nz(codes)
        fields["s" + name] = scales
    return fields


def _tokens(ticket):
    rng = torch.Generator().manual_seed(100 + ticket)
    x = torch.zeros(EP, ROWS, D, dtype=torch.int8)
    x.scatter_(2, torch.randint(D, (EP, ROWS, 1), generator=rng), 1)
    aux = torch.zeros(EP, ROWS, SCALE_PAD)
    aux[:, :, 0] = 2.0 ** torch.randint(3, (EP, ROWS), generator=rng).float()
    aux[:, :, 1] = 2.0 ** -torch.randint(3, (EP, ROWS), generator=rng).float()
    x[:, 0] = 0
    x[:, 0, 0] = 1
    aux[:, 0, :2] = 1
    return torch.cat((x, aux.view(torch.int8)), dim=2)


def _reference(x, fields):
    # Reuse the MoonEP W8A8 SwiGLU reference with one logical expert on both ranks.
    data = dict(x=x[:, :, :D], aux=x[:, :, D:].view(torch.float32))
    data["out"] = torch.empty(EP, ROWS, D, dtype=torch.bfloat16)
    for name, field in fields.items():
        data[name] = field.expand(EP, 1, -1, -1) if name.startswith("w") else field.expand(EP, -1, -1)
    _golden(data, "compute")
    return data["out"]


def _wire_image(fields):
    order = ("w1", "w3", "w2", "s1", "s3", "s2")
    return torch.cat([fields[name].view(torch.int8).flatten() for name in order])


def _allocate(worker, spec):
    shards = [worker.alloc_tensor(spec.shape[1:], spec.dtype, worker_id=r) for r in range(EP)]
    return StackedDeviceTensor(shards, spec.shape, range(EP))


def _upload(worker, stacked, rank, tensor):
    shard = stacked.shards[rank]
    if tensor.shape != shard.shape or tensor.dtype != shard.dtype or not tensor.is_contiguous():
        raise ValueError("Invalid DMA source")
    worker.copy_to(shard.data_ptr, tensor.data_ptr(), shard.nbytes, worker_id=rank)


def _device_round(worker, buffers, plan, x, fields, slot_dir, tier_stats):
    tokens, commands, *payload, directory, stats, output, audit = buffers
    for rank, tier in enumerate(plan[:, 0, 0].tolist()):
        _upload(worker, tokens, rank, x[rank])
        _upload(worker, commands, rank, plan[rank])
        if tier == HOST:
            # Explicit per-miss H2D into a one-expert DMA buffer on the leader only.
            for name, target in zip(FIELDS, payload, strict=True):
                _upload(worker, target, rank, fields[name])
    worker(*buffers)
    # Worker completion fences both ranks, including outgoing puts and all slot readers.
    worker.copy_stacked_from(directory, slot_dir)
    worker.copy_stacked_from(stats, tier_stats)
    y = torch.empty(output.shape, dtype=output.dtype)
    worker.copy_stacked_from(output, y)
    for rank, tier in enumerate(plan[:, 0, 0].tolist()):
        if tier >= PEER:
            image = torch.empty(AUDIT_BYTES, dtype=torch.int8)
            worker.copy_from(image.data_ptr(), audit.shards[rank].data_ptr, AUDIT_BYTES, worker_id=rank)
            if not torch.equal(image, _wire_image(fields)):
                raise AssertionError(f"Rank {rank} packed slot or FP32 scale mismatch")
    return y


def _cpu_round(bank, plan, x, fields, slot_dir, tier_stats):
    actions = plan[:, 0].tolist()
    for rank, (tier, slot, *_) in enumerate(actions):
        if tier == HOST:
            bank[rank, slot] = {name: t.clone() for name, t in fields.items()}
    for rank, (_, slot, dst, *_) in enumerate(actions):
        if dst >= 0:
            bank[1 - rank, dst] = {name: t.clone() for name, t in bank[rank, slot].items()}
            tier_stats[rank, 3] += 1
    y = torch.zeros(EP, ROWS, D, dtype=torch.bfloat16)
    for rank, (tier, slot, _, compute, ticket, layer, expert, _) in enumerate(actions):
        if tier != IDLE:
            tier_stats[rank, tier - 1] += 1
            entry = slot_dir[rank, slot]
            if tier != LOCAL:
                entry[0], entry[1] = layer, expert
                entry[2] += 1
            entry[3] = ticket
            if not torch.equal(_wire_image(bank[rank, slot]), _wire_image(fields)):
                raise AssertionError("Wrong slot payload")
        if compute:
            y[rank] = _reference(x, bank[rank, slot])[rank]
    return y


def _verify(worker, experts_per_rank):
    a, b, c, other = (0, 0), (0, 1), (0, 2), (1, 0)
    empty = (-1, -1, -1, -1)
    both = (0, 1)
    # Independent oracle. Each row gives the cumulative counters and rank 0's directory.
    script = (
        ("1", a, both, (0, 0, 1, 1), (0, 1, 0, 0), ((*a, 0, 1), empty)),
        ("2", a, both, (1, 0, 1, 1), (1, 1, 0, 0), ((*a, 0, 2), empty)),
        ("3/B", b, (0,), (1, 0, 2, 1), (1, 1, 0, 0), ((*a, 0, 2), (*b, 0, 3))),
        ("3/C", c, (0,), (1, 0, 3, 1), (1, 1, 0, 0), ((*c, 1, 4), (*b, 0, 3))),
        ("3/A", a, (0,), (1, 1, 3, 1), (1, 1, 0, 1), ((*c, 1, 4), (*a, 1, 5))),
        ("4", other, (0,), (1, 1, 4, 1), (1, 1, 0, 1), ((*other, 2, 6), (*a, 1, 5))),
    )
    slot_dir = torch.full((EP, SLOTS, 4), -1, dtype=torch.int32)
    tier_stats = torch.zeros(EP, 4, dtype=torch.int32)
    bank = {}
    if worker is not None:
        buffers = [_allocate(worker, spec) for spec in _arguments()]
        for rank in range(EP):
            _upload(worker, buffers[-4], rank, slot_dir[rank])
            _upload(worker, buffers[-3], rank, tier_stats[rank])
    backing = {key: _backing(key) for key in (a, b, c, other)}
    compare = ratio_reldiff(diff_thd=3e-3, pct_thd=0.05)
    for ticket, (epoch, key, ranks, counts0, counts1, slots0) in enumerate(script, 1):
        plan = _plan(slot_dir, key, ranks, ticket, experts_per_rank)
        fields = backing[key]
        x = _tokens(ticket)
        expected = _reference(x, fields)
        # SiLU(4) * 1 maps to code 127 and dequantizes back to SiLU(4).
        sentinel = {a: 1, b: 2, c: 3, other: 4}[key] / (1 + math.exp(-4))
        exact = torch.full((EP,), sentinel, dtype=torch.bfloat16)
        torch.testing.assert_close(expected[:, 0, 0], exact, rtol=0, atol=0)
        if worker is None:
            actual = _cpu_round(bank, plan, x, fields, slot_dir, tier_stats)
        else:
            actual = _device_round(worker, buffers, plan, x, fields, slot_dir, tier_stats)
        slots1 = ((*a, 0, min(ticket, 2)), empty)
        torch.testing.assert_close(slot_dir, torch.tensor((slots0, slots1), dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(tier_stats, torch.tensor((counts0, counts1), dtype=torch.int32), rtol=0, atol=0)
        for rank in ranks:
            passed, reason = compare(
                actual[rank], expected[rank], actual_outputs={}, expected_outputs={}, inputs={}, rtol=0, atol=0,
            )
            if not passed:
                raise AssertionError(f"Epoch {epoch} rank {rank} output mismatch {reason}")
        print(f"Epoch {epoch} key={key} ranks={ranks} tier_stats={tier_stats.tolist()} PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", default="0,1")
    parser.add_argument("--ep", type=int, choices=(EP,), default=EP)
    parser.add_argument("--slots", type=int, choices=(SLOTS,), default=SLOTS)
    parser.add_argument("--experts-per-rank", type=int, choices=(16,), default=16)
    parser.add_argument("--token-capacity", type=int, choices=(ROWS,), default=ROWS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compile-only", action="store_true")
    modes.add_argument("--cpu-only", action="store_true")
    modes.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    try:
        devices = [int(value) for value in args.device.split(",")]
    except ValueError:
        parser.error("--device takes two comma-separated device IDs")
    if len(devices) != EP or len(set(devices)) != EP or min(devices) < 0:
        parser.error("supply two distinct nonnegative device IDs")
    torch.set_num_threads(1)
    if args.cpu_only:
        _verify(None, args.experts_per_rank)
        return
    config = normalize_config(dict(
        backend_type=args.platform, execution_mode=args.sim,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
    ))
    compiled = _make_virtual().compile(*_arguments(), config=config)
    print(f"Compiled {compiled.output_dir}", flush=True)
    if args.compile_only:
        return
    with compiled.prepare(config=config, persistent=True, reset_persistent_windows=False) as worker:
        _verify(worker, args.experts_per_rank)


if __name__ == "__main__":
    main()
