# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Balance DSpark prefill routes and lay out aligned Home and borrowed expert groups."""

import pypto.language as pl
import pypto.language.distributed as pld

INDEX_WIDTH = 16
SIGNAL_WIDTH = 128
TOKEN_TILE = 64
EXPERT_TILE = 16
PREFILL_RECV_TILE = 16


def max_foreign_waves(ranks, experts_per_rank, slots):
    """Bound the receiver's foreign waves under largest-remaining-expert allocation.

    Before a move the donor still owns at least its target + 1 rows, which
    is at least the receiver's target. Its largest expert therefore has at
    least receiver_target / experts_per_rank rows. Each group except the
    final one from a donor exhausts such an expert. The receiver takes at
    most its target, so there are fewer than experts_per_rank nonfinal
    groups in total. Allow one partial wave per donor.
    """
    return (ranks - 1) + (experts_per_rank - 1) // slots


def grouped_capacity(ranks, capacity, experts_per_rank, topk, min_copy_rows):
    """Bound both receiver padding and the retained rows on an unbalanced donor."""
    routes = capacity * topk
    # Home groups, nonfinal borrowed groups, and one final group per donor.
    receiver_groups = min(ranks * experts_per_rank, 2 * experts_per_rank + ranks - 2)
    receiver = routes + receiver_groups * (PREFILL_RECV_TILE - 1)
    # A donor never receives foreign groups. A cutoff can keep its entire original load.
    donor = (ranks * routes if min_copy_rows > 1 else routes) + experts_per_rank * (PREFILL_RECV_TILE - 1)
    return (max(receiver, donor) + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE * PREFILL_RECV_TILE


@pl.jit.inline(auto_scope=False)
def exchange_route_histogram(
    indices: pl.Tensor, active_tokens: pl.Scalar[pl.INT32], hist: pld.DistributedTensor, hist_ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], epoch: pl.Scalar[pl.INT32],
    inputs_ready: pl.Scalar[pl.TASK_ID], ranks: pl.constexpr, capacity: pl.constexpr, expert_width: pl.constexpr, topk: pl.constexpr,
):
    """Exchange one histogram page and return the block-local route ordinals and prefixes."""
    blocks = (capacity + TOKEN_TILE - 1) // TOKEN_TILE
    local_hist = pl.create_tensor([blocks, expert_width], dtype=pl.INT32)
    block_ordinals = pl.create_tensor([blocks, TOKEN_TILE * topk], dtype=pl.INT32)
    with pl.spmd(blocks, name_hint="moonep_route_histogram", deps=[inputs_ready]) as histogram_done:
        hist_block = pl.tile.get_block_idx()
        hist_start = hist_block * TOKEN_TILE
        hist_active = pl.cast(active_tokens, pl.INDEX)
        hist_valid = pl.min(TOKEN_TILE, capacity - hist_start)
        hist_ids = pl.load(indices, [hist_start, 0], [TOKEN_TILE, INDEX_WIDTH], valid_shape=[hist_valid, topk])
        hist_histogram = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        hist_ordinals = pl.tile.full([1, TOKEN_TILE * topk], dtype=pl.INT32, value=-1)
        hist_routes = pl.max(0, pl.min(hist_valid, hist_active - hist_start)) * topk
        for hist_route in pl.range(hist_routes):
            hist_expert = pl.cast(pl.read(hist_ids, [hist_route // topk, hist_route % topk]), pl.INDEX)
            hist_previous = pl.read(hist_histogram, [0, hist_expert])
            pl.write(hist_ordinals, [0, hist_route], hist_previous)
            pl.write(hist_histogram, [0, hist_expert], hist_previous + pl.const(1, pl.INT32))
        local_hist = pl.store(hist_histogram, [hist_block, 0], local_hist)
        block_ordinals = pl.store(hist_ordinals, [hist_block, 0], block_ordinals)

    block_prefix = pl.create_tensor([blocks, expert_width], dtype=pl.INT32)
    with pl.spmd(expert_width // EXPERT_TILE, name_hint="moonep_route_prefix", deps=[histogram_done]) as prefix_done:
        prefix_start = pl.tile.get_block_idx() * EXPERT_TILE
        prefix_running = pl.tile.full([1, EXPERT_TILE], dtype=pl.INT32, value=0)
        for prefix_block in pl.range(blocks):
            block_prefix = pl.store(prefix_running, [prefix_block, prefix_start], block_prefix)
            prefix_block_count = pl.load(local_hist, [prefix_block, prefix_start], [1, EXPERT_TILE])
            prefix_running = pl.add(prefix_running, prefix_block_count)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_hist_publish", deps=[histogram_done]) as published:
        publish_total = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for publish_block in pl.range(blocks):
            publish_full_block_count = pl.load(local_hist, [publish_block, 0], [1, expert_width])
            publish_total = pl.add(publish_total, publish_full_block_count)
        hist = pl.store(publish_total, [rank, 0], hist)
        for publish_peer in pl.range(ranks):
            if publish_peer != rank:
                pld.tile.remote_store(publish_total, hist, publish_peer, [rank, 0])
                pld.system.notify(hist_ready, publish_peer, [rank, 0], epoch, op=pld.NotifyOp.Set)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_hist_wait",
               deps=[published], allow_early_resolve=False) as received:
        for wait_source in pl.range(ranks):
            if wait_source != rank:
                pld.system.defer_wait(hist_ready, [wait_source, 0], epoch, cmp=pld.WaitCmp.Ge)
    return block_ordinals, block_prefix, prefix_done, received


@pl.jit.inline(auto_scope=False)
def plan_routes(
    indices: pl.Tensor, active_tokens: pl.Scalar[pl.INT32], hist: pld.DistributedTensor,
    block_ordinals: pl.Tensor, block_prefix: pl.Tensor,
    allocation: pl.Tensor, bases: pl.Tensor, slot_experts: pl.Tensor, edge_rows: pl.Tensor, destinations: pl.Tensor,
    prefix_done: pl.Scalar[pl.TASK_ID], received: pl.Scalar[pl.TASK_ID], rank: pl.Scalar[pl.INDEX],
    ranks: pl.constexpr, capacity: pl.constexpr, experts_per_rank: pl.constexpr, topk: pl.constexpr, slots: pl.constexpr,
    expert_width: pl.constexpr, owner_width: pl.constexpr, slot_width: pl.constexpr, slot_table_width: pl.constexpr,
    grouped_cap: pl.constexpr, min_copy_rows: pl.constexpr,
):
    """Assign expert slices, pack single-donor waves, and encode the final execution rows."""
    blocks = (capacity + TOKEN_TILE - 1) // TOKEN_TILE
    quota = pl.create_tensor([ranks, INDEX_WIDTH], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_route_quota", deps=[received]) as quota_done:
        quota_totals = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for quota_source in pl.range(ranks):
            quota_source_counts = pl.load(hist, [quota_source, 0], [1, expert_width])
            quota_totals = pl.add(quota_totals, quota_source_counts)
        quota_loads = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        quota_total = pl.const(0, pl.INT32)
        for quota_expert in pl.range(ranks * experts_per_rank):
            quota_owner = quota_expert // experts_per_rank
            quota_rows = pl.read(quota_totals, [0, quota_expert])
            quota_owner_rows = pl.read(quota_loads, [0, quota_owner])
            pl.write(quota_loads, [0, quota_owner], quota_owner_rows + quota_rows)
            quota_total = quota_total + quota_rows
        for quota_owner in pl.range(ranks):
            quota_target = quota_total // pl.const(ranks, pl.INT32)
            if quota_owner < quota_total % ranks:
                quota_target = quota_target + pl.const(1, pl.INT32)
            pl.write(quota_loads, [0, quota_owner], pl.read(quota_loads, [0, quota_owner]) - quota_target)
        quota_quotas = pl.tile.full([ranks, INDEX_WIDTH], dtype=pl.INT32, value=0)
        for quota_iteration in pl.range(2 * ranks):
            quota_donor = pl.const(0, pl.INDEX)
            quota_receiver = pl.const(0, pl.INDEX)
            for quota_candidate in pl.range(1, ranks):
                quota_rows = pl.read(quota_loads, [0, quota_candidate])
                if quota_rows > pl.read(quota_loads, [0, quota_donor]):
                    quota_donor = quota_candidate
                if quota_rows < pl.read(quota_loads, [0, quota_receiver]):
                    quota_receiver = quota_candidate
            quota_surplus = pl.read(quota_loads, [0, quota_donor])
            quota_deficit = pl.read(quota_loads, [0, quota_receiver])
            quota_transfer = pl.min(quota_surplus, -quota_deficit)
            if quota_transfer > 0 and quota_transfer >= min_copy_rows:
                pl.write(quota_quotas, [quota_donor, quota_receiver], quota_transfer)
                pl.write(quota_loads, [0, quota_donor], quota_surplus - quota_transfer)
                pl.write(quota_loads, [0, quota_receiver], quota_deficit + quota_transfer)
        quota = pl.store(quota_quotas, [0, 0], quota)

    owner_allocation = pl.reshape(allocation, [ranks * ranks, owner_width])
    with pl.spmd(ranks, name_hint="moonep_expert_allocation", deps=[quota_done]) as allocation_done:
        alloc_owner = pl.tile.get_block_idx()
        alloc_remaining = pl.load(quota, [alloc_owner, 0], [1, INDEX_WIDTH])
        alloc_owned = pl.tile.full([1, owner_width], dtype=pl.INT32, value=0)
        alloc_assigned = pl.tile.full([ranks, owner_width], dtype=pl.INT32, value=0)
        alloc_totals = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for alloc_source in pl.range(ranks):
            alloc_totals = pl.add(alloc_totals, pl.load(hist, [alloc_source, 0], [1, expert_width]))
        for alloc_local_expert in pl.range(experts_per_rank):
            alloc_expert = alloc_owner * experts_per_rank + alloc_local_expert
            pl.write(alloc_owned, [0, alloc_local_expert], pl.read(alloc_totals, [0, alloc_expert]))
        for alloc_iteration in pl.range(experts_per_rank + ranks):
            alloc_receiver = pl.const(0, pl.INDEX)
            for alloc_candidate in pl.range(1, ranks):
                if pl.read(alloc_remaining, [0, alloc_candidate]) > pl.read(alloc_remaining, [0, alloc_receiver]):
                    alloc_receiver = alloc_candidate
            alloc_needed = pl.read(alloc_remaining, [0, alloc_receiver])
            if alloc_needed > 0:
                alloc_chosen = pl.const(0, pl.INDEX)
                for alloc_candidate in pl.range(1, experts_per_rank):
                    if pl.read(alloc_owned, [0, alloc_candidate]) > pl.read(alloc_owned, [0, alloc_chosen]):
                        alloc_chosen = alloc_candidate
                alloc_available = pl.read(alloc_owned, [0, alloc_chosen])
                alloc_moved = pl.min(alloc_needed, alloc_available)
                if alloc_moved >= min_copy_rows:
                    alloc_old = pl.read(alloc_assigned, [alloc_receiver, alloc_chosen])
                    pl.write(alloc_owned, [0, alloc_chosen], alloc_available - alloc_moved)
                    pl.write(alloc_assigned, [alloc_receiver, alloc_chosen], alloc_old + alloc_moved)
                    pl.write(alloc_remaining, [0, alloc_receiver], alloc_needed - alloc_moved)
                else:
                    pl.write(alloc_remaining, [0, alloc_receiver], pl.const(0, pl.INT32))
        for alloc_local_expert in pl.range(experts_per_rank):
            pl.write(alloc_assigned, [alloc_owner, alloc_local_expert], pl.read(alloc_owned, [0, alloc_local_expert]))
        owner_allocation = pl.store(alloc_assigned, [alloc_owner * ranks, 0], owner_allocation)

    with pl.spmd(ranks, name_hint="moonep_group_layout", deps=[allocation_done]) as layout_done:
        group_destination = pl.tile.get_block_idx()
        group_alloc_all = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
        group_group_bases = pl.tile.full([1, expert_width], dtype=pl.INT32, value=-1)
        group_foreign = pl.tile.full([1, slot_table_width], dtype=pl.INT32, value=-1)
        group_end = pl.const(0, pl.INT32)
        group_count = pl.const(0, pl.INDEX)
        # Pad once at the first nonempty expert of each foreign owner.
        for group_owner_offset in pl.range(ranks):
            group_owner = (group_destination + group_owner_offset) % ranks
            group_first = pl.const(1, pl.INT32)
            for group_local_expert in pl.range(experts_per_rank):
                group_rows = pl.read(group_alloc_all, [group_owner * ranks + group_destination, group_local_expert])
                if group_rows > 0:
                    group_expert = group_owner * experts_per_rank + group_local_expert
                    group_end_value = group_end
                    pl.write(group_group_bases, [0, group_expert], group_end_value)
                    group_tiles = (group_end_value + group_rows + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE
                    group_end = pl.cast(group_tiles * PREFILL_RECV_TILE, pl.INT32)
                    if group_owner_offset != 0:
                        if group_first > 0:
                            group_count = (group_count + slots - 1) // slots * slots
                            group_first = pl.const(0, pl.INT32)
                        group_position = group_count // slots * slot_width + group_count % slots
                        pl.write(group_foreign, [0, group_position], pl.cast(group_expert, pl.INT32))
                        group_count = group_count + 1
        bases = pl.store(group_group_bases, [group_destination, 0], bases)
        slot_experts = pl.store(group_foreign, [group_destination, 0], slot_experts)

    with pl.spmd(ranks, name_hint="moonep_route_edges", deps=[allocation_done]) as edges_done:
        edge_source = pl.tile.get_block_idx()
        edge_prior = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for edge_prior_source in pl.range(edge_source):
            edge_prior = pl.add(edge_prior, pl.load(hist, [edge_prior_source, 0], [1, expert_width]))
        edge_self = pl.load(hist, [edge_source, 0], [1, expert_width])
        edge_alloc_all = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
        edge_edges = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        for edge_expert in pl.range(ranks * experts_per_rank):
            edge_source_start = pl.read(edge_prior, [0, edge_expert])
            edge_source_end = edge_source_start + pl.read(edge_self, [0, edge_expert])
            edge_owner = edge_expert // experts_per_rank
            edge_local_expert = edge_expert % experts_per_rank
            edge_dest_start = pl.const(0, pl.INT32)
            for edge_destination in pl.range(ranks):
                edge_dest_end = edge_dest_start + pl.read(
                    edge_alloc_all, [edge_owner * ranks + edge_destination, edge_local_expert]
                )
                edge_overlap = pl.min(edge_source_end, edge_dest_end) - pl.max(edge_source_start, edge_dest_start)
                edge_old = pl.read(edge_edges, [0, edge_destination])
                pl.write(edge_edges, [0, edge_destination], edge_old + pl.max(edge_overlap, pl.const(0, pl.INT32)))
                edge_dest_start = edge_dest_end
        edge_rows = pl.store(edge_edges, [edge_source, 0], edge_rows)

    with pl.spmd(blocks, name_hint="moonep_route_locations", deps=[prefix_done, layout_done]) as locations_done:
        loc_block = pl.tile.get_block_idx()
        loc_start = loc_block * TOKEN_TILE
        loc_active = pl.cast(active_tokens, pl.INDEX)
        loc_valid = pl.min(TOKEN_TILE, capacity - loc_start)
        loc_ids = pl.load(indices, [loc_start, 0], [TOKEN_TILE, INDEX_WIDTH], valid_shape=[loc_valid, topk])
        loc_ordinals = pl.load(block_ordinals, [loc_block, 0], [1, TOKEN_TILE * topk])
        loc_prefixes = pl.load(block_prefix, [loc_block, 0], [1, expert_width])
        loc_prior = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for loc_source in pl.range(rank):
            loc_prior = pl.add(loc_prior, pl.load(hist, [loc_source, 0], [1, expert_width]))
        loc_alloc_all = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
        loc_bases_all = pl.load(bases, [0, 0], [ranks, expert_width])
        loc_locations = pl.tile.full([TOKEN_TILE, INDEX_WIDTH], dtype=pl.INT32, value=-1)
        loc_routes = pl.max(0, pl.min(loc_active - loc_start, loc_valid)) * topk
        for loc_route in pl.range(loc_routes):
            loc_expert = pl.cast(pl.read(loc_ids, [loc_route // topk, loc_route % topk]), pl.INDEX)
            loc_owner = loc_expert // experts_per_rank
            loc_local_expert = loc_expert % experts_per_rank
            loc_ordinal = (
                pl.read(loc_ordinals, [0, loc_route])
                + pl.read(loc_prefixes, [0, loc_expert])
                + pl.read(loc_prior, [0, loc_expert])
            )
            loc_dest_start = pl.const(0, pl.INT32)
            for loc_destination in pl.range(ranks):
                loc_dest_end = loc_dest_start + pl.read(
                    loc_alloc_all, [loc_owner * ranks + loc_destination, loc_local_expert]
                )
                if loc_dest_start <= loc_ordinal and loc_ordinal < loc_dest_end:
                    loc_row = pl.read(loc_bases_all, [loc_destination, loc_expert]) + loc_ordinal - loc_dest_start
                    loc_loc = loc_destination * grouped_cap + loc_row
                    pl.write(loc_locations, [loc_route // topk, loc_route % topk], pl.cast(loc_loc, pl.INT32))
                loc_dest_start = loc_dest_end
        loc_valid_locations = pl.set_validshape(loc_locations, loc_valid, INDEX_WIDTH)
        destinations = pl.store(loc_valid_locations, [loc_start, 0], destinations)
    return destinations, layout_done, locations_done, edges_done


def _make_test(ranks, capacity, experts_per_rank, topk, slots, min_copy_rows):
    expert_width = (ranks * experts_per_rank + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    owner_width = (experts_per_rank + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    slot_width = (slots + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    table_width = max_foreign_waves(ranks, experts_per_rank, slots) * slot_width
    grouped_cap = grouped_capacity(ranks, capacity, experts_per_rank, topk, min_copy_rows)

    @pl.jit
    def l2_route_plan(
        indices: pl.Tensor[[capacity, topk], pl.INT32], counts: pl.Tensor[[ranks], pl.INT32],
        hist: pld.DistributedTensor[[ranks, expert_width], pl.INT32],
        signals: pld.DistributedTensor[[ranks, SIGNAL_WIDTH], pl.INT32],
        allocation: pl.Out[pl.Tensor[[ranks, ranks, owner_width], pl.INT32]],
        bases: pl.Out[pl.Tensor[[ranks, expert_width], pl.INT32]],
        slot_experts: pl.Out[pl.Tensor[[ranks, table_width], pl.INT32]],
        edge_rows: pl.Out[pl.Tensor[[ranks, INDEX_WIDTH], pl.INT32]],
        destinations: pl.Out[pl.Tensor[[capacity, INDEX_WIDTH], pl.INT32]],
        rank: pl.Scalar[pl.INDEX],
    ):
        epoch = pl.const(1, pl.INT32)
        ready = pl.system.task_dummy(deps=[])
        active = pl.read(counts, [rank])
        ordinals, prefix, prefix_done, received = exchange_route_histogram(
            indices, active, hist, signals, rank, epoch, ready, ranks, capacity, expert_width, topk,
        )
        destinations, _layout, _located, _edges = plan_routes(
            indices, active, hist, ordinals, prefix, allocation, bases, slot_experts, edge_rows, destinations,
            prefix_done, received, rank, ranks, capacity, experts_per_rank, topk, slots,
            expert_width, owner_width, slot_width, table_width, grouped_cap, min_copy_rows,
        )
        return destinations

    @pl.jit.host
    def l3_route_plan(
        indices: pl.Tensor[[ranks, capacity, topk], pl.INT32], counts: pl.Tensor[[ranks], pl.INT32],
        allocation: pl.Out[pl.Tensor[[ranks, ranks, ranks, owner_width], pl.INT32]],
        bases: pl.Out[pl.Tensor[[ranks, ranks, expert_width], pl.INT32]],
        slot_experts: pl.Out[pl.Tensor[[ranks, ranks, table_width], pl.INT32]],
        edge_rows: pl.Out[pl.Tensor[[ranks, ranks, INDEX_WIDTH], pl.INT32]],
        destinations: pl.Out[pl.Tensor[[ranks, capacity, INDEX_WIDTH], pl.INT32]],
    ):
        hist_buffer = pld.alloc_window_buffer([ranks, expert_width], dtype=pl.INT32)
        signals_buffer = pld.alloc_window_buffer([ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        for rank in pl.range(pld.world_size()):
            hist = pld.window(hist_buffer, [ranks, expert_width], dtype=pl.INT32)
            signals = pld.window(signals_buffer, [ranks, SIGNAL_WIDTH], dtype=pl.INT32)
            l2_route_plan(
                indices[rank], counts, hist, signals, allocation[rank], bases[rank], slot_experts[rank],
                edge_rows[rank], destinations[rank], rank, device=rank,
            )
        return destinations

    return l3_route_plan


def _allocate(hist, experts_per_rank, min_copy_rows):
    """Compute quotas and expert slices on CPU with lowest-index tie breaking."""
    import torch

    ranks = hist.shape[0]
    home = hist.sum(0).view(ranks, experts_per_rank)
    avg, extra = divmod(int(home.sum()), ranks)
    balance = (home.sum(1) - avg - (torch.arange(ranks) < extra).long()).tolist()
    quota = [[0] * ranks for _ in range(ranks)]
    while max(balance) > 0:
        src = max(range(ranks), key=balance.__getitem__)
        dst = min(range(ranks), key=balance.__getitem__)
        moved = min(balance[src], -balance[dst])
        if moved < min_copy_rows:
            break
        quota[src][dst] = moved
        balance[src] -= moved
        balance[dst] += moved

    allocation = torch.zeros((ranks, ranks, experts_per_rank), dtype=torch.int32)
    for src, requests in enumerate(quota):
        owned = home[src].tolist()
        while max(requests) > 0:
            dst = max(range(ranks), key=requests.__getitem__)
            expert = max(range(experts_per_rank), key=owned.__getitem__)
            moved = min(requests[dst], owned[expert])
            if moved < min_copy_rows:
                requests[dst] = 0
            else:
                allocation[src, dst, expert] += moved
                owned[expert] -= moved
                requests[dst] -= moved
        allocation[src, src] = torch.tensor(owned)
    return allocation


def _golden(tensors, experts_per_rank, slots, min_copy_rows, case):
    """Enumerate per-expert source routes and consume them in destination order."""
    import torch

    indices = tensors["indices"]
    counts = tensors["counts"].tolist()
    ranks, capacity, topk = indices.shape
    experts = ranks * experts_per_rank
    grouped_cap = grouped_capacity(ranks, capacity, experts_per_rank, topk, min_copy_rows)
    slot_width = (slots + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    routes = [[] for _ in range(experts)]
    hist = torch.zeros((ranks, experts), dtype=torch.int32)
    for src, active in enumerate(counts):
        for token, choices in enumerate(indices[src, :active].tolist()):
            for k, expert in enumerate(choices):
                routes[expert].append((src, token, k))
                hist[src, expert] += 1

    allocation = _allocate(hist, experts_per_rank, min_copy_rows)
    tensors["allocation"].zero_()
    tensors["allocation"][:, :, :, :experts_per_rank] = allocation
    bases = tensors["bases"][0]
    table = tensors["slot_experts"][0]
    edges = tensors["edge_rows"][0]
    locations = tensors["destinations"]
    bases.fill_(-1)
    table.fill_(-1)
    edges.zero_()
    locations.fill_(-1)
    cursors = [0] * experts
    donors_per_destination = []
    for dst in range(ranks):
        base = wave = 0
        donors = set()
        for offset in range(ranks):
            owner = (dst + offset) % ranks
            owned = allocation[owner, dst].tolist()
            groups = [(owner * experts_per_rank + i, rows) for i, rows in enumerate(owned) if rows]
            if offset and groups:
                donors.add(owner)
            for i, (expert, rows) in enumerate(groups):
                if offset and rows < min_copy_rows:
                    raise ValueError("foreign allocation below cutoff")
                if base % PREFILL_RECV_TILE or base + rows > grouped_cap:
                    raise ValueError("unaligned or out-of-bounds group")
                bases[dst, expert] = base
                if offset:
                    table[dst, (wave + i // slots) * slot_width + i % slots] = expert
                start = cursors[expert]
                for row, (src, token, choice) in enumerate(routes[expert][start:start + rows]):
                    locations[src, token, choice] = dst * grouped_cap + base + row
                    edges[src, dst] += 1
                cursors[expert] += rows
                base += (rows + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE * PREFILL_RECV_TILE
            if offset:
                wave += (len(groups) + slots - 1) // slots
        for slot_wave in table[dst].view(-1, slot_width):
            donors_in_wave = {e // experts_per_rank for e in slot_wave.tolist() if e >= 0}
            if len(donors_in_wave) > 1:
                raise ValueError("wave contains multiple donors")
        donors_per_destination.append(len(donors))
    if case == "multi-donor" and max(donors_per_destination) < 2:
        raise ValueError("multi-donor fixture failed to exercise a donor switch")
    if cursors != [len(choices) for choices in routes]:
        raise ValueError("allocated rows do not exhaust source routes")
    for name in ("bases", "slot_experts", "edge_rows"):
        tensors[name][1:].copy_(tensors[name][0])


def _specs(ranks, capacity, experts_per_rank, topk, slots, case):
    import torch
    from golden import TensorSpec

    experts = ranks * experts_per_rank
    counts = torch.tensor([capacity - r for r in range(ranks)], dtype=torch.int32)
    ids = torch.full((ranks, capacity, topk), -1, dtype=torch.int32)
    rng = torch.Generator().manual_seed(2412)
    for src, n in enumerate(counts.tolist()):
        for token in range(n):
            if case == "uniform":
                selected = torch.randperm(experts, generator=rng)[:topk]
            elif case == "balanced":
                selected = ((token + src * capacity) * topk + torch.arange(topk)) % experts
            elif case == "multi-donor":
                donor = torch.arange(topk) % (ranks - 1)
                local = (token + torch.arange(topk) // (ranks - 1)) % experts_per_rank
                selected = donor * experts_per_rank + local
            else:
                size = experts_per_rank if token % 5 < 3 else experts
                selected = torch.randperm(size, generator=rng)[:topk]
            ids[src, token] = selected

    slot_width = (slots + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    table_width = max_foreign_waves(ranks, experts_per_rank, slots) * slot_width
    return [
        TensorSpec("indices", list(ids.shape), torch.int32, init_value=ids),
        TensorSpec("counts", [ranks], torch.int32, init_value=counts),
        TensorSpec("allocation", [ranks, ranks, ranks, experts_per_rank], torch.int32),
        TensorSpec("bases", [ranks, ranks, experts], torch.int32),
        TensorSpec("slot_experts", [ranks, ranks, table_width], torch.int32),
        TensorSpec("edge_rows", [ranks, ranks, INDEX_WIDTH], torch.int32),
        TensorSpec("destinations", [ranks, capacity, INDEX_WIDTH], torch.int32),
    ]


if __name__ == "__main__":
    import argparse
    from functools import partial

    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("--ep", type=int, choices=(2, 4, 8, 16))
    parser.add_argument("-d", "--device")
    parser.add_argument("--case", choices=("uniform", "balanced", "skewed", "multi-donor"))
    parser.add_argument("--min-copy-rows", type=int)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    sizes = (args.ep,) if args.ep else (2, 4) if args.sim and not args.device else (2,)
    if args.min_copy_rows is not None and args.min_copy_rows < 0:
        parser.error("--min-copy-rows must be nonnegative")
    for ep in sizes:
        devices = list(range(ep)) if args.device is None else list(map(int, args.device.split(",")))
        if len(devices) != ep or len(set(devices)) != ep or min(devices) < 0:
            parser.error("--device requires one distinct nonnegative device ID per rank")
        fixtures = [(case, 0) for case in ("uniform", "balanced", "skewed")]
        fixtures.append(("skewed", 64))
        if ep > 2:
            fixtures.append(("multi-donor", 0))
        if args.case is not None:
            fixtures = [(args.case, 0)]
        if args.case == "multi-donor" and ep < 4:
            parser.error("--case multi-donor requires at least four ranks")
        if args.min_copy_rows is not None:
            fixtures = list(dict.fromkeys((case, args.min_copy_rows) for case, _ in fixtures))
        capacity, per_rank, topk, slots = 72, 16, 6, 3
        for case, cutoff in fixtures:
            print(f"EP{ep} {case} min_copy_rows={cutoff}", flush=True)
            result = run(
                fn=_make_test(ep, capacity, per_rank, topk, slots, cutoff),
                specs=_specs(ep, capacity, per_rank, topk, slots, case),
                golden_fn=partial(_golden, experts_per_rank=per_rank, slots=slots, min_copy_rows=cutoff, case=case),
                atol=0, rtol=0, compile_only=args.compile_only,
                config=dict(backend_type=args.platform, execution_mode=args.sim,
                            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)),
            )
            if not result.passed:
                raise SystemExit(result.error or 1)
