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
MIN_SCORE_BASE = 8


def max_foreign_waves(ranks, experts_per_rank, slots):
    """Retain the standalone planner's original slot-table shape."""
    return (ranks - 1) + (experts_per_rank - 1) // slots


def grouped_capacity(ranks, capacity, experts_per_rank, topk, min_copy_rows):
    """Bound both receiver padding and the retained rows on an unbalanced donor."""
    routes = capacity * topk
    # Reserve two banks of group padding. Each proposed move checks the remaining padded capacity.
    receiver_groups = 2 * experts_per_rank
    receiver = routes + receiver_groups * (PREFILL_RECV_TILE - 1)
    # The donor and slot caps can retain surplus even at a zero copy cutoff.
    donor = ranks * routes + experts_per_rank * (PREFILL_RECV_TILE - 1)
    return (max(receiver, donor) + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE * PREFILL_RECV_TILE


def _directory_width(ranks, expert_width, slots, weight_waves):
    # Allow one home segment per expert. Each foreign group uses a slot in one wave and at least one logged move.
    foreign = min(ranks * slots * weight_waves, 2 * ranks)
    return expert_width + (foreign + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE


def specialize_route_guards(function):
    """Expand the compile-time sparse flag before PyPTO lowers the per-route predicate."""
    import ast
    import inspect
    import linecache

    definition = ast.parse(inspect.getsource(function)).body[0]
    definition.decorator_list.clear()
    for stmt in ast.walk(definition):
        if not isinstance(stmt, ast.If) or not isinstance(stmt.test, ast.BoolOp):
            continue
        test = stmt.test
        if isinstance(test.op, ast.Or) and len(test.values) == 2 and ast.unparse(test.values[0]) == "not sparse":
            # The JIT folds a literal if, but retains a mixed boolean expression in dense IR.
            guarded = ast.If(test=test.values[1], body=stmt.body, orelse=stmt.orelse)
            stmt.test = ast.Name(id="sparse", ctx=ast.Load())
            stmt.orelse = stmt.body
            stmt.body = [guarded]
    source = ast.unparse(definition) + "\n"
    filename = f"<{function.__module__}.{function.__name__}.route_guards>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(function.__globals__)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[function.__name__]


@pl.jit.inline(auto_scope=False)
def soft_route(
    indices: pl.Tensor, weights: pl.Tensor, resident_slot: pl.Tensor, rank: pl.Scalar[pl.INDEX],
    active_tokens: pl.Scalar[pl.INT32], layer_id: pl.Scalar[pl.INT32], prev_plan: pl.Scalar[pl.TASK_ID],
    capacity: pl.constexpr, topk: pl.constexpr, experts_per_rank: pl.constexpr, slots: pl.constexpr,
    eps: pl.constexpr, route_scale: pl.constexpr, hash_layers: pl.constexpr,
):
    """Prune remote-cold routes against the resident snapshot at wave entry."""
    # A block spans contiguous packed rows even when topk is not DMA aligned.
    flat_ids = pl.reshape(indices, [1, capacity * topk])
    flat_weights = pl.reshape(weights, [1, capacity * topk])
    if layer_id >= hash_layers:
        with pl.spmd((capacity + TOKEN_TILE - 1) // TOKEN_TILE, name_hint="moonep_soft_route", deps=[prev_plan]):
            start = pl.tile.get_block_idx() * TOKEN_TILE
            live = pl.max(0, pl.min(TOKEN_TILE, pl.cast(active_tokens, pl.INDEX) - start))
            if live > 0:
                block_ids = pl.load(flat_ids, [0, start * topk], [1, TOKEN_TILE * topk], valid_shape=[1, live * topk])
                block_weights = pl.load(flat_weights, [0, start * topk], [1, TOKEN_TILE * topk], valid_shape=[1, live * topk])
                hot_ids = pl.load(resident_slot, [rank, 0], [1, (slots + 7) // 8 * 8], valid_shape=[1, slots])
                for token in pl.range(live):
                    base = token * topk
                    total = pl.const(0.0, pl.FP32)
                    best = pl.const(0, pl.INDEX)
                    best_weight = pl.read(block_weights, [0, base])
                    for k in pl.range(topk):
                        weight = pl.read(block_weights, [0, base + k])
                        total = total + weight
                        if weight > best_weight:
                            best = k
                            best_weight = weight
                    if total > 0.0:
                        best_id = pl.read(block_ids, [0, base + best])
                        cutoff = eps * total
                        surviving_mass = pl.const(0.0, pl.FP32)
                        pruned = pl.const(0, pl.INT32)
                        for k in pl.range(topk):
                            expert = pl.read(block_ids, [0, base + k])
                            weight = pl.read(block_weights, [0, base + k])
                            hot = expert // experts_per_rank == pl.cast(rank, pl.INT32)
                            for slot in pl.range(slots):
                                hot = hot or pl.read(hot_ids, [0, slot]) == expert
                            if not hot and weight < cutoff:
                                pl.write(block_ids, [0, base + k], pl.const(-1, pl.INT32))
                                pl.write(block_weights, [0, base + k], pl.const(0.0, pl.FP32))
                                pruned = pruned + pl.const(1, pl.INT32)
                            else:
                                surviving_mass = surviving_mass + weight
                        if pruned > 0:
                            if surviving_mass == 0.0:
                                pl.write(block_ids, [0, base + best], best_id)
                                pl.write(block_weights, [0, base + best], best_weight)
                                surviving_mass = best_weight
                            for k in pl.range(topk):
                                if pl.read(block_ids, [0, base + k]) >= 0:
                                    kept = pl.read(block_weights, [0, base + k])
                                    pl.write(block_weights, [0, base + k], (kept / surviving_mass) * route_scale)
                block_ids = pl.set_validshape(block_ids, 1, live * topk)
                block_weights = pl.set_validshape(block_weights, 1, live * topk)
                flat_ids = pl.store(block_ids, [0, start * topk], flat_ids)
                flat_weights = pl.store(block_weights, [0, start * topk], flat_weights)
    return indices, weights


@pl.jit.inline(auto_scope=False)
@specialize_route_guards
def exchange_route_histogram(
    indices: pl.Tensor, active_tokens: pl.Scalar[pl.INT32], hist: pld.DistributedTensor, hist_ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX], epoch: pl.Scalar[pl.INT32],
    ranks: pl.constexpr, capacity: pl.constexpr, expert_width: pl.constexpr, topk: pl.constexpr,
    hist_base: pl.Scalar[pl.INDEX], hist_free: pl.Scalar[pl.TASK_ID],
    sparse: pl.constexpr = False,
):
    """Exchange one histogram page and return the block-local route ordinals and prefixes."""
    blocks = (capacity + TOKEN_TILE - 1) // TOKEN_TILE
    local_hist = pl.create_tensor([blocks, expert_width], dtype=pl.INT32)
    block_ordinals = pl.create_tensor([blocks, TOKEN_TILE * topk], dtype=pl.INT32)
    with pl.spmd(blocks, name_hint="moonep_route_histogram") as histogram_done:
        hist_block = pl.tile.get_block_idx()
        hist_start = hist_block * TOKEN_TILE
        hist_active = pl.cast(active_tokens, pl.INDEX)
        hist_valid = pl.min(TOKEN_TILE, capacity - hist_start)
        hist_histogram = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        hist_ordinals = pl.tile.full([1, TOKEN_TILE * topk], dtype=pl.INT32, value=-1)
        hist_live = pl.max(0, pl.min(hist_valid, hist_active - hist_start))
        hist_routes = hist_live * topk
        if hist_routes > 0:
            hist_ids = pl.load(indices, [hist_start, 0], [TOKEN_TILE, INDEX_WIDTH], valid_shape=[hist_live, topk])
            for hist_route in pl.range(hist_routes):
                if not sparse or pl.read(hist_ids, [hist_route // topk, hist_route % topk]) >= 0:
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

    hist_row = hist_base + rank
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_hist_reduce", deps=[histogram_done, hist_free]) as reduced:
        total = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for block in pl.range(blocks):
            block_count = pl.load(local_hist, [block, 0], [1, expert_width])
            total = pl.add(total, block_count)
        hist = pl.store(total, [hist_row, 0], hist)

    with pl.spmd(ranks, name_hint="moonep_hist_publish", deps=[reduced]) as published:
        peer = pl.tile.get_block_idx()
        if peer != rank:
            pld.tensor.put(hist, peer, hist, [hist_row, 0], [hist_row, 0], [1, expert_width])
            pld.system.notify(hist_ready, peer, [hist_row, 0], epoch, op=pld.NotifyOp.Set)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_hist_wait",
               deps=[published], allow_early_resolve=False) as received:
        for wait_source in pl.range(ranks):
            if wait_source != rank:
                pld.system.defer_wait(hist_ready, [hist_base + wait_source, 0], epoch, cmp=pld.WaitCmp.Ge)
    return block_ordinals, block_prefix, prefix_done, received


@pl.jit.inline(auto_scope=False)
def create_resident_slots(ranks: pl.constexpr, slots: pl.constexpr):
    """Start a layer with no valid borrowed weights."""
    resident_slot = pl.create_tensor([ranks, slots], dtype=pl.INT32)
    resident_score = pl.create_tensor([ranks, slots], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_slot_init") as initialized:
        for dst in pl.range(ranks):
            for slot in pl.range(slots):
                pl.write(resident_slot, [dst, slot], pl.const(-1, pl.INT32))
                pl.write(resident_score, [dst, slot], pl.const(0, pl.INT32))
    return resident_slot, resident_score, initialized


@pl.jit.inline(auto_scope=False)
def load_resident_slots(
    resident_table: pld.DistributedTensor, layer_row_base: pl.Scalar[pl.INDEX],
    ranks: pl.constexpr, slots: pl.constexpr, ready_dep: pl.Scalar[pl.TASK_ID],
):
    """Load this layer's encoded expert IDs and heat scores."""
    resident_slot = pl.create_tensor([ranks, slots], dtype=pl.INT32)
    resident_score = pl.create_tensor([ranks, slots], dtype=pl.INT32)
    score_base = pl.max(slots, MIN_SCORE_BASE)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_slot_load", deps=[ready_dep]) as loaded:
        for dst in pl.range(ranks):
            for slot in pl.range(slots):
                encoded = pl.read(resident_table, [layer_row_base + dst, slot])
                pl.write(resident_slot, [dst, slot], encoded - pl.const(1, pl.INT32))
                score = pl.read(resident_table, [layer_row_base + dst, score_base + slot])
                pl.write(resident_score, [dst, slot], score)
    return resident_slot, resident_score, loaded


@pl.jit.inline(auto_scope=False)
def moonep_plan_borrow(
    hist: pld.DistributedTensor, allocation: pl.Tensor, slot_experts: pl.Tensor, plan_flags: pl.Tensor,
    received: pl.Scalar[pl.TASK_ID], ranks: pl.constexpr, experts_per_rank: pl.constexpr, slots: pl.constexpr,
    expert_width: pl.constexpr, owner_width: pl.constexpr, slot_table_width: pl.constexpr,
    grouped_cap: pl.constexpr, min_copy_rows: pl.constexpr, max_donor_fanout: pl.constexpr,
    resident_slot: pl.Tensor, resident_score: pl.Tensor, slot_transfer: pl.Tensor,
    weight_waves: pl.constexpr, slot_schedule: pl.Tensor,
    route_capacity: pl.constexpr, arrival_rows: pl.constexpr, hist_base: pl.Scalar[pl.INDEX],
    prev_plan_done: pl.Scalar[pl.TASK_ID],
    resident_table: pld.DistributedTensor, layer_row_base: pl.Scalar[pl.INDEX],
    persist_slots: pl.constexpr = False, enable_relay: pl.constexpr = False, max_cold_per_wave: pl.constexpr = 0,
):
    """Stage peak-rank migrations and publish the last globally improving set of transfers."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_plan_borrow", deps=[received, prev_plan_done]) as slot_ready:
        zero = pl.const(0, pl.INT32)
        one = pl.const(1, pl.INT32)
        min_move = pl.max(one, min_copy_rows)
        # Arrival and admission costs are expressed in equivalent expert rows on 910C.
        if arrival_rows > 0:
            arrival = pl.const(arrival_rows, pl.INT32)
        else:
            arrival = pl.min(pl.const(1024, pl.INT32), pl.cast(min_copy_rows * 2, pl.INT32))
        if min_copy_rows > 0:
            margin = pl.max(pl.const(256, pl.INT32), pl.cast(min_copy_rows // 2, pl.INT32))
        else:
            margin = pl.const(0, pl.INT32)

        remaining = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for source in pl.range(ranks):
            remaining = pl.add(remaining, pl.load(hist, [hist_base + source, 0], [1, expert_width]))
        loads = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        finish = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        largest = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        padded = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        initial_peak = pl.const(0, pl.INT32)
        min_load = pl.const(2147483647, pl.INT32)
        global_largest = pl.const(0, pl.INT32)
        total_rows = pl.const(0, pl.INT32)
        for owner in pl.range(ranks):
            load = pl.const(0, pl.INT32)
            size = pl.const(0, pl.INT32)
            footprint = pl.const(0, pl.INT32)
            for local in pl.range(experts_per_rank):
                rows = pl.read(remaining, [0, owner * experts_per_rank + local])
                load = load + rows
                size = pl.max(size, rows)
                footprint = footprint + pl.cast((rows + 15) // 16 * 16, pl.INT32)
            pl.write(loads, [0, owner], load)
            pl.write(finish, [0, owner], load)
            pl.write(largest, [0, owner], size)
            pl.write(padded, [0, owner], footprint)
            initial_peak = pl.max(initial_peak, load)
            min_load = pl.min(min_load, load)
            global_largest = pl.max(global_largest, size)
            total_rows = total_rows + load

        flags = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        slot_stride = (slots + INDEX_WIDTH - 1) // INDEX_WIDTH * INDEX_WIDTH
        # Physical residents followed by distinct cold experts already charged to each receiver.
        cache = pl.tile.full([ranks, (slots + weight_waves + INDEX_WIDTH - 1) // INDEX_WIDTH * INDEX_WIDTH], dtype=pl.INT32, value=-1)
        hit_gain = pl.min(min_copy_rows, pl.const(128, pl.INT32))
        hit_min = pl.max(one, hit_gain)
        has_hit = pl.const(0, pl.INT32)
        if min_copy_rows <= route_capacity and min_copy_rows < 99999:
            for dst in pl.range(ranks):
                for slot in pl.range(slots):
                    cached = pl.read(resident_slot, [dst, slot])
                    pl.write(cache, [dst, slot], cached)
                    if cached >= 0:
                        if pl.read(remaining, [0, pl.cast(cached, pl.INDEX)]) >= hit_min:
                            has_hit = one
        spread = initial_peak - min_load
        cold_ok = global_largest >= min_move and spread >= 2 * min_copy_rows + margin
        hit_ok = has_hit != 0 and spread >= hit_gain
        if min_copy_rows <= route_capacity and min_copy_rows < 99999 and total_rows > 0 and (cold_ok or hit_ok):
            counts = pl.load(hist, [hist_base, 0], [ranks, expert_width])
            fanout = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
            # A donor may serve a resident receiver without sending any weights.
            sending = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
            cold_per_peer = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
            cold_sender = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=-1)
            incoming_groups = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
            foreign_rows = pl.tile.full([ranks, expert_width], dtype=pl.INT32, value=0)
            # Each iteration adds at most two receiver/expert/row triples.
            log = pl.tile.full([2 * ranks, INDEX_WIDTH], dtype=pl.INT32, value=0)
            actual_moves = pl.const(0, pl.INDEX)
            accepted_moves = pl.const(0, pl.INDEX)
            accepted_peak = initial_peak
            cold_count = pl.const(0, pl.INT32)
            peak = initial_peak
            running = pl.const(1, pl.INT32)
            for _iteration in pl.range(ranks):
                if running != 0:
                    donor = pl.const(-1, pl.INDEX)
                    for r in pl.range(ranks):
                        if donor < 0 and pl.read(finish, [0, r]) == peak:
                            if pl.read(incoming_groups, [0, r]) == 0 and pl.read(largest, [0, r]) >= hit_min:
                                donor = r
                    running = zero
                    if donor >= 0:
                        hot = donor * experts_per_rank
                        for e in pl.range(1, experts_per_rank):
                            candidate = donor * experts_per_rank + e
                            if pl.read(remaining, [0, candidate]) > pl.read(remaining, [0, hot]):
                                hot = candidate
                        peers = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=-1)
                        starts = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
                        hits = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
                        receivers = pl.const(0, pl.INDEX)
                        new_count = pl.const(0, pl.INT32)
                        sent_count = pl.read(fanout, [0, donor])
                        resident_peer = pl.const(-1, pl.INDEX)
                        resident_expert = pl.const(-1, pl.INDEX)
                        resident_peak = peak
                        resident_rows = pl.const(0, pl.INT32)
                        resident_affinity = pl.const(-1, pl.INT32)
                        # Receiver entries hold a reusable expert, -1 for a cold fill, or -2 for ineligible.
                        hit_experts = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=-2)
                        res_low = pl.cast((hit_min + 15) // 16 * 16, pl.INT32)
                        for r in pl.range(ranks):
                            start = pl.read(finish, [0, r])
                            eligible = r != donor and start < peak and pl.read(sending, [0, r]) == 0
                            if eligible:
                                # Wave zero holds up to slots groups. Each later wave adds one cold group.
                                free_group = pl.read(incoming_groups, [0, r]) < slots + weight_waves - 1
                                paid = pl.read(cold_per_peer, [0, r])
                                hit_expert = pl.const(-1, pl.INDEX)
                                hit_affinity = pl.const(-1, pl.INT32)
                                res_room = grouped_cap - pl.read(padded, [0, r])
                                res_target = (peak - start) // pl.const(2, pl.INT32)
                                res_rounded = pl.cast((res_target + 8) // 16 * 16, pl.INT32)
                                for slot in pl.range(slots + pl.cast(paid, pl.INDEX)):
                                    cached_id = pl.cast(pl.read(cache, [r, slot]), pl.INDEX)
                                    if cached_id >= 0 and cached_id // experts_per_rank == donor:
                                        res_avail = pl.read(remaining, [0, cached_id])
                                        assigned = pl.read(foreign_rows, [r, cached_id])
                                        if res_avail >= hit_min and (free_group or assigned > 0):
                                            affinity = pl.read(counts, [r, cached_id])
                                            if affinity > hit_affinity:
                                                hit_expert = cached_id
                                                hit_affinity = affinity
                                            res_high = pl.cast(pl.min(res_avail, res_room) // 16 * 16, pl.INT32)
                                            res_moved = zero
                                            res_cost = peak
                                            if res_high >= res_low:
                                                res_moved = pl.min(res_high, pl.max(res_low, res_rounded))
                                                res_cost = pl.max(peak - res_moved, start + res_moved)
                                            if res_avail <= res_room and res_avail <= res_target + 128:
                                                whole_cost = pl.max(peak - res_avail, start + res_avail)
                                                if whole_cost <= res_cost:
                                                    res_moved = res_avail
                                                    res_cost = whole_cost
                                            better_tie = res_cost == resident_peak and affinity > resident_affinity
                                            if res_cost < peak and (res_cost < resident_peak or better_tie):
                                                resident_peer = r
                                                resident_expert = cached_id
                                                resident_peak = res_cost
                                                resident_rows = res_moved
                                                resident_affinity = affinity
                                sender = pl.read(cold_sender, [0, r])
                                cold_budget_ok = max_cold_per_wave <= 0 or cold_count < max_cold_per_wave
                                can_fill = cold_ok and free_group and paid < weight_waves and cold_budget_ok
                                if hit_expert >= 0 or (can_fill and (sender < 0 or sender == donor)):
                                    pl.write(hit_experts, [0, r], pl.cast(hit_expert, pl.INT32))

                        for pick in pl.range(2):
                            best_rank = pl.const(-1, pl.INDEX)
                            best_start = peak
                            best_affinity = pl.const(-1, pl.INT32)
                            best_hit = pl.const(0, pl.INT32)
                            if pick == 0 or receivers == 1:
                                first_peer = pl.read(peers, [0, 0])
                                # Find minimum outbound fanout among home donor and (if enabled) warm resident holders.
                                min_sender_fanout = sent_count + new_count
                                if enable_relay:
                                    # Account for at most one extra cold leg already chosen on pick == 0.
                                    alt_min = pl.const(2147483647, pl.INT32)
                                    alt_second = pl.const(2147483647, pl.INT32)
                                    for owner in pl.range(ranks):
                                        can_send = pl.const(0, pl.INT32)
                                        if owner == donor:
                                            can_send = one
                                        elif pl.read(cold_per_peer, [0, owner]) == 0:
                                            for s in pl.range(slots):
                                                if pl.read(resident_slot, [owner, s]) == hot:
                                                    can_send = one
                                        if can_send != 0:
                                            of = pl.read(fanout, [0, owner])
                                            if of < alt_min:
                                                alt_second = alt_min
                                                alt_min = of
                                            elif of < alt_second:
                                                alt_second = of
                                    if new_count == 0:
                                        min_sender_fanout = alt_min
                                    else:
                                        min_sender_fanout = pl.min(alt_min + one, alt_second)
                                cold_budget_ok = max_cold_per_wave <= 0 or cold_count + new_count < max_cold_per_wave
                                cold_budget = min_sender_fanout < max_donor_fanout and cold_budget_ok
                                evict_penalty = zero
                                if persist_slots and min_copy_rows > 0:
                                    evict_penalty = pl.max(pl.const(128, pl.INT32), pl.cast(min_copy_rows // 2, pl.INT32))
                                for r in pl.range(ranks):
                                    reuse_id = pl.cast(pl.read(hit_experts, [0, r]), pl.INDEX)
                                    if r != first_peer and (reuse_id >= 0 or (reuse_id == -1 and cold_budget)):
                                        start = pl.read(finish, [0, r])
                                        hit = zero
                                        affinity_expert = hot
                                        if reuse_id >= 0:
                                            hit = one
                                            affinity_expert = reuse_id
                                        else:
                                            cold_start = arrival * (min_sender_fanout + one)
                                            if persist_slots and evict_penalty > 0:
                                                has_empty = zero
                                                for s in pl.range(slots):
                                                    if pl.read(cache, [r, s]) < 0:
                                                        has_empty = one
                                                if has_empty == 0:
                                                    cold_start = cold_start + evict_penalty
                                            start = pl.max(start, cold_start)
                                        affinity = pl.read(counts, [r, affinity_expert])
                                        tie = hit > best_hit or (hit == best_hit and affinity > best_affinity)
                                        if start < peak and (start < best_start or (start == best_start and tie)):
                                            best_rank = r
                                            best_start = start
                                            best_affinity = affinity
                                            best_hit = hit
                            if best_rank >= 0:
                                pl.write(peers, [0, pick], pl.cast(best_rank, pl.INT32))
                                pl.write(starts, [0, pick], best_start)
                                pl.write(hits, [0, pick], best_hit)
                                receivers = receivers + pl.const(1, pl.INDEX)
                                if best_hit == 0:
                                    new_count = new_count + one

                        best_peak = peak
                        best_legs = pl.const(0, pl.INDEX)
                        # For each proposal retain the expert and rows for both legs.
                        choices = pl.tile.full([2, INDEX_WIDTH], dtype=pl.INT32, value=0)
                        amounts = pl.tile.full([2, INDEX_WIDTH], dtype=pl.INT32, value=0)
                        for proposal in pl.range(receivers):
                            staged = pl.const(0, pl.INT32)
                            local_peak = pl.const(0, pl.INT32)
                            valid = pl.const(1, pl.INT32)
                            for leg in pl.range(proposal + 1):
                                dst = pl.cast(pl.read(peers, [0, leg]), pl.INDEX)
                                base = pl.read(starts, [0, leg])
                                # Compare exact fractional water levels before rounding a split to a tile.
                                numerator = peak - staged - base
                                divisor = pl.const(2, pl.INT32)
                                if proposal == 1 and leg == 0:
                                    second = pl.read(starts, [0, 1])
                                    numerator = peak + second - base - base
                                    divisor = pl.const(3, pl.INT32)
                                hit = pl.read(hits, [0, leg])
                                threshold = min_move
                                entries = pl.const(experts_per_rank, pl.INDEX)
                                if hit != 0:
                                    threshold = hit_min
                                    entries = slots + pl.cast(pl.read(cold_per_peer, [0, dst]), pl.INDEX)
                                free_group = pl.read(incoming_groups, [0, dst]) < slots + weight_waves - 1
                                target = numerator // divisor
                                room = grouped_cap - pl.read(padded, [0, dst])
                                best_size = pl.const(0, pl.INT32)
                                biggest = pl.const(0, pl.INDEX)
                                best_gap = pl.const(2147483647, pl.INT32)
                                expert = pl.const(0, pl.INDEX)
                                moved = pl.const(0, pl.INT32)
                                for entry in pl.range(entries):
                                    candidate = donor * experts_per_rank + entry
                                    if hit != 0:
                                        candidate = pl.cast(pl.read(cache, [dst, entry]), pl.INDEX)
                                    if candidate >= 0 and candidate // experts_per_rank == donor:
                                        avail = pl.read(remaining, [0, candidate])
                                        assigned = pl.read(foreign_rows, [dst, candidate])
                                        if not free_group and assigned == 0:
                                            avail = zero
                                        # The second leg sees the first leg's reservation on this expert.
                                        if leg == 1 and candidate == pl.read(choices, [proposal, 0]):
                                            avail = avail - staged
                                        if avail > best_size or (avail == best_size and candidate < biggest):
                                            biggest = candidate
                                            best_size = avail
                                        if avail >= threshold and avail <= room and avail <= target + 128:
                                            delta = avail * divisor - numerator
                                            gap = pl.max(delta, -delta)
                                            if gap < best_gap or (gap == best_gap and candidate < expert):
                                                best_gap = gap
                                                expert = candidate
                                                moved = avail
                                max_split = pl.cast(pl.min(room, best_size) // 16 * 16, pl.INT32)
                                min_split = pl.cast((threshold + 15) // 16 * 16, pl.INT32)
                                if max_split >= min_split:
                                    rounded = pl.cast((target + 8) // 16 * 16, pl.INT32)
                                    split = pl.min(max_split, pl.max(min_split, rounded))
                                    split_delta = split * divisor - numerator
                                    split_gap = pl.max(split_delta, -split_delta)
                                    if split_gap < best_gap:
                                        expert = biggest
                                        moved = split
                                if moved == 0:
                                    valid = zero
                                pl.write(choices, [proposal, leg], pl.cast(expert, pl.INT32))
                                pl.write(amounts, [proposal, leg], moved)
                                staged = staged + moved
                                local_peak = pl.max(local_peak, base + moved)
                            local_peak = pl.max(local_peak, peak - staged)
                            if valid != 0 and local_peak < best_peak:
                                best_peak = local_peak
                                best_legs = proposal + pl.const(1, pl.INDEX)

                        if resident_peer >= 0 and resident_peak <= best_peak:
                            best_legs = pl.const(1, pl.INDEX)
                            pl.write(peers, [0, 0], pl.cast(resident_peer, pl.INT32))
                            pl.write(starts, [0, 0], pl.read(finish, [0, resident_peer]))
                            pl.write(choices, [0, 0], pl.cast(resident_expert, pl.INT32))
                            pl.write(amounts, [0, 0], resident_rows)
                        if best_legs > 0:
                            for leg in pl.range(best_legs):
                                dst = pl.cast(pl.read(peers, [0, leg]), pl.INDEX)
                                expert = pl.cast(pl.read(choices, [best_legs - 1, leg]), pl.INDEX)
                                moved = pl.read(amounts, [best_legs - 1, leg])
                                old = pl.read(foreign_rows, [dst, expert])
                                if old == 0:
                                    pl.write(incoming_groups, [0, dst], pl.read(incoming_groups, [0, dst]) + one)
                                pl.write(sending, [0, donor], one)
                                needs_copy = one
                                for slot in pl.range(slots):
                                    if pl.read(cache, [dst, slot]) == expert:
                                        needs_copy = zero
                                move_sender = pl.const(-1, pl.INT32)
                                move_src_slot = pl.const(-1, pl.INT32)
                                if old == 0 and needs_copy != 0:
                                    paid = pl.read(cold_per_peer, [0, dst])
                                    chosen_sender = donor
                                    chosen_src_slot = pl.const(-1, pl.INT32)
                                    if enable_relay:
                                        best_sf = pl.const(2147483647, pl.INT32)
                                        if pl.read(fanout, [0, donor]) < max_donor_fanout:
                                            best_sf = pl.read(fanout, [0, donor])
                                            chosen_sender = donor
                                            chosen_src_slot = pl.const(-1, pl.INT32)
                                        for owner in pl.range(ranks):
                                            if owner != donor and owner != dst and pl.read(cold_per_peer, [0, owner]) == 0:
                                                of = pl.read(fanout, [0, owner])
                                                if of < max_donor_fanout and of <= best_sf:
                                                    for s in pl.range(slots):
                                                        if pl.read(resident_slot, [owner, s]) == expert:
                                                            if of < best_sf or chosen_sender == donor:
                                                                best_sf = of
                                                                chosen_sender = owner
                                                                chosen_src_slot = pl.cast(s, pl.INT32)
                                    pl.write(cold_sender, [0, dst], pl.cast(chosen_sender, pl.INT32))
                                    pl.write(sending, [0, chosen_sender], one)
                                    pl.write(cache, [dst, slots + pl.cast(paid, pl.INDEX)], pl.cast(expert, pl.INT32))
                                    pl.write(cold_per_peer, [0, dst], paid + one)
                                    cold_count = cold_count + one
                                    pl.write(fanout, [0, chosen_sender], pl.read(fanout, [0, chosen_sender]) + one)
                                    move_sender = pl.cast(chosen_sender, pl.INT32)
                                    move_src_slot = chosen_src_slot
                                pl.write(foreign_rows, [dst, expert], old + moved)
                                avail = pl.read(remaining, [0, expert])
                                pl.write(remaining, [0, expert], avail - moved)
                                recv_pad = ((old + moved + 15) // 16 - (old + 15) // 16) * 16
                                donor_pad = ((avail + 15) // 16 - (avail - moved + 15) // 16) * 16
                                pl.write(padded, [0, dst], pl.read(padded, [0, dst]) + pl.cast(recv_pad, pl.INT32))
                                pl.write(padded, [0, donor], pl.read(padded, [0, donor]) - pl.cast(donor_pad, pl.INT32))
                                pl.write(loads, [0, dst], pl.read(loads, [0, dst]) + moved)
                                left = pl.read(loads, [0, donor]) - moved
                                pl.write(loads, [0, donor], left)
                                pl.write(finish, [0, donor], left)
                                pl.write(finish, [0, dst], pl.read(starts, [0, leg]) + moved)
                                pl.write(log, [actual_moves, 0], pl.cast(dst, pl.INT32))
                                pl.write(log, [actual_moves, 1], pl.cast(expert, pl.INT32))
                                pl.write(log, [actual_moves, 2], moved)
                                pl.write(log, [actual_moves, 3], move_sender)
                                pl.write(log, [actual_moves, 4], move_src_slot)
                                actual_moves = actual_moves + pl.const(1, pl.INDEX)
                            next_size = pl.const(0, pl.INT32)
                            for e in pl.range(experts_per_rank):
                                next_size = pl.max(next_size, pl.read(remaining, [0, donor * experts_per_rank + e]))
                            pl.write(largest, [0, donor], next_size)
                            peak = pl.const(0, pl.INT32)
                            for r in pl.range(ranks):
                                peak = pl.max(peak, pl.read(finish, [0, r]))
                            gain = initial_peak - peak
                            admitted = gain > margin or (cold_count == 0 and gain >= hit_gain)
                            if peak < accepted_peak and admitted:
                                accepted_peak = peak
                                accepted_moves = actual_moves
                            running = one

            if accepted_moves > 0:
                # Undo any incomplete trailing group of tied bottlenecks.
                for i in pl.range(accepted_moves, actual_moves):
                    dst = pl.cast(pl.read(log, [i, 0]), pl.INDEX)
                    expert = pl.cast(pl.read(log, [i, 1]), pl.INDEX)
                    moved = pl.read(log, [i, 2])
                    pl.write(remaining, [0, expert], pl.read(remaining, [0, expert]) + moved)
                    pl.write(foreign_rows, [dst, expert], pl.read(foreign_rows, [dst, expert]) - moved)

                assignments = pl.tile.full([ranks * ranks, owner_width], dtype=pl.INT32, value=0)
                table = pl.tile.full([ranks, slot_table_width], dtype=pl.INT32, value=-1)
                transfers = pl.tile.full([ranks, slot_table_width], dtype=pl.INT32, value=0)
                # Each schedule entry records the donor, cold slot, work flag, and relay source slot.
                schedule = pl.tile.full([ranks * weight_waves, INDEX_WIDTH], dtype=pl.INT32, value=-1)
                for dst in pl.range(ranks):
                    for local in pl.range(experts_per_rank):
                        expert = dst * experts_per_rank + local
                        pl.write(assignments, [dst * ranks + dst, local], pl.read(remaining, [0, expert]))
                # Publish accepted quotas and pin warm groups to their wave-zero physical slots.
                for i in pl.range(accepted_moves):
                    dst = pl.cast(pl.read(log, [i, 0]), pl.INDEX)
                    expert = pl.cast(pl.read(log, [i, 1]), pl.INDEX)
                    owner = expert // experts_per_rank
                    local = expert % experts_per_rank
                    pl.write(assignments, [owner * ranks + dst, local], pl.read(foreign_rows, [dst, expert]))
                    found = zero
                    for slot in pl.range(slots):
                        if found == 0 and pl.read(cache, [dst, slot]) == expert:
                            pl.write(table, [dst, slot], pl.cast(expert, pl.INT32))
                            found = one
                round_count = pl.const(0, pl.INT32)
                # Only the first slots columns are live. A3 requires 32-byte physical tile rows.
                scores = pl.tile.full([ranks, (slots + 7) // 8 * 8], dtype=pl.INT32, value=0)
                for dst in pl.range(ranks):
                    if persist_slots or slots > 1:
                        for slot in pl.range(slots):
                            pl.write(scores, [dst, slot], pl.read(resident_score, [dst, slot]))
                    last_cold = pl.const(-1, pl.INT32)
                    cold_entries = pl.cast(pl.read(cold_per_peer, [0, dst]), pl.INDEX)
                    for wave in pl.range(weight_waves):
                        # Place accepted cold experts in global-ID order.
                        next_cold = pl.const(ranks * experts_per_rank, pl.INT32)
                        for entry in pl.range(cold_entries):
                            borrowed = pl.read(cache, [dst, slots + entry])
                            if last_cold < borrowed and borrowed < next_cold:
                                if pl.read(foreign_rows, [dst, pl.cast(borrowed, pl.INDEX)]) > 0:
                                    next_cold = borrowed
                        has_work = zero
                        chosen = pl.const(-1, pl.INDEX)
                        min_score = pl.const(2147483647, pl.INT32)
                        for slot in pl.range(slots):
                            column = wave * slot_stride + slot
                            heat = pl.read(scores, [dst, slot])
                            if pl.read(table, [dst, column]) >= 0:
                                # Only wave-zero warm hits are pinned before cold placement.
                                has_work = one
                                if persist_slots or slots > 1:
                                    boosted = pl.min(heat + pl.const(64, pl.INT32), pl.const(1024, pl.INT32))
                                    pl.write(scores, [dst, slot], boosted)
                            else:
                                priority = heat
                                if pl.read(cache, [dst, slot]) < 0:
                                    priority = pl.const(-1, pl.INT32)
                                elif (persist_slots or slots > 1) and wave == 0:
                                    decay = (heat + pl.const(15, pl.INT32)) // pl.const(16, pl.INT32)
                                    pl.write(scores, [dst, slot], pl.max(one, heat - decay))
                                # Empty first, then lowest heat. Strict comparison keeps the first tie.
                                if priority < min_score:
                                    chosen = slot
                                    min_score = priority
                        round_index = dst * weight_waves + wave
                        if next_cold < ranks * experts_per_rank and chosen >= 0:
                            column = wave * slot_stride + chosen
                            pl.write(table, [dst, column], next_cold)
                            pl.write(transfers, [dst, column], one)
                            # Recover the exact accepted sender and relay source slot from log[0..accepted_moves-1].
                            sched_sender = pl.read(cold_sender, [0, dst])
                            sched_src_slot = pl.const(-1, pl.INT32)
                            for li in pl.range(accepted_moves):
                                if pl.read(log, [li, 0]) == dst and pl.read(log, [li, 1]) == next_cold and pl.read(log, [li, 3]) >= 0:
                                    sched_sender = pl.read(log, [li, 3])
                                    sched_src_slot = pl.read(log, [li, 4])
                            pl.write(schedule, [round_index, 0], sched_sender)
                            pl.write(schedule, [round_index, 1], pl.cast(chosen, pl.INT32))
                            pl.write(schedule, [round_index, 3], sched_src_slot)
                            pl.write(cache, [dst, chosen], next_cold)
                            pl.write(resident_slot, [dst, chosen], next_cold)
                            if persist_slots or slots > 1:
                                pl.write(scores, [dst, chosen], pl.const(32, pl.INT32))
                            if persist_slots:
                                pl.write(resident_table, [layer_row_base + dst, chosen], next_cold + one)
                            last_cold = next_cold
                            has_work = one
                        pl.write(schedule, [round_index, 2], has_work)
                        if has_work != 0:
                            round_count = pl.max(round_count, pl.cast(wave + 1, pl.INT32))
                    if persist_slots or slots > 1:
                        for slot in pl.range(slots):
                            if pl.read(cache, [dst, slot]) >= 0:
                                heat = pl.read(scores, [dst, slot])
                                pl.write(resident_score, [dst, slot], heat)
                                if persist_slots:
                                    score_base = pl.max(slots, MIN_SCORE_BASE)
                                    pl.write(resident_table, [layer_row_base + dst, score_base + slot], heat)
                cube = pl.tile.reshape(assignments, [ranks, ranks, owner_width])
                allocation = pl.store(cube, [0, 0, 0], allocation)
                slot_experts = pl.store(table, [0, 0], slot_experts)
                slot_transfer = pl.store(transfers, [0, 0], slot_transfer)
                rounds = pl.tile.reshape(schedule, [ranks, weight_waves, INDEX_WIDTH])
                slot_schedule = pl.store(rounds, [0, 0, 0], slot_schedule)
                pl.write(flags, [0, 0], round_count)
        plan_flags = pl.store(flags, [0, 0], plan_flags)
    return slot_ready


@pl.jit.inline(auto_scope=False)
def plan_routes(
    indices: pl.Tensor, active_tokens: pl.Scalar[pl.INT32], hist: pld.DistributedTensor,
    block_ordinals: pl.Tensor, block_prefix: pl.Tensor,
    allocation: pl.Tensor, bases: pl.Tensor, slot_experts: pl.Tensor, edge_rows: pl.Tensor, destinations: pl.Tensor,
    prefix_done: pl.Scalar[pl.TASK_ID], received: pl.Scalar[pl.TASK_ID], rank: pl.Scalar[pl.INDEX],
    ranks: pl.constexpr, capacity: pl.constexpr, experts_per_rank: pl.constexpr, topk: pl.constexpr, slots: pl.constexpr,
    expert_width: pl.constexpr, owner_width: pl.constexpr, slot_table_width: pl.constexpr,
    grouped_cap: pl.constexpr, min_copy_rows: pl.constexpr, home_groups: pl.Tensor,
    materialize_identity: pl.constexpr, max_donor_fanout: pl.constexpr,
    resident_slot: pl.Tensor, resident_score: pl.Tensor, slot_transfer: pl.Tensor,
    weight_waves: pl.constexpr, slot_schedule: pl.Tensor,
    arrival_rows: pl.constexpr, hist_base: pl.Scalar[pl.INDEX], prev_plan_done: pl.Scalar[pl.TASK_ID],
    resident_table: pld.DistributedTensor, layer_row_base: pl.Scalar[pl.INDEX],
    persist_slots: pl.constexpr = False, enable_relay: pl.constexpr = False, max_cold_per_wave: pl.constexpr = 0,
    sparse: pl.constexpr = False,
):
    """Choose the Home-only or borrowed layout and encode source route destinations."""
    plan_flags = pl.create_tensor([1, INDEX_WIDTH], dtype=pl.INT32)
    plan_done = moonep_plan_borrow(
        hist, allocation, slot_experts, plan_flags, received, ranks, experts_per_rank, slots, expert_width,
        owner_width, slot_table_width, grouped_cap, min_copy_rows, max_donor_fanout,
        resident_slot, resident_score, slot_transfer, weight_waves, slot_schedule, capacity * topk, arrival_rows,
        hist_base, prev_plan_done, resident_table, layer_row_base, persist_slots, enable_relay, max_cold_per_wave,
    )
    active_rounds = pl.read(plan_flags, [0, 0])
    layout_tids = pl.array.create(1, pl.TASK_ID)
    edge_tids = pl.array.create(1, pl.TASK_ID)
    location_tids = pl.array.create(1, pl.TASK_ID)
    if active_rounds == 0:
        # The first token block has no earlier local routes. Reuse its zero prefix for earlier ranks.
        identity_prior = block_prefix[0:1, 0:expert_width]
        identity_ready = _identity_plan(
            hist, bases, edge_rows, home_groups, allocation, slot_experts, identity_prior, rank, plan_done, prefix_done,
            ranks, experts_per_rank, expert_width, owner_width, slot_table_width, materialize_identity,
            slot_transfer, slot_schedule, weight_waves,
            experts_per_rank if experts_per_rank % 8 == 0 else (experts_per_rank + 14) // 8 * 8,
            hist_base,
        )
        identity_locations = _route_locations(
            indices, active_tokens, block_ordinals, block_prefix, bases, destinations, identity_prior,
            prefix_done, identity_ready, identity_ready, rank, ranks, capacity, experts_per_rank, topk,
            expert_width, grouped_cap, True, "moonep_identity_locations", sparse,
        )
        layout_tids[0] = identity_ready
        edge_tids[0] = identity_ready
        location_tids[0] = identity_locations
    else:
        borrowed_layout, borrowed_edges, lookup = _borrowed_layout(
            hist, allocation, bases, slot_experts, edge_rows, plan_done, rank, ranks, experts_per_rank,
            slots, expert_width, owner_width, weight_waves,
            _directory_width(ranks, expert_width, slots, weight_waves), hist_base,
        )
        borrowed_locations = _route_locations(
            indices, active_tokens, block_ordinals, block_prefix, bases, destinations, lookup,
            prefix_done, borrowed_layout, borrowed_edges, rank, ranks, capacity, experts_per_rank, topk,
            expert_width, grouped_cap, False, "moonep_route_locations", sparse,
        )
        layout_tids[0] = borrowed_layout
        edge_tids[0] = borrowed_edges
        location_tids[0] = borrowed_locations
    return destinations, layout_tids[0], location_tids[0], edge_tids[0], plan_done, active_rounds


@pl.jit.inline(auto_scope=False)
def _identity_plan(
    hist: pld.DistributedTensor, bases: pl.Tensor, edge_rows: pl.Tensor, home_groups: pl.Tensor,
    allocation: pl.Tensor, slot_experts: pl.Tensor, identity_prior: pl.Tensor,
    rank: pl.Scalar[pl.INDEX], plan_done: pl.Scalar[pl.TASK_ID], prefix_done: pl.Scalar[pl.TASK_ID],
    ranks: pl.constexpr, experts_per_rank: pl.constexpr, expert_width: pl.constexpr, owner_width: pl.constexpr,
    slot_table_width: pl.constexpr, materialize_identity: pl.constexpr,
    slot_transfer: pl.Tensor, slot_schedule: pl.Tensor, weight_waves: pl.constexpr, hist_width: pl.constexpr,
    hist_base: pl.Scalar[pl.INDEX],
):
    with pl.spmd(ranks, name_hint="moonep_identity_plan", deps=[plan_done, prefix_done]) as ready:
        owner = pl.tile.get_block_idx()
        owner_start = owner * experts_per_rank
        if experts_per_rank % 8 == 0:
            hist_start = owner_start
        else:
            # An unaligned shard spans at most one extra 32-byte GM block.
            hist_start = pl.min(owner_start // 8 * 8, expert_width - hist_width)
        first = owner_start - hist_start
        totals = pl.tile.full([1, hist_width], dtype=pl.INT32, value=0)
        for source in pl.range(ranks):
            if experts_per_rank % INDEX_WIDTH == 0:
                if source == rank:
                    identity_prior = pl.store(totals, [0, owner_start], identity_prior)
            owner_counts = pl.load(hist, [hist_base + source, hist_start], [1, hist_width])
            totals = pl.add(totals, owner_counts)
        owner_bases = pl.tile.full([1, expert_width], dtype=pl.INT32, value=-1)
        groups = pl.tile.full([experts_per_rank, INDEX_WIDTH], dtype=pl.INT32, value=0)
        base = pl.const(0, pl.INT32)
        for local_expert in pl.range(experts_per_rank):
            global_expert = owner_start + local_expert
            rows = pl.read(totals, [0, first + local_expert])
            if rows > 0:
                pl.write(owner_bases, [0, global_expert], base)
                pl.write(groups, [local_expert, 0], base)
                pl.write(groups, [local_expert, 1], rows)
                row_tiles = (rows + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE
                base = base + pl.cast(row_tiles * PREFILL_RECV_TILE, pl.INT32)
        bases = pl.store(owner_bases, [owner, 0], bases)
        if owner == rank:
            home_groups = pl.store(groups, [0, 0], home_groups)
            if experts_per_rank % INDEX_WIDTH != 0:
                # One writer owns the prefix row when adjacent owners share a cache line.
                prior = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
                for earlier in pl.range(rank):
                    earlier_counts = pl.load(hist, [hist_base + earlier, 0], [1, expert_width])
                    prior = pl.add(prior, earlier_counts)
                identity_prior = pl.store(prior, [0, 0], identity_prior)

        source_counts = pl.load(hist, [hist_base + owner, 0], [1, expert_width])
        edges = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        for dst in pl.range(ranks):
            outgoing = pl.const(0, pl.INT32)
            for local in pl.range(experts_per_rank):
                outgoing = outgoing + pl.read(source_counts, [0, dst * experts_per_rank + local])
            pl.write(edges, [0, dst], outgoing)
        edge_rows = pl.store(edges, [owner, 0], edge_rows)

        # Standalone planner outputs include the full allocation and unused slots.
        if materialize_identity:
            audit_alloc = pl.tile.full([ranks, owner_width], dtype=pl.INT32, value=0)
            for audit_local in pl.range(experts_per_rank):
                pl.write(audit_alloc, [owner, audit_local], pl.read(totals, [0, first + audit_local]))
            audit_cube = pl.tile.reshape(audit_alloc, [1, ranks, owner_width])
            allocation = pl.store(audit_cube, [owner, 0, 0], allocation)
            empty_slots = pl.tile.full([1, slot_table_width], dtype=pl.INT32, value=-1)
            slot_experts = pl.store(empty_slots, [owner, 0], slot_experts)
            empty_transfers = pl.tile.full([1, slot_table_width], dtype=pl.INT32, value=0)
            slot_transfer = pl.store(empty_transfers, [owner, 0], slot_transfer)
            empty_schedule = pl.tile.full([weight_waves, INDEX_WIDTH], dtype=pl.INT32, value=-1)
            for wave in pl.range(weight_waves):
                pl.write(empty_schedule, [wave, 2], pl.const(0, pl.INT32))
            schedule = pl.tile.reshape(empty_schedule, [1, weight_waves, INDEX_WIDTH])
            slot_schedule = pl.store(schedule, [owner, 0, 0], slot_schedule)
    return ready


@pl.jit.inline(auto_scope=False)
def _borrowed_layout(
    hist: pld.DistributedTensor, allocation: pl.Tensor, bases: pl.Tensor, slot_experts: pl.Tensor,
    edge_rows: pl.Tensor, plan_done: pl.Scalar[pl.TASK_ID], rank: pl.Scalar[pl.INDEX],
    ranks: pl.constexpr, experts_per_rank: pl.constexpr, slots: pl.constexpr,
    expert_width: pl.constexpr, owner_width: pl.constexpr, weight_waves: pl.constexpr, directory_width: pl.constexpr,
    hist_base: pl.Scalar[pl.INDEX],
):
    """Pack groups in bank order and intersect source excess with destination demand."""
    owner_allocation = pl.reshape(allocation, [ranks * ranks, owner_width])
    with pl.spmd(ranks, name_hint="moonep_group_layout", deps=[plan_done]) as layout_done:
        dst = pl.tile.get_block_idx()
        assigned = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
        slot_stride = (slots + INDEX_WIDTH - 1) // INDEX_WIDTH * INDEX_WIDTH
        foreign = pl.load(slot_experts, [dst, 0], [1, weight_waves * ((slots + INDEX_WIDTH - 1) // INDEX_WIDTH * INDEX_WIDTH)])
        starts = pl.tile.full([1, expert_width], dtype=pl.INT32, value=-1)
        end = pl.const(0, pl.INT32)
        for group in pl.range(experts_per_rank + slots * weight_waves):
            expert = pl.cast(dst * experts_per_rank + group, pl.INT32)
            if group >= experts_per_rank:
                position = group - experts_per_rank
                expert = pl.read(foreign, [0, position // slots * slot_stride + position % slots])
            if expert >= 0:
                owner = pl.cast(expert // experts_per_rank, pl.INDEX)
                local = pl.cast(expert % experts_per_rank, pl.INDEX)
                rows = pl.read(assigned, [owner * ranks + dst, local])
                if rows > 0:
                    pl.write(starts, [0, pl.cast(expert, pl.INDEX)], end)
                    tiles = (rows + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE
                    end = end + pl.cast(tiles * PREFILL_RECV_TILE, pl.INT32)
        bases = pl.store(starts, [dst, 0], bases)

    # Per expert, store the segment count (-1 for home only), source prefix, retained rows and first segment.
    # Per segment, store its destination, exclusive excess end and row offset relative to the excess ordinal.
    lookup = pl.create_tensor([7, directory_width], dtype=pl.INT32)
    with pl.spmd(ranks, name_hint="moonep_route_edges", deps=[plan_done]) as edges_done:
        src = pl.tile.get_block_idx()
        quotas = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
        counts = pl.load(hist, [hist_base, 0], [ranks, expert_width])
        # The local source writes every consumed header and segment in one persistent UB tile.
        directory = pl.tile.create([7, directory_width], dtype=pl.INT32)
        totals = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for peer in pl.range(ranks):
            if src == rank and peer == src:
                for expert in pl.range(ranks * experts_per_rank):
                    pl.write(directory, [1, expert], pl.read(totals, [0, expert]))
            peer_counts = pl.tile.slice(counts, [1, expert_width], [peer, 0])
            totals = pl.add(totals, peer_counts)
        edges = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
        cursor = pl.const(0, pl.INDEX)
        for e in pl.range(ranks * experts_per_rank):
            owner_rank = e // experts_per_rank
            local_e = e % experts_per_rank
            src_count = pl.read(counts, [src, e])
            home = pl.read(quotas, [owner_rank * ranks + owner_rank, local_e])
            if home == pl.read(totals, [0, e]):
                old_home = pl.read(edges, [0, owner_rank])
                pl.write(edges, [0, owner_rank], old_home + src_count)
                if src == rank:
                    pl.write(directory, [0, e], pl.const(-1, pl.INT32))
            else:
                src_quota = pl.read(quotas, [owner_rank * ranks + src, local_e])
                keep = pl.min(src_count, src_quota)
                old_local = pl.read(edges, [0, src])
                pl.write(edges, [0, src], old_local + keep)
                supply_start = pl.const(0, pl.INT32)
                for previous in pl.range(src):
                    supplied = pl.read(counts, [previous, e])
                    assigned_prior = pl.read(quotas, [owner_rank * ranks + previous, local_e])
                    supply_start = supply_start + pl.max(supplied - assigned_prior, pl.const(0, pl.INT32))
                supply_end = supply_start + src_count - keep
                if src == rank:
                    pl.write(directory, [1, e], supply_start)
                    pl.write(directory, [2, e], keep)
                    pl.write(directory, [3, e], pl.cast(cursor, pl.INT32))
                first = cursor
                demand_start = pl.const(0, pl.INT32)
                for receiver in pl.range(ranks):
                    quota = pl.read(quotas, [owner_rank * ranks + receiver, local_e])
                    retained = pl.min(quota, pl.read(counts, [receiver, e]))
                    demand_end = demand_start + quota - retained
                    overlap = pl.min(supply_end, demand_end) - pl.max(supply_start, demand_start)
                    if overlap > 0:
                        old_remote = pl.read(edges, [0, receiver])
                        pl.write(edges, [0, receiver], old_remote + overlap)
                        if src == rank:
                            pl.write(directory, [4, cursor], pl.cast(receiver, pl.INT32))
                            pl.write(directory, [5, cursor], demand_end)
                            pl.write(directory, [6, cursor], retained - demand_start)
                            cursor = cursor + 1
                    demand_start = demand_end
                if src == rank:
                    pl.write(directory, [0, e], pl.cast(cursor - first, pl.INT32))
        edge_rows = pl.store(edges, [src, 0], edge_rows)
        if src == rank:
            lookup = pl.store(directory, [0, 0], lookup)
    return layout_done, edges_done, lookup


@pl.jit.inline(auto_scope=False)
@specialize_route_guards
def _route_locations(
    indices: pl.Tensor, active_tokens: pl.Scalar[pl.INT32],
    block_ordinals: pl.Tensor, block_prefix: pl.Tensor, bases: pl.Tensor, destinations: pl.Tensor, lookup: pl.Tensor,
    prefix_done: pl.Scalar[pl.TASK_ID], layout_done: pl.Scalar[pl.TASK_ID], lookup_done: pl.Scalar[pl.TASK_ID],
    rank: pl.Scalar[pl.INDEX], ranks: pl.constexpr, capacity: pl.constexpr, experts_per_rank: pl.constexpr,
    topk: pl.constexpr, expert_width: pl.constexpr, grouped_cap: pl.constexpr, identity: pl.constexpr,
    name_hint: pl.constexpr,
    sparse: pl.constexpr = False,
):
    blocks = (capacity + TOKEN_TILE - 1) // TOKEN_TILE
    with pl.spmd(blocks, name_hint=name_hint, deps=[prefix_done, layout_done, lookup_done]) as locations_done:
        loc_block = pl.tile.get_block_idx()
        loc_start = loc_block * TOKEN_TILE
        loc_valid = pl.min(TOKEN_TILE, capacity - loc_start)
        loc_live = pl.max(0, pl.min(pl.cast(active_tokens, pl.INDEX) - loc_start, loc_valid))
        loc_locations = pl.tile.full([TOKEN_TILE, INDEX_WIDTH], dtype=pl.INT32, value=-1)
        if loc_live > 0:
            loc_ids = pl.load(indices, [loc_start, 0], [TOKEN_TILE, INDEX_WIDTH], valid_shape=[loc_live, topk])
            loc_ordinals = pl.load(block_ordinals, [loc_block, 0], [1, TOKEN_TILE * topk])
            loc_bases_all = pl.load(bases, [0, 0], [ranks, expert_width])
            if identity:
                loc_prior = pl.load(lookup, [0, 0], [1, expert_width])
                if loc_block > 0:
                    local_prefix = pl.load(block_prefix, [loc_block, 0], [1, expert_width])
                    loc_prior = pl.add(loc_prior, local_prefix)
                for route in pl.range(loc_live * topk):
                    if not sparse or pl.read(loc_ids, [route // topk, route % topk]) >= 0:
                        expert = pl.cast(pl.read(loc_ids, [route // topk, route % topk]), pl.INDEX)
                        owner = expert // experts_per_rank
                        ordinal = pl.read(loc_ordinals, [0, route]) + pl.read(loc_prior, [0, expert])
                        row = pl.read(loc_bases_all, [owner, expert]) + ordinal
                        address = pl.cast(owner * grouped_cap + row, pl.INT32)
                        pl.write(loc_locations, [route // topk, route % topk], address)
            else:
                loc_prior = pl.load(block_prefix, [loc_block, 0], [1, expert_width])
                directory = pl.load(lookup, [0, 0], [7, lookup.shape[1]])
                for loc_route in pl.range(loc_live * topk):
                    if not sparse or pl.read(loc_ids, [loc_route // topk, loc_route % topk]) >= 0:
                        e = pl.cast(pl.read(loc_ids, [loc_route // topk, loc_route % topk]), pl.INDEX)
                        local_ord = pl.read(loc_ordinals, [0, loc_route]) + pl.read(loc_prior, [0, e])
                        count = pl.read(directory, [0, e])
                        prior = pl.read(directory, [1, e])
                        dst = e // experts_per_rank
                        offset = prior + local_ord
                        if count >= 0:
                            keep = pl.read(directory, [2, e])
                            if local_ord < keep:
                                dst = rank
                                offset = local_ord
                            else:
                                rem_ord = prior + local_ord - keep
                                first = pl.cast(pl.read(directory, [3, e]), pl.INDEX)
                                lower = pl.const(0, pl.INT32)
                                for segment in pl.range(pl.cast(count, pl.INDEX)):
                                    i = first + segment
                                    upper = pl.read(directory, [5, i])
                                    if lower <= rem_ord and rem_ord < upper:
                                        dst = pl.cast(pl.read(directory, [4, i]), pl.INDEX)
                                        offset = rem_ord + pl.read(directory, [6, i])
                                    lower = upper
                        row_at_dst = pl.read(loc_bases_all, [dst, e]) + offset
                        encoded = pl.cast(dst * grouped_cap + row_at_dst, pl.INT32)
                        pl.write(loc_locations, [loc_route // topk, loc_route % topk], encoded)
        loc_valid_locations = pl.set_validshape(loc_locations, loc_valid, INDEX_WIDTH)
        destinations = pl.store(loc_valid_locations, [loc_start, 0], destinations)
    return locations_done


def _make_test(ranks, capacity, experts_per_rank, topk, slots, min_copy_rows, max_donor_fanout=2, arrival_rows=0):
    expert_width = (ranks * experts_per_rank + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    owner_width = (experts_per_rank + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    slot_width = (slots + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    table_width = max_foreign_waves(ranks, experts_per_rank, slots) * slot_width
    grouped_cap = grouped_capacity(ranks, capacity, experts_per_rank, topk, min_copy_rows)

    @pl.jit
    def l2_route_plan(
        indices: pl.Tensor[[capacity, topk], pl.INT32], counts: pl.Tensor[[ranks], pl.INT32],
        hist: pld.DistributedTensor[[2 * ranks, expert_width], pl.INT32],
        signals: pld.DistributedTensor[[2 * ranks, SIGNAL_WIDTH], pl.INT32],
        allocation: pl.Out[pl.Tensor[[ranks, ranks, owner_width], pl.INT32]],
        bases: pl.Out[pl.Tensor[[ranks, expert_width], pl.INT32]],
        slot_experts: pl.Out[pl.Tensor[[ranks, table_width], pl.INT32]],
        edge_rows: pl.Out[pl.Tensor[[ranks, INDEX_WIDTH], pl.INT32]],
        destinations: pl.Out[pl.Tensor[[capacity, INDEX_WIDTH], pl.INT32]],
        rank: pl.Scalar[pl.INDEX],
    ):
        epoch = pl.const(1, pl.INT32)
        hist_base = pl.cast(epoch, pl.INDEX) % 2 * ranks
        ready = pl.system.task_dummy(deps=[])
        active = pl.read(counts, [rank])
        ordinals, prefix, prefix_done, received = exchange_route_histogram(
            indices, active, hist, signals, rank, epoch, ranks, capacity, expert_width, topk, hist_base, ready,
        )
        home_groups = pl.create_tensor([experts_per_rank, INDEX_WIDTH], dtype=pl.INT32)
        resident_slot, resident_score, initialized = create_resident_slots(ranks, slots)
        slot_transfer = pl.create_tensor([ranks, table_width], dtype=pl.INT32)
        slot_schedule = pl.create_tensor([ranks, 1, INDEX_WIDTH], dtype=pl.INT32)
        destinations, _layout, _located, _edges, _slots, _borrow = plan_routes(
            indices, active, hist, ordinals, prefix, allocation, bases, slot_experts, edge_rows, destinations,
            prefix_done, received, rank, ranks, capacity, experts_per_rank, topk, slots,
            expert_width, owner_width, table_width, grouped_cap, min_copy_rows, home_groups, True, max_donor_fanout,
            resident_slot, resident_score, slot_transfer, 1, slot_schedule, arrival_rows, hist_base, initialized,
            signals, pl.const(0, pl.INDEX), False, False,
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
        hist_buffer = pld.alloc_window_buffer([2 * ranks, expert_width], dtype=pl.INT32)
        signals_buffer = pld.alloc_window_buffer([2 * ranks, SIGNAL_WIDTH], dtype=pl.INT32)
        for rank in pl.range(pld.world_size()):
            hist = pld.window(hist_buffer, [2 * ranks, expert_width], dtype=pl.INT32)
            signals = pld.window(signals_buffer, [2 * ranks, SIGNAL_WIDTH], dtype=pl.INT32)
            l2_route_plan(
                indices[rank], counts, hist, signals, allocation[rank], bases[rank], slot_experts[rank],
                edge_rows[rank], destinations[rank], rank, device=rank,
            )
        return destinations

    return l3_route_plan


def _allocate(hist, experts_per_rank, slots, min_copy_rows, max_donor_fanout=2, grouped_cap=None,
              resident_slot=None, weight_waves=1, route_capacity=None, arrival_rows=0, max_cold_per_wave=0,
              persist_slots=False):
    """Plan a bounded set of weight copies and retain the last improved global peak."""
    import torch

    ranks = hist.shape[0]
    counts = hist[:, :ranks * experts_per_rank].tolist()
    totals = [sum(column) for column in zip(*counts)]
    owned = [totals[r * experts_per_rank:(r + 1) * experts_per_rank] for r in range(ranks)]
    loads = list(map(sum, owned))
    peak = max(loads)
    margin = max(256, min_copy_rows // 2) if min_copy_rows else 0
    arrival = arrival_rows or min(1024, 2 * min_copy_rows)
    threshold = max(1, min_copy_rows)
    alignment = PREFILL_RECV_TILE

    def padded(rows):
        return (rows + alignment - 1) // alignment * alignment

    allocation = torch.zeros((ranks, ranks, experts_per_rank), dtype=torch.int32)
    for rank in range(ranks):
        allocation[rank, rank] = torch.tensor(owned[rank], dtype=torch.int32)
    cache = [[-1] * slots for _ in range(ranks)] if resident_slot is None else resident_slot.tolist()
    hit_gain = min(128, min_copy_rows)
    hit_min = max(1, hit_gain)
    spread = peak - min(loads)
    cold_ok = max(totals) >= threshold and spread >= 2 * min_copy_rows + margin
    hit_ok = spread >= hit_gain and any(e >= 0 and totals[e] >= hit_min for row in cache for e in row)
    disabled = min_copy_rows >= 99999 or (route_capacity is not None and min_copy_rows > route_capacity)
    if disabled or not peak or not (cold_ok or hit_ok):
        return allocation

    if grouped_cap is None:
        grouped_cap = sum(map(padded, totals)) + alignment * ranks * experts_per_rank
    footprint = [sum(map(padded, row)) for row in owned]
    finish = loads.copy()
    fanout = [0] * ranks
    sending = set()
    cold_experts = [[] for _ in range(ranks)]
    cold_sender = [-1] * ranks
    foreign = [{} for _ in range(ranks)]
    moves = []
    accepted = 0
    best_peak = peak

    def pick_expert(available, numerator, denominator, space, cutoff):
        """Compare the nearest aligned split with each admissible whole expert."""
        target = numerator // denominator
        largest = max(range(experts_per_rank), key=available.__getitem__)
        high = min(space, available[largest]) // alignment * alignment
        low = padded(cutoff)
        candidates = []
        if high >= low:
            rounded = (target + alignment // 2) // alignment * alignment
            rows = max(low, min(high, rounded))
            candidates.append((abs(numerator - denominator * rows), 1, largest, rows))
        for expert, rows in enumerate(available):
            if cutoff <= rows <= min(target + 128, space):
                candidates.append((abs(numerator - denominator * rows), 0, expert, rows))
        if candidates:
            _, _, expert, rows = min(candidates)
            return expert, rows
        return None

    for _ in range(ranks):
        current = max(finish)
        donors = [d for d in range(ranks) if finish[d] == current and not foreign[d] and max(owned[d]) >= hit_min]
        if not donors:
            break
        donor = donors[0]
        hot = max(range(experts_per_rank), key=owned[donor].__getitem__)
        owner_base = donor * experts_per_rank
        reusable = []
        group_limit = slots + weight_waves - 1
        for dst in range(ranks):
            hits = []
            for expert in cache[dst] + cold_experts[dst]:
                if expert < 0 or expert // experts_per_rank != donor:
                    continue
                local = expert - owner_base
                free_group = len(foreign[dst]) < group_limit or expert in foreign[dst]
                if owned[donor][local] >= hit_min and free_group:
                    hits.append(local)
            reusable.append(hits)
        receivers = []
        resident_choices = []
        for _leg in range(2):
            new_count = sum(not hit for _, _, hit in receivers)
            ordinal = fanout[donor] + new_count + 1
            choices = []
            for dst in range(ranks):
                if dst == donor or dst in sending:
                    continue
                if any(picked == dst for _, picked, _ in receivers):
                    continue
                start = finish[dst]
                hits = reusable[dst]
                if hits:
                    affinity = max(counts[dst][owner_base + local] for local in hits)
                    if _leg == 0 and start < current:
                        for slot, local in enumerate(hits):
                            available = [0] * experts_per_rank
                            available[local] = owned[donor][local]
                            chosen = pick_expert(available, current - start, 2, grouped_cap - footprint[dst], hit_min)
                            if chosen is not None:
                                _, moved = chosen
                                cost = max(current - moved, start + moved)
                                if cost < current:
                                    local_affinity = counts[dst][owner_base + local]
                                    resident_choices.append((cost, -local_affinity, dst, slot, local, moved, start))
                else:
                    if not cold_ok or ordinal > max_donor_fanout or cold_sender[dst] not in (-1, donor):
                        continue
                    if max_cold_per_wave > 0 and sum(fanout) + new_count >= max_cold_per_wave:
                        continue
                    if len(cold_experts[dst]) >= weight_waves or len(foreign[dst]) >= group_limit:
                        continue
                    cold_start = arrival * ordinal
                    if persist_slots and min_copy_rows > 0 and min(cache[dst]) >= 0:
                        cold_start += max(128, min_copy_rows // 2)
                    start = max(start, cold_start)
                    affinity = counts[dst][owner_base + hot]
                if start < current:
                    choices.append((start, not hits, -affinity, dst))
            if not choices:
                break
            start, cold, _, dst = min(choices)
            receivers.append((start, dst, not cold))

        proposal = []
        proposal_peak = current
        for size in range(1, len(receivers) + 1):
            work = owned[donor].copy()
            left = current
            candidate = []
            receiver_peak = 0
            for leg, (start, dst, hit) in enumerate(receivers[:size]):
                numerator, denominator = left - start, 2
                if size == 2 and leg == 0:
                    numerator, denominator = left + receivers[1][0] - 2 * start, 3
                available = [rows if e in reusable[dst] else 0 for e, rows in enumerate(work)] if hit else work
                chosen = pick_expert(available, numerator, denominator, grouped_cap - footprint[dst],
                                     hit_min if hit else threshold)
                if chosen is None:
                    break
                expert, rows = chosen
                work[expert] -= rows
                left -= rows
                receiver_peak = max(receiver_peak, start + rows)
                candidate.append((dst, expert, rows, start))
            cost = max(left, receiver_peak)
            if len(candidate) == size and cost < proposal_peak:
                proposal_peak = cost
                proposal = candidate
        if resident_choices:
            cost, _, dst, _, expert, moved, start = min(resident_choices)
            if cost <= proposal_peak:
                proposal = [(dst, expert, moved, start)]
        if not proposal:
            break
        for dst, expert, rows, start in proposal:
            sending.add(donor)
            global_expert = owner_base + expert
            old = foreign[dst].get(global_expert, 0)
            if old == 0 and global_expert not in cache[dst]:
                cold_experts[dst].append(global_expert)
                cold_sender[dst] = donor
                fanout[donor] += 1
            foreign[dst][global_expert] = old + rows
            footprint[dst] += padded(old + rows) - padded(old)
            owned[donor][expert] -= rows
            loads[donor] -= rows
            loads[dst] += rows
            finish[donor] = loads[donor]
            finish[dst] = start + rows
            moves.append((donor, dst, expert, rows))
        after = max(finish)
        gain = peak - after
        if after < best_peak and (gain > margin or (not any(fanout) and gain >= hit_gain)):
            accepted = len(moves)
            best_peak = after

    for donor, dst, expert, rows in moves[:accepted]:
        allocation[donor, donor, expert] -= rows
        allocation[donor, dst, expert] += rows
    return allocation


def _slot_plan(allocation, resident_slot, table_width, weight_waves=1, resident_score=None, persist_slots=False):
    """Place resident experts first and replay writes to each physical slot in round order."""
    import torch

    ranks, _, experts_per_rank = allocation.shape
    slots = resident_slot.shape[1]
    stride = (slots + INDEX_WIDTH - 1) // INDEX_WIDTH * INDEX_WIDTH
    table = torch.full((ranks, table_width), -1, dtype=torch.int32)
    transfers = torch.zeros_like(table)
    scores = resident_score.clone() if resident_score is not None else torch.zeros_like(resident_slot)
    schedule = torch.full((ranks, weight_waves, INDEX_WIDTH), -1, dtype=torch.int32)
    schedule[:, :, 2] = 0
    for dst in range(ranks):
        cached = resident_slot[dst].tolist()
        cold = []
        for owner in range(ranks):
            if owner == dst:
                continue
            for local, rows in enumerate(allocation[owner, dst].tolist()):
                if rows:
                    expert = owner * experts_per_rank + local
                    if expert in cached:
                        table[dst, cached.index(expert)] = expert
                    else:
                        cold.append(expert)
        next_cold = 0
        for wave in range(weight_waves):
            free = [slot for slot in range(slots) if table[dst, wave * stride + slot] < 0]
            if next_cold < len(cold) and free:
                slot = min(free, key=lambda s: -1 if cached[s] < 0 else int(scores[dst, s]))
                col = wave * stride + slot
                table[dst, col] = cold[next_cold]
                transfers[dst, col] = 1
                schedule[dst, wave, 0] = cold[next_cold] // experts_per_rank
                schedule[dst, wave, 1] = slot
                next_cold += 1
            for slot in range(slots):
                col = wave * stride + slot
                expert = int(table[dst, col])
                if persist_slots or slots > 1:
                    heat = int(scores[dst, slot])
                    if transfers[dst, col]:
                        scores[dst, slot] = 32
                    elif wave == 0 and expert >= 0:
                        scores[dst, slot] = min(heat + 64, 1024)
                    elif wave == 0 and cached[slot] >= 0:
                        scores[dst, slot] = max(1, heat - (heat + 15) // 16)
                if expert >= 0:
                    schedule[dst, wave, 2] = 1
                    cached[slot] = expert
                    resident_slot[dst, slot] = expert
        if next_cold != len(cold):
            raise ValueError("cold experts exceed the available weight waves")
    if resident_score is not None and schedule[:, :, 2].any():
        resident_score.copy_(scores)
    return table, transfers, schedule


def _golden(tensors, experts_per_rank, slots, min_copy_rows, case, max_donor_fanout=2,
            resident_slot=None, weight_waves=1, arrival_rows=0, resident_score=None, persist_slots=False,
            max_cold_per_wave=0):
    """Reserve local rows and fill each remaining interval in source order."""
    import torch

    indices = tensors["indices"]
    counts = tensors["counts"].tolist()
    ranks, capacity, topk = indices.shape
    experts = ranks * experts_per_rank
    grouped_cap = grouped_capacity(ranks, capacity, experts_per_rank, topk, min_copy_rows)
    routes = [[[] for _ in range(ranks)] for _ in range(experts)]
    for src, active in enumerate(counts):
        for token, choices in enumerate(indices[src, :active].tolist()):
            for k, expert in enumerate(choices):
                if expert >= 0:
                    routes[expert][src].append(token * INDEX_WIDTH + k)
    hist = torch.tensor([[len(group[src]) for group in routes] for src in range(ranks)], dtype=torch.int32)
    if resident_slot is None:
        resident_slot = torch.full((ranks, slots), -1, dtype=torch.int32)
    allocation = _allocate(hist, experts_per_rank, slots, min_copy_rows, max_donor_fanout, grouped_cap,
                           resident_slot, weight_waves, capacity * topk, arrival_rows, max_cold_per_wave, persist_slots)
    tensors["allocation"].zero_()
    tensors["allocation"][:, :, :, :experts_per_rank] = allocation

    bases = tensors["bases"][0]
    table, transfers, schedule = _slot_plan(
        allocation, resident_slot, tensors["slot_experts"].shape[-1], weight_waves, resident_score, persist_slots,
    )
    tensors["slot_experts"][0].copy_(table)
    if "slot_transfer" in tensors:
        tensors["slot_transfer"].copy_(transfers)
    if "slot_schedule" in tensors:
        tensors["slot_schedule"].copy_(schedule)
    bases.fill_(-1)
    for dst in range(ranks):
        base = 0
        home = range(dst * experts_per_rank, (dst + 1) * experts_per_rank)
        for expert in [*home, *table[dst, table[dst] >= 0].tolist()]:
            owner, local = divmod(expert, experts_per_rank)
            rows = int(allocation[owner, dst, local])
            if rows:
                if base % PREFILL_RECV_TILE or base + rows > grouped_cap:
                    raise ValueError("unaligned or out-of-bounds group")
                bases[dst, expert] = base
                base += (rows + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE * PREFILL_RECV_TILE

    if case == "multi-donor" and min_copy_rows == 0:
        senders = table[table >= 0] // experts_per_rank
        if len(senders.unique()) < 2:
            raise ValueError("multi-donor fixture requires two donating ranks")

    locations = [[-1] * (capacity * INDEX_WIDTH) for _ in range(ranks)]
    edges = [[0] * INDEX_WIDTH for _ in range(ranks)]
    starts = bases.tolist()
    for expert, sources in enumerate(routes):
        owner, local = divmod(expert, experts_per_rank)
        quota = allocation[owner, :, local].tolist()
        if quota[owner] == sum(map(len, sources)):
            row = owner * grouped_cap + starts[owner][expert]
            for src, positions in enumerate(sources):
                edges[src][owner] += len(positions)
                for position in positions:
                    locations[src][position] = row
                    row += 1
        else:
            excess = []
            kept = [min(len(positions), quota[src]) for src, positions in enumerate(sources)]
            for src, positions in enumerate(sources):
                base = src * grouped_cap + starts[src][expert]
                edges[src][src] += kept[src]
                for row, position in enumerate(positions[:kept[src]]):
                    locations[src][position] = base + row
                excess.extend((src, position) for position in positions[kept[src]:])
            cursor = 0
            for dst, assigned in enumerate(quota):
                base = dst * grouped_cap + starts[dst][expert] + kept[dst]
                demand = assigned - kept[dst]
                for row, (src, position) in enumerate(excess[cursor:cursor + demand]):
                    locations[src][position] = base + row
                    edges[src][dst] += 1
                cursor += demand
            if cursor != len(excess):
                raise ValueError("expert demand does not exhaust excess routes")
    tensors["destinations"].copy_(torch.tensor(locations, dtype=torch.int32).reshape(ranks, capacity, INDEX_WIDTH))
    tensors["edge_rows"][0].copy_(torch.tensor(edges, dtype=torch.int32))
    for name in ("bases", "slot_experts", "edge_rows"):
        tensors[name][1:].copy_(tensors[name][0])


def _specs(ranks, capacity, experts_per_rank, topk, slots, case):
    import torch
    from golden import TensorSpec

    experts = ranks * experts_per_rank
    counts = torch.tensor([max(0, capacity - r) for r in range(ranks)], dtype=torch.int32)
    ids = torch.full((ranks, capacity, topk), -1, dtype=torch.int32)
    rng = torch.Generator().manual_seed(2412)
    for src, n in enumerate(counts.tolist()):
        for token in range(n):
            if case == "uniform":
                selected = torch.randperm(experts, generator=rng)[:topk]
            elif case == "balanced":
                selected = ((token + src * capacity) * topk + torch.arange(topk)) % experts
            elif case == "multi-donor":
                donor = torch.arange(topk) % 2
                local = (token + torch.arange(topk) // 2) % experts_per_rank
                selected = donor * experts_per_rank + local
            else:
                size = max(topk, experts_per_rank) if token % 5 < 3 else experts
                selected = torch.randperm(size, generator=rng)[:topk]
            ids[src, token] = selected

    expert_width = (experts + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    owner_width = (experts_per_rank + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    slot_width = (slots + EXPERT_TILE - 1) // EXPERT_TILE * EXPERT_TILE
    table_width = max_foreign_waves(ranks, experts_per_rank, slots) * slot_width
    return [
        TensorSpec("indices", list(ids.shape), torch.int32, init_value=ids),
        TensorSpec("counts", [ranks], torch.int32, init_value=counts),
        TensorSpec("allocation", [ranks, ranks, ranks, owner_width], torch.int32),
        TensorSpec("bases", [ranks, ranks, expert_width], torch.int32),
        TensorSpec("slot_experts", [ranks, ranks, table_width], torch.int32),
        TensorSpec("edge_rows", [ranks, ranks, INDEX_WIDTH], torch.int32),
        TensorSpec("destinations", [ranks, capacity, INDEX_WIDTH], torch.int32),
    ]


if __name__ == "__main__":
    import argparse
    import os
    from functools import partial

    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("--ep", type=int, choices=(2, 4, 8, 16))
    parser.add_argument("-d", "--device")
    parser.add_argument("--case", choices=("uniform", "balanced", "skewed", "multi-donor"))
    parser.add_argument("--min-copy-rows", type=int)
    parser.add_argument(
        "--moonep-arrival-rows", "--arrival-rows", dest="arrival_rows", type=int,
        default=os.environ.get("PYPTO_DSPARK_MOONEP_ARRIVAL_ROWS", "0"),
        help="cold W13 arrival in rows (0 uses min(1024, 2 * min_copy_rows))",
    )
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    sizes = (args.ep,) if args.ep else (2, 4) if args.sim and not args.device else (2,)
    if args.min_copy_rows is not None and args.min_copy_rows < 0:
        parser.error("--min-copy-rows must be nonnegative")
    if args.arrival_rows < 0:
        parser.error("--moonep-arrival-rows must be nonnegative")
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
            fanout = 1 if case == "multi-donor" else 2
            print(f"EP{ep} {case} min_copy_rows={cutoff}", flush=True)
            result = run(
                fn=_make_test(ep, capacity, per_rank, topk, slots, cutoff, fanout, args.arrival_rows),
                specs=_specs(ep, capacity, per_rank, topk, slots, case),
                golden_fn=partial(_golden, experts_per_rank=per_rank, slots=slots, min_copy_rows=cutoff,
                                  case=case, max_donor_fanout=fanout, arrival_rows=args.arrival_rows),
                atol=0, rtol=0, compile_only=args.compile_only,
                config=dict(backend_type=args.platform, execution_mode=args.sim,
                            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)),
            )
            if not result.passed:
                raise SystemExit(result.error or 1)
