#include "chunk_memory.hpp"

#include "chunk_borders.hpp"

#include <algorithm>

void VoxelState::add_scan_chunk(std::unique_ptr<LODHashSet> p_scanned_chunk, const ScanDelta &p_delta) {
    p_scanned_chunk->max_lod = dirty_chunk.max_lod;
    if (verify) {
        _verify_delta(*p_scanned_chunk, p_delta);
    }
    scanned_chunk = std::move(p_scanned_chunk);

    // The loaded set doesn't change here, so the other dirty chunks keep their anchors. With nothing loaded
    // (the first scan: the whole scan enters) there is no anchor to look for.
    const bool any_loaded = !loaded_chunk.is_empty();
    dirty_chunk.reserve(dirty_chunk.size() + p_delta.entered.size());
    for (const ChunkId &id : p_delta.left) {
        if (dirty_chunk.erase(id)) {
            _unanchor(id);
        } else {
            leaving.insert(id);
        }
    }
    for (const ChunkId &id : p_delta.entered) {
        if (loaded_chunk.has(id)) {
            leaving.erase(id);
            if (fade_ms > 0) {
                fade_check.insert(id); // back in the scan: drawn whole again
            }
        } else {
            // Must be generated.
            dirty_chunk.insert(id);
            if (any_loaded) {
                _anchor(id);
            }
        }
    }
}

void VoxelState::add_new_loaded(ChunkOutput &new_output) {
    const ChunkId id = new_output.chunk_id;
    // A re-meshed chunk (an edit) can land after its destruction was marked: drop the pending copy, so
    // it can't be freed twice or leak its new quads. The next update_destroy re-adds it if it is still
    // leaving. (Also covered by "only scanned chunks are re-meshed".)
    if (to_destroy_chunk.has(id)) {
        to_destroy_chunk.erase(id);
    }
    bool redrawn = false;
    if (ChunkOutput *gone = dying.getptr(id)) {
        // Meshed again while it faded out (the camera turned back): the new copy replaces it (two copies in the pages
        // would confuse compaction) and is drawn at once, the same chunk. Pending, it left a hole until the next tick,
        // then faded in over nothing.
        gone->free();
        dying.erase(id);
        fades.erase(id);
        redrawn = true;
    }
    ChunkOutput *old = loaded_chunk.getptr(id);
    if (old) {
        // Loaded again: the sets don't change, but its new rows hide nothing yet (with the fade on, they are pending) and
        // have no borders.
        old->free();
        *old = new_output;
        if (stalled.has(id) || fade_ms > 0 || lod_blend) {
            coverage_changed.insert(id);
        }
        return;
    }

    if (fade_ms > 0) {
        // Not drawn yet (the emit pass wrote it pending): it fades in from the next tick, with what it replaces.
        if (!redrawn) {
            fades[id] = ChunkFade{ 0, 0, PageFormat::FADE_PENDING };
            fade_pending.push_back(id);
        }
        coverage_changed.insert(id); // its header: pending, or drawn (a dying copy's)
    } else if (lod_blend) {
        coverage_changed.insert(id); // its borders, and its neighbours'
    }

    if (dirty_chunk.erase(id)) {
        _unanchor(id);
    }
    loaded_chunk.insert(id, new_output);

    if (!scanned_chunk->has(id)) {
        // A batch that was in flight when the chunk left the scan.
        leaving.insert(id);
        // The scan is an octree cut, so only a chunk outside it can have dirty descendants.
        if (ChunkMath::get_lod(id) > 0 && !dirty_chunk.is_empty()) {
            _rescan_below(id);
        }
    }
}

void VoxelState::update_destroy() {
    to_destroy_chunk.clear();
    stats.leaving_max = std::max(stats.leaving_max, int64_t(leaving.size()));
    for (const ChunkId &id : leaving) {
        // Split: a dirty descendant still needs it.
        if (stalled.has(id)) {
            continue;
        }
        // Merge: an ancestor replacing it is still being generated.
        ChunkId parent_id = id;
        if (dirty_chunk.find_ancestor(parent_id) >= 0) {
            continue;
        }
        const ChunkOutput *output = loaded_chunk.getptr(id);
        if (output) {
            to_destroy_chunk.insert(id, *output);
        }
    }
}

void VoxelState::compute_destroy_full(ChunkHashMap &r_to_destroy, StallMap *r_stalled) const {
    // A loaded chunk stays while one of its descendants is still being generated (split).
    StallMap local_stalled;
    StallMap &stall_chunk = r_stalled ? *r_stalled : local_stalled;
    stall_chunk.clear();
    for (const ChunkId &scan_pos : dirty_chunk) {
        ChunkId parent_id = scan_pos;
        if (loaded_chunk.find_ancestor(parent_id) >= 0) {
            stall_chunk[parent_id].add(ChunkMath::subcube_bits(parent_id, scan_pos), 1);
        }
    }

    r_to_destroy.clear();

    // Anything loaded but not stalled can be safely destroyed.
    for (ChunkHashMap::ConstIterator it = loaded_chunk.begin(); it != loaded_chunk.end(); ++it) {
        if (scanned_chunk->has(it->first)) {
            continue;
        }

        if (stall_chunk.has(it->first)) {
            continue;
        }

        // ... and stays while an ancestor replacing it is still being generated (merge).
        ChunkId parent_id = it->first;
        if (dirty_chunk.find_ancestor(parent_id) >= 0) {
            continue;
        }

        r_to_destroy.insert(it->first, it->second);
    }
}

int64_t VoxelState::verify_against_full() {
    ChunkHashMap full_destroy;
    StallMap full_stalled;
    compute_destroy_full(full_destroy, &full_stalled);

    int64_t mismatches = 0;
    mismatches += full_destroy.size() == to_destroy_chunk.size() ? 0 : 1;
    for (const auto &kv : full_destroy) {
        mismatches += to_destroy_chunk.has(kv.first) ? 0 : 1;
    }
    mismatches += full_stalled.size() == stalled.size() ? 0 : 1;
    for (const auto &kv : full_stalled) {
        const Stall *stall = stalled.getptr(kv.first);
        mismatches += stall && *stall == kv.second ? 0 : 1;
    }
    // dirty = scan - loaded, leaving = loaded - scan.
    int64_t dirty_expected = 0;
    for (const ChunkId &id : *scanned_chunk) {
        const bool dirty = !loaded_chunk.has(id);
        dirty_expected += dirty ? 1 : 0;
        mismatches += dirty_chunk.has(id) == dirty ? 0 : 1;
    }
    mismatches += int64_t(dirty_chunk.size()) == dirty_expected ? 0 : 1;
    int64_t leaving_expected = 0;
    for (const auto &kv : loaded_chunk) {
        const bool out = !scanned_chunk->has(kv.first);
        leaving_expected += out ? 1 : 0;
        mismatches += leaving.has(kv.first) == out ? 0 : 1;
    }
    mismatches += int64_t(leaving.size()) == leaving_expected ? 0 : 1;

    stats.verify_checks++;
    stats.verify_mismatches += mismatches;
    return mismatches;
}

void VoxelState::destroy_marked() {
    for (const auto &kv : to_destroy_chunk) {
        ChunkOutput output = kv.second;
        const ChunkFade *fade = fades.getptr(kv.first);
        if (fade_ms > 0 && output.quad_count > 0 && !(fade && (fade->flags & PageFormat::FADE_PENDING) != 0)) {
            dying.insert(kv.first, output); // drawn: it fades out from the next tick
            fade_died.push_back(kv.first);
            stats.fades_dying++;
        } else {
            output.free();
            fades.erase(kv.first);
        }
        loaded_chunk.erase(kv.first);
        leaving.erase(kv.first);
        if (lod_blend) {
            border_gone.push_back(kv.first);
            if (!dying.has(kv.first)) {
                borders.erase(kv.first); // fading out, it keeps its last borders: its shading doesn't snap back
            }
        }
        // No dirty chunk has it as anchor (update_destroy's split rule), so no anchor changes.
        if (verify && stalled.has(kv.first)) {
            stats.verify_mismatches++;
        }
    }
    to_destroy_chunk.clear();
}

VoxelState::DrawnState VoxelState::_drawn_state(const ChunkId &p_loaded) const {
    const ChunkFade *fade = fades.getptr(p_loaded);
    return DrawnState{ hidden_mask(p_loaded), !(fade && (fade->flags & PageFormat::FADE_PENDING) != 0) };
}

bool VoxelState::_draws_at(const ChunkId &p_point, int p_lod) const {
    const ChunkId id = ChunkBorders::chunk_at_lod(p_point, p_lod);
    if (!loaded_chunk.has(id)) {
        return false;
    }
    const ChunkFade *fade = fades.getptr(id);
    if (fade && (fade->flags & PageFormat::FADE_PENDING) != 0) {
        return false; // not drawn yet: what it replaces still draws there
    }
    return p_lod < int(Subcube::AXIS_BITS) - 1 || (hidden_mask(id) & ChunkMath::subcube_bits(id, p_point)) == 0;
}

int VoxelState::drawn_lod_at(const ChunkId &p_point) const {
    for (int lod = 0; lod < loaded_chunk.max_lod; lod++) {
        if (_draws_at(p_point, lod)) {
            return lod;
        }
    }
    return -1;
}

bool VoxelState::drawn_lod_is(const ChunkId &p_point, int p_lod) const {
    if (p_lod >= loaded_chunk.max_lod || !_draws_at(p_point, p_lod)) {
        return false; // the common case (the same LOD across): one lookup
    }
    for (int lod = 0; lod < p_lod; lod++) {
        if (_draws_at(p_point, lod)) {
            return false;
        }
    }
    return true;
}

void VoxelState::_update_borders() {
    if (!lod_blend) {
        return;
    }
    // The chunks a change can concern: itself, every loaded chunk (any LOD) just past one of its faces, and its
    // children, whose probes can land in it (a chunk 2+ LODs finer sees no band to it either way).
    ov::HashSet<ChunkId, Vector3i64Hasher> near;
    auto gather = [&](const ChunkId &p_id) {
        if (loaded_chunk.has(p_id)) {
            near.insert(p_id);
        }
        const int own = ChunkMath::get_lod(p_id);
        if (own > 0) {
            const int64_t h = int64_t(1) << (own - 1);
            for (int i = 0; i < 8; i++) {
                const ChunkId child = p_id + ChunkId((i & 1) ? h : -h, (i & 2) ? h : -h, (i & 4) ? h : -h);
                if (loaded_chunk.has(child)) {
                    near.insert(child);
                }
            }
        }
        for (int axis = 0; axis < 3; axis++) {
            for (int side = -1; side <= 1; side += 2) {
                ChunkId probes[ChunkBorders::PROBES];
                ChunkBorders::face_probes(p_id, axis, side, probes);
                // Finer by one, the 4 probes are 4 chunks; from this LOD up they are all in the same one.
                for (uint32_t q = 0; q < ChunkBorders::PROBES; q++) {
                    for (int lod = std::max(own - 1, 0); lod < (q == 0 ? loaded_chunk.max_lod : std::min(own, loaded_chunk.max_lod)); lod++) {
                        const ChunkId c = ChunkBorders::chunk_at_lod(probes[q], lod);
                        if (loaded_chunk.has(c)) {
                            near.insert(c);
                        }
                    }
                }
            }
        }
    };
    for (const ChunkId &id : coverage_changed) {
        if (!loaded_chunk.has(id)) {
            continue; // dying: border_gone has it
        }
        const DrawnState now = _drawn_state(id);
        if (const DrawnState *seen = border_seen.getptr(id); seen && *seen == now) {
            continue;
        }
        border_seen[id] = now;
        gather(id);
    }
    for (const ChunkId &id : border_gone) {
        border_seen.erase(id);
        gather(id);
    }
    border_gone.clear();
    for (const ChunkId &id : near) {
        // Only whether a face's probes are all at lod + 1 counts: -1 stands for anything else.
        const int coarser = ChunkMath::get_lod(id) + 1;
        const uint16_t b = ChunkBorders::compute(id, [this, coarser](const ChunkId &p) { return drawn_lod_is(p, coarser) ? coarser : -1; });
        const uint16_t *old = borders.getptr(id);
        if ((old ? *old : 0) == b) {
            continue;
        }
        if (b == 0) {
            borders.erase(id);
        } else {
            borders[id] = b;
        }
        coverage_changed.insert(id);
        stats.borders_changed++;
    }
}

void VoxelState::push_coverage() {
    _update_borders();
    int64_t written = 0;
    for (const ChunkId &id : coverage_changed) {
        const ChunkOutput *output = find_output(id);
        if (!output || !output->owner || output->quad_count == 0) {
            continue;
        }
        output->owner->set_header(*output, hidden_mask(id), fade_header(id));
        written++;
    }
    coverage_changed.clear();
    stats.coverage_written += written;
    stats.coverage_written_max = std::max(stats.coverage_written_max, written);
}

uint64_t VoxelState::hidden_mask(const ChunkId &p_loaded) const {
    if (fade_ms > 0) {
        const ChunkFade *fade = fades.getptr(p_loaded);
        return fade ? fade->shown_hidden : 0;
    }
    const Stall *stall = stalled.getptr(p_loaded);
    return stall ? stall->hidden() : 0;
}

VoxelState::FadeAudit VoxelState::audit_fade(int p_max_examples) const {
    FadeAudit audit;
    auto drawn = [&](const ChunkId &p_id) {
        const ChunkFade *fade = fades.getptr(p_id);
        return !fade || (fade->flags & PageFormat::FADE_PENDING) == 0;
    };
    // Per chunk, the sub-cubes its drawn loaded descendants (empty ones too: nothing to draw there) cover.
    ov::HashMap<ChunkId, uint64_t, Vector3i64Hasher> below;
    for (const auto &kv : loaded_chunk) {
        if (!drawn(kv.first)) {
            continue;
        }
        ChunkId a = kv.first;
        for (int lod = ChunkMath::get_lod(a) + 1; lod <= loaded_chunk.max_lod; lod++) {
            a = ChunkMath::get_parent_from_child(a);
            below[a] |= ChunkMath::subcube_bits(a, kv.first);
        }
    }
    // The nearest drawn loaded ancestor drawing the region (its sub-cube neither hidden nor fading out).
    auto drawn_over = [&](const ChunkId &p_id) {
        ChunkId a = p_id;
        for (int lod = ChunkMath::get_lod(a) + 1; lod <= loaded_chunk.max_lod; lod++) {
            a = ChunkMath::get_parent_from_child(a);
            if (!loaded_chunk.has(a) || !drawn(a)) {
                continue;
            }
            const ChunkFade *fade = fades.getptr(a);
            const uint64_t gone = fade ? fade->shown_hidden | fade->out_mask : 0;
            const uint64_t bits = ChunkMath::subcube_bits(a, p_id);
            if ((gone & bits) != bits) {
                return true;
            }
        }
        return false;
    };
    auto describe = [&](std::vector<ov::str> &r_examples, const char *p_kind, const ChunkId &p_id, uint64_t p_out, uint64_t p_below) {
        if (int(r_examples.size()) >= p_max_examples) {
            return;
        }
        const ChunkFade *fade = fades.getptr(p_id);
        const Stall *stall = stalled.getptr(p_id);
        int pending_below = 0;
        int dirty_below = 0;
        const int lod = ChunkMath::get_lod(p_id);
        const int64_t half = int64_t(1) << lod;
        auto inside = [&](const ChunkId &p_c) {
            return ChunkMath::get_lod(p_c) < lod && std::abs(p_c.x - p_id.x) < half && std::abs(p_c.y - p_id.y) < half && std::abs(p_c.z - p_id.z) < half;
        };
        for (const auto &kv : loaded_chunk) {
            pending_below += inside(kv.first) && !drawn(kv.first) ? 1 : 0;
        }
        for (const ChunkId &id : dirty_chunk) {
            dirty_below += inside(id) ? 1 : 0;
        }
        const ChunkOutput *output = loaded_chunk.getptr(p_id);
        r_examples.push_back(ov::format("%s chunk (%d, %d, %d) lod %d, %d quads: out %x, covered below %x, flags %d, hidden %x, scanned %d, "
                                        "stalled %d (waiting %x), below it %d pending, %d dirty",
                p_kind, p_id.x, p_id.y, p_id.z, lod, output ? int64_t(output->quad_count) : int64_t(-1), p_out, p_below, fade ? fade->flags : 0, fade ? fade->shown_hidden : 0,
                scanned_chunk->has(p_id) ? 1 : 0, stall ? 1 : 0, stall ? stall->waiting : 0, pending_below, dirty_below));
    };
    // A chunk fading in pairs with an ancestor still drawing its region (whole or fading out) or with chunks below it
    // (drawn, dying, fading out).
    ov::HashSet<ChunkId, Vector3i64Hasher> under;
    auto mark_under = [&](const ChunkId &p_id) {
        ChunkId a = p_id;
        for (int lod = ChunkMath::get_lod(a) + 1; lod <= loaded_chunk.max_lod; lod++) {
            a = ChunkMath::get_parent_from_child(a);
            under.insert(a);
        }
    };
    for (const auto &kv : dying) {
        mark_under(kv.first);
    }
    for (const auto &kv : loaded_chunk) {
        if (drawn(kv.first)) {
            mark_under(kv.first);
        }
    }
    for (const auto &kv : fades) {
        const ChunkOutput *output = loaded_chunk.getptr(kv.first);
        if ((kv.second.flags & PageFormat::FADE_IN) == 0 || !output || output->quad_count == 0 || under.has(kv.first)) {
            continue; // an empty chunk fades in nothing
        }
        bool over = false;
        ChunkId a = kv.first;
        for (int lod = ChunkMath::get_lod(a) + 1; lod <= loaded_chunk.max_lod && !over; lod++) {
            a = ChunkMath::get_parent_from_child(a);
            const ChunkFade *fade = fades.getptr(a);
            const bool drawing = (loaded_chunk.has(a) && drawn(a)) || dying.has(a);
            over = drawing && ((fade ? fade->shown_hidden : 0) & ChunkMath::subcube_bits(a, kv.first)) != ChunkMath::subcube_bits(a, kv.first);
        }
        if (!over) {
            audit.unpaired_in++;
            describe(audit.in_examples, "fading-in", kv.first, 0, 0);
        }
    }
    for (const auto &kv : fades) {
        const uint64_t out = kv.second.out_mask;
        if (out == 0) {
            continue;
        }
        const uint64_t *b = below.getptr(kv.first);
        const uint64_t covered = b ? *b : 0;
        if (dying.has(kv.first)) {
            if (covered != ~uint64_t(0) && !drawn_over(kv.first)) {
                audit.unpaired_dying++;
            }
        } else if (const ChunkOutput *output = loaded_chunk.getptr(kv.first);
                output && output->quad_count > 0 && (out & ~covered) != 0 && !drawn_over(kv.first)) {
            audit.unpaired_loaded++;
            describe(audit.examples, "loaded", kv.first, out, covered);
        }
    }
    return audit;
}

PageFormat::FadeHeader VoxelState::fade_header(const ChunkId &p_chunk) const {
    const ChunkFade *fade = fades.getptr(p_chunk);
    PageFormat::FadeHeader h;
    if (const uint16_t *b = borders.getptr(p_chunk)) {
        h.borders = *b;
    }
    if (fade && (fade->flags != 0 || fade->out_mask != 0)) {
        h.stamp = fade_stamp;
        h.flags = fade->flags;
        h.out_mask = fade->out_mask;
    }
    return h;
}

ChunkOutput *VoxelState::find_output(const ChunkId &p_chunk) {
    ChunkOutput *output = loaded_chunk.getptr(p_chunk);
    return output ? output : dying.getptr(p_chunk);
}

uint64_t VoxelState::_fade_target(const ChunkId &p_loaded, const ChunkFade &p_fade) const {
    if (const Stall *stall = stalled.getptr(p_loaded)) {
        return stall->hidden();
    }
    return scanned_chunk->has(p_loaded) ? 0 : p_fade.shown_hidden | p_fade.out_mask;
}

void VoxelState::_fade_changed(const ChunkId &p_chunk, ChunkFade &p_fade) {
    coverage_changed.insert(p_chunk);
    if (p_fade.idle()) {
        fades.erase(p_chunk);
    }
}

void VoxelState::update_fade(uint32_t p_now) {
    if (fade_ms == 0) {
        return;
    }
    // Every frame: what the rule needs drawn again (a dirty chunk waits on it, or the chunk is back in the scan) is.
    for (const ChunkId &id : fade_check) {
        ChunkFade *fade = loaded_chunk.has(id) ? fades.getptr(id) : nullptr;
        if (!fade) {
            continue;
        }
        const uint64_t target = _fade_target(id, *fade);
        if (((fade->shown_hidden | fade->out_mask) & ~target) != 0) {
            fade->shown_hidden &= target;
            fade->out_mask &= target;
            _fade_changed(id, *fade);
        }
    }
    const uint32_t tick = p_now / fade_ms;
    if (tick == fade_tick) {
        return;
    }
    fade_tick = tick;
    fade_stamp = uint16_t(tick * fade_ms);
    // The last tick's fades end: faded in, drawn; faded out, hidden; dying, freed.
    for (const ChunkId &id : fade_active) {
        ChunkFade *fade = fades.getptr(id);
        if (!fade) {
            continue;
        }
        if (ChunkOutput *output = dying.getptr(id); output && fade->out_mask == ~uint64_t(0)) {
            output->free();
            dying.erase(id);
            fades.erase(id);
            borders.erase(id);
            continue;
        }
        fade->flags &= ~PageFormat::FADE_IN;
        fade->shown_hidden |= fade->out_mask;
        fade->out_mask = 0;
        _fade_changed(id, *fade);
    }
    fade_active.clear();
    // This tick's: everything that changed since starts at once, so each side of a swap has the other's stamp. A
    // chunk fading in pairs with the sub-cubes it covers of its nearest drawn ancestor (fade_paired).
    fade_paired.clear();
    for (const ChunkId &id : fade_pending) {
        ChunkFade *fade = fades.getptr(id);
        if (!fade || (fade->flags & PageFormat::FADE_PENDING) == 0) {
            continue;
        }
        ChunkId drawn = id;
        while (loaded_chunk.find_ancestor(drawn) >= 0) {
            const ChunkFade *above = fades.getptr(drawn);
            if (!above || (above->flags & PageFormat::FADE_PENDING) == 0) {
                fade_paired[drawn] |= ChunkMath::subcube_bits(drawn, id);
                break;
            }
        }
        fade->flags = PageFormat::FADE_IN;
        fade_active.push_back(id);
        coverage_changed.insert(id);
        stats.fades_started++;
    }
    fade_pending.clear();
    for (const ChunkId &id : fade_check) {
        if (!loaded_chunk.has(id)) {
            continue;
        }
        // Only over what fades in this tick: a sub-cube the rule hides with nothing landed in it (nothing scanned there,
        // or its chunks empty) keeps drawing until a replacement lands or the chunk dies (then it fades out whole).
        ChunkFade *existing = fades.getptr(id);
        const uint64_t done = existing ? existing->shown_hidden | existing->out_mask : 0;
        const uint64_t wanted = _fade_target(id, existing ? *existing : ChunkFade()) & ~done;
        const uint64_t *paired = fade_paired.getptr(id);
        const uint64_t start = wanted & (paired ? *paired : 0);
        if ((wanted & ~start) != 0) {
            fade_retry.push_back(id);
        }
        if (start == 0) {
            continue;
        }
        ChunkFade &fade = fades[id];
        fade.out_mask |= start;
        fade_active.push_back(id);
        stats.fades_started++;
        _fade_changed(id, fade);
    }
    fade_check.clear();
    for (const ChunkId &id : fade_retry) {
        fade_check.insert(id); // what it still hides unpaired: checked again at every tick
    }
    fade_retry.clear();
    for (const ChunkId &id : fade_died) {
        if (!dying.has(id)) {
            continue;
        }
        ChunkFade &fade = fades[id];
        fade.flags = 0;
        fade.out_mask = ~uint64_t(0);
        fade_active.push_back(id);
        coverage_changed.insert(id);
        stats.fades_started++;
    }
    fade_died.clear();
}

void VoxelState::free_dying() {
    for (auto &kv : dying) {
        kv.second.free();
    }
    dying.clear();
}

int64_t VoxelState::hidden_subcubes() const {
    int64_t total = 0;
    for (const auto &kv : stalled) {
        total += WorldCoord::popcount64(kv.second.hidden());
    }
    return total;
}

void Stall::add(uint64_t p_bits, int32_t p_delta) {
    count += p_delta;
    for (uint64_t bits = p_bits; bits != 0; bits &= bits - 1) {
        const int b = WorldCoord::ctz64(bits);
        n[b] += p_delta;
        waiting = n[b] > 0 ? waiting | uint64_t(1) << b : waiting & ~(uint64_t(1) << b);
    }
}

bool Stall::operator==(const Stall &p_o) const {
    return count == p_o.count && waiting == p_o.waiting && std::equal(n, n + 64, p_o.n);
}

void VoxelState::clear() {
    const int max_lod = dirty_chunk.max_lod;
    dirty_chunk.clear();
    scanned_chunk = std::make_unique<LODHashSet>();
    loaded_chunk.clear();
    to_destroy_chunk.clear();
    dirty_anchor.clear();
    stalled.clear();
    coverage_changed.clear();
    leaving.clear();
    fades.clear();
    dying.clear();
    fade_tick = 0;
    fade_stamp = 0;
    fade_pending.clear();
    fade_check.clear();
    fade_died.clear();
    fade_active.clear();
    fade_paired.clear();
    fade_retry.clear();
    borders.clear();
    border_seen.clear();
    border_gone.clear();
    set_max_lod(max_lod);
}

void VoxelState::_anchor(const ChunkId &p_dirty) {
    ChunkId parent_id = p_dirty;
    if (loaded_chunk.find_ancestor(parent_id) >= 0) {
        dirty_anchor.insert(p_dirty, parent_id);
        _stall_add(parent_id, p_dirty, 1);
    }
}

void VoxelState::_unanchor(const ChunkId &p_dirty) {
    const ChunkId *anchor = dirty_anchor.getptr(p_dirty);
    if (anchor) {
        _stall_add(*anchor, p_dirty, -1);
        dirty_anchor.erase(p_dirty);
    }
}

void VoxelState::_stall_add(const ChunkId &p_loaded, const ChunkId &p_dirty, int32_t p_delta) {
    Stall *stall = stalled.getptr(p_loaded);
    const uint64_t before = stall ? stall->hidden() : 0;
    if (!stall) {
        stall = &stalled[p_loaded];
        stall->since = frame;
    }
    stall->add(ChunkMath::subcube_bits(p_loaded, p_dirty), p_delta);
    uint64_t after = 0;
    if (stall->count == 0) {
        stats.handoff_frames.add(frame - stall->since);
        stalled.erase(p_loaded);
    } else {
        after = stall->hidden();
    }
    if (after != before) {
        coverage_changed.insert(p_loaded);
        if (fade_ms > 0) {
            fade_check.insert(p_loaded);
        }
    }
}

void VoxelState::_rescan_below(const ChunkId &p_loaded) {
    const uint64_t t0 = ov::now_usec();
    const int lod = ChunkMath::get_lod(p_loaded);
    const int64_t half = int64_t(1) << lod; // a LOD-L chunk spans its centre +- 2^L ids
    int32_t moved = 0;
    for (const ChunkId &id : dirty_chunk) {
        if (ChunkMath::get_lod(id) >= lod || std::abs(id.x - p_loaded.x) >= half || std::abs(id.y - p_loaded.y) >= half || std::abs(id.z - p_loaded.z) >= half) {
            continue; // not a descendant
        }
        ChunkId *anchor = dirty_anchor.getptr(id);
        if (anchor) {
            if (ChunkMath::get_lod(*anchor) < lod) {
                continue; // a loaded chunk between the two is nearer
            }
            _stall_add(*anchor, id, -1);
            *anchor = p_loaded;
        } else {
            dirty_anchor.insert(id, p_loaded);
        }
        _stall_add(p_loaded, id, 1);
        moved++;
    }
    stats.rescans++;
    stats.rescan_reanchored += moved;
    stats.rescan_usec += ov::now_usec() - t0;
}

void VoxelState::_verify_delta(const LODHashSet &p_new, const ScanDelta &p_delta) {
    const LODHashSet &old_scan = *scanned_chunk;
    int64_t mismatches = 0;
    for (const ChunkId &id : p_delta.left) {
        mismatches += old_scan.has(id) && !p_new.has(id) ? 0 : 1;
    }
    for (const ChunkId &id : p_delta.entered) {
        mismatches += !old_scan.has(id) && p_new.has(id) ? 0 : 1;
    }
    // With both checks, equal sizes make new = old - left + entered.
    mismatches += int64_t(p_new.size()) == int64_t(old_scan.size()) - int64_t(p_delta.left.size()) + int64_t(p_delta.entered.size()) ? 0 : 1;
    stats.delta_mismatches += mismatches;

    int64_t violations = 0;
    for (const ChunkId &id : p_new) {
        ChunkId parent_id = id;
        violations += p_new.find_ancestor(parent_id) >= 0 ? 1 : 0;
    }
    stats.octree_violations += violations;
    if (mismatches > 0 || violations > 0) {
        ov::report_error(__FILE__, __LINE__, ov::format("VoxelState: scan delta check: %d delta mismatches, %d scanned chunks with a scanned ancestor.", mismatches, violations));
    }
}
