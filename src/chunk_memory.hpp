#pragma once

#include "chunk_output.hpp"
#include "latency_hist.hpp"
#include "lod_structures.hpp"
#include "ov/clock.hpp"

#include <memory>

// A stalled chunk: the dirty chunks that have it as nearest loaded ancestor (split rule: it stays), in total and
// per sub-cube they overlap (ChunkMath::subcube_bits, bit order Subcube::bit).
struct Stall {
    int32_t count = 0;
    int32_t n[64] = {};
    uint64_t waiting = 0; // the sub-cubes with n > 0
    uint64_t since = 0; // VoxelState::frame when it was first stalled (stats; not compared)

    // One dirty chunk overlapping p_bits anchored (+1) or no longer anchored (-1).
    void add(uint64_t p_bits, int32_t p_delta);
    // Coverage: the sub-cubes no dirty chunk waits on are covered (the chunks replacing it there are loaded).
    uint64_t hidden() const { return ~waiting; }
    bool operator==(const Stall &p_o) const;
};
using StallMap = ov::HashMap<ChunkId, Stall, Vector3i64Hasher>;

// A chunk's LOD fade (VoxelState::fade_ms > 0), a layer over the destroy rule and its coverage: what the rule shows
// fades in, what it hides or destroys fades out, both from the same tick (docs/discovery-lod.md, "LOD fade").
struct ChunkFade {
    uint64_t shown_hidden = 0; // the sub-cubes its rows hide: the rule's (Stall::hidden), once their fade out ended
    uint64_t out_mask = 0; // sub-cubes fading out this tick (all of them: a dying chunk)
    uint32_t flags = 0; // PageFormat::FADE_PENDING (landed, waits for the next tick) | FADE_IN (fading in this tick)

    bool idle() const { return shown_hidden == 0 && out_mask == 0 && flags == 0; }
};

// What the main thread knows of the chunks: the scan, the loaded set, and which loaded chunks can go.
// The destroy rule (a chunk outside the scan goes once nothing still being generated needs it) is kept
// up to date per event (scan delta, mesher result, destruction) instead of recomputed per frame:
// update_destroy only looks at the loaded chunks outside the scan. compute_destroy_full is the
// recompute from scratch, the oracle of the unit tests and of --destroy_verify.
struct VoxelState {
    void set_max_lod(int p_max_lod) {
        dirty_chunk.max_lod = p_max_lod;
        loaded_chunk.max_lod = p_max_lod;
        to_destroy_chunk.max_lod = p_max_lod;
        leaving.max_lod = p_max_lod;
        dying.max_lod = p_max_lod;
        scanned_chunk->max_lod = p_max_lod;
    };

    // Scanned, not loaded yet: always the scan minus the loaded set.
    LODHashSet dirty_chunk;
    // The latest scan, handed over by the discoverer without a copy.
    std::unique_ptr<LODHashSet> scanned_chunk = std::make_unique<LODHashSet>();
    ChunkHashMap loaded_chunk;
    ChunkHashMap to_destroy_chunk;

    // Dirty chunk -> its nearest loaded ancestor, for the dirty chunks that have one.
    ov::HashMap<ChunkId, ChunkId, Vector3i64Hasher> dirty_anchor;
    // Loaded chunk -> its Stall, for the loaded chunks some dirty chunk has as nearest loaded ancestor.
    StallMap stalled;
    // Loaded and not scanned: the only chunks that can be destroyed.
    LODHashSet leaving;
    // Chunks whose header (hidden_mask, fade_header) changed, or that were re-meshed into new rows, since push_coverage.
    ov::HashSet<ChunkId, Vector3i64Hasher> coverage_changed;

    // LOD fade: 0 off (the rule's changes show at once). Otherwise every change the rule makes to what is drawn
    // cross-fades over fade_ms: fades start on ticks of fade_ms, so a chunk shown and what it replaces share a stamp.
    uint32_t fade_ms = 0;
    // The chunks with a fade state (loaded or dying).
    ov::HashMap<ChunkId, ChunkFade, Vector3i64Hasher> fades;
    // Destroyed by the rule (out of the loaded set) but still drawn: they fade out whole, then are freed.
    ChunkHashMap dying;

    // LOD blend: false off. Otherwise each drawn chunk's header says which of its faces have a coarser chunk across them
    // (ChunkBorders), for the page shader's normal blend.
    bool lod_blend = false;
    // The loaded chunks' borders (0s left out).
    ov::HashMap<ChunkId, uint16_t, Vector3i64Hasher> borders;

    // The caller's frame counter (VoxelTerrain::_process), for the hand-off latency.
    uint64_t frame = 0;

    // Debug (--destroy_verify): check every scan delta against the full sets, and every update_destroy
    // against compute_destroy_full.
    bool verify = false;

    struct Stats {
        // A stale result (loaded after it left the scan) can become the nearest loaded ancestor of dirty
        // chunks below it: a pass over the dirty set. Counted, it should be rare.
        int64_t rescans = 0;
        int64_t rescan_reanchored = 0; // dirty chunks those passes moved to the new chunk
        uint64_t rescan_usec = 0;
        int64_t leaving_max = 0;
        int64_t coverage_written = 0; // hidden masks pushed (push_coverage), in total
        int64_t coverage_written_max = 0; // in one push
        // --destroy_verify.
        int64_t verify_checks = 0;
        int64_t verify_mismatches = 0; // to_destroy, stall counts, dirty and leaving sets vs the full recompute
        int64_t delta_mismatches = 0; // scan deltas that don't lead from the previous scan to the new one
        int64_t octree_violations = 0; // scanned chunks with a scanned ancestor (the scan must be an octree cut)
        // Frames from a loaded chunk's first stalled sub-cube to its last one clearing (its replacements loaded, or no
        // longer scanned): how long a parent stays drawn over its children. Cumulative.
        LatencyHist handoff_frames;
        int64_t fades_started = 0; // chunks fading in, and chunks fading sub-cubes or all of themselves out
        int64_t fades_dying = 0; // destroyed chunks kept while they faded out
        int64_t borders_changed = 0; // chunks whose border codes changed (LOD blend)
    } stats;

    // A new scan and the change from the previous one (see ScanDelta).
    void add_scan_chunk(std::unique_ptr<LODHashSet> p_scanned_chunk, const ScanDelta &p_delta);

    void add_new_loaded(ChunkOutput &new_output);

    // Fills to_destroy_chunk (copies of the outputs) from the leaving chunks.
    void update_destroy();

    // The destroy rule recomputed from scratch over every dirty and loaded chunk. r_to_destroy gets the
    // loaded chunks that can go (copies of their outputs); r_stalled (optional) the Stall of every loaded chunk a
    // dirty chunk has as nearest loaded ancestor.
    void compute_destroy_full(ChunkHashMap &r_to_destroy, StallMap *r_stalled = nullptr) const;
    // The sub-cubes of a loaded chunk that can be hidden (PageFormat's coverage texel): the covered ones of a
    // stalled chunk, none (0) otherwise. With the fade on, those whose fade out ended (ChunkFade::shown_hidden).
    uint64_t hidden_mask(const ChunkId &p_loaded) const;
    // A loaded or dying chunk's fade header (the default draws it).
    PageFormat::FadeHeader fade_header(const ChunkId &p_chunk) const;
    // A loaded or dying chunk's output (compaction moves both), null if neither.
    ChunkOutput *find_output(const ChunkId &p_chunk);
    // The covered sub-cubes of all the stalled chunks (stats).
    int64_t hidden_subcubes() const;
    // Compares to_destroy_chunk (as update_destroy left it), stalled, dirty_chunk and leaving
    // with the full recompute; the number of differences, also added to stats.verify_mismatches.
    int64_t verify_against_full();

    // Frees the chunks of to_destroy_chunk and drops them from the loaded set (with the fade on, the drawn ones go to
    // dying first).
    void destroy_marked();

    // The fade's frame, at p_now ms on the fade clock (after destruction and compaction, before push_coverage):
    // sub-cubes the rule needs again are drawn at once; on a new tick, the last tick's fades end (sub-cubes hidden,
    // dying chunks freed) and the next ones start (landed chunks in; newly hidden sub-cubes and dying chunks out).
    void update_fade(uint32_t p_now);

    // Hands the header (hidden_mask, fade_header) of every loaded or dying chunk in coverage_changed to its owner (the
    // meshers whose chunks live in pages, ChunkReleaser::set_header); call after compaction, so the rows are current.
    void push_coverage();

    // Debug (--destroy_verify with the fade on): what fades out with nothing drawn in its place, the dither's holes. A
    // sub-cube of a loaded chunk, or a dying chunk, fading out with no drawn (not pending) chunk below it and no drawn
    // ancestor over it; up to p_max_examples described in r_examples.
    struct FadeAudit {
        int64_t unpaired_loaded = 0; // loaded chunks with quads and such sub-cubes
        int64_t unpaired_dying = 0; // dying chunks fading out over nothing (or over sub-cubes without surface)
        int64_t unpaired_in = 0; // chunks fading in with nothing drawn (or fading out) over or under them
        std::vector<ov::str> examples; // loaded ones: a bug (dying ones can't tell an empty sub-cube)
        std::vector<ov::str> in_examples; // fading-in ones: right where nothing was drawn (a load, terrain coming into view)
    };
    FadeAudit audit_fade(int p_max_examples = 0) const;

    // The LOD of the finest loaded chunk drawing the LOD0 point p_point (not pending, its sub-cube there not hidden),
    // -1 if none: what ChunkBorders probes.
    int drawn_lod_at(const ChunkId &p_point) const;
    // drawn_lod_at(p_point) == p_lod, looking at p_lod first (usually not drawn there: one lookup).
    bool drawn_lod_is(const ChunkId &p_point, int p_lod) const;

    // Frees the dying chunks at once (World::stop, with the loaded ones).
    void free_dying();

    // Back to an empty state (the loaded and dying outputs must have been freed).
    void clear();

private:
    void _anchor(const ChunkId &p_dirty);
    void _unanchor(const ChunkId &p_dirty);
    // Dirty chunk p_dirty anchored to (+1) or no longer anchored to (-1) loaded chunk p_loaded: its Stall, and
    // coverage_changed when its hidden mask changes.
    void _stall_add(const ChunkId &p_loaded, const ChunkId &p_dirty, int32_t p_delta);
    // Recomputes the borders of the loaded chunks next to those whose drawing changed (coverage_changed, border_gone)
    // and marks the ones that changed in coverage_changed.
    void _update_borders();
    void _rescan_below(const ChunkId &p_loaded);
    // The fade: the tick of the fades running (fade clock / fade_ms) and its stamp (the clock's low 16 bits at its
    // start); the landed chunks waiting for the next tick; the loaded chunks whose hidden sub-cubes the rule changed,
    // the chunks that died, and the chunks fading this tick.
    uint32_t fade_tick = 0;
    uint16_t fade_stamp = 0;
    std::vector<ChunkId> fade_pending;
    ov::HashSet<ChunkId, Vector3i64Hasher> fade_check;
    std::vector<ChunkId> fade_died;
    std::vector<ChunkId> fade_active;
    // This tick: per drawn chunk, the sub-cubes covered by chunks starting to fade in (what may fade out with them);
    // the chunks still hiding sub-cubes nothing paired yet.
    ov::HashMap<ChunkId, uint64_t, Vector3i64Hasher> fade_paired;
    std::vector<ChunkId> fade_retry;
    // Chunks destroyed since push_coverage: their neighbours' borders change.
    std::vector<ChunkId> border_gone;
    // Per loaded chunk, what drawn_lod_at last saw of it (drawn or pending, its hidden sub-cubes): a header change that
    // leaves it alone (a fade stamp, a re-mesh) moves no border, so _update_borders skips it.
    struct DrawnState {
        uint64_t hidden = 0;
        bool drawn = false;
        bool operator==(const DrawnState &p_o) const { return hidden == p_o.hidden && drawn == p_o.drawn; }
    };
    ov::HashMap<ChunkId, DrawnState, Vector3i64Hasher> border_seen;
    DrawnState _drawn_state(const ChunkId &p_loaded) const;
    // The LOD-p_lod chunk holding p_point is loaded and draws there (not pending, its sub-cube not hidden).
    bool _draws_at(const ChunkId &p_point, int p_lod) const;
    // What the rule hides of a loaded chunk now: its stall's covered sub-cubes; none back in the scan; leaving and no
    // longer stalled (about to die), what it hides already.
    uint64_t _fade_target(const ChunkId &p_loaded, const ChunkFade &p_fade) const;
    void _fade_changed(const ChunkId &p_chunk, ChunkFade &p_fade);
    void _verify_delta(const LODHashSet &p_new, const ScanDelta &p_delta);
};
