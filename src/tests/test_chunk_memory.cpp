#include "test_common.hpp"

#include "chunk_borders.hpp"
#include "chunk_memory.hpp"

#include <cmath>
#include <random>
#include <vector>

namespace {

constexpr int MAX_LOD = 5;

const ChunkId PARENT(2, 2, 2); // LOD 1

std::vector<ChunkId> children_of(const ChunkId &p_parent) {
    const int64_t h = ChunkMath::get_lod_size(p_parent) / 2;
    std::vector<ChunkId> out;
    for (int i = 0; i < 8; i++) {
        out.push_back(p_parent + ChunkId((i & 1) ? h : -h, (i & 2) ? h : -h, (i & 4) ? h : -h));
    }
    return out;
}

void scan(VoxelState &r_state, const std::vector<ChunkId> &p_ids) {
    std::unique_ptr<LODHashSet> scanned = std::make_unique<LODHashSet>();
    for (const ChunkId &id : p_ids) {
        scanned->insert(id);
    }
    ScanDelta delta;
    ScanDelta::between(*r_state.scanned_chunk, *scanned, delta);
    r_state.add_scan_chunk(std::move(scanned), delta);
}

// A chunk as a mesher hands it back. No RIDs and no owner, so free() has nothing to release.
void load(VoxelState &r_state, const std::vector<ChunkId> &p_ids) {
    for (const ChunkId &id : p_ids) {
        ChunkOutput out;
        out.chunk_id = id;
        r_state.add_new_loaded(out);
    }
}

// The incremental destroy check, compared with the full recompute.
void update(VoxelState &r_state) {
    r_state.update_destroy();
    CHECK(r_state.verify_against_full() == 0);
}

VoxelState make_state() {
    VoxelState state;
    state.set_max_lod(MAX_LOD);
    state.verify = true;
    return state;
}

} // namespace

TEST_CASE("VoxelState: a scan marks the chunks not loaded yet as dirty") {
    VoxelState state = make_state();
    load(state, { ChunkId(1, 1, 1) });
    scan(state, { ChunkId(1, 1, 1), ChunkId(3, 1, 1) });
    CHECK(state.dirty_chunk.size() == 1);
    CHECK(state.dirty_chunk.has(ChunkId(3, 1, 1)));
}

TEST_CASE("VoxelState: a parent stays until all its children are loaded (split)") {
    VoxelState state = make_state();
    load(state, { PARENT });
    const std::vector<ChunkId> children = children_of(PARENT);
    scan(state, children);

    update(state);
    CHECK_FALSE(state.to_destroy_chunk.has(PARENT));

    load(state, std::vector<ChunkId>(children.begin(), children.end() - 1));
    update(state);
    CHECK_FALSE(state.to_destroy_chunk.has(PARENT)); // one child still missing

    load(state, { children.back() });
    update(state);
    CHECK(state.to_destroy_chunk.has(PARENT));
    CHECK(state.to_destroy_chunk.size() == 1);
}

TEST_CASE("VoxelState: a stalled parent hides the sub-cubes of its children as they land (coverage)") {
    VoxelState state = make_state();
    const ChunkId parent(8, 8, 8); // LOD 3
    load(state, { parent });
    std::vector<ChunkId> children = children_of(parent);
    // One child split once more: its 8 LOD-1 children stand in its place in the scan.
    std::vector<ChunkId> scanned(children.begin() + 1, children.end());
    const std::vector<ChunkId> grandchildren = children_of(children[0]);
    scanned.insert(scanned.end(), grandchildren.begin(), grandchildren.end());
    scan(state, scanned);
    update(state);
    CHECK(state.hidden_mask(parent) == 0); // every sub-cube still waits
    CHECK(state.coverage_changed.has(parent));
    state.coverage_changed.clear();

    uint64_t expected = 0;
    for (size_t i = 0; i < scanned.size(); i++) {
        load(state, { scanned[i] });
        update(state);
        expected |= ChunkMath::subcube_bits(parent, scanned[i]);
        if (i + 1 < scanned.size()) {
            CHECK(state.hidden_mask(parent) == expected);
            CHECK(state.coverage_changed.has(parent));
            CHECK(state.to_destroy_chunk.is_empty());
        }
        state.coverage_changed.clear();
    }
    CHECK(expected == ~uint64_t(0));
    // The last one landed: the parent is no longer stalled, hides nothing, and goes.
    CHECK(state.hidden_mask(parent) == 0);
    CHECK(state.stalled.is_empty());
    CHECK(state.to_destroy_chunk.has(parent));
}

TEST_CASE("VoxelState: the hand-off latency runs from a parent's first stalled sub-cube to its last child") {
    VoxelState state = make_state();
    state.frame = 10;
    load(state, { PARENT });
    const std::vector<ChunkId> children = children_of(PARENT);
    scan(state, children); // frame 10: the parent stalls
    update(state);
    CHECK(state.stats.handoff_frames.count() == 0);
    state.frame = 15;
    load(state, std::vector<ChunkId>(children.begin(), children.end() - 1));
    update(state);
    CHECK(state.stats.handoff_frames.count() == 0); // one child still missing
    state.frame = 27;
    load(state, { children.back() });
    update(state);
    CHECK(state.stats.handoff_frames.count() == 1);
    CHECK(state.stats.handoff_frames.max() == 17);
    CHECK(state.stats.handoff_frames.percentile(0.5) == 17);
}

TEST_CASE("VoxelState: children stay until their parent is loaded (merge)") {
    VoxelState state = make_state();
    const std::vector<ChunkId> children = children_of(PARENT);
    load(state, children);
    scan(state, { PARENT });

    update(state);
    CHECK(state.to_destroy_chunk.size() == 0);

    load(state, { PARENT });
    update(state);
    CHECK(state.to_destroy_chunk.size() == 8);
    for (const ChunkId &child : children) {
        CHECK(state.to_destroy_chunk.has(child));
    }
}

TEST_CASE("VoxelState: an unrelated chunk outside the scan is destroyed at once") {
    VoxelState state = make_state();
    load(state, { ChunkId(1, 1, 1), ChunkId(-31, 1, 1) });
    scan(state, { ChunkId(1, 1, 1) });
    update(state);
    CHECK(state.to_destroy_chunk.size() == 1);
    CHECK(state.to_destroy_chunk.has(ChunkId(-31, 1, 1)));
}

namespace {

// Randomized runs of the scan -> mesher -> destroy loop on a small world: LODs [0, SIM_MAX_LOD), 2x2x2
// roots at the top LOD (ids in [-2^SIM_MAX_LOD, 2^SIM_MAX_LOD]).
constexpr int SIM_MAX_LOD = 5;

uint64_t id_hash(const ChunkId &p_id) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (const int64_t v : { p_id.x, p_id.y, p_id.z }) {
        h ^= uint64_t(v) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h;
}

// An octree cut like the discoverer's: from the roots down, a node is dropped (no surface: a verdict fixed
// per id, like the SDF's), split while the camera is close, kept otherwise.
void sim_scan_node(const ChunkId &p_node, int p_lod, const double p_camera[3], double p_split, LODHashSet &r_scan) {
    if (id_hash(p_node) % 8 == 0) {
        return;
    }
    const double size = double(int64_t(1) << p_lod);
    const double dx = double(p_node.x) - p_camera[0];
    const double dy = double(p_node.y) - p_camera[1];
    const double dz = double(p_node.z) - p_camera[2];
    if (p_lod == 0 || std::sqrt(dx * dx + dy * dy + dz * dz) - std::sqrt(3.0) * size >= p_split * size) {
        r_scan.insert(p_node);
        return;
    }
    const int64_t h = int64_t(1) << (p_lod - 1);
    for (int i = 0; i < 8; i++) {
        sim_scan_node(p_node + ChunkId((i & 1) ? h : -h, (i & 2) ? h : -h, (i & 4) ? h : -h), p_lod - 1, p_camera, p_split, r_scan);
    }
}

// The rows of the chunks as the GPU holds them: each output is a fresh row range (its serial in quad_offset) that
// hides nothing and is pending (the emit pass's header) until set_header writes it, and is gone once released.
struct MockPages : ChunkReleaser {
    struct Row {
        uint64_t hidden = 0;
        PageFormat::FadeHeader fade;
    };
    ov::HashMap<uint32_t, Row, ov::DefaultHash> rows;
    uint32_t next = 0;

    void load(ChunkOutput &r_out) {
        r_out.owner = this;
        r_out.quad_count = 1;
        r_out.quad_offset = next++;
        Row row;
        row.fade.flags = PageFormat::FADE_PENDING;
        rows.insert(r_out.quad_offset, row);
    }
    void release_chunk(const ChunkOutput &p_chunk) override { rows.erase(p_chunk.quad_offset); }
    void set_header(const ChunkOutput &p_chunk, uint64_t p_mask, const PageFormat::FadeHeader &p_fade) override {
        rows[p_chunk.quad_offset] = Row{ p_mask, p_fade };
    }
};

// What a chunk's rows draw (loaded or dying), for the overlap and hole counts: nothing while pending, and per sub-cube
// whether drawn whole (not hidden, not fading out, the chunk not fading in).
struct Drawn {
    bool any = false; // something of it, whole or fading
    uint64_t whole = 0; // the sub-cubes drawn whole
};
Drawn drawn_of(const VoxelState &p_state, const ChunkId &p_id) {
    const bool loaded = p_state.loaded_chunk.has(p_id);
    if (!loaded && !p_state.dying.has(p_id)) {
        return {};
    }
    const PageFormat::FadeHeader h = p_state.fade_ms > 0 ? p_state.fade_header(p_id) : PageFormat::FadeHeader();
    const uint64_t hidden = loaded || p_state.fade_ms > 0 ? p_state.hidden_mask(p_id) : 0;
    if ((h.flags & PageFormat::FADE_PENDING) != 0 || hidden == ~uint64_t(0)) {
        return {};
    }
    return { true, (h.flags & PageFormat::FADE_IN) != 0 ? 0 : ~(hidden | h.out_mask) };
}

struct Sim {
    std::mt19937_64 rng;
    MockPages pages;
    VoxelState state;
    double camera[3] = { 0.0, 0.0, 0.0 };
    double split = 2.0;

    // Discoverer: the latest scan and its delta, until the main thread takes them (a skipped scan's delta
    // is merged into the next one, like ChunkDiscoverer::_publish).
    LODHashSet worker_scan;
    std::unique_ptr<LODHashSet> published;
    ScanDelta published_delta;
    // Mesher: queue rebuilt from the dirty chunks on every scan (minus those in flight), results back in any order.
    std::vector<ChunkId> queue;
    std::vector<ChunkId> in_flight;
    LODHashSet in_flight_set;

    int64_t events = 0;
    int64_t scans_published = 0;
    int64_t scans_skipped = 0;
    int64_t results = 0;
    int64_t stale_results = 0;
    int64_t destroyed = 0;
    // Broken invariants, counted (doctest's REQUIRE needs exceptions); a run stops at the first.
    int64_t failures = 0;
    // The fade clock (ms): FRAME_MS a frame.
    uint32_t clock = 0;
    static constexpr uint32_t FRAME_MS = 7;
    // Every COUNT_EVERY frames when `count` is set (the fade test): loaded or dying chunks
    // drawn whole over a sub-cube an ancestor also draws whole (two LODs in one place, not a cross-fade), and scanned
    // chunks with nothing drawn over or under them (holes).
    bool count = false;
    static constexpr int COUNT_EVERY = 4;
    int64_t overlaps = 0;
    int64_t holes = 0;

    int64_t border_mismatches = 0; // LOD blend: stored borders != recomputed
    int64_t band_faces = 0; // chunk-frames with a border code (the test sees some)

    explicit Sim(uint64_t p_seed, uint32_t p_fade_ms = 0, bool p_band = false) :
            rng(p_seed) {
        state.set_max_lod(SIM_MAX_LOD);
        state.verify = true;
        state.fade_ms = p_fade_ms;
        state.lod_blend = p_band;
    }

    int64_t unpaired_dying = 0; // VoxelState::audit_fade, summed
    int64_t unpaired_loaded = 0;

    void count_overlaps_and_holes() {
        if (state.fade_ms > 0) {
            const VoxelState::FadeAudit audit = state.audit_fade();
            unpaired_dying += audit.unpaired_dying;
            unpaired_loaded += audit.unpaired_loaded;
        }
        LODHashSet under; // ancestors of something drawn
        under.max_lod = SIM_MAX_LOD;
        auto count = [&](const ChunkId &p_id) {
            const Drawn d = drawn_of(state, p_id);
            if (!d.any) {
                return;
            }
            ChunkId a = p_id;
            for (int lod = ChunkMath::get_lod(a) + 1; lod < SIM_MAX_LOD; lod++) {
                a = ChunkMath::get_parent_from_child(a);
                if (!under.has(a)) {
                    under.insert(a);
                }
                const Drawn ad = drawn_of(state, a);
                if (d.whole != 0 && (ad.whole & ChunkMath::subcube_bits(a, p_id)) != 0) {
                    overlaps++;
                    break;
                }
            }
        };
        for (const auto &kv : state.loaded_chunk) {
            count(kv.first);
        }
        for (const auto &kv : state.dying) {
            count(kv.first);
        }
        for (const ChunkId &id : *state.scanned_chunk) {
            if (drawn_of(state, id).any || under.has(id)) {
                continue;
            }
            bool covered = false;
            ChunkId a = id;
            for (int lod = ChunkMath::get_lod(a) + 1; lod < SIM_MAX_LOD && !covered; lod++) {
                a = ChunkMath::get_parent_from_child(a);
                const Drawn ad = drawn_of(state, a);
                covered = ad.any && (state.hidden_mask(a) & ChunkMath::subcube_bits(a, id)) != ChunkMath::subcube_bits(a, id);
            }
            holes += covered ? 0 : 1;
        }
    }

    int uniform(int p_n) { return int(rng() % uint64_t(p_n)); }

    void publish_scan() {
        // Random walk, with jumps and LOD distance changes now and then.
        const double world = double(int64_t(1) << SIM_MAX_LOD);
        if (uniform(20) == 0) {
            for (double &c : camera) {
                c = (double(uniform(2001)) / 1000.0 - 1.0) * world;
            }
        } else {
            for (double &c : camera) {
                c = std::clamp(c + double(uniform(7) - 3), -world, world);
            }
        }
        if (uniform(30) == 0) {
            split = 1.0 + double(uniform(4));
        }
        std::unique_ptr<LODHashSet> scan = std::make_unique<LODHashSet>();
        const int64_t root = int64_t(1) << (SIM_MAX_LOD - 1);
        for (int i = 0; i < 8; i++) {
            sim_scan_node(ChunkId((i & 1) ? root : -root, (i & 2) ? root : -root, (i & 4) ? root : -root), SIM_MAX_LOD - 1, camera, split, *scan);
        }
        ScanDelta delta;
        ScanDelta::between(worker_scan, *scan, delta);
        delta.apply(worker_scan);
        if (published) {
            published_delta.merge(delta);
            scans_skipped++;
        } else {
            published_delta = delta;
        }
        published = std::move(scan);
        scans_published++;
    }

    void take_scan() {
        state.add_scan_chunk(std::move(published), published_delta);
        queue.clear();
        for (const ChunkId &id : state.dirty_chunk) {
            if (!in_flight_set.has(id)) {
                queue.push_back(id);
            }
        }
    }

    void dispatch() {
        // Bounded like the meshers' batches in flight.
        for (int n = 1 + uniform(16); n > 0 && !queue.empty() && in_flight.size() < 48; n--) {
            const size_t i = size_t(uniform(int(queue.size())));
            const ChunkId id = queue[i];
            queue[i] = queue.back();
            queue.pop_back();
            in_flight.push_back(id);
            in_flight_set.insert(id);
        }
    }

    void result() {
        const size_t i = size_t(uniform(int(in_flight.size())));
        ChunkOutput out;
        out.chunk_id = in_flight[i];
        pages.load(out);
        in_flight[i] = in_flight.back();
        in_flight.pop_back();
        in_flight_set.erase(out.chunk_id);
        results++;
        stale_results += state.scanned_chunk->has(out.chunk_id) ? 0 : 1;
        state.add_new_loaded(out);
    }

    // The frame's destroy check, then (like _process) the frame's results, then the destruction.
    void frame() {
        update(state);
        for (const auto &kv : state.to_destroy_chunk) {
            failures += state.loaded_chunk.has(kv.first) && !state.scanned_chunk->has(kv.first) ? 0 : 1;
        }
        for (int n = uniform(3); n > 0 && !in_flight.empty(); n--) {
            result();
        }
        destroyed += state.to_destroy_chunk.size();
        state.destroy_marked();
        // After compaction (none here): every loaded or dying chunk's rows hide what its coverage says, and fade as
        // its fade says (with the fade off, the rows' fade is never read).
        clock += FRAME_MS;
        state.update_fade(clock);
        state.push_coverage();
        auto check_rows = [&](const ChunkId &p_id, const ChunkOutput &p_out) {
            const MockPages::Row *row = pages.rows.getptr(p_out.quad_offset);
            failures += row && row->hidden == state.hidden_mask(p_id) ? 0 : 1;
            failures += !row || (state.fade_ms == 0 && !state.lod_blend) || row->fade == state.fade_header(p_id) ? 0 : 1;
        };
        for (const auto &kv : state.loaded_chunk) {
            check_rows(kv.first, kv.second);
            if (state.lod_blend) {
                // The incremental borders, as the host was given them = a recompute from scratch.
                const uint64_t full = ChunkBorders::compute(kv.first, [&](const ChunkId &p) { return state.drawn_lod_at(p); });
                const MockPages::Row *row = pages.rows.getptr(kv.second.quad_offset);
                border_mismatches += row && row->fade.borders == full ? 0 : 1;
                band_faces += full != 0 ? 1 : 0;
            }
        }
        for (const auto &kv : state.dying) {
            check_rows(kv.first, kv.second);
            failures += state.loaded_chunk.has(kv.first) ? 1 : 0;
        }
        failures += pages.rows.size() == state.loaded_chunk.size() + state.dying.size() ? 0 : 1;
        if (count && (clock / FRAME_MS) % COUNT_EVERY == 0) {
            count_overlaps_and_holes();
        }
    }

    // The incremental destroy check against the full recompute (which also checks dirty = scan - loaded
    // and leaving = loaded - scan), as if a frame ran now.
    void check_incremental() {
        state.update_destroy();
        failures += state.verify_against_full();
        state.to_destroy_chunk.clear();
        failures += state.stats.verify_mismatches + state.stats.delta_mismatches + state.stats.octree_violations;
    }

    // The dirty set is always the scan minus the loaded chunks.
    void check_dirty() {
        int64_t expected = 0;
        for (const ChunkId &id : *state.scanned_chunk) {
            const bool dirty = !state.loaded_chunk.has(id);
            expected += dirty ? 1 : 0;
            failures += state.dirty_chunk.has(id) == dirty ? 0 : 1;
        }
        failures += int64_t(state.dirty_chunk.size()) == expected ? 0 : 1;
    }

    void step() {
        const int r = uniform(100);
        if (r < 6) {
            publish_scan();
        } else if (r < 16) {
            if (published) {
                take_scan();
            }
        } else if (r < 36) {
            dispatch();
        } else if (r < 75) {
            if (!in_flight.empty()) {
                result();
            }
        } else {
            frame();
        }
        events++;
        check_dirty();
        check_incremental();
    }

    // No new scan: the mesher drains, then the loaded set must be exactly the scan.
    void settle() {
        if (published) {
            take_scan();
        }
        for (int guard = 0; guard < 100000 && (!queue.empty() || !in_flight.empty() || !state.to_destroy_chunk.is_empty() || !state.dying.is_empty() || !state.fades.is_empty());
                guard++) {
            dispatch();
            while (!in_flight.empty()) {
                result();
            }
            frame();
            frame();
        }
        failures += state.dirty_chunk.is_empty() ? 0 : 1;
        failures += state.loaded_chunk.size() == state.scanned_chunk->size() ? 0 : 1;
        failures += state.dying.is_empty() && state.fades.is_empty() ? 0 : 1; // every fade ended
        for (const ChunkId &id : *state.scanned_chunk) {
            failures += state.loaded_chunk.has(id) ? 0 : 1;
        }
    }
};

} // namespace

// I1 of the incremental destroy: after every event the incremental state gives the same to_destroy set
// and stall counts as the full recompute.
TEST_CASE("VoxelState: randomized scans and results, incremental destroy = full recompute") {
    int64_t events = 0;
    for (uint64_t seed = 1; seed <= 4; seed++) {
        Sim sim(seed);
        for (int i = 0; i < 25000 && sim.failures == 0; i++) {
            sim.step();
            if (i % 5000 == 4999) {
                sim.settle();
            }
        }
        CHECK(sim.failures == 0);
        events += sim.events;
        MESSAGE("seed ", seed, ": ", sim.events, " events, ", sim.state.stats.verify_checks, " comparisons, ", sim.state.stats.rescans, " rescans, ", sim.scans_published, " scans (", sim.scans_skipped, " skipped), ", sim.results,
                " results (", sim.stale_results, " stale), ", sim.destroyed, " destroyed, last scan ", sim.state.scanned_chunk->size(), " chunks, ", sim.overlaps, " overlaps, ", sim.holes, " holes");
    }
    CHECK(events >= 100000);
}

namespace {

// Chunks with rows (a fade keeps drawn ones while they fade out).
void load_paged(VoxelState &r_state, MockPages &r_pages, const std::vector<ChunkId> &p_ids) {
    for (const ChunkId &id : p_ids) {
        ChunkOutput out;
        out.chunk_id = id;
        r_pages.load(out);
        r_state.add_new_loaded(out);
    }
}

uint32_t fade_flags(const VoxelState &p_state, const ChunkId &p_id) {
    return p_state.fade_header(p_id).flags;
}

// A chunk loaded and faded in (fade 100 ms, ticks at 100, 200, ...): drawn at p_at.
VoxelState faded_in(MockPages &r_pages, const std::vector<ChunkId> &p_ids, uint32_t p_at) {
    VoxelState state = make_state();
    state.fade_ms = 100;
    scan(state, p_ids);
    load_paged(state, r_pages, p_ids);
    state.update_fade(p_at - 200);
    state.update_fade(p_at - 100);
    state.update_fade(p_at);
    return state;
}

} // namespace

TEST_CASE("LOD fade: a split's child fades in over its parent's sub-cubes from the same tick, then they are hidden") {
    MockPages pages;
    const ChunkId parent(4, 4, 4); // LOD 2
    VoxelState state = faded_in(pages, { parent }, 300);
    CHECK(state.fade_header(parent) == PageFormat::FadeHeader());
    CHECK(state.fades.is_empty());

    const std::vector<ChunkId> children = children_of(parent);
    scan(state, children);
    update(state);
    load_paged(state, pages, { children[0] });
    update(state);
    state.update_fade(350); // mid-tick: the child waits, the parent draws the place whole
    CHECK(fade_flags(state, children[0]) == PageFormat::FADE_PENDING);
    CHECK(state.hidden_mask(parent) == 0);
    CHECK(state.fade_header(parent).out_mask == 0);

    state.update_fade(400);
    const uint64_t bits = ChunkMath::subcube_bits(parent, children[0]);
    CHECK(fade_flags(state, children[0]) == PageFormat::FADE_IN);
    CHECK(state.fade_header(parent).out_mask == bits);
    CHECK(state.fade_header(parent).stamp == state.fade_header(children[0]).stamp); // the complementary dither
    CHECK(state.hidden_mask(parent) == 0); // fading, not hidden yet

    state.update_fade(500);
    CHECK(state.fade_header(children[0]) == PageFormat::FadeHeader());
    CHECK(state.fade_header(parent) == PageFormat::FadeHeader());
    CHECK(state.hidden_mask(parent) == bits);
}

TEST_CASE("LOD fade: a merge fades the parent in and its destroyed children out from the same tick") {
    MockPages pages;
    const std::vector<ChunkId> children = children_of(PARENT);
    VoxelState state = faded_in(pages, children, 300);
    scan(state, { PARENT });
    update(state);
    load_paged(state, pages, { PARENT });
    update(state);
    CHECK(state.to_destroy_chunk.size() == 8);
    state.destroy_marked(); // out of the loaded set (the rule's), still drawn
    CHECK(state.loaded_chunk.size() == 1);
    CHECK(state.dying.size() == 8);
    CHECK(pages.rows.size() == 9);

    state.update_fade(400);
    CHECK(fade_flags(state, PARENT) == PageFormat::FADE_IN);
    for (const ChunkId &child : children) {
        CHECK(state.fade_header(child).out_mask == ~uint64_t(0));
        CHECK(state.fade_header(child).stamp == state.fade_header(PARENT).stamp);
    }
    state.update_fade(500);
    CHECK(state.dying.is_empty());
    CHECK(pages.rows.size() == 1);
    CHECK(state.fade_header(PARENT) == PageFormat::FadeHeader());
    CHECK(state.fades.is_empty());
}

TEST_CASE("LOD fade: a split undone draws the parent whole at once, its children fade out") {
    MockPages pages;
    const ChunkId parent(4, 4, 4);
    VoxelState state = faded_in(pages, { parent }, 300);
    const std::vector<ChunkId> children = children_of(parent);
    scan(state, children);
    update(state);
    load_paged(state, pages, { children[0] });
    update(state);
    state.update_fade(400);
    state.update_fade(500);
    CHECK(state.hidden_mask(parent) == ChunkMath::subcube_bits(parent, children[0]));

    scan(state, { parent });
    update(state);
    state.update_fade(520); // mid-tick: needed whole again, shown at once
    CHECK(state.hidden_mask(parent) == 0);
    CHECK(state.to_destroy_chunk.has(children[0]));
    state.destroy_marked();
    state.update_fade(600);
    CHECK(state.fade_header(children[0]).out_mask == ~uint64_t(0));
    state.update_fade(700);
    CHECK(state.dying.is_empty());
    CHECK(state.fades.is_empty());
}

TEST_CASE("LOD fade: a dying chunk meshed again is drawn at once; an edited drawn chunk stays drawn") {
    MockPages pages;
    const std::vector<ChunkId> children = children_of(PARENT);
    VoxelState state = faded_in(pages, children, 300);
    scan(state, { PARENT });
    update(state);
    load_paged(state, pages, { PARENT });
    update(state);
    state.destroy_marked();
    CHECK(state.dying.has(children[0]));
    scan(state, children);
    load_paged(state, pages, { children[0] }); // back in the scan and meshed while it faded out
    CHECK_FALSE(state.dying.has(children[0]));
    CHECK(state.loaded_chunk.has(children[0]));
    CHECK(pages.rows.size() == 1 + 8); // its old rows released, the new ones in
    // Drawn at once, as its dying copy was: pending, it left a hole until the next tick, then faded in over nothing
    // (the black chunks flying up and down).
    CHECK(fade_flags(state, children[0]) == 0);
    state.push_coverage();
    const MockPages::Row *again = pages.rows.getptr(state.loaded_chunk[children[0]].quad_offset);
    CHECK((again && again->fade == PageFormat::FadeHeader()));

    // An edit re-meshes a drawn chunk: its new rows (pending from the emit pass) get its header, drawn.
    const ChunkOutput before = state.loaded_chunk[PARENT];
    state.update_fade(400);
    state.update_fade(500);
    CHECK(state.fade_header(PARENT) == PageFormat::FadeHeader());
    state.push_coverage();
    load_paged(state, pages, { PARENT });
    state.push_coverage();
    const MockPages::Row *row = pages.rows.getptr(state.loaded_chunk[PARENT].quad_offset);
    CHECK((row && row->fade == PageFormat::FadeHeader()));
    CHECK_FALSE(pages.rows.has(before.quad_offset));
}

// The same with the LOD fade: the incremental destroy still equals the recompute (the fade only delays what the rule
// shows), the rows' headers follow the state, every fade ends once the camera stops, and the fade draws no more two
// LODs in one place than the rule alone (only cross-fades, which this count leaves out) nor leaves more holes than the
// tick it waits.
TEST_CASE("LOD fade: randomized scans and results over the rule: same destroy, headers follow, fades paired") {
    for (uint64_t seed = 1; seed <= 2; seed++) { // two Sims a seed: the suite's time budget
        Sim off(seed);
        Sim on(seed, 50);
        off.count = on.count = true;
        for (int i = 0; i < 25000 && off.failures == 0 && on.failures == 0; i++) {
            off.step();
            on.step();
            if (i % 5000 == 4999) {
                off.settle();
                on.settle();
            }
        }
        CHECK(off.failures == 0);
        CHECK(on.failures == 0);
        CHECK(on.state.stats.fades_started > 0);
        CHECK(on.state.stats.fades_dying > 0);
        // A sub-cube fades out only with what fades in over it (fade_paired): the rare exceptions are pairs whose new
        // side was destroyed during the tick. Unpaired sub-cubes wait drawn, a little more overlap than the rule alone.
        CHECK(on.unpaired_loaded * 1000 < on.state.stats.fades_started);
        CHECK(on.overlaps * 100 <= off.overlaps * 115);
        MESSAGE("seed ", seed, ": overlaps ", off.overlaps, " off, ", on.overlaps, " on; holes ", off.holes, " off, ", on.holes, " on; ", on.state.stats.fades_started, " fades, ", on.state.stats.fades_dying, " dying; unpaired fade-outs: ", on.unpaired_loaded, " sub-cube sets, ", on.unpaired_dying, " dying chunks (to nothing)");
    }
}

// LOD blend: every loaded chunk's border codes, kept up to date per change, equal the recompute from scratch at every
// frame, with the fade off and on (pending chunks, hidden and fading sub-cubes, dying chunks).
TEST_CASE("LOD blend: randomized scans and results, incremental borders = recompute") {
    for (uint32_t fade_ms : { 0u, 50u }) {
        Sim sim(7, fade_ms, true);
        for (int i = 0; i < 6000 && sim.failures == 0 && sim.border_mismatches == 0; i++) {
            sim.step();
            if (i % 2000 == 1999) {
                sim.settle();
            }
        }
        CHECK(sim.failures == 0);
        CHECK(sim.border_mismatches == 0);
        CHECK(sim.band_faces > 0);
        CHECK(sim.state.stats.borders_changed > 0);
        MESSAGE("fade ", fade_ms, " ms: ", sim.state.stats.borders_changed, " border changes, ", sim.band_faces, " chunk-frames with borders");
    }
}

// A chunk meshed again gets fresh rows (no borders from the emit pass): with the fade off its header must still be
// rewritten, or its blend is lost until a neighbour changes LOD.
TEST_CASE("LOD blend: a chunk meshed again with the fade off gets its borders back") {
    MockPages pages;
    VoxelState state = make_state();
    state.lod_blend = true;
    const ChunkId parent(4, 4, 4); // LOD 2, split
    const ChunkId coarse(12, 4, 4); // LOD 2, across the +x faces of the children at x = 6
    std::vector<ChunkId> ids = children_of(parent);
    ids.push_back(coarse);
    scan(state, ids);
    load_paged(state, pages, ids);
    update(state);
    state.push_coverage();
    const ChunkId fine(6, 6, 6); // LOD 1, spans 4..8
    // Past its +x face, the coarse chunk spans y and z 0..8: the cells of index -1, 0 and 1 there (2 is past it, empty).
    uint64_t plus_x = 0;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            plus_x |= uint64_t(1) << ChunkBorders::cell(2, j, k);
        }
    }
    const MockPages::Row *row = pages.rows.getptr(state.loaded_chunk[fine].quad_offset);
    CHECK((row && row->fade.borders == plus_x));

    load_paged(state, pages, { fine }); // an edit meshes it again
    state.push_coverage();
    row = pages.rows.getptr(state.loaded_chunk[fine].quad_offset);
    CHECK((row && row->fade.borders == plus_x));
}
