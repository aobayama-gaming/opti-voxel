#include "test_common.hpp"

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

namespace {

bool pending(const VoxelState &p_state, const ChunkId &p_id) {
    const ChunkFade *fade = p_state.fades.getptr(p_id);
    return fade && fade->pending();
}

bool fading_in_from(const VoxelState &p_state, const ChunkId &p_id, uint32_t p_ms) {
    const PageFormat::FadeHeader h = p_state.fade_header(p_id);
    return h.flags == PageFormat::FADE_IN && h.in_ms == p_ms;
}

} // namespace

TEST_CASE("LOD fade: a split's replacements wait for their whole octant, then cross-fade with it") {
    VoxelState state = make_state();
    state.fade_ms = 100;
    const ChunkId parent(4, 4, 4); // LOD 2
    load(state, { parent });
    CHECK(state.update_fade(0) == false);
    CHECK(fading_in_from(state, parent, 0)); // landed over nothing: fades in
    CHECK(state.update_fade(100) == false);
    CHECK(state.fade_header(parent) == PageFormat::FadeHeader());
    CHECK(state.fades.is_empty());

    // Octant 0 split twice: 8 LOD-0 chunks, the 7 other octants one LOD-1 chunk each.
    const std::vector<ChunkId> children = children_of(parent);
    const std::vector<ChunkId> grandchildren = children_of(children[0]);
    std::vector<ChunkId> scanned(children.begin() + 1, children.end());
    scanned.insert(scanned.end(), grandchildren.begin(), grandchildren.end());
    scan(state, scanned);
    update(state);

    load(state, std::vector<ChunkId>(grandchildren.begin(), grandchildren.end() - 1));
    state.update_fade(200);
    for (size_t i = 0; i + 1 < grandchildren.size(); i++) {
        CHECK(pending(state, grandchildren[i])); // octant 0 still waits on one of them
    }
    CHECK(state.fade_header(parent).out_mask == 0);
    CHECK(state.hidden_mask(parent) == 0); // drawn whole over its pending replacements

    load(state, std::vector<ChunkId>(children.begin() + 1, children.end()));
    state.update_fade(210);
    for (size_t i = 1; i < children.size(); i++) {
        CHECK(fading_in_from(state, children[i], 210));
    }
    PageFormat::FadeHeader h = state.fade_header(parent);
    CHECK(h.out_mask == 0xFEu); // the same stamp: the complementary dither
    CHECK(h.out_ms[1] == 210);
    CHECK(h.out_ms[7] == 210);
    CHECK(state.hidden_mask(parent) == 0); // fading, not hidden yet
    CHECK(pending(state, grandchildren[0]));

    load(state, { grandchildren.back() });
    state.update_fade(250);
    for (const ChunkId &g : grandchildren) {
        CHECK(fading_in_from(state, g, 250));
    }
    h = state.fade_header(parent);
    CHECK(h.out_mask == 0xFFu);
    CHECK(h.out_ms[0] == 250);
    // Covered, no longer stalled, but kept while it fades out.
    CHECK(state.stalled.is_empty());
    update(state);
    CHECK_FALSE(state.to_destroy_chunk.has(parent));

    CHECK(state.update_fade(309) == false);
    CHECK(state.hidden_mask(parent) == 0);
    CHECK(state.update_fade(310) == false); // octants 1..7 faded out: hidden; still held for octant 0
    CHECK(state.hidden_mask(parent) == Subcube::octants_bits(0xFEu));
    CHECK(state.fade_header(parent).out_mask == 1u);
    CHECK(state.fade_header(children[1]) == PageFormat::FadeHeader());
    update(state);
    CHECK_FALSE(state.to_destroy_chunk.has(parent));
    CHECK(state.update_fade(350) == true); // the hold ends
    CHECK(state.hidden_mask(parent) == ~uint64_t(0));
    update(state);
    CHECK(state.to_destroy_chunk.has(parent));
    CHECK(state.to_destroy_chunk.size() == 1);
}

// A split whose replacements never land (a coarser chunk is scanned instead): nothing fades out of the parent, it stays
// drawn until the coarser chunk replaces it.
TEST_CASE("LOD fade: a split abandoned before any replacement landed keeps the parent drawn") {
    VoxelState state = make_state();
    state.fade_ms = 100;
    const ChunkId parent(4, 4, 4); // LOD 2
    load(state, { parent });
    state.update_fade(0);
    state.update_fade(100);
    scan(state, children_of(parent));
    update(state);
    scan(state, { ChunkMath::get_parent_from_child(parent) });
    update(state);
    state.update_fade(110);
    CHECK(state.fade_header(parent).out_mask == 0);
    state.update_fade(300);
    CHECK(state.hidden_mask(parent) == 0);
}

// An octant's fade-out ends from the full clock: an update after more than the 16-bit stamps' range still ends it.
TEST_CASE("LOD fade: a fade-out ends after a pause longer than the 16-bit stamps' range") {
    VoxelState state = make_state();
    state.fade_ms = 100;
    const ChunkId parent(4, 4, 4);
    load(state, { parent });
    state.update_fade(0);
    state.update_fade(100);
    const std::vector<ChunkId> children = children_of(parent);
    scan(state, children);
    update(state);
    load(state, children);
    state.update_fade(200);
    CHECK(state.fade_header(parent).out_mask == 0xFFu);
    CHECK(state.update_fade(200 + 65536 + 50) == true); // 16 bits read 50 ms in; the clock says it ended
    CHECK(state.fade_header(parent).out_mask == 0);
}

TEST_CASE("LOD fade: a merge fades the parent in over its children, kept until they faded out") {
    VoxelState state = make_state();
    state.fade_ms = 100;
    const std::vector<ChunkId> children = children_of(PARENT);
    scan(state, children);
    load(state, children);
    state.update_fade(0);
    state.update_fade(100);
    scan(state, { PARENT });
    update(state);
    load(state, { PARENT });
    CHECK(pending(state, PARENT)); // not drawn before its stamp
    CHECK(state.update_fade(1000) == false);
    CHECK(fading_in_from(state, PARENT, 1000));
    for (const ChunkId &child : children) {
        const PageFormat::FadeHeader h = state.fade_header(child);
        CHECK(h.out_mask == 0xFFu);
        CHECK(h.out_ms[3] == 1000);
    }
    update(state);
    CHECK(state.to_destroy_chunk.is_empty());
    CHECK(state.update_fade(1099) == false);
    CHECK(state.update_fade(1100) == true);
    update(state);
    CHECK(state.to_destroy_chunk.size() == 8);
    state.destroy_marked();
    CHECK(state.fade_header(PARENT) == PageFormat::FadeHeader());
    CHECK(state.fades.is_empty());
}

TEST_CASE("LOD fade: a split undone draws the parent whole again over its children fading out") {
    VoxelState state = make_state();
    state.fade_ms = 100;
    load(state, { PARENT });
    scan(state, { PARENT });
    state.update_fade(0);
    state.update_fade(100);
    const std::vector<ChunkId> children = children_of(PARENT);
    scan(state, children);
    load(state, { children[0], children[1] });
    state.update_fade(200);
    CHECK(state.fade_header(PARENT).out_mask == 3u);
    state.update_fade(300); // octants 0 and 1 hidden; the hold ends, the stall keeps it
    CHECK(state.hidden_mask(PARENT) == Subcube::octants_bits(3u));

    scan(state, { PARENT });
    update(state);
    state.update_fade(310);
    CHECK(state.hidden_mask(PARENT) == 0);
    CHECK(state.fade_header(PARENT) == PageFormat::FadeHeader());
    CHECK(state.fade_header(children[0]).out_mask == 0xFFu);
    CHECK(state.fade_header(children[0]).out_ms[0] == 310);
    update(state);
    CHECK(state.to_destroy_chunk.is_empty());
    CHECK(state.update_fade(410) == true);
    update(state);
    CHECK(state.to_destroy_chunk.size() == 2);
}

TEST_CASE("LOD fade: off, chunks are drawn at once and stalled ones hide each covered sub-cube") {
    VoxelState state = make_state();
    load(state, { PARENT });
    const std::vector<ChunkId> children = children_of(PARENT);
    scan(state, children);
    load(state, { children[0] });
    CHECK(state.update_fade(0) == false);
    CHECK(state.fades.is_empty());
    CHECK(state.fade_header(children[0]) == PageFormat::FadeHeader());
    CHECK(state.hidden_mask(PARENT) == ChunkMath::subcube_bits(PARENT, children[0]));
}

TEST_CASE("LOD fade: fade stamps wrap with the clock") {
    VoxelState state = make_state();
    state.fade_ms = 100;
    load(state, { PARENT });
    const std::vector<ChunkId> children = children_of(PARENT);
    scan(state, children);
    load(state, children);
    const uint32_t t0 = 0xFFFFFFC0u; // 64 ms before the 32-bit clock wraps
    state.update_fade(t0);
    CHECK(state.fade_header(PARENT).out_ms[0] == uint16_t(t0));
    CHECK(state.update_fade(t0 + 99) == false);
    CHECK(state.update_fade(t0 + 100) == true);
    CHECK(state.hidden_mask(PARENT) == ~uint64_t(0));
    CHECK(state.fades.size() == 1); // the parent's expired octants; the children are drawn whole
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

// The rows of the chunks as the GPU holds them: each output is a fresh row range (its serial in quad_offset) whose
// header is the emit pass's (nothing hidden, pending) until set_header writes it, and is gone once released.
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
    void set_header(const ChunkOutput &p_chunk, uint64_t p_hidden, const PageFormat::FadeHeader &p_fade) override {
        rows[p_chunk.quad_offset] = Row{ p_hidden, p_fade };
    }
};

struct Sim {
    std::mt19937_64 rng;
    MockPages pages;
    VoxelState state;
    double camera[3] = { 0.0, 0.0, 0.0 };
    double split = 2.0;
    uint32_t clock = 0; // the fade clock (ms): FRAME_MS a frame
    static constexpr uint32_t FRAME_MS = 7;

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

    explicit Sim(uint64_t p_seed, uint32_t p_fade_ms = 0) :
            rng(p_seed) {
        state.set_max_lod(SIM_MAX_LOD);
        state.verify = true;
        state.fade_ms = p_fade_ms;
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
        // After compaction (none here): every loaded chunk's rows hide what its coverage says, and fade as its fade says
        // (with the fade off, the rows' fade is never read).
        clock += FRAME_MS;
        state.update_fade(clock);
        state.push_coverage();
        for (const auto &kv : state.loaded_chunk) {
            const MockPages::Row *row = pages.rows.getptr(kv.second.quad_offset);
            failures += row && row->hidden == state.hidden_mask(kv.first) ? 0 : 1;
            failures += !row || state.fade_ms == 0 || row->fade == state.fade_header(kv.first) ? 0 : 1;
        }
        failures += pages.rows.size() == state.loaded_chunk.size() ? 0 : 1;
        for (const auto &kv : state.fades) {
            failures += state.loaded_chunk.has(kv.first) ? 0 : 1;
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
        for (int guard = 0; guard < 100000 && (!queue.empty() || !in_flight.empty() || !state.to_destroy_chunk.is_empty() || !state.fades.is_empty());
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
                " results (", sim.stale_results, " stale), ", sim.destroyed, " destroyed, last scan ", sim.state.scanned_chunk->size(), " chunks");
    }
    CHECK(events >= 100000);
}

// The same with the LOD fade: the holds keep the incremental destroy equal to the recompute, the rows' fade headers
// follow the state, and once the camera stops every fade ends (nothing left pending or held, the loaded set = the scan).
TEST_CASE("LOD fade: randomized scans and results, incremental destroy = full recompute, every fade ends") {
    for (uint64_t seed = 1; seed <= 3; seed++) {
        Sim sim(seed, 50);
        for (int i = 0; i < 20000 && sim.failures == 0; i++) {
            sim.step();
            if (i % 5000 == 4999) {
                sim.settle();
                CHECK(sim.state.fades.is_empty());
            }
        }
        CHECK(sim.failures == 0);
        CHECK(sim.state.stats.fades_started > 0);
        CHECK(sim.state.stats.fade_holds > 0);
        MESSAGE("seed ", seed, ": ", sim.events, " events, ", sim.state.stats.fades_started, " fades, ", sim.state.stats.fade_holds, " holds");
    }
}
