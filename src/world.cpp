#include "world.hpp"

#include "trace.hpp"

#include "ov/executor.hpp"
#include "ov/json.hpp"
#include "ov/math.hpp"
#include "ov/on_error.hpp"

#include <cmath>
#include <map>
#include <utility>

namespace ov {

namespace {

// A frame() section: its time goes to its stat and, while tracing, to a "terrain" span of the same name.
class Section {
public:
    Section(TimingStat &r_stat, const char *p_name) :
            stat(r_stat), span("terrain", p_name), t0(now_usec()) {}
    ~Section() { stat.add(now_usec() - t0); }
    Section(const Section &) = delete;
    Section &operator=(const Section &) = delete;

private:
    TimingStat &stat;
    const Trace::Scope span;
    const uint64_t t0;
};

// A planet's +y pole less the flat datum (LOD0 voxels): where the flat world's voxel 0 goes, so the poses made for its
// datum stand the same over the pole (start's default origin, scene_shift).
VoxelPos pole_lift(const BaseSurface &p_planet, double p_voxel_size) {
    return p_planet.tangent_point(0, 0) - VoxelPos(0, std::llround(BaseSurface::DATUM_M / p_voxel_size), 0);
}

// The render position (metres) of LOD0 voxel p_voxel, the render origin at p_origin, in double.
void render_m(const VoxelPos &p_voxel, const VoxelPos &p_origin, double p_voxel_size, double r_pos[3]) {
    r_pos[0] = double(p_voxel.x - p_origin.x) * p_voxel_size;
    r_pos[1] = double(p_voxel.y - p_origin.y) * p_voxel_size;
    r_pos[2] = double(p_voxel.z - p_origin.z) * p_voxel_size;
}

} // namespace

World::World() :
        sdf(std::make_unique<SDFCascade>()) {}

World::~World() {
    stop();
}

str World::Settings::validate() const {
    if (discoverer_mode < 0 || discoverer_mode > 1) {
        return format("discoverer_mode %d: expected 0 (CPU) or 1 (GPU).", discoverer_mode);
    }
    if (!(chunk_param.skirt_depth >= 0.0f)) {
        return "skirt_depth must not be negative.";
    }
    for (const int64_t v : { world_origin_request.x, world_origin_request.y, world_origin_request.z }) {
        if (v > WorldCoord::MAX_ABS_ORIGIN_VOXEL || v < -WorldCoord::MAX_ABS_ORIGIN_VOXEL) {
            return "world_origin must be within +-2^60 voxels.";
        }
    }
    if (!(rebase_distance_m >= 0.0f)) {
        return "rebase_distance_m must be >= 0.";
    }
    if (lod_blend_cells < 0 || lod_blend_cells > GPUDirectMesher::MAX_LOD_BLEND_CELLS) {
        return ov::format("lod_blend_cells must be in [0, %d].", GPUDirectMesher::MAX_LOD_BLEND_CELLS);
    }
    if (!(lod_fade_s >= 0.0f && lod_fade_s <= 10.0f)) {
        return "lod_fade_s must be in [0, 10].";
    }
    // The remembered view axis lags the camera's by up to RESCAN_TURN_DEG: a smaller margin would leave the frustum's
    // edge outside the cone.
    if (!(lod_view_margin_deg >= ChunkDiscoverer::RESCAN_TURN_DEG && lod_view_margin_deg <= 180.0f)) {
        return format("lod_view_margin_deg must be in [%d, 180].", int(ChunkDiscoverer::RESCAN_TURN_DEG));
    }
    if (std::isnan(lod_view_memory_m)) {
        return "lod_view_memory_m must be a number.";
    }
    if (direct.max_batches_per_frame < 1 || direct.max_batches_per_frame > GPUDirectMesher::MAX_BATCHES_PER_FRAME) {
        return format("direct batches_per_frame must be in [1, %d].", int(GPUDirectMesher::MAX_BATCHES_PER_FRAME));
    }
    if (!(direct.gpu_budget_ms >= 0.0f)) {
        return "direct gpu_budget_ms must be >= 0 (0: no budget).";
    }
    return str();
}

bool World::fail(const str &p_error) {
    error = p_error;
    OV_ERR_PRINT("World: " + p_error);
    return false;
}

bool World::load_world() {
    OV_ERR_FAIL_COND_V_MSG(started, false, "World: the world is set before start.");
    if (content_read && config.world_path == content_path && config.world_json == content_json && config.world_dir == content_dir) {
        return true;
    }
    WorldFile loaded;
    const str err = config.world_json.empty() ? WorldFile::load(config.world_path.empty() ? str(WorldFile::DEFAULT_PATH) : config.world_path, loaded)
                                              : WorldFile::parse_text(config.world_json, config.world_dir, loaded);
    if (!err.empty()) {
        return fail(err);
    }
    content = loaded;
    content_path = config.world_path;
    content_json = config.world_json;
    content_dir = config.world_dir;
    content_read = true;
    config.chunk_param.voxel_size = float(content.voxel_m);
    return true;
}

bool World::start(const Projection &p_projection, const Hosts &p_hosts, const Float3 *p_camera_pos, const Float3 *p_camera_forward,
        double p_camera_far_m) {
    ChunkParam &chunk_param = config.chunk_param;
    OV_ERR_FAIL_COND_V_MSG(started, false, "World: already started.");
    error = str();
    if (const str err = config.validate(); !err.empty()) {
        return fail(err);
    }
    if (!load_world()) {
        return false;
    }
    const int lod_numbers = content.lods;
    // One chunk-id unit is half a LOD0 chunk, a whole number of voxels.
    if (chunk_param.chunk_voxel_dimension() % 2 != 0) {
        return fail("chunk_size - 2 * skirt_size must be even.");
    }
    if (lod_numbers < 1 || lod_numbers > ChunkMath::MAX_LOD_NUMBERS) {
        return fail("lod_numbers out of range.");
    }
    // The mesher needs the main device. Without one (headless, the Compatibility renderer) the page pool would
    // dereference null on the device's thread: the terrain stays empty instead.
    if (p_hosts.device == nullptr) {
        return fail("no GPU device (headless or the Compatibility renderer): the terrain is disabled.");
    }
    if (p_hosts.pages == nullptr) {
        return fail("no host to draw the mesher's output.");
    }
    hosts = p_hosts;

    started = true;
    start_usec = now_usec();

    chunk_param.origin_chunk = start_origin();
    if (chunk_param.origin_voxel() != config.world_origin_request) {
        VLOG(1, "World: world origin at ", WorldCoord::to_string(chunk_param.origin_voxel()), " voxels");
    }
    world_origin_chunk = chunk_param.origin_chunk;

    sdf->set_world(content); // the climate parsed and checked by configure() (get_world_error)
    sdf->set_stream_sources(config.archetype_stream);
    sdf->specialize = config.specialize_shaders;
    if (has_start_edits) {
        sdf->set_edits(start_edits); // replayed by configure() (an edit refused: get_world_error)
    }
    const float min_skirt = sdf->min_skirt_depth(chunk_param, lod_numbers);
    if (chunk_param.skirt_depth < min_skirt) {
        VLOG(1, "World: skirt_depth raised from ", chunk_param.skirt_depth, " to ", min_skirt, " voxels (the terrain's band steps)");
        chunk_param.skirt_depth = min_skirt;
    }
    {
        OV_TRACE("world", "start_configure");
        sdf->configure(chunk_param, lod_numbers);
    }
    // A refused planet, climate or species: no world was configured.
    if (const str err = sdf->get_world_error(); !err.empty()) {
        started = false;
        return fail(err);
    }
    sdf->set_walk_verify(config.walk_verify);
    if (config.walk_gpu) {
        sdf->start_field_gpu(chunk_param); // attached by sdf->poll() once its device is ready
    }

    state.set_max_lod(lod_numbers);
    state.verify = config.destroy_verify;
    state.fade_ms = uint32_t(std::lround(double(config.lod_fade_s) * 1000.0));
    state.lod_blend = config.lod_blend_cells > 0; // the borders the page shader blends the coarse normals by

    OV_TRACE("world", "start_discoverer");
    chunk_discoverer = new ChunkDiscoverer();
    chunk_discoverer->set_config(chunk_param, sdf.get());
    if (config.discoverer_mode != 0 && points_gpu == nullptr) {
        points_gpu = LocalGpuThread::create();
    }
    chunk_discoverer->set_gpu(config.discoverer_mode != 0 ? points_gpu.get() : nullptr);
    chunk_discoverer->set_compare(config.discovery_compare);
    // The pixel error is measured against the camera's vertical FOV and the 3D render's height. The view cone holds the
    // frustum: its half-angle is the half-FOV along the screen diagonal.
    const float fov_rad = p_projection.fov_rad > 0.0f ? p_projection.fov_rad : ov::deg_to_rad(75.0f);
    // The view loads LODs [0, lod_view_max]: the cascade keeps the engine's levels, the coarsest chunks are this LOD's.
    const int view_lods = config.lod_view_max >= 0 ? ov::min(lod_numbers, config.lod_view_max + 1) : lod_numbers;
    chunk_discoverer->setup_lod(view_lods, config.lod_pixel_error, p_projection.viewport_height, fov_rad, config.lod_pixel_error_back,
            ChunkMath::view_cone_half_angle(fov_rad, p_projection.aspect, ov::deg_to_rad(config.lod_view_margin_deg)),
            config.lod_pixel_errors);
    chunk_discoverer->set_view_memory(config.lod_view_memory_m);
    // The far plane is a depth along the view axis: the farthest point drawn is at the frustum's corners.
    far_reach = 1.0 / std::cos(double(ChunkMath::view_cone_half_angle(fov_rad, p_projection.aspect, 0.0f)));
    chunk_discoverer->start();

    {
        OV_TRACE("world", "start_mesher");
        direct_mesher = new GPUDirectMesher();
        GPUDirectMesher::Settings direct = config.direct;
        direct.lod_blend_cells = config.lod_blend_cells;
        direct_mesher->initialize(sdf.get(), chunk_param, lod_numbers, hosts.device, hosts.pages, direct, std::exchange(reused_pages, nullptr));
        direct_mesher->set_debug_view(config.debug_view);
    }
    last_dispatch_times = DispatchTimes(); // the new mesher's start from 0
    if (content.weather.on) {
        // The table and the spec stay as they are while the world runs (configure is before start).
        const Climate::Table *climate = sdf->get_climate();
        const SDFCascade *cascade = sdf.get();
        Weather::ForcingFn forcing;
        if (climate != nullptr) {
            forcing = [climate, cascade](const VoxelPos &p_voxel, int p_m) { return Weather::forcing_at(*climate, cascade->program(), p_voxel, p_m); };
        }
        weather = std::make_unique<Weather>(content.weather, sdf->get_base(), double(chunk_param.voxel_size), content.seed, forcing);
    }
    // Only for a host that draws them (binds their textures).
    if (content.atmosphere && hosts.atmosphere_textures) {
        atmosphere = new Atmosphere();
        atmosphere->start(hosts.device, sdf->get_base(), double(chunk_param.voxel_size), sdf->ground_top_m(), content.atmosphere_scale,
                hosts.atmosphere_textures, content.atmosphere_density, content.atmosphere_tint);
        // The clouds are the weather's: none without it (a flat world, a torus, "weather" off).
        if (content.clouds && weather && hosts.cloud_textures) {
            clouds = new Clouds();
            const double vm = double(chunk_param.voxel_size);
            const CloudLayer layer = content.cloud_top_m > 0.0 ? CloudLayer::between(content.cloud_bottom_m, content.cloud_top_m, vm)
                                                               : CloudLayer::for_base(sdf->get_base().curvature_radius_m(vm), sdf->ground_top_m(), vm, content.atmosphere_scale);
            clouds->start(hosts.device, atmosphere, sdf->get_base(), vm, layer, weather->grid(), hosts.cloud_textures);
        }
    }

    if (p_camera_pos != nullptr && p_camera_forward != nullptr) {
        chunk_discoverer->set_camera(ChunkMath::chunk_at_render(*p_camera_pos, config.chunk_param), *p_camera_forward, p_camera_far_m * far_reach, config.lod_view_min);
        last_load_centre = *p_camera_pos;
        has_camera = true;
    }
    VLOG(1, "World: started");
    return true;
}

int World::add_instance(int p_type, const VoxelPos &p_anchor, const float *p_rotation, const float *p_params, int p_op, float p_k) {
    const int id = sdf->add_instance(p_type, p_anchor, p_rotation, p_params, p_op, p_k);
    if (id >= 0) {
        _apply_instance_edit();
    }
    return id;
}

int World::type_index(const str &p_name) const {
    return started ? sdf->get_library().find(p_name) : -1;
}

str World::save_edits(const str &p_path) const {
    return WorldFile::save_edits(p_path, live_edits());
}

bool World::remove_instance(int p_id) {
    const bool ok = sdf->remove_instance(p_id);
    if (ok) {
        _apply_instance_edit();
    }
    return ok;
}

bool World::move_instance(int p_id, const VoxelPos &p_anchor, const float *p_rotation) {
    const bool ok = sdf->move_instance(p_id, p_anchor, p_rotation);
    if (ok) {
        _apply_instance_edit();
    }
    return ok;
}

void World::_apply_instance_edit() {
    const uint64_t t0 = now_usec();
    const VoxelBox &box = sdf->last_edit_box();
    if (!box.valid) {
        return;
    }
    // The loaded chunks whose samples the edit can change: their box grown by the locality margin at
    // their LOD meets the edit's region.
    std::vector<ChunkId> remesh;
    for (const auto &kv : state.loaded_chunk) {
        if (sdf->edit_affects_chunk(kv.first)) {
            remesh.push_back(kv.first);
        }
    }
    if (direct_mesher) {
        direct_mesher->remesh_chunks(remesh);
    }
    if (chunk_discoverer) {
        chunk_discoverer->invalidate(box);
    }
    destroy_dirty = true;
    edit_stats.edits++;
    edit_stats.remesh_last = int64_t(remesh.size());
    edit_stats.remesh_total += int64_t(remesh.size());
    edit_stats.apply.add(now_usec() - t0);
}

void World::_record_dispatch_times(const DispatchTimes &p_now) {
    process_stats.gate_admit.add(p_now.gate_admit - last_dispatch_times.gate_admit);
    process_stats.build_lists.add(p_now.build_lists - last_dispatch_times.build_lists);
    process_stats.record_bytes.add(p_now.record_bytes - last_dispatch_times.record_bytes);
    last_dispatch_times = p_now;
}

void World::frame(const Float3 *p_camera_pos, const Float3 *p_camera_forward, double p_camera_far_m, const Float3 *p_load_centre) {
    if (!started) {
        return;
    }
    if (error.empty() && direct_mesher != nullptr && direct_mesher->has_failed()) {
        fail("the mesher's passes failed to compile: nothing is drawn.");
    }

    Section total(process_stats.process_total, "process");
    state.frame = exec_time;
    ov::executor().pump(); // an inline executor's queued tasks and woken workers (a threaded one runs them itself)
    {
        Section section(process_stats.stream_poll, "stream_poll");
        sdf->poll(); // an edit's rebuilt index base, the streamed keys computed since the last frame (before the meshers ask)
    }

    if (p_camera_pos != nullptr && p_camera_forward != nullptr) {
        const Float3 &centre = p_load_centre != nullptr ? *p_load_centre : *p_camera_pos;
        chunk_discoverer->set_camera(ChunkMath::chunk_at_render(centre, config.chunk_param), *p_camera_forward, p_camera_far_m * far_reach, config.lod_view_min);
        last_load_centre = centre;
        has_camera = true;
    }
    if (weather) {
        const bool landed = weather->update(now_usec());
        Weather::Sample here;
        if (p_camera_pos != nullptr) {
            const double camera[3] = { double(p_camera_pos->x), double(p_camera_pos->y), double(p_camera_pos->z) };
            wind_at_camera = weather_at(camera, here) ? here.wind_mps : Float3();
        }
        if (clouds) {
            // The noises drift at the weather's pace: its wind times its time scale.
            const float k = float(content.weather.time_scale);
            clouds->set_weather(*weather, Float3{ wind_at_camera.x * k, wind_at_camera.y * k, wind_at_camera.z * k }, landed);
        }
    }
    if (atmosphere && p_camera_pos != nullptr) {
        const BaseSurface::Render base = base_render();
        atmosphere->frame(*p_camera_pos, sun, base);
        if (clouds) {
            clouds->frame(*p_camera_pos, sun, base, render_origin_voxel());
        }
    }

    {
        Section section(process_stats.scan_ingest, "scan_ingest");
        std::unique_ptr<LODHashSet> new_scanned_chunk;
        std::unique_ptr<ScanDelta> scan_delta;
        if (chunk_discoverer->get_scanned_chunks(new_scanned_chunk, scan_delta, scan_view)) {
            scan_received = true;
            destroy_dirty = true;
            {
                Section apply(process_stats.scan_apply, "scan_apply");
                state.add_scan_chunk(std::move(new_scanned_chunk), *scan_delta);
            }
            direct_mesher->send_chunk(state.dirty_chunk, scan_view);
        }
    }

    // Only a new scan or new results change what can be destroyed.
    if (destroy_dirty) {
        destroy_dirty = false;
        {
            Section section(process_stats.destroy_from_scan, "destroy_from_scan");
            state.update_destroy();
        }
        if (config.destroy_verify) {
            int64_t mismatches = 0;
            {
                Section section(process_stats.destroy_verify, "destroy_verify");
                mismatches = state.verify_against_full();
            }
            if (mismatches > 0) {
                OV_ERR_PRINT(ov::format("World: incremental destroy check differs from the full recompute: %d differences (frame %d).", mismatches,
                        exec_time));
            }
        }
    }

    {
        Section section(process_stats.mesher_dispatch, "mesher_dispatch");
        direct_mesher->process_queue();
    }
    _record_dispatch_times(direct_mesher->get_dispatch_times());

    {
        Section section(process_stats.mesher_collect, "mesher_collect");
        const bool results = direct_mesher->get_results(state);
        destroy_dirty = destroy_dirty || results;
    }

    {
        Section section(process_stats.destroy_chunks, "destroy_chunks");
        state.destroy_marked();
    }

    // After destruction (to_destroy_chunk holds copies of the outputs it moves), and never while the
    // auditor holds page ranges.
    {
        Section section(process_stats.compact, "compact");
        if (!auditor) {
            direct_mesher->compact(state);
        }
    }

    // The fades that start and end, then the stalled chunks hide the sub-cubes their replacements cover. After
    // compaction: the rows are current.
    {
        Section section(process_stats.coverage, "coverage");
        const uint32_t fade_now = uint32_t((now_usec() - start_usec) / 1000);
        state.update_fade(fade_now);
        if (config.destroy_verify && state.fade_ms > 0) {
            const VoxelState::FadeAudit fade_audit = state.audit_fade(3);
            for (const ov::str &example : fade_audit.examples) {
                OV_ERR_PRINT(ov::format("World: fade over nothing (frame %d, fade clock %d ms): %s", exec_time, fade_now, example));
            }
            for (const ov::str &example : fade_audit.in_examples) {
                VLOG(1, "World: fade in over nothing (frame ", exec_time, "): ", example);
            }
        }
        state.push_coverage();
        direct_mesher->flush_headers(); // this frame: a re-meshed chunk's old rows were killed with compaction
        hosts.pages->set_fade(fade_now, state.fade_ms);
    }

    if (auditor && auditor->step()) {
        audit = auditor->get_report();
        auditor->destroy();
        auditor = nullptr;
        VLOG(1, "World: page audit: ", to_json(audit));
    }

    if (discovery_audit.running) {
        _poll_discovery_audit();
    }

    exec_time++;

    if (frames_until_loaded < 0 && is_load_complete(has_camera ? &last_load_centre : nullptr)) {
        frames_until_loaded = exec_time;
        usec_until_loaded = int64_t(now_usec() - start_usec);
        VLOG(1, "World: load complete after ", exec_time, " frames, ", double(usec_until_loaded) / 1000.0, " ms");
    }
}

bool World::debug_audit_pages() {
    OV_ERR_FAIL_COND_V_MSG(!direct_mesher, false, "debug_audit_pages needs a started world.");
    OV_ERR_FAIL_COND_V_MSG(auditor, false, "An audit is already running.");
    std::map<int, size_t> index_of_page;
    std::vector<PageAuditor::PageInfo> pages;
    for (const auto &kv : state.loaded_chunk) {
        if (kv.second.page < 0) {
            continue;
        }
        if (index_of_page.count(kv.second.page) == 0) {
            index_of_page[kv.second.page] = pages.size();
            PageAuditor::PageInfo info;
            info.page = kv.second.page;
            pages.push_back(info);
        }
        pages[index_of_page[kv.second.page]].live.push_back({ kv.second.quad_offset, kv.second.quad_count, kv.first, kv.second.palette });
    }
    audit = ov::Value::object();
    auditor = new PageAuditor();
    auditor->start(direct_mesher->get_pool(), pages, config.chunk_param);
    return true;
}

bool World::debug_audit_discovery() {
    OV_ERR_FAIL_COND_V_MSG(!direct_mesher, false, "debug_audit_discovery needs a started world.");
    OV_ERR_FAIL_COND_V_MSG(discovery_audit.running, false, "A discovery audit is already running.");
    OV_ERR_FAIL_COND_V_MSG(!scan_received, false, "No scan received yet.");

    const uint64_t t0 = now_usec();
    const LODHashSet &scanned = *state.scanned_chunk;
    LODHashSet reference;
    ChunkDiscoverer::ScanCounters counters;
    chunk_discoverer->scan(scan_view, false, reference, counters);

    int64_t scanned_not_in_ref = 0;
    for (const ChunkId &id : scanned) {
        if (!reference.has(id)) {
            scanned_not_in_ref++;
        }
    }
    std::vector<ChunkId> culled;
    for (const ChunkId &id : reference) {
        if (!scanned.has(id)) {
            culled.push_back(id);
        }
    }

    // LOD difference across chunk faces (the skirt hides a jump of 1).
    std::vector<int64_t> faces;
    face_lod_jumps(scanned, chunk_discoverer->get_max_lod(), faces);
    int max_jump = 0;
    ov::Value jumps = ov::Value::object(); // jump -> faces
    for (int j = 0; j < int(faces.size()); j++) {
        if (faces[j] > 0) {
            jumps[itos(j)] = faces[j];
            max_jump = j;
        }
    }

    discovery_audit = DiscoveryAudit();
    discovery_audit.running = true;
    discovery_audit.start_usec = t0;
    discovery_audit.expected = int64_t(culled.size());
    ov::Value &base = discovery_audit.base;
    base["camera_chunk"] = WorldCoord::to_string(scan_view.camera_chunk);
    base["reference"] = int64_t(reference.size());
    base["reference_nodes_visited"] = counters.nodes_visited;
    base["scanned"] = int64_t(scanned.size());
    base["culled"] = int64_t(culled.size());
    base["scanned_not_in_reference"] = scanned_not_in_ref;
    base["max_lod_jump"] = max_jump;
    base["lod_jump_faces"] = jumps;
    base["reference_ms"] = double(now_usec() - t0) / 1000.0;
    discovery_audit_result = ov::Value::object();

    direct_mesher->audit_count_chunks(culled);
    VLOG(1, "World: discovery audit started: reference ", int64_t(reference.size()), " chunks, scanned ", int64_t(scanned.size()), ", checking ",
            int64_t(culled.size()), " culled chunks");
    return true;
}

void World::_poll_discovery_audit() {
    std::vector<std::pair<ChunkId, uint32_t>> counts;
    direct_mesher->take_audit_counts(counts);
    for (const std::pair<ChunkId, uint32_t> &c : counts) {
        discovery_audit.checked++;
        if (c.second == 0) {
            continue;
        }
        discovery_audit.misses++;
        discovery_audit.miss_quads += c.second;
        const int lod = ChunkMath::get_lod(c.first);
        ov::Value &by_lod = discovery_audit.misses_by_lod[itos(lod)];
        by_lod = by_lod.as_int() + 1;
        if (discovery_audit.miss_examples.size() < 20) {
            ov::Value e = ov::Value::object();
            e["id"] = WorldCoord::to_string(c.first);
            e["lod"] = lod;
            e["quads"] = int64_t(c.second);
            e["distance_chunks"] = scan_view.camera_chunk.distance_to(c.first);
            discovery_audit.miss_examples.push_back(e);
        }
    }
    if (!direct_mesher->is_audit_idle()) {
        return;
    }
    ov::Value r = discovery_audit.base;
    r["checked"] = discovery_audit.checked;
    r["misses"] = discovery_audit.misses;
    r["miss_quads"] = discovery_audit.miss_quads;
    r["misses_by_lod"] = discovery_audit.misses_by_lod;
    r["miss_examples"] = discovery_audit.miss_examples;
    r["ms"] = double(now_usec() - discovery_audit.start_usec) / 1000.0;
    r["ok"] = discovery_audit.misses == 0 && discovery_audit.checked == discovery_audit.expected && r["scanned_not_in_reference"].as_int() == 0;
    discovery_audit_result = r;
    discovery_audit.running = false;
    VLOG(1, "World: discovery audit: ", to_json(r));
}

int World::lod_at_distance(double p_distance_m) const {
    return started ? chunk_discoverer->lod_at_distance(p_distance_m) : 0;
}

bool World::is_load_complete(const Float3 *p_load_centre) {
    if (!started || !scan_received || !state.dirty_chunk.is_empty()) {
        return false;
    }
    // The received scan must be the camera's current one: a camera moved (bench --above_ground) or turned
    // after start is otherwise "loaded" with the first scan while the next one is still running.
    // The view of the last set_camera (frame) carries the remembered views; a camera moved since is
    // caught by its chunk, a turn since by the next frame.
    if (p_load_centre != nullptr && (ChunkDiscoverer::view_changed(scan_view, chunk_discoverer->get_view()) || ChunkMath::chunk_at_render(*p_load_centre, config.chunk_param) != scan_view.camera_chunk)) {
        return false;
    }
    return direct_mesher->is_idle();
}

bool World::is_edit_settled() {
    if (!started) {
        return false;
    }
    return direct_mesher->is_edit_settled();
}

double World::load_radius() const {
    if (chunk_discoverer == nullptr) {
        return 0.0;
    }
    // The camera is within one step of its top-LOD ancestor, the grid spans `count` steps on each
    // side of it and each top chunk reaches one step (its half extent) past its centre.
    int64_t step;
    int64_t count;
    chunk_discoverer->get_scan_grid(step, count);
    const double ids = double((count + 2) * step) * std::sqrt(3.0);
    return ids * config.chunk_param.id_unit_m();
}

double World::sdf_at(const double p_render_pos[3]) const {
    if (sdf->program().nodes.empty()) {
        return 0.0; // no world configured (before start, or refused: get_error): nothing to sample
    }
    WorldPos p;
    p.voxel = voxel_at(p_render_pos); // the cascade only exists on lattice points: the LOD0 voxel corner (within one voxel)
    return sdf->evaluate_view(p, 0); // called every frame: streamed instances come once resident
}

VoxelPos World::voxel_at(const double p_render_pos[3]) const {
    const double vs = double(config.chunk_param.voxel_size);
    const double offset[3] = { p_render_pos[0] / vs, p_render_pos[1] / vs, p_render_pos[2] / vs };
    return WorldCoord::offset_pos(config.chunk_param.origin_voxel(), offset).voxel;
}

void World::tangent_position(double p_u_m, double p_v_m, double r_render_pos[3]) const {
    const double vs = double(config.chunk_param.voxel_size);
    render_m(sdf->get_base().tangent_point(std::llround(p_u_m / vs), std::llround(p_v_m / vs)), config.chunk_param.origin_voxel(), vs, r_render_pos);
}

ChunkId World::start_origin() const {
    const ChunkParam &chunk_param = config.chunk_param;
    const int64_t root_units = int64_t(1) << content.lods;
    const int64_t root_voxels = root_units * chunk_param.half_chunk_voxels();
    VoxelPos request = config.world_origin_request;
    if (const BaseSurface planet = settings_planet(); planet.curved() && request == VoxelPos(0, 0, 0)) {
        request = pole_lift(planet, double(chunk_param.voxel_size));
    }
    return ChunkId(WorldCoord::floor_div(request.x, root_voxels) * root_units, WorldCoord::floor_div(request.y, root_voxels) * root_units,
            WorldCoord::floor_div(request.z, root_voxels) * root_units);
}

BaseSurface World::settings_planet() const {
    const double radius = content.planet_radius_m;
    ov::str refusal; // the configure's world error: start() says it once
    return radius > 0.0 ? BaseSurface::planet(radius, double(config.chunk_param.voxel_size), content.planet_ring_m, &refusal)
                        : BaseSurface();
}

VoxelPos World::render_origin_voxel() const {
    ChunkParam param = config.chunk_param;
    if (!started) {
        param.origin_chunk = start_origin();
    }
    return param.origin_voxel();
}

void World::scene_shift(double r_shift_m[3]) const {
    const BaseSurface planet = settings_planet();
    const VoxelPos origin = render_origin_voxel();
    render_m(planet.curved() ? pole_lift(planet, double(config.chunk_param.voxel_size)) : origin, origin,
            double(config.chunk_param.voxel_size), r_shift_m);
}

UpAxis World::up_at(const double p_render_pos[3]) const {
    return sdf->up_at(voxel_at(p_render_pos));
}

BaseSurface::Render World::base_render() const {
    return sdf->get_base().render(config.chunk_param.origin_voxel(), double(config.chunk_param.voxel_size));
}

Sea::Render World::sea_render() const {
    return Sea::render(content.sea, sdf->get_base(), config.chunk_param.origin_voxel(), double(config.chunk_param.voxel_size));
}

double World::sea_height_at(const double p_render_pos[3]) const {
    if (!started || !content.sea.on) {
        return NAN;
    }
    const double vs = double(config.chunk_param.voxel_size);
    const double offset[3] = { p_render_pos[0] / vs, p_render_pos[1] / vs, p_render_pos[2] / vs };
    return Sea::height_at(sdf->get_base(), WorldCoord::offset_pos(config.chunk_param.origin_voxel(), offset), vs, content.sea.level_m);
}

bool World::weather_at(const double p_render_pos[3], Weather::Sample &r_sample) const {
    if (!started || !weather) {
        return false;
    }
    const double vs = double(config.chunk_param.voxel_size);
    const double offset[3] = { p_render_pos[0] / vs, p_render_pos[1] / vs, p_render_pos[2] / vs };
    const UpAxis up = sdf->get_base().up_dir(WorldCoord::offset_pos(config.chunk_param.origin_voxel(), offset).voxel);
    const double dir[3] = { up[0], up[1], up[2] };
    return weather->at(dir, r_sample);
}

bool World::recenter(const Float3 &p_camera_pos, Float3 &r_shift) {
    if (!started || !(config.rebase_distance_m > 0.0f)) {
        return false;
    }
    const float d = ov::max(std::abs(p_camera_pos.x), ov::max(std::abs(p_camera_pos.y), std::abs(p_camera_pos.z)));
    if (!(d > config.rebase_distance_m)) {
        return false;
    }
    return rebase(ChunkMath::recentered_origin(p_camera_pos, config.chunk_param), r_shift);
}

bool World::rebase(const ChunkId &p_origin, Float3 &r_shift) {
    OV_ERR_FAIL_COND_V_MSG(!started, false, "World: rebase before start.");
    OV_ERR_FAIL_COND_V_MSG(!ChunkMath::is_render_origin(p_origin), false, "World: a render origin is an even chunk id.");
    // The auditor and the discovery audit hold render positions and page ranges from their start.
    if (auditor || discovery_audit.running) {
        return false;
    }
    ChunkParam &chunk_param = config.chunk_param;
    r_shift = ChunkMath::origin_shift_m(chunk_param.origin_chunk, p_origin, chunk_param);
    chunk_param.origin_chunk = p_origin;
    direct_mesher->set_render_origin(p_origin);
    last_load_centre = last_load_centre - r_shift;
    if (clouds) {
        clouds->shift(r_shift);
    }
    rebases++;
    VLOG(1, "World: render origin moved to chunk ", WorldCoord::to_string(p_origin), ", render positions by -",
            ov::format("%.1f, %.1f, %.1f", r_shift.x, r_shift.y, r_shift.z), " m");
    return true;
}

void World::set_debug_view(int p_view) {
    config.debug_view = p_view;
    if (direct_mesher) {
        direct_mesher->set_debug_view(p_view);
    }
}

ov::Value World::process_times_ms() const {
    ov::Value d = ov::Value::object();
    for (const auto &[name, stat] : process_stats.sections()) {
        d[name] = double(stat->total) / 1000.0;
    }
    return d;
}

ov::Value World::debug_stats() {
    ov::Value d = ov::Value::object();
    if (!started) {
        return d;
    }
    const ChunkParam &chunk_param = config.chunk_param;
    d["lods"] = content.lods;
    ov::Value origin = ov::Value::object();
    origin["requested_voxel"] = WorldCoord::to_string(config.world_origin_request);
    origin["voxel"] = WorldCoord::to_string(world_origin_chunk * chunk_param.half_chunk_voxels());
    origin["chunk"] = WorldCoord::to_string(world_origin_chunk);
    origin["render_voxel"] = WorldCoord::to_string(chunk_param.origin_voxel());
    origin["render_chunk"] = WorldCoord::to_string(chunk_param.origin_chunk);
    origin["rebases"] = rebases;
    d["world_origin"] = origin;
    ov::Value table = sdf->get_gpu_table()->get_stats();
    const ov::Value walk = sdf->walk_gpu_stats();
    if (!walk.is_empty()) {
        table["walk_gpu"] = walk;
    }
    d["table"] = table;
    if (const Climate::Table *climate = sdf->get_climate()) {
        ov::Value c = ov::Value::object();
        c["path"] = config.world_json.empty() ? config.world_path : "(text from " + config.world_dir + ")"; // set_world_json: no file
        c["fields"] = int64_t(climate->fields.size());
        c["biomes"] = int64_t(climate->biomes.size());
        ov::str layout_error;
        c["channels"] = int64_t(Terrain::gpu_layout(sdf->program(), layout_error).channels); // the widest level's channels
        d["climate"] = c;
    }
    d["frames"] = int64_t(exec_time);
    d["load_complete"] = is_load_complete(has_camera ? &last_load_centre : nullptr);
    d["frames_until_loaded"] = frames_until_loaded;
    d["ms_until_loaded"] = usec_until_loaded < 0 ? -1.0 : double(usec_until_loaded) / 1000.0;

    int64_t live_triangles = 0;
    int64_t drawn_triangles = 0;
    int64_t non_empty_chunks = 0;
    for (const auto &kv : state.loaded_chunk) {
        live_triangles += kv.second.triangle_count;
        drawn_triangles += kv.second.drawn_triangles;
        non_empty_chunks += kv.second.triangle_count > 0 ? 1 : 0;
    }

    ov::Value chunks = ov::Value::object();
    chunks["scanned"] = int64_t(state.scanned_chunk->size());
    chunks["loaded"] = int64_t(state.loaded_chunk.size());
    chunks["loaded_non_empty"] = non_empty_chunks;
    chunks["pending"] = int64_t(state.dirty_chunk.size());
    // Settle check: once the load is complete both must be 0 (a scanned chunk not loaded is a hole).
    int64_t loaded_not_scanned = 0;
    int64_t scanned_not_loaded = 0;
    for (const auto &kv : state.loaded_chunk) {
        loaded_not_scanned += state.scanned_chunk->has(kv.first) ? 0 : 1;
    }
    for (const ChunkId &id : *state.scanned_chunk) {
        scanned_not_loaded += state.loaded_chunk.has(id) ? 0 : 1;
    }
    chunks["loaded_not_scanned"] = loaded_not_scanned;
    chunks["scanned_not_loaded"] = scanned_not_loaded;
    chunks["live_triangles"] = live_triangles;
    chunks["drawn_triangles"] = drawn_triangles;
    d["chunks"] = chunks;

    ov::Value process = ov::Value::object();
    for (const auto &[name, stat] : process_stats.sections()) {
        process[name] = stat->to_value();
    }
    d["process"] = process;

    const VoxelState::Stats &vs = state.stats;
    ov::Value destroy = ov::Value::object();
    destroy["leaving"] = int64_t(state.leaving.size());
    destroy["leaving_max"] = vs.leaving_max;
    destroy["stalled"] = int64_t(state.stalled.size());
    destroy["rescans"] = vs.rescans;
    destroy["rescan_reanchored"] = vs.rescan_reanchored;
    destroy["rescan_ms_total"] = double(vs.rescan_usec) / 1000.0;
    destroy["verify"] = config.destroy_verify;
    destroy["verify_checks"] = vs.verify_checks;
    destroy["verify_mismatches"] = vs.verify_mismatches;
    destroy["delta_mismatches"] = vs.delta_mismatches;
    destroy["octree_violations"] = vs.octree_violations;
    destroy["coverage_hidden_subcubes"] = state.hidden_subcubes(); // now
    destroy["coverage_written"] = vs.coverage_written;
    destroy["coverage_written_max"] = vs.coverage_written_max;
    // Frames a stalled parent stays drawn over its children (first stalled sub-cube to the last cleared), cumulative.
    destroy["handoff_frames"] = to_value(vs.handoff_frames);
    destroy["fades_started"] = vs.fades_started;
    destroy["fades_dying"] = vs.fades_dying;
    destroy["fading"] = int64_t(state.fades.size());
    destroy["dying"] = int64_t(state.dying.size());
    d["destroy"] = destroy;

    if (weather) {
        d["weather"] = weather->get_stats();
    }
    d["discoverer"] = chunk_discoverer->get_stats();
    d["mesher"] = direct_mesher->get_stats();

    ov::Value edits = ov::Value::object();
    edits["edits"] = edit_stats.edits;
    edits["live"] = int64_t(sdf->live_edits().size());
    edits["remesh_total"] = edit_stats.remesh_total;
    edits["remesh_last"] = edit_stats.remesh_last;
    edits["apply"] = edit_stats.apply.to_value();
    d["edits"] = edits;
    return d;
}

void World::stop(Kept *r_kept) {
    QuadPagePool *pages = std::exchange(reused_pages, nullptr); // no mesher took them: start failed or never ran
    if (!started) {
        if (r_kept != nullptr) {
            r_kept->pages = pages;
            r_kept->points_gpu = std::move(points_gpu);
        } else if (pages != nullptr) {
            pages->destroy();
        }
        points_gpu.reset();
        return;
    }
    if (pages != nullptr) {
        pages->destroy(); // handed to reuse after start: no mesher takes them
    }
    started = false;

    // Debug tools first: the auditor holds pages of the mesher. A run may be in flight: it deletes itself once its
    // readbacks have arrived.
    if (auditor) {
        auditor->destroy();
        auditor = nullptr;
    }

    {
        OV_TRACE("world", "stop_discoverer");
        chunk_discoverer->stop(); // its passes freed on the GPU thread's device, parked there
        delete chunk_discoverer;
        chunk_discoverer = nullptr;
        if (r_kept != nullptr) {
            r_kept->points_gpu = std::move(points_gpu);
        }
        points_gpu.reset(); // its thread frees the device
    }
    sdf->stop_field_gpu(); // its thread frees its device; a walk still computing falls back to the CPU's field

    {
        OV_TRACE("world", "stop_chunks");
        // Release loaded chunks first: GPU Direct chunks hand their range back to the mesher.
        for (auto &kv : state.loaded_chunk) {
            kv.second.free();
        }
        state.loaded_chunk.clear();
        state.free_dying();
    }

    weather.reset(); // its tick running finishes
    if (clouds) {
        clouds->destroy(); // deletes itself on the device's thread, before the atmosphere's textures go
        clouds = nullptr;
    }
    if (atmosphere) {
        atmosphere->destroy(); // deletes itself on the device's thread
        atmosphere = nullptr;
    }
    QuadPagePool *kept = direct_mesher->destroy(r_kept != nullptr); // deletes itself on the device's thread
    if (r_kept != nullptr) {
        r_kept->pages = kept;
    }
    direct_mesher = nullptr;
    state.clear();
}

} // namespace ov
