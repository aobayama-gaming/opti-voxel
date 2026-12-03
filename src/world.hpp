#pragma once

#include "GPU_direct_mesher.hpp"
#include "atmosphere.hpp"
#include "chunk_discoverer.hpp"
#include "chunk_memory.hpp"
#include "clouds.hpp"
#include "debug_log.hpp"
#include "gpu_device.hpp"
#include "local_gpu_thread.hpp"
#include "page_auditor.hpp"
#include "page_host.hpp"
#include "sdf_cascade.hpp"
#include "sea.hpp"
#include "weather.hpp"
#include "world_file.hpp"

#include "ov/value.hpp"

#include <memory>
#include <utility>
#include <vector>

namespace ov {

// The engine: one terrain world, driven frame by frame by its host (Godot's VoxelTerrain, the Dawn adapter). It owns
// the terrain (SDFCascade), the discoverer, the mesher (GPUDirectMesher) and the loaded chunks (VoxelState); the host
// lends it a GPU device and draws the mesher's quad pages (PageHost). Main thread only, like the host's frame loop.
class World {
public:
    // How the engine runs, set before start(); what the terrain is lives in the world file.
    struct Settings {
        // The world file (WorldFile, a host path), empty for WorldFile::DEFAULT_PATH.
        str world_path;
        // Or the world itself, a world file's text whose relative paths start from world_dir (an editor's world, never
        // written to a file). The host sets one of the two (VoxelTerrain's setters clear the other).
        str world_json;
        str world_dir;
        ChunkParam chunk_param; // skirt_depth set by the host, voxel_size by load_world; the render origin by start() and recenter()
        VoxelPos world_origin_request; // LOD0 voxels, snapped down to the root chunk span by start()
        // recenter() moves the render origin to the camera once it is farther than this from it (metres, on any axis):
        // render positions stay small, so float precision holds anywhere in the world. 0: never (a fixed origin).
        float rebase_distance_m = 1024.0f;
        // false: every source placed whole at configure (the stream's oracle), which needs a box only the checks give
        // (SDFTable::set_whole_region): a world with instances is refused.
        bool archetype_stream = true;
        float lod_pixel_error = 2.0f;
        float lod_pixel_error_back = 0.0f; // 0: lod_pixel_error everywhere
        std::vector<float> lod_pixel_errors; // per LOD, replaces lod_pixel_error (0 or past the end: lod_pixel_error)
        float lod_view_margin_deg = 20.0f;
        float lod_view_memory_m = -1.0f; // < 0: auto (ChunkDiscoverer::set_view_memory)
        int lod_view_max = -1; // the coarsest LOD the view loads (< 0: the engine's top): its reach
        int lod_view_min = 0; // the finest LOD the view loads (ScanView::min_lod), read every frame
        // LOD fade: a chunk and what it replaces cross-fade (a dithered blend) over this many seconds instead of swapping in
        // one frame (VoxelState::fade_ms, docs/discovery-lod.md). 0: off.
        float lod_fade_s = 0.25f;
        // LOD blend: toward a face with a coarser chunk across, a chunk's normals turn into the coarser one's over this
        // many cells (docs/discovery-lod.md "LOD blend"; GPUDirectMesher::Settings::lod_blend_cells). 0: off.
        int lod_blend_cells = 0;
        GPUDirectMesher::Settings direct;
        int debug_view = 0;
        bool specialize_shaders = true; // SDFCascade::specialize
        bool destroy_verify = false;
        int discoverer_mode = 1; // 0 CPU, 1 GPU (CPU when no local device can be made)
        bool discovery_compare = false;
        bool walk_gpu = true;
        bool walk_verify = false;

        // Why these settings can't start a world (a value out of its range), empty if they can. start() refuses with it.
        str validate() const;
    };

    // The camera's projection, which the LOD distances are measured against.
    struct Projection {
        float viewport_height = 1080.0f; // the 3D render's height in pixels
        float fov_rad = 0.0f; // vertical; 0: 75 degrees
        float aspect = 16.0f / 9.0f;
    };

    // What the host lends: the main device (its thread runs the mesher's GPU work, Device::post) and the drawer.
    struct Hosts {
        gpu::Device *device = nullptr;
        PageHost *pages = nullptr; // the mesher's pages
        // The atmosphere's textures for the host's shaders, on the device's thread (Atmosphere::TexturesFn).
        Atmosphere::TexturesFn atmosphere_textures;
        // The clouds' textures, the same way (Clouds::TexturesFn).
        Clouds::TexturesFn cloud_textures;
    };

    World();
    ~World();
    World(const World &) = delete;
    World &operator=(const World &) = delete;

    Settings &settings() { return config; }
    const Settings &settings() const { return config; }

    // Reads Settings::world_json or world_path (again only if it changed): the voxel size, the LOD count and the content from then on, so
    // a host can place its scene before start(), which calls it. False (an error) if the file was refused.
    bool load_world();
    const WorldFile &world_file() const { return content; }

    // The terrain built and the discoverer and mesher started; false (an error) without a device or with bad settings.
    bool start(const Projection &p_projection, const Hosts &p_hosts, const Float3 *p_camera_pos, const Float3 *p_camera_forward,
            double p_camera_far_m = 0.0);
    // One frame: the camera (render space, null: none), the scans and meshes that landed, the next batches.
    // p_camera_far_m: the depth of the camera's far plane in metres (0: none, an infinite projection): nothing farther
    // than its frustum's corners reach (far / cos of the diagonal half-FOV), in any direction, is scanned (ChunkMath::beyond_far).
    // p_load_centre: where the LOD rings centre (render space, null: the camera), e.g. an orbit view's pivot.
    void frame(const Float3 *p_camera_pos, const Float3 *p_camera_forward, double p_camera_far_m = 0.0, const Float3 *p_load_centre = nullptr);
    // What a stopped world hands to the next one's start (stop(&kept), reuse(kept)), so that a restart on the same
    // device and host neither frees nor makes them: GPU Direct's page pool (a pool handed to reuse, or null), the GPU
    // discoverer's device on its thread (or null).
    struct Kept {
        QuadPagePool *pages = nullptr;
        std::unique_ptr<LocalGpuThread> points_gpu;
    };
    // Frees the loaded chunks, the mesher (its GPU objects on the device's thread) and the discoverer. r_kept: what it
    // keeps for the next world goes there instead (Kept).
    void stop(Kept *r_kept = nullptr);
    // What a world stopped before kept (stop(&kept)), for the next start. Freed by stop if no start took it.
    void reuse(Kept &&p_kept) {
        reused_pages = p_kept.pages;
        points_gpu = std::move(p_kept.points_gpu);
    }
    bool is_started() const { return started; }
    // Why the last start() failed (its file, planet, climate or species refused, no device, bad settings), or why the
    // started world draws nothing (the mesher's passes failed to compile: seen by frame()); empty otherwise. Hosts show it.
    const str &get_error() const { return error; }
    // The LOD the view's rule gives at p_distance_m from the camera (ChunkDiscoverer::lod_at_distance); 0 before start.
    int lod_at_distance(double p_distance_m) const;
    // The direction towards the sun (render space, unit): the atmosphere's light from the next frame on.
    void set_sun(const Float3 &p_towards_sun) { sun = p_towards_sun; }
    // The atmosphere (null: off, or before start).
    const Atmosphere *get_atmosphere() const { return atmosphere; }
    // The clouds (null: off, no weather, or before start): their cover, type and drift are the weather's.
    const Clouds *get_clouds() const { return clouds; }
    // The weather's wind at the camera (render metres per second, tangent; 0 without weather), as of the last frame.
    const Float3 &camera_wind() const { return wind_at_camera; }

    SDFCascade &terrain() { return *sdf; }
    const SDFCascade &terrain() const { return *sdf; }
    const ChunkParam &chunk_param() const { return config.chunk_param; }
    uint32_t frames() const { return exec_time; }

    // True once every scanned chunk is meshed and the mesher has nothing in flight; p_load_centre (the camera now, or
    // frame's p_load_centre; null: none) must still be in the scanned centre chunk.
    bool is_load_complete(const Float3 *p_load_centre);
    // The instance edits made so far are meshed.
    bool is_edit_settled();
    int64_t pending_chunk_count() const { return int64_t(state.dirty_chunk.size()); }
    // Distance from the camera (metres) that bounds every chunk the discoverer can load (0 before start).
    double load_radius() const;
    // SDF (metres, LOD 0) at a render-space position: the camera's distance to the terrain; 0 without a configured
    // world (a refused one: get_error).
    double sdf_at(const double p_render_pos[3]) const;
    // The LOD0 voxel holding a render-space position (an edit's anchor).
    VoxelPos voxel_at(const double p_render_pos[3]) const;
    // The render-space point (u, v) metres along the base's reference tangent plane (BaseSurface::tangent_point).
    void tangent_position(double p_u_m, double p_v_m, double r_render_pos[3]) const;
    // What the hosts add to their scenes' render positions (poses made for the flat world from its world origin, its
    // datum BaseSurface::DATUM_M up) so they stand the same over a planet's +y pole: 0 on the flat world. Before start
    // too (from the settings), so a host places its scene before the first scan.
    void scene_shift(double r_shift_m[3]) const;
    // The render origin's LOD0 voxel; before start, the world origin start() will take (start_origin).
    VoxelPos render_origin_voxel() const;
    // The base's up at a render-space position (BaseSurface::up_dir): +y on the flat world, the planet's radial direction.
    UpAxis up_at(const double p_render_pos[3]) const;
    // The base in render space (BaseSurface::render), for the shaders' altitude, up and level spans (glsl_render): it
    // changes with the render origin.
    BaseSurface::Render base_render() const;
    // The world file's sea in render space (Sea::render): off without one; it changes with the render origin, like
    // base_render.
    Sea::Render sea_render() const;
    // The height of a render-space position above the sea's level in metres (Sea::height_at), negative under water; NAN
    // without a sea or before start.
    double sea_height_at(const double p_render_pos[3]) const;
    // The weather at a render-space point (docs/weather.md): false without one (not a planet, "weather" off) or before its
    // first state.
    bool weather_at(const double p_render_pos[3], Weather::Sample &r_sample) const;
    const Weather *get_weather() const { return weather.get(); }

    // Render-origin rebasing. Render space (every Float3 the host passes or gets) is metres from the render origin,
    // which starts at the world origin. Called by the host before frame(): when the camera is farther than
    // rebase_distance_m from the render origin, moves it under the camera (ChunkMath::recentered_origin) and returns
    // true with r_shift, the metres the host subtracts from every render position it holds (its camera, nodes, paths)
    // in the same frame. Deferred (false) while an audit holds render positions.
    bool recenter(const Float3 &p_camera_pos, Float3 &r_shift);
    // Moves the render origin to p_origin (even: ChunkMath::is_render_origin), r_shift as recenter's. The meshes
    // follow (the pages' bounds and decode); nothing is re-meshed.
    bool rebase(const ChunkId &p_origin, Float3 &r_shift);
    const ChunkId &render_origin() const { return config.chunk_param.origin_chunk; }
    // The world origin start() snapped (the render origin it started at).
    const ChunkId &world_origin() const { return world_origin_chunk; }

    void set_debug_view(int p_view);

    // Instance edits (archetype table): p_type a library index (type_index), the anchor in LOD0 voxels, a 9-float
    // row-major rotation and 8 params (null: identity / zero), op a Combine. The chunks the edit can change are re-meshed,
    // the discoverer rescans.
    int add_instance(int p_type, const VoxelPos &p_anchor, const float *p_rotation, const float *p_params, int p_op, float p_k);
    bool remove_instance(int p_id);
    bool move_instance(int p_id, const VoxelPos &p_anchor, const float *p_rotation);
    // The library index of the type named p_name (DefLibrary::find), -1 if none is (or before start).
    int type_index(const str &p_name) const;
    // The live edits (SDFTable::live_edits): what a restart keeps and an edits file saves.
    std::vector<SDFTable::Edit> live_edits() const { return sdf->live_edits(); }
    // The live edits written as an edits file at p_path (a host path; WorldFile::save_edits): empty, or why not.
    str save_edits(const str &p_path) const;
    // The edits the next start() replays in place of the world file's "edits" (a restart keeps the live ones).
    void set_start_edits(const std::vector<SDFTable::Edit> &p_edits) {
        start_edits = p_edits;
        has_start_edits = true;
    }

    ov::Value debug_stats();
    // { section: total ms since start } of frame(), cheap enough to read every frame.
    ov::Value process_times_ms() const;

    // Read back every page holding loaded chunks and classify all drawn quad slots.
    bool debug_audit_pages();
    const ov::Value &audit_report() const { return audit; }
    // Rebuild the current scan without culling and count the quads of every chunk the cull dropped (a
    // culled chunk with quads is a hole). Run it with the camera still and the load complete.
    bool debug_audit_discovery();
    const ov::Value &discovery_audit_report() const { return discovery_audit_result; }

private:
    Settings config;
    WorldFile content; // what load_world read
    str content_path; // the world it read: world_path, or world_json from world_dir
    str content_json;
    str content_dir;
    bool content_read = false; // content is what load_world read (not WorldFile defaults)
    std::vector<SDFTable::Edit> start_edits; // set_start_edits
    bool has_start_edits = false;
    Hosts hosts;
    std::unique_ptr<SDFCascade> sdf;
    ChunkDiscoverer *chunk_discoverer = nullptr;
    GPUDirectMesher *direct_mesher = nullptr;
    QuadPagePool *reused_pages = nullptr; // reuse's, until start's mesher takes it
    std::unique_ptr<LocalGpuThread> points_gpu; // the GPU discoverer's device (reuse's or start's), outlives the discoverer
    Atmosphere *atmosphere = nullptr; // deletes itself on the device's thread (destroy)
    std::unique_ptr<Weather> weather; // its worker ticks the weather (WorldFile::Weather on)
    Clouds *clouds = nullptr; // the same; reads the atmosphere's textures, so goes first
    Float3 wind_at_camera;
    Float3 sun{ 0.0f, 1.0f, 0.0f };
    PageAuditor *auditor = nullptr;
    ov::Value audit = ov::Value::object();
    VoxelState state;

    bool started = false;
    str error; // get_error
    // p_error kept for get_error and printed; false (start's and load_world's refusal).
    bool fail(const str &p_error);
    // update_destroy is needed (a scan or mesher results arrived since it last ran).
    bool destroy_dirty = false;
    // View of the scan currently in state.scanned_chunk.
    ScanView scan_view;
    Float3 last_load_centre; // the LOD rings' centre of the last frame (and start: the camera), render space
    ChunkId world_origin_chunk;
    // The world origin start() takes: the request snapped down to the root chunk span (2^lods chunk-id units), so
    // the start is the same for any requested origin; on a planet a request of (0, 0, 0) stands for its pole
    // (pole_lift: the camera starts near the render origin there), any other is absolute. It is also the first render
    // origin; a rebase then moves that one by even ids only (ChunkMath::recentered_origin), so render-relative Morton keys
    // are no longer root-aligned after one.
    ChunkId start_origin() const;
    // The settings' planet base (BaseSurface::planet), the default flat one without a planet: what start() configures.
    BaseSurface settings_planet() const;
    int64_t rebases = 0;
    bool has_camera = false;
    double far_reach = 1.0; // the farthest point drawn / the far plane's depth: 1 / cos(the diagonal half-FOV)

    // Discovery audit (debug_audit_discovery): quad counts of every chunk the cull dropped.
    struct DiscoveryAudit {
        bool running = false;
        ov::Value base = ov::Value::object(); // sizes, lod jump: filled when it starts
        int64_t expected = 0;
        int64_t checked = 0;
        int64_t misses = 0;
        int64_t miss_quads = 0;
        ov::Value miss_examples = ov::Value::array();
        ov::Value misses_by_lod = ov::Value::object();
        uint64_t start_usec = 0;
    } discovery_audit;
    ov::Value discovery_audit_result = ov::Value::object();
    void _poll_discovery_audit();

    void _apply_instance_edit();
    struct EditStats {
        int64_t edits = 0;
        int64_t remesh_total = 0;
        int64_t remesh_last = 0;
        TimingStat apply; // the edit + the re-mesh enqueue
    } edit_stats;

    uint32_t exec_time = 0;
    bool scan_received = false;
    int64_t frames_until_loaded = -1;
    uint64_t start_usec = 0;
    int64_t usec_until_loaded = -1;

    struct ProcessStats {
        TimingStat process_total;
        TimingStat stream_poll; // SDFBase::poll (the streamed keys landed, the stream's evictions)
        TimingStat scan_ingest; // get_scanned_chunks + add_scan_chunk + send_chunk
        TimingStat scan_apply; // part of scan_ingest: VoxelState::add_scan_chunk (the scan delta)
        TimingStat destroy_from_scan; // VoxelState::update_destroy
        TimingStat destroy_verify; // VoxelState::verify_against_full (destroy_verify)
        TimingStat mesher_dispatch; // process_queue
        // Parts of mesher_dispatch (the mesher's DispatchTimes, per frame).
        TimingStat gate_admit; // ChunkGate::admit
        TimingStat build_lists; // SDFGpuTable::build_lists
        TimingStat record_bytes; // SDFGpuTable::record_bytes
        TimingStat mesher_collect; // get_results
        TimingStat destroy_chunks; // VoxelState::destroy_marked
        TimingStat compact; // GPUDirectMesher::compact
        TimingStat coverage; // VoxelState::update_fade + push_coverage

        // The sections by name, for the reports.
        std::vector<std::pair<const char *, const TimingStat *>> sections() const {
            return { { "total", &process_total }, { "stream_poll", &stream_poll }, { "scan_ingest", &scan_ingest }, { "scan_apply", &scan_apply },
                { "destroy_from_scan", &destroy_from_scan }, { "destroy_verify", &destroy_verify }, { "mesher_dispatch", &mesher_dispatch },
                { "gate_admit", &gate_admit }, { "build_lists", &build_lists }, { "record_bytes", &record_bytes },
                { "mesher_collect", &mesher_collect }, { "destroy_chunks", &destroy_chunks }, { "compact", &compact }, { "coverage", &coverage } };
        }
    } process_stats;
    DispatchTimes last_dispatch_times; // the mesher's, at the previous frame
    // The mesher's dispatch sub-timers since the previous frame, into their sections.
    void _record_dispatch_times(const DispatchTimes &p_now);
};

} // namespace ov
