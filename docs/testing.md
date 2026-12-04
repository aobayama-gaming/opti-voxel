# Verifying changes

Every check tool in detail. The short list of what to run when is in `CLAUDE.md`.

- `tools/unit_test.sh [--no-build] [filter]`: the C++ unit tests (`src/tests/`, doctest) inside
  headless Godot, a few seconds, no GPU. `filter` is a doctest wildcard on test names
  (`'ChunkMath*'`). Tests are compiled into non-release builds only (`OPTI_VOXEL_TESTS`).
- `tools/format.sh [--check] [files]`: clang-format 23.1.3 through `uvx` on `src/`.
- `tools/biome_mixer.sh [--open=PATH] [--biome=NAME] [--world] [--set=ID.KEY=V] [--shot=PATH]` opens the biome mixer (a window;
  `docs/climate.md`); `--check` is its headless self-test (world.json read and written back the same, every biome and a
  graph of every engine kind drawn by the engine, `ClimateReportNode.preview`, and every node's UI built, edits, the
  export and its refusal, the blank planet world drawn, its fields edited and a ground under its centre refused: `MIXER: {json}`, exit 0 ok, 4 not ok or a script error). `--shot` draws the sharp
  map once, waits for the 3D view's terrain, restarts it twice on the same world (an edit's path), saves the window and
  the view, prints the map's time and the three loads (`MIXER_SHOT: terrain_loads_ms`) and quits. `--drag=ID.KEY=A:B:S` drags a
  node's value A to B and back each second for S seconds, one edit a frame (a slider held), and prints `MIXER_DRAG:`
  fps and the p50 / p95 / max of the frame, the recompile, the restart (its frame copy alone: `hold_ms`) and the load
  after each restart; with `--shot=PATH` it saves a window shot a second (left out of the frame times) and the engine
  trace (`PATH_trace.json`, `src/trace.hpp`: `restart_world`, `restart_stop` / `_load` / `_start`, `start_mesher` ...).
- `tools/weather_report.sh [--no-build] [--world=PATH] [--minutes=0,1,10] [--width=512]` (`WeatherReport`, headless, CPU
  only, seconds; default `res://worlds/ocean_test.planet.json`): a world's weather run on its own clock and mapped at game
  minutes after its spin-up (`cover_<min>.png`, `wind_<min>.png`, equirectangular), `report.md` with the storms, the
  mean cover, the largest wind, the share raining and the forcing's and tick's times (`docs/weather.md` "Report").
- `tools/climate_report.sh [--no-build] [--world=PATH] [--extent_km=KM] [--size=N] [--surface=0|1] [--lattice=M]`
  (`ClimateReport`, headless, CPU only, seconds): a climate table sampled on one lattice over the base's tangent plane, each point traced down to its ground
  surface along the base's up (`--surface=0`: the plane itself, kilometres off the ground at 25 LODs; on a planet the slice
  spans at most its diameter, whatever `--extent_km` says): per-biome share and mean
  weight, the pick drift (the share of points whose pick at the coarsest modulated level differs: what the ground's
  coarsest modulated octave reads vs the material), where each pair of biomes meets nearest the centre with the player's `--spawn=U,V` (metres along the base's tangent plane: x, z on the flat world), per-field range,
  the ground under each biome (mean altitude above the base, height std, mean slope), CPU us per point, `biomes_blend.png` /
  `biomes_pick.png` / `ground_height.png` / `field_*.png`. Tune a table from it before any GPU run.
- `tools/cascade_test.sh [--no-build] [--full=0|1] [--world=PATH] [--check=0|1] [--points=0|1] [--table=0|1] [--timing=0|1] [--runs=10] [--sets=4,4c]`
  (`CascadeSpike` over the core's `CascadeCheck`, `res://debug/cascade_spike.tscn`, local RenderingDevice: needs a
  window; on Dawn: `ov_dawn --cascade-check='{"timing":false}'`). **Quick by default**: 20 chunks per LOD (every
  place and every 2^32 boundary, a third of the CPU runs) and no timing tables; `--full=1` takes the 64+ below and the
  timing, for a large cascade change or before a release. The cost is the NVIDIA driver compiling a climate set's
  specialised shader (4c: ~4 min, its G1 debug variant ~15 min): the script keeps its disk cache large and whole
  (`__GL_SHADER_DISK_CACHE_SIZE` 10 GB, no cleanup), so a rerun with unchanged GLSL is a hit (G10 on 4c: 233 s -> 21
  s); the first run after a GLSL change compiles (timeout `CASCADE_TIMEOUT`, 3600 s). The CPU oracle runs one chunk
  per task on every core in G1, G9 and G10. The checks: the
  GPU cascade passes vs `Terrain::run` (the world's `LevelProgram`), every channel of every level (read back level by level) and the
  `sdf_sample` of 64+ chunks per LOD 0-24 near 0, +-2^60 and across 2^32 boundaries, in mixed-LOD batches,
  the bare ground `4` and `4c` (the example climate at 5 cm; `4f` its biomes on the template's notes with their curves),
  each set a world file, voxel and LODs from its engine (G1; a set whose file doesn't load or whose climate or planet
  is refused, an unknown label or an empty `--sets` fails the run before any check, and a level not compared counts as differing); the LOD relation on the GPU outputs (G3: at the copy
  points of each chunk's Λ_L, the GPU's Λ_{L+1} channels copied and flushed, then `last_code(L)` on the CPU, against the
  GPU's output and pick); `--generic=1` runs every check on the generic text; the discoverer's point items vs
  `Terrain::point` + `SDFCascade::sdf`, 5,120 corners per LOD (`--points`, D1); the meshers' samples of a cascade
  with 600 scattered instances and the chunks' real lists vs `SDFCascade::sample_sdf` + skirt (`--table`, G9); the
  example climate's per-sample biome material vs `SDFCascade::ground_material`, every LOD (`--biomes`, G10); GPU timestamps of the passes for
  single-LOD batches of 128 at LOD 0, 4, ... 24 (G6). Report: `<run>/cascade.md`. Run it after touching
  `cascade*`, `exact_noise.hpp`, `gpu_frame.hpp`, `sdf_cascade.hpp` or `cascade_points_gpu*` / `local_points_gpu*`.
- CI (`.github/workflows/ci.yml`) runs format, the `-Werror` build and the unit tests on every PR.
  Everything that needs a GPU stays local.
- `tools/check.sh [--no-build] [--spike] [--discovery] [--keep-going]`: the correctness gate, ~2 min.
  One build, the unit tests, then a load run with `--audit=1 --discovery_audit=1`,
  `origin_parity.sh`, `frame_test.sh`, the QuadPagePool spike (with `--spike`, or automatically when
  `src/quad_page_pool*` differs from `dev`) and `discovery_audit.sh` (with `--discovery`, or
  automatically when `src/chunk_discoverer*`, `src/sdf*` or `src/chunk_math*` differ from `dev`, ~2 min).
  Prints PASS/FAIL per step. Perf numbers come from `bench_ab.sh` instead.
- `tools/bench.sh [--no-build] --scenario=load|fly [--shot=loaded:x.png]
  [--view=0..7] [--audit=1] [--cool=1]`: builds, runs `adapter/godot/project/debug/bench.tscn` with a fixed
  camera, writes `bench/results/<run>/stats.json` + `godot.log` + screenshots, prints a summary.
  Exits non-zero on build failure, crashes, `ERROR` lines, leaked RIDs, and (exit 4) a requested
  audit that failed (or a load that did not settle, a `--destroy_verify` mismatch). `bench/results/LAST` holds the latest run dir.
  A load is complete once the received scan is the camera's current one and the mesher is idle
  (`VoxelTerrain::is_load_complete`).
  The flags that set a VoxelTerrain property (`--world=`, `--terrain=`, `--lod_error=`, `--mesher_budget=`,
  `--origin=`, ..., `--grade=0`, and `--shadows=0` / `--ssao=0`: no light casts shadows / no SSAO, to tell a shading
  artefact from a shadow or an occlusion; `--lod_blend=N`, docs/discovery-lod.md) go through one parser, `presets.gd`'s `apply_args`, which the player shares; the
  world checks their ranges when it starts (`World::Settings::validate`: the terrain's error, nothing loads).
  `--origin=X,Y,Z` sets the world origin (voxels). `--rebase_m=M` the render origin's rebase distance (default
  1024, 0 off); `--still=1` stops the clouds' drift and the leaves' sway, so shots of one pose taken at different times
  match. Render-origin check: `bench.sh --scenario=fly --fly_dist=20000 --still=1 --audit=1
  --shot=loaded:a.png --shot=steady_end:b.png`, then `tools/shot_diff.py <run>/a.png <run>/b.png` (rebases on the
  way out and back; `world_origin.rebases` in stats.json). `--cool=1` waits for the GPU to cool first (perf
  runs only; `bench_ab.sh` / `bench_compare.sh` pass it): until 65 C, a plateau, or 30 s at most.
  `BENCH_ROOT=<checkout>` benches another tree with this harness. `BENCH_RESOLUTION=1920x1080` sets the window
  (default 1280x720; the LOD follows the pixels, so 1080p draws ~25% more quads).
  `--profile=1`: a per-frame profile, `<run>/profile.json` and `profile.md` (`tools/profile_report.py <run>`):
  per phase the wall frame time, each `VoxelTerrain::_process` section, the GPU and render-thread CPU per
  renderer pass and mesher step, and what the frames over 16.7 ms spend against the others (see `docs/gotchas.md` for
  how the per-pass timestamps are obtained). It also tabulates, from `stats.json`, the stream per phase
  (`table.stream`: keys computed / evicted per kind and LOD in `computed_by_key`, worker busy, admit / poll / land /
  evict ms, `park_frames`, the gate's `stale_parked`, `destroy.handoff_frames`: frames a stalled parent stays drawn,
  {count, p50, p95, max}, cumulative) and `mesher.gpu_by_list_words` (GPU µs per batch by its list words, log2 bins).
  `_process` sections: `stream_poll`, and `gate_admit` / `build_lists` / `record_bytes` inside `mesher_dispatch`.
- `--trace=1` (`--trace_max=N` events, default 2M): the engine trace (`src/trace.hpp`), `<run>/trace.json`, a Chrome
  trace for ui.perfetto.dev: one track per thread (main, render, discoverer, field_gpu, the pool's workers) with
  `OV_TRACE(system, stage)` spans, a GPU track (every captured frame's intervals: the mesher's `vx_*` always, every
  renderer pass with `--profile=1`, placed as early as their recording allows) and flows for the hand-offs (`scan`
  discoverer -> main, `batch` main -> render -> GPU -> readback -> main, `stream_job` start -> worker, `field` worker ->
  FieldGPU, `kill` / `compact` / `hidden` main -> render). Each span records its parent (the span open on its thread
  when it started) and each flow point the span it is in: the call tree is exact whatever the clock's resolution.
  `tools/engine_map.py <run>` (run by bench.sh) draws `engine_map.html` (a lane per thread, each stage's
  ms per frame against the 16.7 ms budget, the hand-offs as arrows with their median latency, per phase) and
  `engine_map.md` (hot spots by self time, hand-off latencies). `tools/engine_structure.py <run>` (run by bench.sh)
  draws how the engine is built, without timings: `engine_structure.html`, per thread the stages nested in the stage
  that runs them in execution order, how often each runs, the hand-offs as arrows, and per stage its code (found by
  scanning `src/` for the trace points: file:line, function, the comments there and on its declaration);
  `engine_structure.md`, the same tree as text to diff between runs, plus the trace points no run reached. A new system gets a span where its work runs and a
  flow where it hands work to another thread; `_process` sections are spans through `Section`. Off, a span costs one
  atomic load.
- `tools/cpu_profile.sh [--no-build] [--sampler=perf|eu-stack|auto] -- <bench.sh args>`: builds with
  `debug_symbols=yes` (+ frame pointers; the next plain build recompiles everything), samples the bench's Godot
  (perf at 499 Hz on-CPU, else eu-stack every 0.5 s, wall clock, which stalls the frames) and writes `<run>/cpu.md`
  (`tools/cpu_report.py`): top self symbols of the main thread and of the other threads, top inclusive ones.
  perf at 499 Hz slows a 1M load by ~40%: shares from the sampled run, times from an unsampled one. The 1M profile of
  2026-10-23 and its ranked causes: `docs/forest-1m-profile.md`.
- `bench.gd --scenario=approach`: loads 1,500 m above and 2 km behind the start (`--approach_from`, `--approach_out`,
  along -X), flies straight to it in `--approach_seconds=20` without waiting, then settle / steady;
  `--approach_shots=DIR` saves a shot per second in the run's `--view` (run it twice for shaded | LOD). `--approach_cycles=N`
  flies in, out, in... N legs (a triangle wave: the camera turning back up and down, `approach_NNN_Ss.png` shots).
- `--audit=1`: reads every page back and classifies all drawn slots
  (live / dead_zero / stale / partial / broken). Anything but live/dead_zero is a bug. Also writes a
  per-chunk mesh digest (quad count + order-independent hash of the chunk-local corners) to
  `<run>/chunks.json`.
- `--discovery_audit=1`: rebuilds the current scan without culling (`ChunkDiscoverer::scan` with `p_cull` false) and
  counts the quads of every chunk the cull dropped on the GPU (passes sdf/edges/vertices, count only).
  A dropped chunk with quads is a miss, i.e. a hole; `ok` needs 0 misses and a max LOD jump of 1
  between face neighbours. `bench.sh` also fails a load-complete run whose loaded set != scanned set
  (`chunks.loaded_not_scanned` / `scanned_not_loaded`).
  `tools/discovery_audit.sh [--only=a,b] [-- bench args]` runs it over 17 poses/settings (default,
  lod_error 4, underground, east, high, deep, far origin, 5 cm voxels, fly, on 25 LODs (`worlds/lods25`)
  `lods25_10km` looking down from 10 km up, `lods25_100km` at the horizon from 100 km up, and planets: Earth's
  `planet_pole`, `planet_equator` (world y level there) and `planet_high` (100 km up), a 2 km planet at 5 cm's
  `tiny_pole`, `tiny_equator` and `tiny_space` (5 km out, the planet in view)) and writes
  `bench/results/<date>-discovery.md`. Run it after touching the discoverer or the SDF.
- Hole hunting: run the main scene with `godot --path adapter/godot/project -- --marks=DIR`; H saves the camera
  pose, a screenshot, the chunk counts and a discovery audit to `DIR/marks.jsonl` (closing the window
  saves a last pose); F5 saves the live instance edits (the digs) to `user://<world>.edits.json`, which a world file's
  `"edits"` loads. Replay a mark with `bench.sh --cam_pos=... --pitch=... --yaw=... --lod_error=4`. R records the
  viewport frame by frame (half size) and the pose of each frame to `DIR/rec_NNN/` until pressed again
  (`debug/frame_recorder.gd`): for what one screenshot misses (a flicker, a chunk wrong for a few frames).
- `--view=N` debug views: 1 normals, 2 LOD, 3 page, 4 wireframe, 5 chunk, 6 group, 7 quad index,
  8 faceted (clay, per-triangle normals: crisp creases; the shapes scene starts in it), 9 material (palette ids),
  10 / 11 the bark seam probe (raw bytes, `bench.gd --probe`), 12 biome (each material's debug colour: a climate's
  biomes; B toggles it in the player), 13 coverage (hidden quads magenta, see Coverage), 14 LOD fade (chunks fading in
  cyan, fading out magenta; `--lod_fade=S`, docs/discovery-lod.md), 15 fluid cells (the fluid's octree over the shaded
  terrain, a planet only: docs/fluid.md "The debug view"). The ids and names are one table, `src/debug_views.hpp`
  (`VoxelTerrain.get_debug_views`): the player's HUD names the view shown on its first line, V steps through them and
  F1 lists them all by number. The player's `--spawn=U,V`
  (metres along the base's tangent plane, `VoxelTerrain.get_tangent_position`) starts it above that point.
- `tools/fluid_test.sh [--no-build] [--world=PATH]` (`res://debug/fluid_spike.tscn`, `FluidSpike` over the core's
  `FluidCheck`; Dawn: `ov_dawn --fluid-check`): the fluid's GPU pool and apron pass against the CPU's fill on a world's
  octree (default tiny.world.json); needs a window. docs/fluid.md "Checks".
- `res://debug/spike.tscn` (`QuadPoolSpike` over the core's `QuadPoolCheck`): isolated test of the GPU -> page path (write, indirect
  count, kills) with CPU verification; run it after touching `QuadPagePool`.
- `tools/bench_compare.sh [--runs=2] "a:--lod_error=2" "b:--lod_error=4"`: interleaved runs,
  median table with spread and Δ%, written to `bench/results/<date>-compare.md`.
- `tools/bark_seams.sh [--no-build] [--only=a,b]` (needs a window, ~2.5 min): the 5 cm forest at six close-up poses
  (marks where seams were seen), `bench.gd --probe` (page shader views 10 / 11: the bark's grain, chunk, LOD, depth,
  normal azimuth as raw bytes) and `tools/bark_seams.py`: pairs of neighbouring bark pixels, inside a chunk / across a
  same-LOD border / across a LOD change, where the grain steps 4x more than next to it; fails on lines of such jumps
  (> 100 pairs) or > 5% of same-LOD border pairs jumping. Writes `report.md` and `<pose>_seams.png` / `_shaded.png`.
  Run it after touching the bark, `value_noise` or the page shader's normals. The float hash failed it (270 pairs on
  lines on one pose); the current bark: 0.02% of pairs jump inside chunks, 3% across borders.
- `tools/frame_test.sh [--no-build] [--world=PATH]` (`FrameSpike` over the core's `FrameCheck`;
  on Dawn: `ov_dawn --frame-check[=VOXEL_M]`): GPU vs CPU check of the integer
  frame and the exact noise at 5 far origins: WorldPos and anchors, then every probe of the probe
  table bit for bit over a fixed grid plus 1,024 hash-random points per origin (hash, octave
  decomposition at k 0..62, perlin3/2, a 2D and a 3D fBm, the archetype IR's `arch_*`
  sets, at LODs 0, 1, 5, 14, 24), pairs reaching the same voxel, absolute points identical
  at every origin, and continuity along lines across voxel and noise-cell low-word wraps; then `AtmosphereCheck`
  (`atmosphere_check` in the report: the atmosphere's passes against their CPU reference, docs/look.md). Run it after
  touching `world_coord.hpp`, `gpu_frame.hpp`, `chunk_math`, `exact_noise.hpp`, the SDF or `atmosphere*`. A new noise or SDF
  term adds an entry (CPU fn + GLSL fn) to `make_probes()` in `src/frame_spike.cpp`.
- `tools/origin_parity.sh [--world=PATH] [-- bench args]`: the same world point seen
  from different origins (`--camera_voxel`): runs zero, zero2 (determinism), then pairs one root span
  apart near 0, at ~1e15 m and at 2^48 (voxel and noise-cell low-word wraps). Each pair must load the
  same non-empty chunks with identical mesh digests (`chunks.json`); pair screenshots are informational
  (a camera 229 km from its origin jitters at the cm level). Report: `bench/results/<date>-parity.md`.
