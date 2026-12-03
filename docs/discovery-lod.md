# Discoverer, view-dependent LOD, destroy and coverage

Which chunks are scanned, loaded and dropped. Run `tools/discovery_audit.sh` after touching the discoverer or the SDF.

- Discoverer: the cull verdict of a node only depends on its id and the (fixed) SDF, so it is cached
  across scans (`CullCache`; its `verify`, the unit tests', recomputes every hit and counts the mismatches). The walk is breadth first, one wave per LOD: each wave's uncached nodes give
  their 8 corners, deduplicated on the voxel (~6 nodes share a corner), evaluated in one batch
  (`SDFBase::evaluate_batch`; `SDFCascade` spreads it over the `WorkerThreadPool` with the
  allocation-free `Terrain::point`). `VoxelTerrain.discoverer_mode` / `--discoverer=cpu|gpu` (bench
  and player): 0 CPU, 1 GPU (default). The GPU path,
  `LocalPointsGPU` (`src/local_points_gpu.*`, shared with the site walks' `FieldGPU`), runs the cascade passes on point
  items (`CascadePasses::create_points`, `CascadePointsGPU::cull_values`: the unit register read back, metres on the CPU
  with `SDFCascade::to_metres`) on a **local device (`ov::gpu::create_local_device`) on a thread of its own**
  (`LocalGpuThread`, `src/local_gpu_thread.*`, which a local RenderingDevice needs: one thread makes it, uses it and
  frees it): the discoverer runs its passes' create, each wave's `cull_values` and their free there, waiting. The
  World owns the thread and a restart hands it to the next world (`World::Kept`, `VoxelTerrain.restart_world`): the
  passes freed park on the device (`Device::park`) and the next world's create takes those built alike, so a restart
  makes no device and no pipeline (`gpu_init` 2.1 s per world -> ~2.3 ms, the mixer's 3D view). It does nothing on the
  main RD or the render thread. No local device (headless): one
  warning, CPU. Both paths give the same bits; `--discovery_compare=1` runs a fresh CPU scan for every
  scan and ERRORs on any difference (its time counts in the discoverer's latency stat): run `discovery_audit.sh -- --discovery_compare=1`
  (and `--world=res://worlds/lods25.world.json`) after touching the discoverer, the cascade passes or `CascadePointsGPU`.
  `stats.json["discoverer"]`: mode, scratch MB, `gpu_init_ms` (device + shader, before the first scan),
  compare counts, first and last scan (scan / cull / walk
  ms, corners, unique corners, dedup ratio, per wave GPU ms, batches, readback bytes). `--cam_pos=X,Y,Z --pitch=DEG --yaw=DEG` place the bench camera;
  `--camera_voxel=X,Y,Z` makes the scene (camera, lights, cam_pos) relative to that absolute voxel
  instead of the world origin.
- Error per LOD (`VoxelTerrain.lod_pixel_errors`, `World::Settings::lod_pixel_errors`, `--lod_errors=4,4,2,1,1` in bench.gd
  and the player; empty by default): entry L replaces `lod_pixel_error` in LOD L's distance (0 or past the list:
  `lod_pixel_error`). LOD L's band runs from LOD L-1's distance to its own, so a finer error than the LOD below widens it
  (more of its chunks) and a coarser one narrows it: at 2x coarser it vanishes (`setup_lod` warns). On a ground, a band
  holds about (1/e_L^2 - 1/(4 e_{L-1}^2)) / (3/16) times the chunks of the uniform error-2 band. The back ratio
  (`lod_pixel_error_back / lod_pixel_error`) applies on top. Check a new profile with `--discovery_audit=1`.
- View-dependent LOD (`VoxelTerrain.lod_pixel_error_back` / `lod_view_margin_deg`, `--lod_error_back=F
  --lod_view_margin=DEG` in bench.gd and the main scene; off by default): a scan carries a `ScanView` (camera
  chunk, forward, the view cone = the frustum's diagonal half-FOV + margin, `back_scale` = back / front error - 1).
  The split test compares `ChunkMath::lod_distance`: the distance plus back_scale times the bounding sphere's
  gap to the cone (1-Lipschitz). In the cone it is the front rule bit for bit; far behind, the back error's.
  Face neighbours stay within one LOD up to a ratio of 4 (unit-tested at 720p; 8 gave jumps of 2, so
  `setup_lod` warns past 4). View memory (`lod_view_memory_m`, `--lod_view_memory=M`; default -1 = where LOD 2
  starts, 0 = off): the view carries up to 64 `ScanView::memories` (camera chunk, view axis, fade = distance from
  the camera past M), sorted by fade, and the gap is `ChunkMath::lod_cone_gap` = min over them of gap to their
  cone + fade: still 1-Lipschitz, still a pure function of the view (audit / compare re-scan it). `remember_view`
  adds the camera chunk's view unless one there is within `RESCAN_TURN_DEG` (8 degrees), replacing the most faded
  (least recently used among equals) when full; memory 0 keeps one view, replaced on every new chunk or turn. The
  remembered axis lags the camera by up to 8 degrees, so `lod_view_margin_deg` is at least that; besides camera chunk crossings, a rescan only follows an added memory. Turning in place: about 40 memories in the
  first turn, then no rescan and no re-mesh. Walking on: the views fade with distance (no timer). `bench.gd
  --scenario=turn --turns=N` and `--scenario=turn_walk --walk=M`; `discoverer.delta_entered_total /
  delta_left_total` in each phase's stats count the churn.
  The mesher's queues are indexed by `ChunkMath::load_queue`: in the cone first, then by LOD, Morton order
  inside (batches stay compact for page culling). `--scenario=turn` (bench.gd) turns the camera 360 degrees after the load.
  Cost with memory 0 (measured in PR 34): a turn re-meshes the cone's edges, and that churn fragments pages like a fly does (on dev, a fly out and
  back already leaves +64% draw calls): after one full turn at error 1 | 4, the steady state is +26% render GPU
  vs error 1 without the split. A locality-aware compaction would close it.
- View reach in LODs (`VoxelTerrain.lod_view_max`, `World::Settings::lod_view_max`, default -1: the engine's top):
  the discoverer loads LODs 0 to this one only, the cascade keeps the engine's levels (the same terrain). The biome
  mixer's 3D view uses 10.
- Load centre (`VoxelTerrain.set_lod_centre` / `clear_lod_centre`, `World::frame`'s `p_load_centre`, default the camera):
  where the LOD rings centre, e.g. an orbit view's pivot; the camera's forward still steers back_scale and the memories.
- View floor in LODs (`VoxelTerrain.lod_view_min`, `World::Settings::lod_view_min`, `ScanView::min_lod`, read every
  frame): a node at it is never split, so the finer chunks are replaced by their ancestors at it.
  `ChunkDiscoverer::lod_at_distance` (`VoxelTerrain.get_lod_at_distance`) gives the split rule's LOD at a distance; the
  mixer floors its view at its orbit distance's LOD round the pivot (a restart loads in ~250 ms instead of timing out).
- Far limit (`VoxelTerrain.lod_far_limit`, default on; with `--lod_far_limit=0` in bench and
  player the world gets 0, no limit): the adapter hands `World::frame` the depth of the camera's far plane (Godot:
  `Camera3D.far`, which `Presets.clip_planes` ties to the altitude, ~2,100x it with a 105 km floor, when the world's LODs are above
  15; Dawn: 0, its projection is infinite). The farthest point drawn is a corner of that plane: `World` scales it by
  1 / cos(the diagonal half-FOV), ~1.86x at 75 degrees and 16:9. `ScanView::far_ids` is that reach in chunk-id
  units, rounded up to a power of two (`ChunkMath::far_ids`), and it only shrinks once the needed step falls to a
  quarter of it (`ChunkDiscoverer::far_step`: a camera bobbing around one altitude doesn't drop and re-mesh the outer
  ring). The walk drops every node whose box, grown by its half extent (skirts and boundary vertices reach past it),
  is wholly past that from the camera's LOD0 chunk (`ChunkMath::beyond_far`, before its cull test:
  `discoverer.last_scan.beyond_far`). Such a node is never drawn whichever way the camera turns, so the cut keeps
  the same splits and only loses chunks, like culled ones; the discovery audit rebuilds with the same view. Shadows:
  a caster past the far plane would need to rise far * tan(sun elevation) to reach the shadow map (~56 km at 105 km
  and 28 degrees), so nothing the terrain makes is lost. Measured on the video terrain (world climate, 25 LODs, 5 cm,
  error 1 | 3), an occlusion census of the loaded set (a tool since removed): every chunk past LOD 15-16 lies beyond the far plane's
  corners at 2-500 m above the ground, a third of the non-empty chunks and a quarter of their quads; on forest5cm
  (15 LODs) ~3%. With the limit (bench, 960x540, on | off): 23-29% fewer chunks loaded, 31-41% fewer non-empty ones,
  20-27% fewer live triangles, 8-17% fewer draw calls in view; the power-of-two step still keeps ~5% of the chunks
  past the corners (a finer step is the follow-up).
- Occlusion census (a one-frame depth readback, removed after the measure; `git log -- tools/occlusion_census.py`): which loaded
  chunks one frame's depth hides. At low altitude 15-21% of the quads in front of the camera are hidden (most of
  LODs 6-14 at 2 m: the ground hides the far ground), but a rule that keeps hidden nodes coarse must keep face
  neighbours within one LOD and its coarse mesh hidden, which needs the node's whole 3x3x3 neighbourhood hidden
  (a child's grown box must lie in its parent's: g >= 1 node size): that only drops 0-5% more after the far
  limit. Not implemented.
- Destroy check (`VoxelState`, `src/chunk_memory.*`) is incremental: the discoverer publishes each scan
  with its delta (`ScanDelta`: entered / left, merged across the scans the main thread skipped), and
  VoxelState keeps per event the dirty chunks' nearest loaded ancestors, the stall count per loaded chunk
  (split rule) and `leaving` (loaded, not scanned); `update_destroy` only looks at `leaving`. It relies
  on the scan being an octree cut. `compute_destroy_full` is the oracle: `--destroy_verify=1` checks every
  delta and every destroy check against it and ERRORs on a difference (unit test: the randomized run in
  `test_chunk_memory.cpp`). Run a fly with it after touching `chunk_memory`, the discoverer's publish or
  the meshers' result path. `destroy.rescans` counts the rare pass over the dirty set (a stale result).
- Coverage (the split rule per sub-cube): a stalled chunk stays loaded until its last dirty descendant lands, but
  it stops drawing where the chunks replacing it already have. `VoxelState::stalled` (a `Stall` per stalled chunk)
  counts the dirty chunks anchored to it, in total (the split rule) and in each of its 4x4x4 sub-cubes
  (`subcube.hpp`, `ChunkMath::subcube_bits`; `--destroy_verify` and the randomized test check it against the full
  recompute); `hidden_mask` = the sub-cubes at 0. `push_coverage` (after compaction) hands the changed masks to the
  chunks' `ChunkReleaser` owner; the direct mesher writes them, at its next `process_queue`, into header texel 2 of
  the chunk's rows and flags them in texel 1's palette word (`PageFormat::COVERAGE_FLAG`: unflagged rows skip the
  fetch; `QuadPagePool::rt_set_header`: a staging texture + `texture_copy`, since `texture_update` writes whole
  layers), so kills, fresh pages and the emit pass clear it and compaction carries it. The page shader collapses a quad
  whose 4 corners all lie in hidden sub-cubes (overlap at the cut, never a gap). View 13 draws the hidden quads
  magenta and the stalled chunks' still drawn ones orange. `destroy.coverage_*` in the stats.
- LOD fade (`World::Settings::lod_fade_s`, `VoxelTerrain.lod_fade_s`, `--lod_fade=S`; 0.25 s by default, 0 = off, the
  swaps above in one frame): a chunk and what it replaces cross-fade over S seconds with a dithered blend instead of popping. The state of
  the art for discrete LODs of opaque geometry (Unity's LOD cross-fade, Unreal's dithered LOD transition, Godot's
  visibility-range fade, godot_voxel's `lod_fade_duration`): both sides drawn during the fade, a fixed screen-space
  threshold (4x4 Bayer on the pixel, time-invariant, so FSR 2 resolves it) and complementary tests, the side fading in
  keeps `h < f`, the side fading out `h >= f`, so every pixel is drawn by exactly one of them. Geomorphing doesn't fit
  surface nets (no vertex correspondence between LODs).
  - The fade is a layer over the destroy rule and its coverage, which decide what is drawn exactly as with the fade
    off (the oracle and `--destroy_verify` don't know the fade). It only delays what they change: a landed chunk
    (written `FADE_PENDING` by the emit pass) fades in, sub-cubes the coverage newly hides fade out and are hidden at the
    end (`ChunkFade::shown_hidden` lags `Stall::hidden`), and chunks the rule destroys move to `VoxelState::dying` (out
    of the loaded set, rows kept) and fade out whole before they are freed. Fades start on ticks of the fade's length
    (`fade_ms`), so everything that changed since the last tick starts together: a chunk and what it replaces always
    share a stamp (one 16-bit stamp per row, the complementary dither). The cost: a change waits up to a tick to start.
    What the rule needs drawn again (a dirty chunk waits on a sub-cube, a split undone) is drawn at once.
  - A sub-cube fades out only paired: with a chunk starting to fade in over it in the same tick (`fade_paired`: per
    drawn chunk, the sub-cubes of the chunks fading in below it). The coverage also hides sub-cubes nothing replaces
    yet (`Stall::hidden` = what no dirty chunk waits on); fading those out dithered the parent away over nothing, dots
    through to the terrain behind while flying up and down. They stay drawn (`fade_retry`, checked again each tick)
    until a chunk lands there or the parent dies, which costs a little more overlap than the rule alone.
  - `VoxelState::update_fade(now)` runs once a frame after the destruction and compaction (World's fade clock, ms since
    start); on a new tick, the last tick's fades end (sub-cubes hidden, dying chunks freed) and the next ones start.
    Compaction moves dying chunks' rows too (`VoxelState::find_output`); a dying chunk meshed again is replaced by the
    new copy. The headers go out with the coverage (`ChunkReleaser::set_header`, header texels 3 and 4,
    `PageFormat::FadeHeader`: stamp, flags, the 64-bit mask of sub-cubes fading out) and are flushed in the same frame
    (a re-meshed chunk's old rows are killed with compaction: a header a frame late left it missing for one).
    `FADE_FLAG` in texel 1 marks the rows whose fade isn't drawn-whole, so the others cost the shader no fetch.
  - The page shader (both adapters, `PageFormat::glsl_fade()`: `page_quad_fade` / `page_fade_keep`, over the adapter's
    `page_texel`): per quad, the chunk's fade-in, and its fade-out when each of its 4 corners is in a sub-cube hidden or
    fading out (coverage's rule for hiding it); a quad pending or faded out collapses in the vertex stage, a fading one
    discards its fragments by the dither, last. Godot compiles the discard only while the fade is on (a shader that can
    discard loses early depth). Godot's shadow pass runs the same fragment test; Dawn's has no fragment stage, so its
    fading quads switch at half the fade. View 14 draws what fades in cyan and what fades out magenta.
    `destroy.fades_started`, `destroy.fades_dying`, `destroy.fading`, `destroy.dying` in the stats.
  - `--destroy_verify=1` with the fade on also runs `VoxelState::audit_fade` every frame: a loaded chunk with quads
    fading sub-cubes out with nothing drawn below or over them is an ERROR (the dither's holes); chunks fading in over
    nothing go to the log (right at a load or where terrain comes into view, a bug elsewhere: a dying chunk meshed
    again used to come back pending and fade in over nothing, the black chunks flying up and down; it is now drawn at
    once).
  - Tests: the randomized destroy test runs with and without the fade side by side: same destroy, headers follow the
    state, every fade ends once the camera stops, almost no sub-cube fades out unpaired (< 1 in 1000 fades: a pair
    whose new side died within the tick), overlaps (two LODs in one place outside cross-fades) within +15% of the rule
    alone (measured -12..+10%) and holes ~+2% (the tick wait).
- LOD blend (`World::Settings::lod_blend_cells`, `VoxelTerrain.lod_blend_cells`, `--lod_blend=N`; 0 = off): where a chunk meets a coarser one, its shading turns into the coarser one's over N cells, so the border shows
  no line. What showed it was never the geometry (the skirt seals it) but the lighting: each LOD shades with its own
  normals (a low sun's `dot(N, L)` and the ground colour by slope both read them), so the two sides of a border were
  lit apart.
  - The borders: where around each drawn chunk a chunk one LOD coarser is drawn. The neighbourhood is cut into
    half-chunk cells, 4 per axis (indices -1 .. 2; 0 and 1 the chunk's own halves): the 56 shell cells are every face
    by quarter, the 12 edges and the 8 corners, one probe each (a cell is a sub-cube of a coarser chunk, so one probe
    tells it). A bit per cell, 64 bits in header texel 5 (`ChunkBorders`; `VoxelState::_update_borders`, incremental,
    a doctest checks it against a recompute). Faces alone missed a coarser chunk across an edge or a corner (a hole at
    the corners of a finer region) and dropped a face whose quarters disagreed (a neighbour partly split). Only rows
    with a bit set carry the fade flag for it, so the others skip the header fetches.
    They depend on the neighbours, so they live in the header, rewritten like the coverage: a neighbour changing LOD
    never remeshes a chunk.
  - The coarse normals: what depends on the chunk alone is in its mesh. The cascade's level 1 (the LOD above the
    chunk's own, which every chunk's run passes through) also takes, on its points within N + 2 cells of a face, the
    sample a LOD L + 1 chunk takes there: the run's finish for L + 1 (`last_code(L + 1)`: the bits that chunk's samples
    have) and the instances of the chunk's list folded per sample at L + 1 (`CascadeGLSL::glsl_coarse_buffer`). Its
    normal goes to `coarse_normal` (uint per sample, packSnorm 8 bits); the emit pass blends the 8 around each corner of
    a quad within N cells of a face into the row's coarse texel for that quad (`PageFormat::COARSE_TEXEL`, after the
    corners: one texel per quad, the 4 corners' octahedral normals, 0 none). The fold takes this chunk's list: the records a LOD L + 1
    chunk would drop are eroded away at their drop LOD (the band rule), so they add next to nothing; where trees hand
    over to moment blobs between L and L + 1, the coarse side's blobs are not in the fine list (a record's drop LOD isn't
    on the GPU: that would need it in DefRecord). Intermediate channels at L + 1 would cost
    nothing but are not the coarse chunk's surface (its finish, the biome blend, hasn't run), so they would not match.
  - The page shaders (`page_blend_weight` / `page_blend_normal`, shared GLSL, Godot and Dawn) mix the corner's normal
    toward its coarse one by a weight of 1 at a coarser cell down to 0 at N cells from the nearest one (euclidean, so
    edges and corners round off); a cell is outside the chunk, so the weight is > 0 only within N of a face, where the
    compute side stored coarse normals (`chunk_face_distance`). The coarse texel is fetched only where the weight is
    > 0. Debug view 15 shows the weight (red; yellow: a weight with no coarse normal, a bug). A finer neighbour keeps its own: the fine
    side does the blending.
  - Cost: page rows are 326 texels instead of 261 (+25% page memory, whether the blend is on or not), a batch buffer of
    4 B per sample while on, and level 1's extra finish + fold on ~90% of its points (the strip is 3D: N + 2 cells
    from 6 faces covers most of a 32^3 box). Measured in the PR that added it (A/B on forest5cm and the climate world).
