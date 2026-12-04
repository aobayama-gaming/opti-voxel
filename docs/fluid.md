# Fluid

Plan, approved with the user (2026-12-04); the octree is in (`src/fluid_octree.*`), the rest is the design. The engine's
grid fluid: one isotropic 3D solver on the GPU in a brick octree around a small world, its cells cubes whose size grows
with the height above the ground. The weather is its first user (`docs/weather.md`); smoke, fire and steam can come
after on the same core. It never feeds the SDF: the terrain stays a function of the absolute position.

## Why a cubic octree
The column model (`feature/weather-levels`, never merged: a cube sphere times stretched levels) is a real 3D fluid,
but not an isotropic one: the vertical wind lives on other faces than the side wind and goes through other code, the
convection, the rain, the cloud's radiation and the ground's heating are per column, and the grid is a sphere's (the
cube's corners and seams were where it blew up, 2026-11-26). On a tiny planet none of that buys anything:

- **The air is as tall as the planet is wide.** A 2 km planet under 1-3 km of air: the weather is as tall as it is
  wide, so cubes fit it. A shell grid's thin-atmosphere assumption is wrong there (its cells twice as wide at the top).
- **The game happens in 3D near the ground:** fog filling a valley, wind round a hill or a house, a cap cloud on a
  peak, a chimney's smoke. Relief, caves and anything built are walls read from the SDF; a surface grid has none.
- **Any shape:** gravity and height come from the base (sphere, torus, flat), the cells don't know which.
- **A GPU's favourite shape:** uniform blocks of cells, stencil passes, multigrid.

**Scope, and its limit:** cubic cells fit while the air is about as tall as the world is wide. The cloud layer (1-2 km)
needs cells of ~100 m at most; at ~10M cells that covers a planet up to ~15-20 km in radius. An Earth (40,000 km
round, 10 km of air) needs flat cells (10 km wide, 100 m thick), which only a surface grid has: a different model,
not planned. The user commits to tiny planets (2026-12-04): many of them, one simulation each.

## The octree
- **Bricks:** the unit is a brick of 8^3 cubic cells. Level `L` cells are `CELL_M 2^L` wide (`CELL_M` from the planet
  file, 25 m by default); a brick of level `L` covers `8 CELL_M 2^L`. The octree only says which bricks exist and at
  which level: the GPU works brick by brick, never cell by cell through a tree.
- **Refinement by height above the ground** (fixed for the planet's life, the same for every player): the height is
  the terrain SDF's distance, not the base's, so fine cells hug the mountains too (where their clouds form). Bands in
  the planet file, `levels: [{ "up_to_m": 400 }, { "up_to_m": 1200 }, { "up_to_m": 3000 }]` by default: 25 m cells to
  400 m, 50 m to 1200 m, 100 m to the top. A brick takes the finest level any of its points needs.
- **The build** (`FluidOctree::build`, CPU, once): from the coarsest bricks over the ground's box down, a level at a
  time (`refine`: the level's bricks classified in `parallel_for`, then their leaves kept and the split ones' children
  taken to the next level; the 2:1 balance's splits go through it too). A brick's centre
  decides first (the distances are bounds, so every point is within its half diagonal of them): no air possible,
  dropped; the centre itself in a finer band, split into 8; even its lowest possible point in its band, kept. Only an
  undecided brick reads 5^3 points over it (every 2 cells, the cut lattice's even points; every point within `0.22 side`
  of one) for tighter bounds. The cut cells and the frames run per brick in `parallel_for` (the frames read the base
  only, `FluidGround::altitude_m`, never the terrain).
- **2:1 balance:** a brick's neighbours (faces, edges, corners) are at most one level apart: after the build every brick
  more than one level coarser than a neighbour is split, until none is (test: every brick's 26 sides).
- **Bricks sit on the global lattice**, so a band ends on a brick's edge, not at its height: a coarser brick straddling a
  band's top splits whole, and the finest cells reach up to one brick over their band (at 50 m a brick is 400 m, the
  first band's whole height). That, not the bound, is the octree's waste.
- **The ground and the lid:** "air" is `min(terrain, top_m - height)`: the lid is cut like the ground. A brick the
  ground or the lid crosses gets its cut cells (below); a brick whose every cell is closed is dropped.
- **The ground it reads** (`FluidGround`): a curved `BaseSurface` (`altitude_m`: the base's altitude and up in metres
  from its centre, `up_dir`'s rule, the one source of the base) and a terrain function over it: the height over the
  terrain at a point, given its altitude, with a declared `slope` (the most it changes per metre, at least 1). The bands
  read the height as it is (so they are metres over the ground whatever the slope), the bounds widen their reach by the
  slope. None: the base itself. The function is called from the build's `parallel_for`: it must be reentrant. Positions
  are metres from the base's centre. A flat base is refused until the wrapped tile.
- **Over a world's terrain** (`FluidWorld`, `fluid_world.hpp`): the terrain function is the cascade's `ground_field`
  (thread-safe) at the point rounded to a voxel, read at the coarsest LOD whose lattice step is under a quarter cell
  (`read_lod`: LOD 7 at 5 cm voxels and 50 m cells), its distance taken as the height (never more, so the bands come
  out at least as fine as asked) with slope `SDF_SLOPE` 2 (the cascade's distance isn't a strict bound, and a coarse
  LOD extends its lattice reading along the gradient). `FluidWorld::build(world file)` configures an SDF of its own from
  the file (a running world is never read: its edits are left out) and builds the octree and its lines;
  `FluidWorld::Builder` runs it on a worker of its own (a pool task couldn't: the build's `parallel_for` waits).
  Test: on `tiny.world.json`, 1 m over the ground along 200 directions is always a finest brick. A runtime edit (digging) rebuilds the bricks it touches: later, its own PR. Past `MAX_BRICKS` (2^20, a build
  argument) the build refuses: a settings mistake, not a world.
- **Size, measured** on the 2 km sphere with 3 km of air (2026-12-04, the build's own counts):

  | cells | bands (m) | bricks per level | cells | cut bricks | build |
  |---|---|---|---|---|---|
  | 50 m | 400, 1200 | 1936, 808, 96 | 1.45M | 976 | 0.10 s |
  | 25 m | 400, 1200 | 7728, 2464, 944 | 5.70M | 2632 | 0.38 s |
  | 25 m | 200, 600, 1400 | 5232, 1432, 944, 72 | 3.93M | 2536 | 0.33 s |

  The plan's estimate was 2.6M at 25 m: the lattice costs 1.5-2.2x; a fourth level wins a third back. Uniform 25 m
  would be ~31M. The first PRs run at 50 m; the band sizes are data. The build times above are with the analytic base.
  Over `tiny.world.json`'s terrain (2 km, 819 m of relief) at 50 m: 3444 bricks, 1.76M cells, 1.5 s, of which the cut
  cells' corners (9^3 SDF reads per cut brick, ~20 us each at LOD 7) are 1.45 s and the refinement 64 ms. The lever
  is a cache of the corner samples shared by neighbouring bricks (each face's 81 are read twice), then fewer reads in
  a cut brick's cells far from the ground.
- **The debug view** "Fluid cells" (`DebugView::FLUID_CELLS`, 15; the player's V or F1): the Godot adapter's
  `FluidCellView` (a child of the terrain) asks the `Builder` for the world's octree the first time the view comes on and
  draws `FluidWorld::cell_lines` over the shaded terrain: per brick the cell lattice on its six faces, its edges
  brighter, the finest level green, then yellow, blue, magenta. The HUD names the bricks, cells, levels and the build
  time. A flat world draws nothing and says why.
- **Indexing:** a brick table (level, integer brick coordinates, its cut block) in a fixed order (level, z, y, x), and
  26 neighbour slots per brick (`FluidOctree::Neighbour`): `SAME` a brick of its level, `COARSER` the brick one level up
  holding the region, `FINER` a run of `finer()` listing the region's children that touch it (a face 4, an edge 2, a
  corner 1, -1 where the ground has none), `NONE` no air there; tested both ways (a `SAME` points back, a `FINER`
  child's `COARSER` is the brick). For the render and the queries, a coarse 3D indirection grid over the planet's box (one entry
  per coarsest brick, pointing into a small per-entry tree when finer bricks are under it). Coordinates are integer
  cells from the planet's centre, int32 is enough (a 20 km planet is under 2^11 coarse bricks a side); positions on the
  GPU are relative to the planet's centre in metres, never absolute (`docs/integer-frame.md`: the planet's centre is
  its own frame, its world position stays int64 on the CPU).

## The state
- **Per cell, all in one brick pool** (buffers of bricks, a brick's cells contiguous): the wind (3 components, the
  cell's centre), the scalars (potential temperature, vapour, cloud water, rain; a user adds its own), and the frame
  (the base's up and altitude, `FRAME_FLOATS`).
- **Cut cells** (bricks the ground or the lid crosses only; the others are wholly open): the cell's open volume and its
  6 faces' open shares (`CUT_FLOATS`), from the air's distance at the brick's 9^3 corners (integer lattice points: a
  corner two bricks share has the same bits in both, so their shared faces' shares are equal to the bit, tested): one
  function for a face and a cell (`open_share`), the corners' range when it decides, else trilinear (bilinear on a
  face) at 4 sub-samples a side, each counted by a smooth step over its width (an axis plane exact). A brick whose air
  bound clears half a sub-sample is wholly open without a corner read. The open volume of the 2 km sphere's 3 km shell and of a torus's: within 1% of the exact ones (tested).
- **Aprons** (`FluidApron`, the CPU form; `FluidPool`, the GPU pass, its GLSL beside it): each brick is stored with a
  1-cell apron (10^3 slots for 8^3 cells; the pool is per brick, per field, its 1000 slots), filled from its neighbours
  before each stencil, in two phases. Phase 1: a same-level neighbour's cell copied, a finer one's 8 children averaged
  (restriction), no brick there (the ground, past the lid) the brick's own nearest cell (zero gradient; the walls
  proper are the cut cells' fluxes). Phase 2: a coarser neighbour's cell extended along its slopes, minmod-limited,
  read across the coarse brick's own apron as phase 1 left it (so across the transition the coarse cell sees the fine
  side's mean), then clamped to the cells it read. A linear field comes out exact and no slot holds a new extremum
  (tested); a prolonged slot whose offset points to a wall (no brick on that side) takes the other side's slope, first
  order there (`FluidApron::extrapolation`: AT_WALL, never INSIDE the air, tested). Every stencil kernel then reads
  only its own brick: one code for every cell, the transitions confined to the apron pass. Memory: 1000/512 of the
  cells, ~2x; ~3.4M x 2 x 8 floats ~220 MB at 25 m (to measure; 16-bit scalars where they hold).
  On the GPU: one workgroup of 128 threads per brick, a dispatch per phase. Measured (`tools/fluid_test.sh`,
  tiny.world.json at 50 m, 3444 bricks, 4 fields): bit-identical to the CPU's fill, 0.59 ms a pass, submission
  included (RTX 3070 Laptop); the slots: 1.39M copied, 39k restricted, 166k prolonged (4.3k at a wall), 86k own.
- **Face velocities** (MAC), the projection's: on every open face, the face's normal speed. At a coarse-fine face the
  face is split into its 4 fine sub-faces, owned by the fine side.

## The transitions (fine meets coarse)
The user's question (2026-12-04): is the change of cell size safe? Yes if four things hold, each with its test:
1. **Conservation by construction:** every flux is computed on the fine sub-faces; the coarse cell's flux through
   that face is their sum (Berger & Colella 1989's refluxing, here simply the face's ownership). Mass, heat and water
   crossing a transition are exact to float rounding. Test: a blob advected up through two transitions and back, its
   total within 1e-5, its range within its start's.
2. **No false wind at the seam:** a uniform wind blowing across a transition stays uniform (the projection makes no
   pressure at the seam). The Poisson operator at a coarse-fine face uses the fine cell and the coarse value
   prolonged to the fine cell's level (Losasso, Gibou & Fedkiw 2004, "Simulating water and smoke with an octree data
   structure": symmetric, so the matrix stays SPD and the solver stable; first order at the seam only). Test: uniform
   flow, divergence after projection under 1e-6 of the flow's, the wind's change under 1e-4.
3. **A thermal crosses intact:** a warm bubble (Robert 1993 / Bryan & Fritsch 2002) rising from 25 m cells into 50 m
   ones keeps its rise speed and buoyancy within the coarse grid's resolution; what it loses is the detail under 50 m,
   which is the point. Test: the bubble's top height and peak w against the same bubble on a uniform 25 m grid.
4. **Small eddies fade, they don't reflect:** an eddy smaller than a coarse cell is averaged out when it rises, not
   bounced back as noise. The limited flux scheme damps it; checked on the dry convective boundary layer with its top
   straddling a transition (the w rms profile continuous through it).

What it won't do: a coarse region can't hold features smaller than its cells, by design (aloft, the weather's features
are larger). Horizontal wind mostly stays inside its band; the transitions are crossed by rising and falling air, rain,
and air going over a mountain, which tests 3 and the mountain wave (below) cover.

## The solver
One step (`dt` under the finest cells' advective CFL, 0.5; one dt for every level to start, per-level subcycling only
if the cost asks):
1. **Advect** every field, the wind's three components included, with **one** conservative flux-form scheme (limited
   linear reconstruction, SSP-RK2: the column model's, which passed the dry boundary layer at 0.625 w* and kept BOMEX's
   water where MacCormack made 0.25 g/kg per 5 min), through the MAC face speeds. One kernel for every field.
2. **Forces:** buoyancy along the local gravity, Coriolis `-2 Omega x u` with the planet's spin vector (the full 3D
   rotation, not only its vertical part), the users' sources (the weather's physics).
3. **Project:** face speeds from the cells' wind (averaged), the Poisson equation for the pressure over the open
   volumes and apertures (cut cells: Ng, Min & Gibou 2009; Batty, Bertails & Bridson 2007), the face speeds made
   divergence-free, the cells' wind corrected by the averaged pressure gradient (the approximate projection of
   Almgren, Bell & Colella's AMR codes and Gerris, Popinet 2003). **Multigrid** whose levels are the octree's own plus
   coarser ones, a red-black Gauss-Seidel smoother inside each brick, V-cycles warm-started from the last step until
   the residual drops 1e-4; replaces the column model's 20 plain sweeps.
- **The checkerboard risk:** a cell-centred wind can hold an odd-even pattern the face projection doesn't see (the
  column model's collocated w held 70-90% of its rms that way, 2026-11-25). Measured each test by the weather
  debugger's checkerboard line; if it shows, the wind moves to the faces (full MAC staggering) in every direction.
- **Walls:** a closed face's flux is zero; the ground's exchange (drag, heat, vapour) goes through a cut cell's wetted
  area. **The top:** a lid over a sponge (Rayleigh damping over the last ~10% of the height, as the cloud-resolving
  models do), so gravity waves leave instead of reflecting.

## Gravity and height
From the base shape (`BaseSurface`): `g(p) = -g n(p)`, `n` the unit gradient of the base's distance (a sphere: radial;
a torus: away from the tube's centre circle; flat: up), the height `z(p)` the base's distance. Every user reads them:
the reference state (density, Exner, the start's sounding) is a function of `z`, buoyancy points along `n`, rain falls
along `-n`. The refinement's height is the terrain's distance (above), the physics' the base's. Computed once per cell
at build, stored (a cell's `n` as 3 floats, `z` as one).

## The GPU side
- **Device:** the main `ov::gpu::Device` (the render thread), because the clouds read the state directly; a tick's
  passes are spread over the frames of the tick's period with a per-frame budget (as the meshers' pacing), the
  published state double-buffered and blended in time by the render. A tick's `OV_TRACE` span, its hand-off a
  `Trace::flow`.
- **Both adapters:** everything goes through `ov::gpu::Device`, so Godot and Dawn get it alike (Dawn's 3D textures:
  check at the render PR).
- **Kernels:** a dispatch per pass over the brick list (one workgroup per brick, 8x8x8 or 8x8x4), the brick's 10^3
  apron in shared memory. Constants (8, the apron, the field offsets) are C++ substituted into the GLSL
  (`GPUFrame::glsl_functions()` shows how), never retyped.
- **Readbacks:** the users' small summaries only (the weather: per surface cell wind, rain, temperature, every tick;
  async, counted, deleted on the last), never the whole state.
- **Float:** not bit-exact across GPUs. The fluid is a look and a gameplay state, never a terrain input, so the
  float-mirror rule doesn't apply; one engine runs it for everyone (a multiplayer world would take one host's).

## Cost model (estimate; the PRs measure it)
Traffic per cell and step: advection ~0.5 KB (8 fields, 2 stages, 7-point reads), projection ~1-2 KB (a few V-cycles),
physics ~0.2 KB: ~2.5 KB. With the measured octrees: at 50 m (1.45M cells) ~3.6 GB a step, ~15 ms at ~250 GB/s; at
25 m with 4 levels (3.9M) ~10 GB, ~40 ms. At the 2 Hz tick, one step a tick (25 m cells, 10 m/s: the CFL allows 1.25 s, a
tick is 0.5 s), that is ~0.5 ms a frame at 60 fps at 50 m, ~1.3 ms at 25 m. The first PRs measure at 50 m and the band
sizes follow the measure. A sped-up weather (`time_scale` > 1) multiplies the steps. If the lattice's waste costs too
much, the lever is smaller bricks near the ground (4^3), measured against the kernels' efficiency.

## Checks
`tools/fluid_test.sh` (`FluidCheck` on a local device: Godot's `FluidSpike`, Dawn's `ov_dawn --fluid-check`): a
world's octree, its pool holding three linear fields and a hashed one, the apron pass on the GPU against the CPU's
fill slot for slot (ok: none past 1e-6 of the fields' magnitude), the linear fields' slots against the field (1e-5 of
it), every kind of slot present, none extrapolated inside the air. The pool is one storage binding, at most 128 MiB
(WebGPU's guarantee; `FluidPool::create` refuses past it): ~8.4k bricks of 4 fields, 4.2k of 8. The 25 m weather
binds per field (a later PR).
Pure parts (CPU, doctest, CI): the octree's build (bands, 2:1 balance, no brick inside the ground, the refusals), the
brick table and neighbours, the apron's restriction and prolongation weights (a linear field exact), gravity and height
per base, the cut cells' fractions (a plane and a sphere against their exact volumes), the reference state.
GPU (`ov_dawn --fluid-check`, headless like `--check`: no window; the same cases on the Godot device through a report
node): the four transition tests above; the Poisson solve's residual and its convergence per V-cycle; a closed box at
rest stays at rest (walls and cut cells make no wind); the **dry convective boundary layer** (Moeng & Sullivan 1994:
w rms peak ~0.63 w* near 0.35 h, the column model's 0.625); **flow over a hill** (Schär et al. 2002's mountain wave
benchmark: the wave's pattern and its decay into the sponge) for the walls and the cut cells.
The weather's own (BOMEX, the typhoon, the hour on the tiny planet and the torus) are in `docs/weather.md`.

## PR order
Each PR builds, passes its tests, and is small enough to review (~1,000 hand-written lines).
1. **The octree** (core, CPU, no GPU; in): `FluidOctree` built from a `FluidGround` and the bands, the brick table and
   its neighbours, gravity and height, cut cells; doctest.
2. **The GPU pool and the apron pass** (in): `FluidPool`, `FluidApron` (its CPU oracle), `FluidCheck`
   (`tools/fluid_test.sh`, `ov_dawn --fluid-check`).
3. **Advection** (one flux kernel), the blob through transitions; the planet file's `fluid` block (`cell_m`,
   `bands_m`, `top_m`) and the state's debug view once a field moves.
4. **The projection** (multigrid, cut cells, sponge): uniform flow across a transition, the box at rest, the hill.
5. **Forces and the dry boundary layer:** buoyancy, Coriolis, the warm bubble across a transition, the dry CBL.
Then the weather on top (`docs/weather.md` "The rewrite"). Smoke, fire and steam are later users; water needs a free
surface (FLIP or a level set) on top of the same grid and solver, not designed here.
