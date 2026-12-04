# Weather

The weather is a state that changes in time over the whole planet: wind, pressure, temperature, vapour, cloud water,
rain. It is not the climate. The climate (`docs/climate.md`) is a fixed function of the position that places the biomes
and shapes the ground; the weather is simulated, forced by the climate, and read by what is drawn (clouds, leaves, later
the sea and rain). It never feeds the SDF: the terrain stays a function of the absolute position.

Status: the grid (`src/weather_grid.*`), the simulation (`src/weather_sim.*`), its worker in `World`
(`src/weather.*`) with a report (`tools/weather_report.sh`), and the clouds drawn from it (`docs/look.md` "Weather") are
in, and the mixer edits a biome's weather and plays a world's as a time-lapse. Later steps at the end. Planets only: the weather is simulated over a sphere, never over a
flat shape or a torus (decided with the user, 2026-11-24: the engine is for planets).

**Being replaced** (decided with the user, 2026-12-04): the weather moves onto the GPU fluid (`docs/fluid.md`), an
isotropic 3D simulation in a cubic octree refined by height, over any base (sphere, torus, flat). "The rewrite" below
is its plan; the sections after it describe what is in `dev` until the rewrite's last PR deletes it.

## The rewrite (plan, 2026-12-04)
Why: `WeatherSim` (the sections below) is 2D shallow water, judged a failure in game (one flat deck, no typhoons,
2026-11-25). Its replacement on `feature/weather-levels` (33 commits, never merged: a non-hydrostatic moist Boussinesq
fluid on the cube sphere times stretched levels) passed the dry boundary layer (0.625 w*) and BOMEX (cover 0.112, the
paper's 0.13), but a tick costs ~250 ms of CPU at 70 cells a face side (so it ticks at 2 Hz), its clouds were limited by
the resolution the CPU affords (a thermal 2-3 cells wide), its grid is a sphere's only, and its convection, rain,
radiation and ground are per column. The tiny planet is the game (the user, 2026-12-04: many small planets, one
simulation each); on it the air is as tall as the planet is wide, so the weather is a user of the cubic-octree fluid.

**What the weather adds to the fluid** (each a 3D operator or local to a cell; no per-column code):
- **Fields:** potential temperature, vapour, cloud water, rain (the fluid's scalars), the buoyancy `g ((theta -
  theta_ref) / theta_ref + 0.61 (q_v - q_v,ref) - q_c - q_r)` along the local gravity against the reference state, a
  function of the height (the column model's sounding, its constants and its lessons kept: the start saturates at the
  mixed layer's top, the air over the inversion on the moist adiabat, `docs/fluid.md` "Gravity and height").
- **Microphysics:** Kessler's warm rain as the column model ported it from DCMIP2016 (`kessler.f90`), per cell: the
  saturation adjustment, autoconversion, accretion, evaporation. Its rain falls through the fluid's one advection
  scheme, at the wind plus the terminal speed along `-n` (no column loop).
- **Radiation:** clear air relaxed to its equilibrium (Held & Suarez, the column model's `relax_days`, local); a
  cloud's longwave cooling and the sunlight reaching the ground both from the cloud water's optical depth along a ray,
  one march function for any direction (up for the longwave, towards the sun for the shade): cloud shadows fall where
  the sun puts them, on slopes too.
- **The ground:** every cut cell's wetted area is ground. Its state is a force-restore slab (Deardorff 1978, the column
  model's) on the sun's angle to the ground's own normal (the SDF's, so a south slope warms first), its biome weather
  (`ground_k`, `thermal_inertia`, `wetness`, `z0_m`, `storms`) sampled once at its point, the bulk fluxes into the cell
  through its wetted area. The ground's later state (frost, snow, puddles) is the weather's to keep and the page
  shader's to draw; it never changes the SDF.
- **Dropped from the column model:** the shallow convection (EDMF: resolved at 25 m), the partial cloud (added back
  only if BOMEX at 25 m asks for it), the cube sphere grid, the stretched levels, the surface exchange's x15-40 twist
  (measured again at 25 m before keeping any).
- **The render:** the clouds read the cloud water through the fluid's indirection grid and brick pool (trilinear in a
  brick, the aprons make the bricks meet), two states blended in time, the noise only its texture (`0.5 + u`, as now).
- **Queries and gameplay:** a per-ground-cell summary (wind, rain, temperature, vapour, cloud over it) read back each
  tick: the player's HUD, the leaves' sway, the sea later.
- **Checks** (GPU, headless through `ov_dawn`): **BOMEX** (Siebesma et al. 2003: cover ~0.13 near the base), **sea
  fog** (the column model's case), the **warm-core vortex** on an f-plane (Reed & Jablonowski, DCMIP2016) growing into
  a typhoon, a **mountain** with moist air blowing over it making a cap cloud, an **hour** on the tiny planet and on a
  torus with nothing drifting (energy, water, mean temperature). Each with the numbers it must hit, in its PR.

**PR order** (after the fluid's five, `docs/fluid.md`):
6. Moist fields and Kessler, the rain through the advection; BOMEX, sea fog.
7. The ground: cut cells' ground state, the sun and the day, biome forcing, radiation with the ray march; the hour on
   the tiny planet.
8. The weather in `World` (the GPU tick paced over frames, the queries, stats, the report and the mixer's time-lapse on
   the new state); `WeatherSim`, `WeatherGrid` and their tests deleted, the planet file's `weather` block replaced.
9. The clouds drawn from the fluid's state (Godot, then Dawn).
10. The torus and the flat (a wrapped tile) planets; the typhoon and the mountain cloud.
`feature/weather-levels` stays unmerged as the reference for constants, benchmarks and lessons; its code is not ported.

## Grid
`WeatherGrid` (`src/weather_grid.*`, engine-free, double): the planet's directions as an equiangular cube sphere, 6 faces
of N x N cells.
- **A face** is a cube axis (`MAJOR`) with two tangent axes (`U`, `V`, `U x V = MAJOR`, the table `WeatherGrid::FACE`).
  A direction belongs to the face of its largest |component| (x before y before z on a tie), at the angles
  `a = atan(d.U / d.MAJOR)`, `b = atan(d.V / d.MAJOR)` in [-pi/4, pi/4]; its cell coordinates are `x = (a / (pi/2) + 1/2) N`
  and `y` likewise. Equal angles keep the cells' areas within a factor ~1.4 (unit test; a gnomonic grid's: ~5).
- **Size:** N in [4, 1024]. On the 2 km planets N = 64 gives ~49 m cells (24.6k cells), N = 128 ~25 m (98k).
- **Layout:** each face padded with a halo of 1 cell; x fastest, then y, then the face (`index`). A field has `comps`
  floats per padded cell, interleaved. The same layout is a 3D texture (N + 2 wide and high, one layer per face).
- **The halo** (`fill_halo`): each halo cell along an edge is a bilinear read of the neighbouring face's interior at the
  halo cell's centre extended past the edge (a table of 4 sources and weights, made once). A cube corner's halo cell,
  which no face holds (three faces meet there), is linear in its own face's chart: the two edge halo cells beside it
  minus the interior corner cell, filled after the edges. A smooth field read through the halo (`sample`, bilinear
  between the 4 centres round a point) is second order everywhere, edges and corners included (unit test: worst error
  under 0.01 at N = 32 for a field of unit-scale gradients, divided by ~4 at N = 64; reading a corner from a third face's
  nearest cells was first order, 0.015 at N = 32).
- **Positions:** the grid is directions only. A cell's place is its direction at an altitude over a SPHERE
  (`cell_voxel`: the centre plus the direction times radius + altitude, rounded to a LOD0 voxel), so the climate can be
  sampled under it with the integer frame (`SDFCascade::climate_at`).
- **GLSL:** `glsl_lookup` gives `vec3 weather_uvw(vec3 dir, float n)`: the padded texel coordinates over [0, 1] and the
  face's index, its face table generated from `WeatherGrid::FACE` (one source). It is float and not bit-exact with
  `sample` (atan in float32, hardware filtering): the weather is a look, not a terrain input, so the float-mirror rule
  (`docs/gotchas.md`) does not apply. The direction a shader passes is the base's up at the point (`base_up`), never an
  absolute position.

## Simulation
`WeatherSim` (`src/weather_sim.*`, engine-free, CPU): one layer of rotating shallow water over the whole planet on the
grid, carrying vapour and cloud water. Every interior cell is written from the previous state only, so `parallel_for`
over the rows (LOW priority) gives the same bits on any thread count; the halos are refilled between passes.
- **State** (`Field`, per padded cell): the wind, a 3D vector tangent to the sphere in the planet's axes (no per-face
  frames at the seams); `ETA`, the layer's thickness anomaly, its pressure `c^2 ETA` (`WAVE_MPS` = 20 m/s);
  `TEMP`, the air's temperature anomaly; `VAPOUR` (saturation 1) and `CLOUD`, cloud water. **Diagnostics** (`Diag`):
  the cover (`CLOUD / FULL_CLOUD`), the type (stratus 0 to cumulus 1, rising with the lift and the heat) and the rain.
  The cloud cover and type are only the simulation's: biomes don't set them.
- **A substep** (`step(dt)` cuts dt into substeps of at most half a cell over the wave speed, the gravity waves' CFL):
  1. The air from upstream (semi-Lagrangian: the state sampled where the wind brings it from), the Coriolis as an exact
     rotation of the wind about the up by `-f dt` (`f = 2 Omega n_y`), the wind relaxed towards its target, the drag,
     the temperature relaxed to the biome's heat, the vapour raised towards its moisture.
  2. The pressure: the wind pushed by `-grad(c^2 ETA - BUOYANCY TEMP)` (warm air makes a low), central differences
     through each cell's dual vectors (made once from its neighbours' positions, so the cube's distortion is in them).
  3. The column: `ETA` follows the divergence; converging air rises (the lift), lowering the saturation (`1 +
     SATURATION_HEAT TEMP - SATURATION_LIFT lift`): vapour past it condenses, cloud under it evaporates, cloud past
     `RAIN_CLOUD` rains out; a little diffusion (`DIFFUSION`, a stabiliser).
- **Coriolis:** a game value from the storm radius: `Omega = c / (storm_m sqrt 2)`, so the Rossby radius at 45 degrees
  is the planet file's `storm_m` (a quarter of the radius by default). The real Omega on a 2 km planet makes no storm;
  on it the default gives a 222 s rotation of the weather (not the sun's day).
- **The prevailing wind** (`prevailing`): east (the pole is +y) times `-sin(6 |latitude|)`: trade easterlies peaking at
  15 degrees, westerlies at 45, polar easterlies at 75, calm at the equator and the poles.
- **Storms:** each substep a cell starts one with its biome's chance (`storms`: what a whole planet of that biome
  starts in an hour), drawn from a hash of the seed, the tick, the substep and the cell; a storm is a warm, moist low of
  the storm radius (`inject_storm`) which the Coriolis spins up: counterclockwise in the north, clockwise in the south.
- **Cost** (a standalone run of the core, one thread, this laptop, 2026-11-24): a 0.1 s tick at N = 64 (24.6k cells,
  one substep) takes ~4 ms; at 10 ticks a second that is 4% of one core.

## Forcing
Each cell's biome weather (`Climate::BiomeWeather`, a biome's `"weather"` block, `docs/climate.md`): the cell's biome
weights at its centre on the ground blend their biomes' values. `wind` scales the prevailing wind there, `drag` the
ground's drag (forest high, sea and ice low: wind builds over open water), `heat` the temperature the air relaxes to
(hot ground: a thermal low the air flows into), `moisture` the vapour the ground gives (a biome over 1 makes cloud by
itself; under, cloud only where air converges), `gust` the look's gusts, `storms` the storms it starts. The forcing is
sampled once when the weather starts (the climate never changes); the weather never changes the ground.

## Planet file
`"weather"`: on by default over a sphere (`"on": false` turns it off), refused over a flat shape or a torus. `grid`
(cells a face side, 64), `tick_hz` (10), `time_scale` (game seconds a real second simulates, 1), `prevailing_mps` (8),
`storm_m` (0: a quarter of the radius), `spin_up_s` (game seconds simulated before the first frame, 60). At
`time_scale` 1 and the default prevailing wind a 2 km planet's weather crosses its half circumference in ~10 minutes.

## Worker
`Weather` (`src/weather.*`, engine-free): the simulation on a worker of its own (`ov::executor().start_worker`,
"weather"), owned by `World` when the world file's weather is on. It needs no GPU: it runs headless too.
- **Start:** the worker's first step builds the forcing (each cell's `forcing_at` at its ground point, the climate read at
  the level whose cells are about the grid's, `parallel_for` at LOW priority) and runs the spin-up. On `ocean_test`: 98 ms.
- **The clock:** `World::frame` calls `update(now)`: the real time since the last frame (0.25 s at most) times `tick_hz`,
  from the first state on. The worker runs one tick (`time_scale / tick_hz` game seconds) per step while ticks are due;
  more than `MAX_BEHIND` (20) behind, the excess is dropped (the weather slows, it never runs away).
- **States:** each tick publishes `LOOK` floats per padded cell (wind, cover, type, rain, temperature, vapour); `update`
  collects the latest and keeps the previous one. The frame shows the time one tick behind the clock: `blend()` is where
  it stands between the two (the clouds' texture blend, next step).
- **Queries:** `World::weather_at(render position)` (the base's up there, sampled on the latest state), Godot's
  `VoxelTerrain.get_weather_at` (a Dictionary), the player's HUD line (wind, cover, rain); `debug_stats()["weather"]`
  (ticks, game seconds, storms, dropped and behind ticks, the tick's and the forcing's times, Omega, the substep).
- **Cost:** in Godot (its pool runs the rows), a tick at N = 64 takes 1.0 ms on average, 3.6 ms at most, on the worker.

## Report
`tools/weather_report.sh` (`WeatherReport`, CPU only, headless): the world's weather on a clock of its own, each tick
waited for, mapped at game minutes after the spin-up: `cover_<min>.png` (cover grey, rain blue) and `wind_<min>.png` (the
way the wind blows as a hue: east red, north yellow-green, west cyan, south violet; its speed as the brightness),
equirectangular with the +y pole at the top, and `report.md`. The test biomes of `ocean_test.planet.json` carry a
weather block (the ocean moist, smooth and stormy; the land drier, warmer, rougher): clouds over the ocean, sheared into
bands by the prevailing winds, one storm in ten minutes, a few percent of the planet raining.

## Mixer
The biome mixer (`debug/biome_mixer/`) edits a biome's weather and shows a world's.
- **A biome's push:** its output node carries one slider per key of the `"weather"` block (`_weather_row` in
  `nodes.gd`). The keys, ranges and defaults are the engine's (`Climate::WEATHER_KEYS`, which the parser reads too,
  through `ClimateReportNode.weather_keys`); `set_weather` writes the biome's block.
- **The time-lapse** (the toolbar's "Weather", `weather_lapse.gd`): the engine runs the mixer's world on the CPU on a
  thread (`ClimateReportNode.weather_frames`, `WeatherReport::frames`: the report's maps as images, from the world's text)
  and maps the whole planet each game minute for 20 minutes; a slider steps through them, the cover and rain or the
  wind. On `ocean_test`, about 12 s of CPU (12,000 ticks at ~1 ms). A world without weather says why.
- **Checked:** the mixer's headless check sets a weather key through the mixer and finds it in the file the engine
  accepts; unit tests run `WeatherReport::frames` from a world's text (sizes, the minute's time, no weather refused)
  and parse every key at its bounds and refuse it past them.

## Plan
Agreed with the user (2026-11-24). Stacked PRs, `feature/weather-*`:
1. **Grid** (#178): the cube sphere, its halo and sampling, the GLSL lookup.
2. **Simulation** (#179): `WeatherSim`, a biome's `"weather"` block and the planet file's.
3. **Worker** (#180): `Weather` in `World`, its queries and stats, the report.
4. **Clouds** (#181): the clouds read cover and type from the weather texture (two states blended), their noises drift with
   the wind at the camera, the leaves' sway reads it too; `CloudClimate`, a biome's `"clouds"` block, the flat 2D cloud
   layer and the clouds over a flat shape or a torus are removed (one path: the simulation's).
5. **Mixer:** a biome's weather edited in the mixer, a time-lapse of the world's weather.

Later: curl-noise gusts, the FFT sea reading the wind (U10, fetch, swell), rain and ground wetness, saving the weather.
Superseded by "The rewrite" above.
