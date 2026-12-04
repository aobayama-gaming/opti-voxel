#pragma once

#include "gpu_device.hpp"

#include "ov/value.hpp"

// The fluid's GPU pool checked on any device (docs/fluid.md "Checks"): a world's octree (FluidWorld::build, default
// res://worlds/tiny.world.json), its pool filled with three linear fields and a hashed one, the apron pass run on the GPU,
// and every apron slot compared with FluidApron's CPU fill; the linear fields' slots (copied, restricted, prolonged)
// against the field itself at the slot's centre. Godot: FluidSpike (tools/fluid_test.sh); Dawn: ov_dawn --fluid-check.
namespace FluidCheck {

// Tolerances relative to the fields' largest magnitude (at least 1; float32's step is 6e-8 of it):
// a linear field's slots against the field at their centre (float32 storage of the cells: a few steps; this is ~170)...
constexpr double LINEAR_TOLERANCE = 1e-5;
// ...the GPU's slots against the CPU's (the same operations; the fluid isn't bound to bit-exactness, docs/fluid.md
// "Float": a fused multiply-add may differ in the last bits).
constexpr double GPU_TOLERANCE = 1e-6;

// p_device: a local device (synced). p_options: { "world": a world file's path }. The report: "ok", counts, maxima.
ov::Value run(ov::gpu::Device &p_device, const ov::Value &p_options);

} // namespace FluidCheck
