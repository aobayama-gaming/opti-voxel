#pragma once

#include "gpu_device.hpp"

#include "ov/value.hpp"

// The fluid's GPU pool checked on any device (docs/fluid.md "Checks"): a world's octree (FluidWorld::build, default
// res://worlds/tiny.world.json), its pool filled with three linear fields and a hashed one, the apron pass run on the GPU,
// and every apron slot compared with FluidApron's CPU fill; the linear fields' slots (copied, restricted, prolonged)
// against the field itself at the slot's centre. Godot: FluidSpike (tools/fluid_test.sh); Dawn: ov_dawn --fluid-check.
namespace FluidCheck {

// Linear fields' slots within this of the field at their centre (values of a few units: float32's steps, ~1e-6).
constexpr double LINEAR_TOLERANCE = 1e-4;
// The GPU's slots within this of the CPU's (the same sums; a fused multiply-add differs in the last bits).
constexpr double GPU_TOLERANCE = 1e-4;

// p_device: a local device (synced). p_options: { "world": a world file's path }. The report: "ok", counts, maxima.
ov::Value run(ov::gpu::Device &p_device, const ov::Value &p_options);

} // namespace FluidCheck
