#pragma once

#include "fluid_apron.hpp"
#include "fluid_octree.hpp"
#include "gpu_device.hpp"

#include "ov/str.hpp"

#include <cstdint>
#include <vector>

// The fluid's state on the GPU (docs/fluid.md "The GPU side"): the octree's brick table, its neighbours and finer
// lists, and a pool of fields laid out as FluidApron's (per brick, per field, APRON^3 slots), with the apron pass:
// one workgroup per brick fills its apron from its neighbours' cells, FluidApron::apron_value's rules (the GLSL beside
// it here). Owned by its creator, on the device's thread; release() frees it there.
class FluidPool {
public:
    static constexpr uint32_t GROUP = 128; // the apron pass's threads per brick
    // The GPU's integer cell coordinates are int32: a brick's finest-level coordinates, doubled, stay under this.
    static constexpr int64_t COORD_LIMIT = int64_t(1) << 30;
    // The pool is one storage binding: WebGPU guarantees 128 MiB a binding (a larger pool would bind per field).
    static constexpr uint64_t MAX_POOL_BYTES = uint64_t(128) << 20;

    FluidPool() = default;
    ~FluidPool() { release(); }
    FluidPool(const FluidPool &) = delete;
    FluidPool &operator=(const FluidPool &) = delete;

    // The apron pass's GLSL, its constants substituted from FluidOctree and FluidApron.
    static ov::str apron_glsl();

    // p_tree's tables and p_fields fields of zeros on p_device; false and r_error set if the tree's coordinates don't fit
    // the GPU's int32, the pool is past MAX_POOL_BYTES or the pass fails to compile (nothing is left allocated then).
    bool create(ov::gpu::Device &p_device, const FluidOctree &p_tree, int p_fields, ov::str &r_error);
    // Frees every object on the device (idempotent).
    void release();

    // The whole pool (floats() floats, FluidApron's layout), the aprons included.
    void upload(const std::vector<float> &p_data);
    // Records the apron pass: every brick's apron, every field, from the cells as they are.
    void fill_aprons();

    ov::gpu::Buffer fields() const { return data; }
    size_t floats() const { return size_t(brick_count) * size_t(field_count) * FluidApron::SLOTS; }
    uint32_t bricks() const { return brick_count; }

private:
    ov::gpu::Device *device = nullptr;
    ov::gpu::Buffer brick_table;
    ov::gpu::Buffer links;
    ov::gpu::Buffer finer;
    ov::gpu::Buffer data;
    ov::gpu::Pipeline apron;
    ov::gpu::BindSet apron_set;
    uint32_t brick_count = 0;
    int field_count = 0;
};
