#include "fluid_pool.hpp"

#include "trace.hpp"

#include "ov/format.hpp"
#include "ov/on_error.hpp"

#include <algorithm>
#include <cstdlib>

namespace {

// FluidApron's plan, readable and apron_value on the GPU, step for step (FluidApron's comments say why each step);
// push.phase 0 fills the slots of phase 1 (own, copy, restrict), 1 the prolonged ones. Not `precise`: the fluid isn't
// bound to bit-exactness (docs/fluid.md "Float"; FluidCheck allows the last bits).
constexpr const char APRON_GLSL[] = R"glsl(#version 450
layout(local_size_x = %u, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) restrict readonly buffer Bricks { ivec4 bricks[]; }; // level, pos
layout(set = 0, binding = 1, std430) restrict readonly buffer Links { ivec2 links[]; }; // per brick and direction: kind, index
layout(set = 0, binding = 2, std430) restrict readonly buffer Finer { int finer[]; };
layout(set = 0, binding = 3, std430) restrict buffer Fields { float data[]; };
layout(push_constant, std430) uniform Push { uint brick_count; uint field_count; uint groups_x; uint phase; } push;

const int BRICK = %d;
const int BRICK_SHIFT = %d;
const int APRON = %d;
const uint SLOTS = %uu;
const int DIRS = %d;
const int KIND_SAME = %d;
const int KIND_COARSER = %d;
const int KIND_FINER = %d;
const int OWN = %d;
const int COPY = %d;
const int RESTRICT = %d;
const int PROLONG = %d;

%s
uint slot_of(ivec3 c) {
    return uint(c.x + 1 + APRON * (c.y + 1 + APRON * (c.z + 1)));
}

float at(int b, uint f, ivec3 c) {
    return data[(uint(b) * push.field_count + f) * SLOTS + slot_of(c)];
}

float minmod(float a, float b) {
    if (a * b <= 0.0) {
        return 0.0;
    }
    return abs(a) < abs(b) ? a : b;
}

bool is_apron(ivec3 c) {
    return any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, ivec3(BRICK)));
}

// FluidApron::plan: the source, its brick, its cell and (prolonged) the offset.
int plan(int b, ivec3 c, out int src, out ivec3 cell, out vec3 off) {
    ivec3 pos = bricks[b].yzw;
    ivec3 d = ivec3(c.x < 0 ? -1 : (c.x >= BRICK ? 1 : 0), c.y < 0 ? -1 : (c.y >= BRICK ? 1 : 0), c.z < 0 ? -1 : (c.z >= BRICK ? 1 : 0));
    ivec2 link = links[b * DIRS + dir_of(d)];
    ivec3 g = pos * BRICK + c;
    off = vec3(0.0);
    if (link.x == KIND_SAME) {
        src = link.y;
        cell = (c + BRICK) - BRICK * ((c + BRICK) >> BRICK_SHIFT);
        return COPY;
    }
    if (link.x == KIND_COARSER) {
        src = link.y;
        ivec3 gc = g >> 1;
        cell = gc - bricks[src].yzw * BRICK;
        off = vec3(equal(g - 2 * gc, ivec3(0))) * -0.5 + 0.25;
        return PROLONG;
    }
    if (link.x == KIND_FINER) {
        ivec3 lo = ivec3(lessThan(d, ivec3(0)));
        ivec3 count = ivec3(equal(d, ivec3(0))) + 1;
        ivec3 f = (2 * g) >> BRICK_SHIFT;
        ivec3 child = f - 2 * (pos + d);
        int fine = finer[link.y + (child.x - lo.x) + count.x * ((child.y - lo.y) + count.y * (child.z - lo.z))];
        if (fine >= 0) {
            src = fine;
            cell = 2 * g - f * BRICK;
            return RESTRICT;
        }
    }
    src = b;
    cell = clamp(c, ivec3(0), ivec3(BRICK - 1));
    return OWN;
}

bool readable(int b, ivec3 c) {
    if (!is_apron(c)) {
        return true;
    }
    int src;
    ivec3 cell;
    vec3 off;
    int source = plan(b, c, src, cell, off);
    return source == COPY || source == RESTRICT;
}

void main() {
    int b = int(gl_WorkGroupID.x + gl_WorkGroupID.y * push.groups_x);
    if (uint(b) >= push.brick_count) {
        return;
    }
    for (uint s = gl_LocalInvocationID.x; s < SLOTS; s += gl_WorkGroupSize.x) {
        ivec3 c = ivec3(int(s) - APRON * (int(s) / APRON), (int(s) / APRON) - APRON * (int(s) / (APRON * APRON)), int(s) / (APRON * APRON)) - 1;
        if (!is_apron(c)) {
            continue;
        }
        int src;
        ivec3 cell;
        vec3 off;
        int source = plan(b, c, src, cell, off);
        if ((source == PROLONG) != (push.phase == 1u)) {
            continue;
        }
        // A prolongation's neighbours along each axis: which it may read (the same for every field).
        bvec3 has_below = bvec3(false), has_above = bvec3(false);
        if (source == PROLONG) {
            has_below = bvec3(readable(src, cell - ivec3(1, 0, 0)), readable(src, cell - ivec3(0, 1, 0)), readable(src, cell - ivec3(0, 0, 1)));
            has_above = bvec3(readable(src, cell + ivec3(1, 0, 0)), readable(src, cell + ivec3(0, 1, 0)), readable(src, cell + ivec3(0, 0, 1)));
        }
        for (uint field = 0u; field < push.field_count; field++) {
            float value;
            if (source == RESTRICT) {
                float sum = 0.0;
                for (int e = 0; e < 8; e++) {
                    sum += at(src, field, cell + ivec3(e & 1, (e >> 1) & 1, (e >> 2) & 1));
                }
                value = sum * 0.125;
            } else if (source == PROLONG) {
                float v = at(src, field, cell);
                value = v;
                float low = v;
                float high = v;
                for (int a = 0; a < 3; a++) {
                    // No dynamic vector index (some translators refuse it).
                    ivec3 e = ivec3(a == 0 ? 1 : 0, a == 1 ? 1 : 0, a == 2 ? 1 : 0);
                    bool hb = a == 0 ? has_below.x : (a == 1 ? has_below.y : has_below.z);
                    bool ha = a == 0 ? has_above.x : (a == 1 ? has_above.y : has_above.z);
                    float vb = hb ? at(src, field, cell - e) : v;
                    float va = ha ? at(src, field, cell + e) : v;
                    float down = v - vb;
                    float up = va - v;
                    float slope = hb && ha ? minmod(down, up) : (hb ? down : up);
                    value += slope * (a == 0 ? off.x : (a == 1 ? off.y : off.z));
                    low = min(low, min(vb, va));
                    high = max(high, max(vb, va));
                }
                value = clamp(value, low, high);
            } else {
                value = at(src, field, cell);
            }
            data[(uint(b) * push.field_count + field) * SLOTS + s] = value;
        }
    }
}
)glsl";

struct Push {
    uint32_t brick_count;
    uint32_t field_count;
    uint32_t groups_x;
    uint32_t phase;
};

constexpr uint32_t MAX_GROUPS_X = 65535;

int log2_exact(int p_v) {
    int s = 0;
    while ((1 << s) < p_v) {
        s++;
    }
    return s;
}

} // namespace

ov::str FluidPool::apron_glsl() {
    static_assert((FluidApron::BRICK & (FluidApron::BRICK - 1)) == 0, "the GLSL shifts by the brick's log2");
    return ov::format(APRON_GLSL, GROUP, FluidApron::BRICK, log2_exact(FluidApron::BRICK), FluidApron::APRON, uint32_t(FluidApron::SLOTS),
            FluidOctree::DIRS, int(FluidOctree::SAME), int(FluidOctree::COARSER), int(FluidOctree::FINER), int(FluidApron::OWN),
            int(FluidApron::COPY), int(FluidApron::RESTRICT), int(FluidApron::PROLONG), FluidOctree::dir_of_glsl());
}

bool FluidPool::create(ov::gpu::Device &p_device, const FluidOctree &p_tree, int p_fields, ov::str &r_error) {
    using namespace ov::gpu;
    OV_TRACE("fluid", "pool_create");
    release();
    const std::vector<FluidOctree::Brick> &tree_bricks = p_tree.bricks();
    std::vector<int32_t> table;
    table.reserve(tree_bricks.size() * 4);
    for (const FluidOctree::Brick &b : tree_bricks) {
        for (int a = 0; a < 3; a++) {
            // The pass's furthest coordinate: twice an apron slot's, one cell past either side of the brick.
            const int64_t reach = std::max(std::llabs(int64_t(b.pos[a])), std::llabs(int64_t(b.pos[a]) + 1)) * FluidApron::BRICK * 2 + 2;
            if (reach >= COORD_LIMIT) {
                r_error = ov::format("a fluid brick at %d along axis %d: past the GPU's int32 cell coordinates", int(b.pos[a]), a);
                return false;
            }
        }
        table.insert(table.end(), { b.level, b.pos[0], b.pos[1], b.pos[2] });
    }
    if (table.empty() || p_fields < 1) {
        r_error = "a fluid pool needs a brick and a field";
        return false;
    }
    const uint64_t pool_floats = uint64_t(tree_bricks.size()) * uint64_t(p_fields) * FluidApron::SLOTS;
    if (pool_floats * sizeof(float) > MAX_POOL_BYTES || pool_floats > UINT32_MAX) {
        r_error = ov::format("a fluid pool of %d bricks x %d fields is %d MiB, past one binding's %d MiB", int(tree_bricks.size()), p_fields,
                int(pool_floats * sizeof(float) >> 20), int(MAX_POOL_BYTES >> 20));
        return false;
    }
    std::vector<int32_t> link_table;
    link_table.reserve(tree_bricks.size() * FluidOctree::DIRS * 2);
    for (size_t b = 0; b < tree_bricks.size(); b++) {
        for (int d = 0; d < FluidOctree::DIRS; d++) {
            const FluidOctree::Neighbour &n = p_tree.neighbour(int(b), d);
            link_table.push_back(int32_t(n.kind));
            link_table.push_back(n.index);
        }
    }
    std::vector<int32_t> finer_list = p_tree.finer();
    if (finer_list.empty()) {
        finer_list.push_back(-1); // a buffer can't be empty
    }
    const Pipeline pipeline = p_device.create_compute_pipeline("fluid_apron", apron_glsl(), r_error);
    if (!pipeline.is_valid()) {
        return false;
    }
    device = &p_device;
    apron = pipeline;
    brick_count = uint32_t(tree_bricks.size());
    field_count = p_fields;
    brick_table = p_device.create_buffer(BufferKind::STORAGE, table.size() * sizeof(int32_t), table.data());
    links = p_device.create_buffer(BufferKind::STORAGE, link_table.size() * sizeof(int32_t), link_table.data());
    finer = p_device.create_buffer(BufferKind::STORAGE, finer_list.size() * sizeof(int32_t), finer_list.data());
    data = p_device.create_buffer(BufferKind::STORAGE, floats() * sizeof(float));
    apron_set = p_device.create_bind_set(apron, { { 0, BufferKind::STORAGE, brick_table }, { 1, BufferKind::STORAGE, links }, { 2, BufferKind::STORAGE, finer }, { 3, BufferKind::STORAGE, data } });
    return true;
}

void FluidPool::release() {
    if (device == nullptr) {
        return;
    }
    for (const ov::gpu::Handle h : { ov::gpu::Handle(apron_set), ov::gpu::Handle(apron), ov::gpu::Handle(brick_table), ov::gpu::Handle(links), ov::gpu::Handle(finer),
                 ov::gpu::Handle(data) }) {
        device->free(h);
    }
    device = nullptr;
    brick_table = links = finer = data = ov::gpu::Buffer();
    apron = ov::gpu::Pipeline();
    apron_set = ov::gpu::BindSet();
    brick_count = 0;
    field_count = 0;
}

void FluidPool::upload(const std::vector<float> &p_data) {
    OV_ERR_FAIL_COND_MSG(device == nullptr || p_data.size() != floats(), "FluidPool::upload: not created, or not the pool's size.");
    OV_TRACE("fluid", "pool_upload");
    device->update_buffer(data, 0, p_data.size() * sizeof(float), p_data.data());
}

void FluidPool::fill_aprons() {
    OV_ERR_FAIL_COND_MSG(device == nullptr, "FluidPool::fill_aprons: not created.");
    OV_TRACE("fluid", "apron_pass");
    const uint32_t groups_x = std::min(brick_count, MAX_GROUPS_X);
    for (uint32_t phase = 0; phase < 2; phase++) {
        // Phase 1 (prolongations) reads the coarse bricks' aprons phase 0 wrote: the dispatches run in order.
        const Push push{ brick_count, uint32_t(field_count), groups_x, phase };
        device->dispatch(apron, apron_set, &push, sizeof(push), groups_x, (brick_count + groups_x - 1) / groups_x, 1);
    }
}
