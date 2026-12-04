#include "fluid_check.hpp"

#include "fluid_apron.hpp"
#include "fluid_pool.hpp"
#include "fluid_world.hpp"
#include "world_file.hpp"

#include "ov/clock.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace {

constexpr int FIELDS = 4; // three linear, one hashed
constexpr int LINEAR = 3;
// The linear fields' gradients, per metre (values of a few units over the planet's box).
constexpr double GRADIENT[LINEAR][3] = { { 1e-3, 2e-3, -0.5e-3 }, { -0.3e-3, 0.7e-3, 1.1e-3 }, { 0.9e-3, -1.3e-3, 0.2e-3 } };
constexpr int TIMED_PASSES = 20;

double linear(int p_field, const double p_m[3]) {
    return GRADIENT[p_field][0] * p_m[0] + GRADIENT[p_field][1] * p_m[1] + GRADIENT[p_field][2] * p_m[2];
}

// A value in [-1, 1) per brick and cell, uncorrelated between neighbours.
float hashed(uint32_t p_brick, uint32_t p_cell) {
    uint32_t h = p_brick * 0x9E3779B1u ^ (p_cell + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return float(h >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

// The centre of brick p_brick's slot (p_i, p_j, p_k), apron or cell (m).
void slot_centre(const FluidOctree &p_tree, int p_brick, int p_i, int p_j, int p_k, double r_m[3]) {
    double lo[3];
    p_tree.brick_lo_m(p_brick, lo);
    const double cell = p_tree.cell_m(p_tree.bricks()[size_t(p_brick)].level);
    const int c[3] = { p_i, p_j, p_k };
    for (int a = 0; a < 3; a++) {
        r_m[a] = lo[a] + (c[a] + 0.5) * cell;
    }
}

} // namespace

ov::Value FluidCheck::run(ov::gpu::Device &p_device, const ov::Value &p_options) {
    using namespace FluidApron;
    ov::Value report = ov::Value::object();
    report["ok"] = false;
    const ov::str path = p_options["world"].is_string() ? p_options["world"].as_str() : ov::str("res://worlds/tiny.world.json");
    report["world"] = path;
    WorldFile world;
    if (const ov::str err = WorldFile::load(path, world); !err.empty()) {
        report["error"] = "the world file: " + err;
        return report;
    }
    const FluidWorld::Built built = FluidWorld::build(world, FluidOctree::Settings());
    report["build_ms"] = built.ms;
    if (built.tree == nullptr) {
        report["error"] = "the octree: " + built.error;
        return report;
    }
    const FluidOctree &tree = *built.tree;
    const int bricks = int(tree.bricks().size());
    report["bricks"] = int64_t(bricks);
    report["cells"] = int64_t(tree.cells());

    // The cells: three linear fields at their centres and a hashed one; the aprons zero.
    std::vector<float> data(size_t(bricks) * FIELDS * SLOTS, 0.0f);
    for (int b = 0; b < bricks; b++) {
        for (int k = 0; k < BRICK; k++) {
            for (int j = 0; j < BRICK; j++) {
                for (int i = 0; i < BRICK; i++) {
                    double p[3];
                    slot_centre(tree, b, i, j, k, p);
                    for (int f = 0; f < LINEAR; f++) {
                        data[index(b, f, FIELDS, slot(i, j, k))] = float(linear(f, p));
                    }
                    data[index(b, LINEAR, FIELDS, slot(i, j, k))] = hashed(uint32_t(b), uint32_t(FluidOctree::cell_index(i, j, k)));
                }
            }
        }
    }

    // The CPU's fill, and its linear slots against the fields.
    std::vector<float> cpu = data;
    fill(tree, FIELDS, cpu);
    int64_t sources[4] = {};
    int64_t at_wall = 0, inside = 0;
    double linear_err = 0.0;
    for (int b = 0; b < bricks; b++) {
        for (int k = -1; k <= BRICK; k++) {
            for (int j = -1; j <= BRICK; j++) {
                for (int i = -1; i <= BRICK; i++) {
                    if (!is_apron(i, j, k)) {
                        continue;
                    }
                    const Source source = plan(tree, b, i, j, k).source;
                    sources[source]++;
                    const Extrapolation e = extrapolation(tree, b, i, j, k);
                    at_wall += e == AT_WALL;
                    inside += e == INSIDE;
                    if (source == OWN || e != EXACT) {
                        continue; // a stand-in, or first order (FluidApron::extrapolation)
                    }
                    double p[3];
                    slot_centre(tree, b, i, j, k, p);
                    for (int f = 0; f < LINEAR; f++) {
                        const double v = double(cpu[index(b, f, FIELDS, slot(i, j, k))]);
                        linear_err = std::fmax(linear_err, std::fabs(v - linear(f, p)));
                    }
                }
            }
        }
    }
    report["slots_copied"] = sources[COPY];
    report["slots_restricted"] = sources[RESTRICT];
    report["slots_prolonged"] = sources[PROLONG];
    report["slots_own"] = sources[OWN];
    report["slots_extrapolated_at_wall"] = at_wall;
    report["slots_extrapolated_inside"] = inside;
    report["cpu_linear_max_error"] = linear_err;

    // The GPU's.
    FluidPool pool;
    ov::str error;
    if (!pool.create(p_device, tree, FIELDS, error)) {
        report["error"] = "the pool: " + error;
        return report;
    }
    pool.upload(data);
    pool.fill_aprons();
    p_device.sync();
    const ov::bytes read = p_device.read_buffer(pool.fields(), 0, 0);
    double gpu_diff = 0.0;
    int64_t gpu_mismatch = 0;
    if (read.size() != data.size() * sizeof(float)) {
        error = ov::format("read %d bytes of the pool's %d", int(read.size()), int(data.size() * sizeof(float)));
    } else {
        std::vector<float> gpu(data.size());
        std::memcpy(gpu.data(), read.data(), read.size());
        for (size_t n = 0; n < gpu.size(); n++) {
            const double diff = std::fabs(double(gpu[n]) - double(cpu[n]));
            gpu_diff = std::fmax(gpu_diff, std::isnan(diff) ? INFINITY : diff);
            gpu_mismatch += !(diff <= GPU_TOLERANCE);
        }
    }
    report["gpu_cpu_max_diff"] = gpu_diff;
    report["gpu_mismatch_slots"] = gpu_mismatch;

    // The pass's time: TIMED_PASSES of them and one wait (a local device: submission included).
    const uint64_t start = ov::now_usec();
    for (int n = 0; n < TIMED_PASSES; n++) {
        pool.fill_aprons();
    }
    p_device.sync();
    report["apron_pass_ms"] = double(ov::now_usec() - start) / 1000.0 / TIMED_PASSES;
    pool.release();

    if (!error.empty()) {
        report["error"] = error;
        return report;
    }
    const bool covered = sources[COPY] > 0 && sources[RESTRICT] > 0 && sources[PROLONG] > 0;
    if (!covered) {
        report["error"] = "the octree has no transition: restriction or prolongation went unchecked";
    }
    report["ok"] = covered && linear_err <= LINEAR_TOLERANCE && inside == 0 && gpu_mismatch == 0;
    return report;
}
