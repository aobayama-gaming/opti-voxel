#include "fluid_world.hpp"

#include "sdf_cascade.hpp"
#include "trace.hpp"

#include "ov/clock.hpp"

#include <cmath>

namespace FluidWorld {

int read_lod(double p_voxel_m, int p_lods, double p_cell_m) {
    int lod = 0;
    while (lod + 1 < p_lods && std::ldexp(p_voxel_m, lod + 1) <= 0.25 * p_cell_m) {
        lod++;
    }
    return lod;
}

std::unique_ptr<FluidGround> ground(const SDFCascade &p_sdf, double p_voxel_m, int p_lods, double p_cell_m, ov::str *r_refusal) {
    const BaseSurface &base = p_sdf.get_base();
    const VoxelPos centre = base.centre();
    const int lod = read_lod(p_voxel_m, p_lods, p_cell_m);
    FluidGround::Terrain terrain = [&p_sdf, centre, p_voxel_m, lod](const double p_m[3], double) {
        const VoxelPos v = centre + VoxelPos(std::llround(p_m[0] / p_voxel_m), std::llround(p_m[1] / p_voxel_m), std::llround(p_m[2] / p_voxel_m));
        return double(p_sdf.ground_field(v, lod).w) * p_voxel_m;
    };
    return FluidGround::create(base, p_voxel_m, std::move(terrain), SDF_SLOPE, r_refusal);
}

void centre_render(const BaseSurface &p_base, const VoxelPos &p_render_origin, double p_voxel_m, double r_pos[3]) {
    const VoxelPos d = p_base.centre() - p_render_origin;
    r_pos[0] = double(d.x) * p_voxel_m;
    r_pos[1] = double(d.y) * p_voxel_m;
    r_pos[2] = double(d.z) * p_voxel_m;
}

ov::Color level_color(int p_level) {
    static const ov::Color COLORS[] = {
        { 0.25f, 1.0f, 0.35f, 1.0f }, // green
        { 1.0f, 0.85f, 0.2f, 1.0f }, // yellow
        { 0.3f, 0.6f, 1.0f, 1.0f }, // blue
        { 1.0f, 0.35f, 0.9f, 1.0f }, // magenta
        { 1.0f, 0.5f, 0.2f, 1.0f }, // orange
    };
    constexpr int N = int(sizeof(COLORS) / sizeof(COLORS[0]));
    return COLORS[((p_level % N) + N) % N];
}

void cell_lines(const FluidOctree &p_tree, Lines &r_lines) {
    constexpr int B = FluidOctree::BRICK;
    const size_t bricks = p_tree.bricks().size();
    r_lines.points.clear();
    r_lines.colors.clear();
    r_lines.points.reserve(bricks * BRICK_SEGMENTS * 2);
    r_lines.colors.reserve(bricks * BRICK_SEGMENTS * 2);
    for (size_t b = 0; b < bricks; b++) {
        const int level = p_tree.bricks()[b].level;
        const double cell = p_tree.cell_m(level);
        double lo[3];
        p_tree.brick_lo_m(int(b), lo);
        const ov::Color edge = level_color(level);
        const ov::Color face{ edge.r, edge.g, edge.b, FACE_ALPHA };
        for (int a = 0; a < 3; a++) {
            const int u = (a + 1) % 3, v = (a + 2) % 3;
            for (int j = 0; j <= B; j++) {
                for (int i = 0; i <= B; i++) {
                    const bool i_side = i == 0 || i == B, j_side = j == 0 || j == B;
                    if (!i_side && !j_side) {
                        continue; // inside the brick: only its surface is drawn
                    }
                    double p[3];
                    p[a] = lo[a];
                    p[u] = lo[u] + i * cell;
                    p[v] = lo[v] + j * cell;
                    const Float3 from{ float(p[0]), float(p[1]), float(p[2]) };
                    p[a] += B * cell;
                    const Float3 to{ float(p[0]), float(p[1]), float(p[2]) };
                    const ov::Color c = i_side && j_side ? edge : face;
                    r_lines.points.push_back(from);
                    r_lines.points.push_back(to);
                    r_lines.colors.push_back(c);
                    r_lines.colors.push_back(c);
                }
            }
        }
    }
}

Built build(const WorldFile &p_world, const FluidOctree::Settings &p_settings) {
    const uint64_t start = ov::now_usec();
    Built out;
    SDFCascade sdf;
    sdf.specialize = false; // the CPU reads only: no specialised shader text
    ChunkParam param;
    out.error = sdf.configure_world(p_world, param);
    if (out.error.empty()) {
        const std::unique_ptr<FluidGround> fluid_ground = ground(sdf, p_world.voxel_m, p_world.lods, p_settings.cell_m, &out.error);
        std::unique_ptr<FluidOctree> tree = std::make_unique<FluidOctree>();
        if (fluid_ground != nullptr && FluidOctree::build(*fluid_ground, p_settings, *tree, &out.error)) {
            cell_lines(*tree, out.lines);
            out.tree = std::move(tree);
        }
    }
    out.ms = double(ov::now_usec() - start) / 1000.0;
    return out;
}

Builder::~Builder() {
    if (worker) {
        worker->stop();
    }
}

void Builder::request(const WorldFile &p_world, const FluidOctree::Settings &p_settings) {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        pending = std::make_unique<WorldFile>(p_world);
        pending_settings = p_settings;
        building = true;
    }
    if (!worker) {
        worker = ov::executor().start_worker("fluid_build", *this);
    }
    worker->wake();
}

std::unique_ptr<Built> Builder::take() {
    const std::lock_guard<std::mutex> lock(mutex);
    return std::move(finished);
}

bool Builder::busy() const {
    const std::lock_guard<std::mutex> lock(mutex);
    return building;
}

bool Builder::step() {
    std::unique_ptr<WorldFile> world;
    FluidOctree::Settings settings;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        world = std::move(pending);
        settings = pending_settings;
    }
    if (world == nullptr) {
        return false;
    }
    OV_TRACE("fluid", "build");
    std::unique_ptr<Built> built = std::make_unique<Built>(build(*world, settings));
    const std::lock_guard<std::mutex> lock(mutex);
    if (pending == nullptr) {
        finished = std::move(built);
    } // else another request came meanwhile: this one is stale, and the wake steps again
    building = pending != nullptr;
    return false;
}

} // namespace FluidWorld
