#pragma once

#include "fluid_octree.hpp"
#include "world_coord.hpp"
#include "world_file.hpp"

#include "ov/color.hpp"
#include "ov/executor.hpp"
#include "ov/str.hpp"

#include <memory>
#include <mutex>
#include <vector>

class SDFCascade;

// The fluid's octree over a world's terrain (docs/fluid.md "The ground it reads"), and its cells drawn as lines (the
// debug view DebugView::FLUID_CELLS).
namespace FluidWorld {

// The terrain's distance is read as its height over the ground: never more, so the bands are at least as fine as asked.
// The cascade's distance is no strict bound and a coarse LOD extends its lattice reading along the gradient: twice the
// base's slope covers both.
constexpr double SDF_SLOPE = 2.0;

// The LOD whose lattice step is the largest under a quarter of p_cell_m (the octree samples a cell at that spacing, so a
// finer reading adds nothing), within [0, p_lods).
int read_lod(double p_voxel_m, int p_lods, double p_cell_m);

// FluidGround over p_sdf's base and its ground (SDFCascade::ground_field at read_lod: thread-safe, as the build's
// parallel_for wants). Null and r_refusal set like FluidGround::create (a flat world). p_sdf must outlive it.
std::unique_ptr<FluidGround> ground(const SDFCascade &p_sdf, double p_voxel_m, int p_lods, double p_cell_m, ov::str *r_refusal = nullptr);

// The render position (metres) of the base's centre, the render origin at p_render_origin: where the octree's metres
// start in render space.
void centre_render(const BaseSurface &p_base, const VoxelPos &p_render_origin, double p_voxel_m, double r_pos[3]);

// The cells as segments: per brick, the cell lattice on its six faces (the lines along each axis on the brick's
// surface, its 12 edges brighter), coloured by level.
struct Lines {
    std::vector<Float3> points; // segment ends in pairs, metres from the base's centre
    std::vector<ov::Color> colors; // one per point
};
// A face lattice line's alpha (an edge's is 1): the viewers tell them apart by it, to fade the lattice out nearer.
constexpr float FACE_ALPHA = 0.35f;
// Segments per brick.
constexpr int BRICK_SEGMENTS = 3 * 4 * FluidOctree::BRICK;
void cell_lines(const FluidOctree &p_tree, Lines &r_lines);
// A level's colour (finest green, then yellow, blue, magenta, ...).
ov::Color level_color(int p_level);

// An octree built for a world file, its lines, or why not.
struct Built {
    std::unique_ptr<FluidOctree> tree; // null: refused (error)
    Lines lines;
    ov::str error;
    double ms = 0.0; // the whole build: the SDF's configure, the octree, the lines
};
// p_world's octree at p_settings over an SDF of its own (configured here from the file, so a running world is never
// read: its edits are left out), and its lines. Any thread but a pool task (the build's parallel_for waits).
Built build(const WorldFile &p_world, const FluidOctree::Settings &p_settings);

// build() on a worker of its own, so the main thread never waits: request(), then take() each frame. A request while
// one builds replaces the one pending; the destructor waits for the build running.
class Builder final : public ov::WorkerLoop {
public:
    Builder() = default;
    ~Builder() override;
    void request(const WorldFile &p_world, const FluidOctree::Settings &p_settings);
    // The build of the last request, once, when it is done; null until then.
    std::unique_ptr<Built> take();
    bool busy() const;

    bool step() override;

private:
    mutable std::mutex mutex;
    std::unique_ptr<WorldFile> pending; // these four under mutex
    FluidOctree::Settings pending_settings;
    std::unique_ptr<Built> finished;
    bool building = false;
    std::unique_ptr<ov::Worker> worker; // started by the first request
};

} // namespace FluidWorld
