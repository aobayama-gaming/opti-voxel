#pragma once

#include "fluid_world.hpp"

#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>

#include <memory>

using namespace godot;

// The fluid's octree over the world's planet (FluidWorld, docs/fluid.md) drawn as lines while its parent VoxelTerrain
// shows DebugView::FLUID_CELLS: per brick the cell lattice on its faces, coloured by level (finest green). Built on a
// worker of its own the first time the view comes on (and again on a new planet); it follows the render origin.
class FluidCellView : public Node3D {
    GDCLASS(FluidCellView, Node3D)

protected:
    static void _bind_methods();

public:
    FluidCellView();
    void _process(double p_delta) override;
    // { on, building, error, bricks, cells, levels, cell_m, build_ms } (the HUD's line).
    Dictionary get_stats() const;

private:
    // The finished build as the lines' mesh.
    void show(const FluidWorld::Built &p_built);

    FluidWorld::Builder builder;
    MeshInstance3D *lines = nullptr;
    Dictionary stats;
    bool on = false;
    // The planet it was asked for: a new one (another world started) builds again.
    VoxelPos asked_centre;
    double asked_radius = -1.0;
    double asked_voxel_m = 0.0;
};
