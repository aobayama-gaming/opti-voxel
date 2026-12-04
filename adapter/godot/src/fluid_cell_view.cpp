#include "fluid_cell_view.hpp"

#include "debug_views.hpp"
#include "godot_conv.hpp"
#include "voxel_terrain.hpp"
#include "world.hpp"

#include "ov/log.hpp"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

void FluidCellView::_bind_methods() {
    ClassDB::bind_method(D_METHOD("get_stats"), &FluidCellView::get_stats);
}

FluidCellView::FluidCellView() {
    set_as_top_level(true); // render space, whatever the parent's transform
    lines = memnew(MeshInstance3D);
    lines->set_visible(false);
    lines->set_cast_shadows_setting(GeometryInstance3D::SHADOW_CASTING_SETTING_OFF);
    add_child(lines);
}

void FluidCellView::_process(double) {
    const VoxelTerrain *terrain = Object::cast_to<VoxelTerrain>(get_parent());
    on = terrain != nullptr && terrain->get_debug_view() == DebugView::FLUID_CELLS && terrain->core().is_started();
    if (std::unique_ptr<FluidWorld::Built> built = builder.take()) {
        show(*built);
    }
    lines->set_visible(on && lines->get_mesh().is_valid());
    if (!on) {
        return;
    }
    const ov::World &world = terrain->core();
    const BaseSurface &base = world.terrain().get_base();
    const double vs = double(world.settings().chunk_param.voxel_size);
    if (base.centre() != asked_centre || base.get_radius() != asked_radius || vs != asked_voxel_m) {
        asked_centre = base.centre();
        asked_radius = base.get_radius();
        asked_voxel_m = vs;
        lines->set_mesh(Ref<ArrayMesh>());
        stats = Dictionary();
        builder.request(world.world_file(), FluidOctree::Settings());
    }
    double centre[3];
    FluidWorld::centre_render(base, world.render_origin_voxel(), vs, centre);
    set_position(Vector3(real_t(centre[0]), real_t(centre[1]), real_t(centre[2])));
}

void FluidCellView::show(const FluidWorld::Built &p_built) {
    stats = Dictionary();
    stats["error"] = godot_str(p_built.error);
    stats["build_ms"] = p_built.ms;
    if (p_built.tree == nullptr) {
        OV_LOG(1, "fluid cells: none (%s)", p_built.error.c_str());
        return;
    }
    const FluidOctree &tree = *p_built.tree;
    stats["bricks"] = int64_t(tree.bricks().size());
    stats["cells"] = int64_t(tree.cells());
    stats["levels"] = tree.levels();
    stats["cell_m"] = tree.cell_m(0);
    OV_LOG(1, "fluid cells: %d bricks, %d cells, %d levels in %.0f ms", int(tree.bricks().size()), int(tree.cells()), tree.levels(), p_built.ms);

    const FluidWorld::Lines &segments = p_built.lines;
    PackedVector3Array points;
    PackedColorArray colors;
    points.resize(int64_t(segments.points.size()));
    colors.resize(int64_t(segments.colors.size()));
    Vector3 *point = points.ptrw();
    Color *color = colors.ptrw();
    for (size_t i = 0; i < segments.points.size(); i++) {
        point[i] = godot_v3(segments.points[i]);
        color[i] = godot_color(segments.colors[i]);
    }
    Array arrays;
    arrays.resize(Mesh::ARRAY_MAX);
    arrays[Mesh::ARRAY_VERTEX] = points;
    arrays[Mesh::ARRAY_COLOR] = colors;
    Ref<ArrayMesh> mesh;
    mesh.instantiate();
    mesh->add_surface_from_arrays(Mesh::PRIMITIVE_LINES, arrays);
    Ref<StandardMaterial3D> material;
    material.instantiate();
    material->set_shading_mode(BaseMaterial3D::SHADING_MODE_UNSHADED);
    material->set_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR, true);
    material->set_flag(BaseMaterial3D::FLAG_DISABLE_FOG, true);
    material->set_transparency(BaseMaterial3D::TRANSPARENCY_ALPHA);
    mesh->surface_set_material(0, material);
    lines->set_mesh(mesh);
}

Dictionary FluidCellView::get_stats() const {
    Dictionary d = stats.duplicate();
    d["on"] = on;
    d["building"] = builder.busy();
    return d;
}
