#include "fluid_cell_view.hpp"

#include "debug_views.hpp"
#include "godot_conv.hpp"
#include "voxel_terrain.hpp"
#include "world.hpp"

#include "ov/log.hpp"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

namespace {

// How far the lines show: a brick's edges out to EDGE_FADE_M, its face lattice (the cells) to FACE_FADE_M, each fading
// over the last half, so the bricks near the camera read through the ones behind.
constexpr double EDGE_FADE_M = 4000.0;
constexpr double FACE_FADE_M = 600.0;

ov::str line_shader() {
    return ov::format(R"(shader_type spatial;
render_mode unshaded, fog_disabled, cull_disabled, blend_mix, depth_draw_never, shadows_disabled;
varying vec4 color;
void vertex() {
    color = COLOR;
}
void fragment() {
    bool edge = color.a > %f;
    float fade = 1.0 - smoothstep(0.5, 1.0, length(VERTEX) / (edge ? %f : %f));
    ALBEDO = color.rgb;
    ALPHA = (edge ? 1.0 : color.a) * fade;
}
)",
            double(FluidWorld::FACE_ALPHA), EDGE_FADE_M, FACE_FADE_M);
}

} // namespace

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
    Ref<Shader> shader;
    shader.instantiate();
    shader->set_code(godot_str(line_shader()));
    Ref<ShaderMaterial> material;
    material.instantiate();
    material->set_shader(shader);
    mesh->surface_set_material(0, material);
    lines->set_mesh(mesh);
}

Dictionary FluidCellView::get_stats() const {
    Dictionary d = stats.duplicate();
    d["on"] = on;
    d["building"] = builder.busy();
    return d;
}
