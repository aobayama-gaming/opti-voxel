#pragma once

// The debug views (World::Settings::debug_view): the ids the page shaders branch on (the GLSL still spells them as
// literals) and their names, the one list the viewers cycle and show. docs/testing.md "Debug views".
namespace DebugView {

enum Id : int {
    SHADED = 0,
    NORMALS = 1,
    LOD = 2,
    PAGE = 3,
    WIREFRAME = 4,
    CHUNK = 5,
    GROUP = 6,
    QUAD_INDEX = 7,
    FACETED = 8,
    MATERIAL = 9,
    BARK_GRAIN = 10, // the bench's bark seam probe (tools/bark_seams.sh): bytes, not a picture
    BARK_DEPTH = 11, // the same
    BIOME = 12,
    COVERAGE = 13,
    LOD_FADE = 14,
    FLUID_CELLS = 15, // the terrain shaded, the fluid's octree drawn over it (the Godot adapter's FluidCellView)
};

struct Info {
    Id id;
    const char *name;
    bool cycled; // V steps through it (the bark probes are the bench's)
};

inline constexpr Info ALL[] = {
    { SHADED, "Shaded", true },
    { NORMALS, "Normals", true },
    { LOD, "LOD", true },
    { PAGE, "Page", true },
    { WIREFRAME, "Wireframe", true },
    { CHUNK, "Chunk", true },
    { GROUP, "Group", true },
    { QUAD_INDEX, "Quad index", true },
    { FACETED, "Faceted", true },
    { MATERIAL, "Material", true },
    { BARK_GRAIN, "Bark grain probe", false },
    { BARK_DEPTH, "Bark depth probe", false },
    { BIOME, "Biome", true },
    { COVERAGE, "Coverage", true },
    { LOD_FADE, "LOD fade", true },
    { FLUID_CELLS, "Fluid cells", true },
};

// The view's name, "" for an id not in ALL.
inline const char *name(int p_id) {
    for (const Info &info : ALL) {
        if (int(info.id) == p_id) {
            return info.name;
        }
    }
    return "";
}

} // namespace DebugView
