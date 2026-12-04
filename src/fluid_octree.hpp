#pragma once

#include "base_surface.hpp"
#include "world_coord.hpp"

#include "ov/containers.hpp"
#include "ov/str.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// The fluid's grid (docs/fluid.md "The octree"): bricks of 8^3 cubic cells, their size doubling with the height above
// the terrain, built once on the CPU from the ground, then uploaded. Positions are metres from the base's centre
// (double); bricks and cells are integers at their level, on one lattice of finest cells.

// What the octree is built round: a curved base and the terrain over it.
class FluidGround {
public:
    // The height over the terrain (m, negative under it) at p_m, given the base's altitude there, changing by at most
    // `slope` times the distance between two points (the bands read it as it is, the bounds widen by the slope). Null:
    // the base itself (slope 1). Called from several threads at once (the build's parallel_for): it must be reentrant.
    using Terrain = std::function<double(const double p_m[3], double p_height_m)>;

    struct Sample {
        double terrain_m = 0.0; // the height over the terrain
        double height_m = 0.0; // the base's altitude
        double up[3] = {}; // the base's unit up (the gravity is -g up)
    };

    // Null and r_refusal set on a FLAT base (it needs the wrapped tile, later), a voxel size that isn't positive or a
    // slope under 1.
    static std::unique_ptr<FluidGround> create(const BaseSurface &p_base, double p_voxel_m, Terrain p_terrain = nullptr, double p_slope = 1.0,
            ov::str *r_refusal = nullptr);

    Sample sample(const double p_m[3]) const;
    // The base's altitude (m) and unit up at p_m: sample without the terrain.
    double altitude_m(const double p_m[3], double r_up[3]) const;
    // A box holding every point whose altitude is under p_top_m.
    void bounds(double p_top_m, double r_min[3], double r_max[3]) const;
    // The most the terrain's height (and so the air's depth) changes per metre: the build's bounds widen by it.
    double slope() const { return slope_bound; }

private:
    FluidGround(const BaseSurface &p_base, double p_voxel_m, Terrain p_terrain, double p_slope) :
            base(p_base), voxel_m(p_voxel_m), terrain(std::move(p_terrain)), slope_bound(p_slope) {}

    BaseSurface base;
    double voxel_m;
    Terrain terrain;
    double slope_bound;
};

class FluidOctree {
public:
    static constexpr int BRICK = 8; // cells a brick side
    static constexpr int BRICK_CELLS = BRICK * BRICK * BRICK;
    static constexpr int MAX_LEVELS = 8;
    // A refusal past this many bricks (512 cells each): a settings mistake, not a world.
    static constexpr size_t MAX_BRICKS = size_t(1) << 20;
    // Sub-samples a side of a cut cell's volume and faces.
    static constexpr int SUB = 4;
    // A cut cell's floats: its open volume, then its faces' open shares -x, +x, -y, +y, -z, +z.
    static constexpr int CUT_FLOATS = 7;
    // A cell's frame floats: the base's up (x, y, z), its altitude (m).
    static constexpr int FRAME_FLOATS = 4;
    // The 26 directions to a brick's neighbours (dir_offset).
    static constexpr int DIRS = 26;

    struct Settings {
        double cell_m = 50.0; // the finest cells' width
        // Level i's cells up to bands_m[i] over the terrain (increasing); the coarsest level, one more, above.
        std::vector<double> bands_m{ 400.0, 1200.0 };
        double top_m = 3000.0; // the air's lid, over the base
    };

    struct Brick {
        int32_t level = 0;
        int32_t pos[3] = {}; // in bricks of its level: it spans [pos, pos + 1) * brick_m(level)
        int32_t cut = -1; // its cells' block in cuts(), -1: every cell wholly open
    };

    enum Kind : int8_t {
        NONE, // no air there (the ground, over the lid, outside the box)
        SAME, // index: the brick of the same level
        COARSER, // index: the brick one level coarser holding the region
        FINER, // index: dir_children(dir) entries of finer(), the region's children touching the brick (-1: none there)
    };
    struct Neighbour {
        Kind kind = NONE;
        int32_t index = -1;
    };

    // r_tree built from p_ground, or false and r_refusal set (the settings, a box too large, over p_max_bricks).
    static bool build(const FluidGround &p_ground, const Settings &p_settings, FluidOctree &r_tree, ov::str *r_refusal = nullptr,
            size_t p_max_bricks = MAX_BRICKS);

    int levels() const { return int(settings.bands_m.size()) + 1; }
    double cell_m(int p_level) const;
    double brick_m(int p_level) const { return cell_m(p_level) * BRICK; }
    const Settings &get_settings() const { return settings; }
    // The finest level a point p_m_over metres over the terrain needs (the bands).
    int level_for(double p_m_over) const;

    const std::vector<Brick> &bricks() const { return brick_list; }
    size_t cells() const { return brick_list.size() * BRICK_CELLS; }
    static int cell_index(int p_i, int p_j, int p_k) { return p_i + BRICK * (p_j + BRICK * p_k); }
    // A brick's lowest corner, a cell's centre (m).
    void brick_lo_m(int p_brick, double r_m[3]) const;
    // p_i, p_j, p_k: -1 to BRICK (an apron slot's centre: the lattice extended).
    void cell_centre(int p_brick, int p_i, int p_j, int p_k, double r_m[3]) const;
    // The brick holding p_m (-1 if none) and, unless null, its cell there.
    int find(const double p_m[3], int *r_cell = nullptr) const;

    // Direction p_dir's offset, each component -1, 0 or 1 (never all 0); the direction of an offset (-1 for 0, 0, 0).
    static void dir_offset(int p_dir, int r_d[3]);
    static int dir_of(int p_dx, int p_dy, int p_dz);
    // dir_of in GLSL (`int dir_of(ivec3 d)`), for the passes that read the links.
    static ov::str dir_of_glsl();
    // How many children of a neighbour region touch a brick through p_dir: a face 4, an edge 2, a corner 1.
    static int dir_children(int p_dir);
    // The region p_dir of p_pos, at the same level.
    static Vector3i64 neighbour_pos(const int32_t p_pos[3], int p_dir);
    const Neighbour &neighbour(int p_brick, int p_dir) const { return neighbours[size_t(p_brick) * DIRS + size_t(p_dir)]; }
    const std::vector<int32_t> &finer() const { return finer_list; }

    // Per cell (brick * BRICK_CELLS + cell_index), FRAME_FLOATS each.
    const std::vector<float> &frames() const { return frame_list; }
    // Per cut brick, BRICK_CELLS cells of CUT_FLOATS.
    const std::vector<float> &cuts() const { return cut_list; }
    // A cell's open volume share, its face's (p_face: -x, +x, -y, +y, -z, +z).
    float open(int p_brick, int p_cell) const;
    float aperture(int p_brick, int p_cell, int p_face) const;

private:
    struct Build;
    using Index = ov::HashMap<Vector3i64, int32_t, Vector3i64Hasher>;

    Settings settings;
    std::vector<Brick> brick_list;
    std::vector<Index> index_of; // per level: pos -> brick
    std::vector<Neighbour> neighbours;
    std::vector<int32_t> finer_list;
    std::vector<float> frame_list;
    std::vector<float> cut_list;

    // A lattice point in finest cells to metres: one product, so a point two bricks share has the same bits in both.
    double metres(int64_t p_fine) const { return double(p_fine) * settings.cell_m; }
    // Brick p_pos of p_level's corner p_i (0 to BRICK) along an axis, in finest cells.
    static int64_t corner_fine(int p_level, int32_t p_pos, int p_i) { return (int64_t(p_pos) * BRICK + p_i) * (int64_t(1) << p_level); }
    int32_t brick_at(int p_level, const Vector3i64 &p_pos) const;
    // A cut cell's floats, null if the brick is wholly open.
    const float *cut_cell(int p_brick, int p_cell) const;
};
