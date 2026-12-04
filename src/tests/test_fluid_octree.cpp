#include "test_common.hpp"

#include "base_surface.hpp"
#include "fluid_apron.hpp"
#include "fluid_octree.hpp"
#include "fluid_world.hpp"
#include "sdf_cascade.hpp"

#include <cmath>
#include <memory>
#include <vector>

namespace {

constexpr double VOXEL_M = 0.5;
constexpr double RADIUS_M = 2000.0;

// Deterministic points (an LCG: the same set on every platform).
struct Points {
    uint64_t state = 0x2545F4914F6CDD1Dull;
    double next01() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return double(state >> 11) * (1.0 / 9007199254740992.0);
    }
    void in_box(const double p_lo[3], const double p_hi[3], double r_p[3]) {
        for (int a = 0; a < 3; a++) {
            r_p[a] = p_lo[a] + (p_hi[a] - p_lo[a]) * next01();
        }
    }
};

double length(const double p_v[3]) {
    return std::sqrt(p_v[0] * p_v[0] + p_v[1] * p_v[1] + p_v[2] * p_v[2]);
}

// The 2 km sphere.
const FluidGround &sphere() {
    static const std::unique_ptr<FluidGround> ground = FluidGround::create(BaseSurface::planet(RADIUS_M, VOXEL_M), VOXEL_M);
    return *ground;
}

// The mountain: a bump of 500 m, 600 m wide, round the sphere's +y pole.
double bump(const double p_m[3]) {
    const double angle = std::acos(ov::clamp(p_m[1] / ov::max(length(p_m), 1e-9), -1.0, 1.0));
    const double s = angle * RADIUS_M / 600.0;
    return 500.0 * std::exp(-s * s);
}

// The sphere with the mountain on it: the height over it changes by at most 2 per metre (the bump's slope is under 1).
const FluidGround &mountain() {
    static const std::unique_ptr<FluidGround> ground = FluidGround::create(BaseSurface::planet(RADIUS_M, VOXEL_M), VOXEL_M, [](const double p_m[3], double p_height_m) { return p_height_m - bump(p_m); }, 2.0);
    return *ground;
}

// The default octrees over them, built once for the cases that read them.
FluidOctree built(const FluidGround &p_ground) {
    FluidOctree tree;
    FluidOctree::build(p_ground, FluidOctree::Settings(), tree);
    return tree;
}

const FluidOctree &sphere_tree() {
    static const FluidOctree tree = built(sphere());
    return tree;
}

const FluidOctree &mountain_tree() {
    static const FluidOctree tree = built(mountain());
    return tree;
}

bool inside(const FluidOctree &p_tree, int p_brick, const double p_m[3]) {
    double lo[3];
    p_tree.brick_lo_m(p_brick, lo);
    const double side = p_tree.brick_m(p_tree.bricks()[size_t(p_brick)].level);
    for (int a = 0; a < 3; a++) {
        if (p_m[a] < lo[a] || p_m[a] >= lo[a] + side) {
            return false;
        }
    }
    return true;
}

// Every brick holding p_m (brute force).
int holders(const FluidOctree &p_tree, const double p_m[3]) {
    int n = 0;
    for (size_t b = 0; b < p_tree.bricks().size(); b++) {
        n += inside(p_tree, int(b), p_m);
    }
    return n;
}

// The open share of the cell holding p_m, -1 if no brick holds it.
float open_at(const FluidOctree &p_tree, const double p_m[3]) {
    int cell = 0;
    const int b = p_tree.find(p_m, &cell);
    return b < 0 ? -1.0f : p_tree.open(b, cell);
}

// The total open volume (m^3).
double open_volume(const FluidOctree &p_tree) {
    double v = 0.0;
    for (size_t b = 0; b < p_tree.bricks().size(); b++) {
        const double c = p_tree.cell_m(p_tree.bricks()[b].level);
        for (int cell = 0; cell < FluidOctree::BRICK_CELLS; cell++) {
            v += double(p_tree.open(int(b), cell)) * c * c * c;
        }
    }
    return v;
}

// A cell's frame floats.
const float *frame_at(const FluidOctree &p_tree, size_t p_brick, int p_cell) {
    return &p_tree.frames()[(p_brick * FluidOctree::BRICK_CELLS + size_t(p_cell)) * FluidOctree::FRAME_FLOATS];
}

// The opposite direction's index.
int opposite(int p_dir) {
    int d[3];
    FluidOctree::dir_offset(p_dir, d);
    return FluidOctree::dir_of(-d[0], -d[1], -d[2]);
}

} // namespace

TEST_CASE("FluidOctree: the levels, the bands and the directions") {
    const FluidOctree &tree = sphere_tree();
    CHECK_OR_RETURN(!tree.bricks().empty());
    CHECK(tree.levels() == 3);
    CHECK(tree.cell_m(0) == 50.0);
    CHECK(tree.cell_m(2) == 200.0);
    CHECK(tree.brick_m(1) == 800.0);
    CHECK(tree.level_for(0.0) == 0);
    CHECK(tree.level_for(399.0) == 0);
    CHECK(tree.level_for(400.0) == 1);
    CHECK(tree.level_for(5000.0) == 2);
    int faces = 0, edges = 0, corners = 0, round_trips = 0;
    for (int d = 0; d < FluidOctree::DIRS; d++) {
        int o[3];
        FluidOctree::dir_offset(d, o);
        round_trips += FluidOctree::dir_of(o[0], o[1], o[2]) == d;
        const int n = FluidOctree::dir_children(d);
        faces += n == 4;
        edges += n == 2;
        corners += n == 1;
    }
    CHECK(round_trips == FluidOctree::DIRS);
    CHECK(faces == 6);
    CHECK(edges == 12);
    CHECK(corners == 8);
    CHECK(FluidOctree::dir_of(0, 0, 0) == -1);
}

TEST_CASE("FluidOctree: every point of the air in one brick, as fine as its height asks") {
    const FluidGround &ground = sphere();
    const FluidOctree &tree = sphere_tree();
    CHECK_OR_RETURN(!tree.bricks().empty());
    const double top = tree.get_settings().top_m;
    double lo[3], hi[3];
    ground.bounds(top, lo, hi);
    Points points;
    int air = 0, outside = 0, held_twice = 0, too_coarse = 0;
    for (int n = 0; n < 3000; n++) {
        double p[3];
        points.in_box(lo, hi, p);
        const FluidGround::Sample s = ground.sample(p);
        if (s.height_m < 1.0 || s.height_m > top - 1.0) {
            continue;
        }
        air++;
        const int b = tree.find(p);
        if (b < 0 || !inside(tree, b, p)) {
            outside++;
            continue;
        }
        held_twice += holders(tree, p) != 1;
        too_coarse += tree.bricks()[size_t(b)].level > tree.level_for(s.terrain_m);
    }
    CHECK(air > 300);
    CHECK(outside == 0);
    CHECK(held_twice == 0);
    CHECK(too_coarse == 0);
    // Deep in the ground: no brick; over the lid: none, or a closed cell.
    const double deep[3] = { 0.0, 100.0, 0.0 };
    CHECK(tree.find(deep) == -1);
    const double space[3] = { 0.0, RADIUS_M + top + 600.0, 0.0 };
    CHECK(open_at(tree, space) <= 0.0f);
}

TEST_CASE("FluidOctree: 2:1 balance, the neighbour table both ways") {
    const FluidOctree &tree = mountain_tree();
    CHECK_OR_RETURN(!tree.bricks().empty());
    const std::vector<FluidOctree::Brick> &bricks = tree.bricks();
    int same = 0, coarser = 0, finer = 0, none = 0;
    int bad = 0; // the checks below, counted (millions of asserts are slow)
    for (size_t b = 0; b < bricks.size(); b++) {
        const FluidOctree::Brick &brick = bricks[b];
        double lo[3];
        tree.brick_lo_m(int(b), lo);
        for (int d = 0; d < FluidOctree::DIRS; d++) {
            int o[3];
            FluidOctree::dir_offset(d, o);
            const Vector3i64 region = FluidOctree::neighbour_pos(brick.pos, d);
            const FluidOctree::Neighbour &n = tree.neighbour(int(b), d);
            // A point of the region just across the brick's side (at the finest cells' scale).
            const double side = tree.brick_m(brick.level), eps = 0.25 * tree.cell_m(0);
            double across[3];
            for (int a = 0; a < 3; a++) {
                across[a] = o[a] > 0 ? lo[a] + side + eps : (o[a] < 0 ? lo[a] - eps : lo[a] + 0.5 * side);
            }
            const int found = tree.find(across);
            // 2:1: whatever holds the region's touching side is at most one level away.
            bad += found >= 0 && std::abs(bricks[size_t(found)].level - brick.level) > 1;
            switch (n.kind) {
                case FluidOctree::SAME: {
                    same++;
                    const FluidOctree::Brick &m = bricks[size_t(n.index)];
                    bad += m.level != brick.level || Vector3i64(m.pos[0], m.pos[1], m.pos[2]) != region;
                    const FluidOctree::Neighbour &back = tree.neighbour(n.index, opposite(d));
                    bad += back.kind != FluidOctree::SAME || back.index != int32_t(b);
                } break;
                case FluidOctree::COARSER: {
                    coarser++;
                    const FluidOctree::Brick &m = bricks[size_t(n.index)];
                    bad += m.level != brick.level + 1 || found != n.index;
                    // Where the coarse brick's region back that way is this brick's parent, it lists this brick among
                    // its finer neighbours (across an edge or a corner it may be another region).
                    const Vector3i64 parent = WorldCoord::floor_div(Vector3i64(brick.pos[0], brick.pos[1], brick.pos[2]), 2);
                    const bool from_parent = FluidOctree::neighbour_pos(m.pos, opposite(d)) == parent;
                    bad += !from_parent && FluidOctree::dir_children(d) == 4;
                    if (from_parent) {
                        const FluidOctree::Neighbour &back = tree.neighbour(n.index, opposite(d));
                        bool listed = false;
                        for (int c = 0; back.kind == FluidOctree::FINER && c < FluidOctree::dir_children(d); c++) {
                            listed = listed || tree.finer()[size_t(back.index + c)] == int32_t(b);
                        }
                        bad += !listed;
                    }
                } break;
                case FluidOctree::FINER: {
                    finer++;
                    bool any = false;
                    for (int c = 0; c < FluidOctree::dir_children(d); c++) {
                        const int32_t i = tree.finer()[size_t(n.index + c)];
                        if (i < 0) {
                            continue;
                        }
                        any = true;
                        const FluidOctree::Neighbour &back = tree.neighbour(i, opposite(d));
                        bad += bricks[size_t(i)].level != brick.level - 1 || back.kind != FluidOctree::COARSER || back.index != int32_t(b);
                    }
                    bad += !any;
                } break;
                case FluidOctree::NONE:
                    none++;
                    bad += found != -1;
                    break;
            }
        }
    }
    CHECK(bad == 0);
    CHECK(same > 0);
    CHECK(coarser > 0);
    CHECK(finer > 0);
    CHECK(none > 0);
}

TEST_CASE("FluidOctree: the cut cells hold the air's volume, shared faces alike") {
    const FluidOctree &tree = sphere_tree();
    CHECK_OR_RETURN(!tree.bricks().empty());
    const double top = tree.get_settings().top_m;
    const double r0 = RADIUS_M, r1 = RADIUS_M + top;
    const double shell = 4.0 / 3.0 * ov::PI * (r1 * r1 * r1 - r0 * r0 * r0);
    CHECK(std::fabs(open_volume(tree) / shell - 1.0) < 0.01);
    // A face two bricks of a level share: the same open share from both sides, to the bit.
    int shared = 0, differ = 0;
    for (size_t b = 0; b < tree.bricks().size(); b++) {
        const FluidOctree::Neighbour &n = tree.neighbour(int(b), FluidOctree::dir_of(1, 0, 0));
        if (n.kind != FluidOctree::SAME || (tree.bricks()[b].cut < 0 && tree.bricks()[size_t(n.index)].cut < 0)) {
            continue;
        }
        for (int k = 0; k < FluidOctree::BRICK; k++) {
            for (int j = 0; j < FluidOctree::BRICK; j++) {
                const float mine = tree.aperture(int(b), FluidOctree::cell_index(FluidOctree::BRICK - 1, j, k), 1);
                const float theirs = tree.aperture(n.index, FluidOctree::cell_index(0, j, k), 0);
                differ += mine != theirs;
                shared++;
            }
        }
    }
    CHECK(shared > 0);
    CHECK(differ == 0);
    int out_of_range = 0;
    for (float f : tree.cuts()) {
        out_of_range += !(f >= 0.0f && f <= 1.0f);
    }
    CHECK(out_of_range == 0);
}

TEST_CASE("FluidOctree: gravity and height from the base, sphere and torus") {
    const FluidOctree &tree = sphere_tree();
    CHECK_OR_RETURN(!tree.bricks().empty());
    const int cell = FluidOctree::cell_index(3, 4, 5);
    double worst_up = 0.0, worst_h = 0.0;
    for (size_t b = 0; b < tree.bricks().size(); b += 7) {
        double p[3];
        tree.cell_centre(int(b), 3, 4, 5, p);
        const float *f = frame_at(tree, b, cell);
        const double r = length(p);
        for (int a = 0; a < 3; a++) {
            worst_up = ov::max(worst_up, std::fabs(double(f[a]) - p[a] / r));
        }
        worst_h = ov::max(worst_h, std::fabs(double(f[3]) - (r - RADIUS_M)));
    }
    CHECK(worst_up < 1e-5);
    CHECK(worst_h < 0.01);

    // A torus: a 1 km tube round a 3 km ring, up away from the ring's circle.
    const double ring = 3000.0, tube = 1000.0;
    std::unique_ptr<FluidGround> torus = FluidGround::create(BaseSurface::planet(tube, VOXEL_M, ring), VOXEL_M);
    CHECK_OR_RETURN(torus != nullptr);
    FluidOctree::Settings s;
    s.top_m = 1500.0;
    FluidOctree t;
    const bool built = FluidOctree::build(*torus, s, t); // built once: the macro reads its condition twice
    CHECK_OR_RETURN(built);
    worst_up = worst_h = 0.0;
    for (size_t b = 0; b < t.bricks().size(); b += 5) {
        double p[3];
        t.cell_centre(int(b), 1, 6, 2, p);
        const double rxz = std::sqrt(p[0] * p[0] + p[2] * p[2]);
        const double q[3] = { p[0] - p[0] / rxz * ring, p[1], p[2] - p[2] / rxz * ring };
        const double len = length(q);
        const float *f = frame_at(t, b, FluidOctree::cell_index(1, 6, 2));
        for (int a = 0; a < 3; a++) {
            worst_up = ov::max(worst_up, std::fabs(double(f[a]) - q[a] / len));
        }
        worst_h = ov::max(worst_h, std::fabs(double(f[3]) - (len - tube)));
    }
    CHECK(worst_up < 1e-5);
    CHECK(worst_h < 0.01);
    // Its air: the tube of tube + top less the tube (Pappus).
    const double outer = tube + s.top_m;
    const double air = 2.0 * ov::PI * ov::PI * ring * (outer * outer - tube * tube);
    CHECK(std::fabs(open_volume(t) / air - 1.0) < 0.01);
}

TEST_CASE("FluidOctree: a mountain gets the fine cells the ground has") {
    const FluidOctree &tree = mountain_tree();
    CHECK_OR_RETURN(!tree.bricks().empty());
    // 700 m over the base over the peak (500 m): the finest cells.
    const double over_peak[3] = { 0.0, RADIUS_M + 700.0, 0.0 };
    const int a = tree.find(over_peak);
    CHECK_OR_RETURN(a >= 0);
    CHECK(tree.bricks()[size_t(a)].level == 0);
    // The finest bricks reach higher over the peak than over the antipode.
    double reach[2] = { 0.0, 0.0 };
    for (size_t b = 0; b < tree.bricks().size(); b++) {
        if (tree.bricks()[b].level != 0) {
            continue;
        }
        double p[3];
        tree.cell_centre(int(b), 4, 4, 4, p);
        const double r = length(p);
        if (std::fabs(p[1]) / r > 0.98) {
            double &m = reach[p[1] > 0.0 ? 0 : 1];
            m = ov::max(m, r - RADIUS_M);
        }
    }
    CHECK(reach[0] > reach[1] + 300.0);
    // The mountain's inside holds no air.
    const double in_peak[3] = { 0.0, RADIUS_M + 200.0, 0.0 };
    CHECK(open_at(tree, in_peak) <= 0.0f);
}

TEST_CASE("FluidOctree: refusals") {
    ov::str why;
    CHECK(FluidGround::create(BaseSurface::flat(0), VOXEL_M, nullptr, 1.0, &why) == nullptr);
    CHECK(!why.empty());
    why.clear();
    CHECK(FluidGround::create(BaseSurface::planet(RADIUS_M, VOXEL_M), VOXEL_M, nullptr, 0.5, &why) == nullptr);
    CHECK(!why.empty());
    FluidOctree tree;
    FluidOctree::Settings s;
    s.cell_m = 0.0;
    why.clear();
    CHECK(!FluidOctree::build(sphere(), s, tree, &why));
    CHECK(!why.empty());
    s = FluidOctree::Settings();
    s.bands_m = { 400.0, 300.0 };
    CHECK(!FluidOctree::build(sphere(), s, tree, &why));
    s.bands_m = std::vector<double>(FluidOctree::MAX_LEVELS, 100.0);
    CHECK(!FluidOctree::build(sphere(), s, tree, &why));
    CHECK(!FluidOctree::build(sphere(), FluidOctree::Settings(), tree, &why, 100));
    CHECK(tree.bricks().empty());
}

TEST_CASE("FluidWorld: the read LOD is the coarsest lattice under a quarter cell") {
    CHECK(FluidWorld::read_lod(0.05, 15, 50.0) == 7); // 6.4 m <= 12.5 m < 12.8 m
    CHECK(FluidWorld::read_lod(0.05, 4, 50.0) == 3); // the world's LODs cap it
    CHECK(FluidWorld::read_lod(1.0, 15, 2.0) == 0);
}

TEST_CASE("FluidWorld: the cell lines are each brick's surface lattice, coloured by level") {
    const FluidOctree &tree = sphere_tree();
    FluidWorld::Lines lines;
    FluidWorld::cell_lines(tree, lines);
    CHECK_OR_RETURN(lines.points.size() == tree.bricks().size() * FluidWorld::BRICK_SEGMENTS * 2);
    CHECK(lines.colors.size() == lines.points.size());
    int bad = 0;
    for (size_t b = 0; b < tree.bricks().size(); b++) {
        const int level = tree.bricks()[b].level;
        const float brick = float(tree.brick_m(level));
        const ov::Color edge = FluidWorld::level_color(level);
        for (int s = 0; s < FluidWorld::BRICK_SEGMENTS; s++) {
            const size_t i = (b * FluidWorld::BRICK_SEGMENTS + size_t(s)) * 2;
            const Float3 d = lines.points[i + 1] - lines.points[i];
            const float along = std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z);
            const int axes = int(d.x != 0.0f) + int(d.y != 0.0f) + int(d.z != 0.0f);
            const ov::Color c = lines.colors[i];
            bad += axes != 1 || std::fabs(along - brick) > 1e-3f * brick || c.r != edge.r || c.g != edge.g || c.b != edge.b;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("FluidWorld: on tiny.world.json the ground lies in the finest bricks") {
    WorldFile world;
    const ov::str loaded = WorldFile::load("res://worlds/tiny.world.json", world); // once: the macro reads its condition twice
    CHECK_OR_RETURN(loaded.empty());
    const FluidOctree::Settings settings;
    const FluidWorld::Built built = FluidWorld::build(world, settings);
    CHECK(built.error.empty());
    CHECK_OR_RETURN(built.tree != nullptr);
    const FluidOctree &tree = *built.tree;
    CHECK(built.lines.points.size() == tree.bricks().size() * FluidWorld::BRICK_SEGMENTS * 2);
    // The ground the build read, from an SDF configured the same way.
    SDFCascade sdf;
    ChunkParam param;
    const ov::str configured = sdf.configure_world(world, param);
    CHECK_OR_RETURN(configured.empty());
    const std::unique_ptr<FluidGround> ground = FluidWorld::ground(sdf, world.voxel_m, world.lods, settings.cell_m);
    CHECK_OR_RETURN(ground != nullptr);
    // Along deterministic directions: the ground (the terrain function's sign change, by bisection), then 1 m over it.
    Points points;
    int found = 0, coarse = 0, missing = 0;
    for (int n = 0; n < 200; n++) {
        double dir[3];
        const double lo[3] = { -1.0, -1.0, -1.0 }, hi[3] = { 1.0, 1.0, 1.0 };
        points.in_box(lo, hi, dir);
        const double len = length(dir);
        if (len < 0.1 || len > 1.0) {
            continue;
        }
        auto at = [&](double p_r, double r_p[3]) {
            for (int a = 0; a < 3; a++) {
                r_p[a] = dir[a] / len * p_r;
            }
        };
        auto height = [&](double p_r) {
            double p[3];
            at(p_r, p);
            return ground->sample(p).terrain_m;
        };
        double in = 500.0, out = 4900.0;
        if (!(height(in) < 0.0 && height(out) > 0.0)) {
            continue;
        }
        for (int i = 0; i < 40; i++) {
            const double mid = 0.5 * (in + out);
            (height(mid) < 0.0 ? in : out) = mid;
        }
        double p[3];
        at(out + 1.0, p);
        const int b = tree.find(p);
        found++;
        missing += b < 0;
        coarse += b >= 0 && tree.bricks()[size_t(b)].level != 0;
    }
    CHECK(found > 100);
    CHECK(missing == 0);
    CHECK(coarse == 0);
}

TEST_CASE("FluidApron: a linear field's apron is exact through copies, restrictions and prolongations") {
    using namespace FluidApron;
    const FluidOctree &tree = mountain_tree();
    const int bricks = int(tree.bricks().size());
    const double gradient[3] = { 1e-3, -2e-3, 0.5e-3 };
    auto centre = [&](int p_b, int p_i, int p_j, int p_k, double r_m[3]) {
        double lo[3];
        tree.brick_lo_m(p_b, lo);
        const double cell = tree.cell_m(tree.bricks()[size_t(p_b)].level);
        const int c[3] = { p_i, p_j, p_k };
        for (int a = 0; a < 3; a++) {
            r_m[a] = lo[a] + (c[a] + 0.5) * cell;
        }
    };
    auto field = [&](const double p_m[3]) { return gradient[0] * p_m[0] + gradient[1] * p_m[1] + gradient[2] * p_m[2]; };
    std::vector<float> data(size_t(bricks) * SLOTS, 0.0f);
    for (int b = 0; b < bricks; b++) {
        for (int k = 0; k < BRICK; k++) {
            for (int j = 0; j < BRICK; j++) {
                for (int i = 0; i < BRICK; i++) {
                    double p[3];
                    centre(b, i, j, k, p);
                    data[index(b, 0, 1, slot(i, j, k))] = float(field(p));
                }
            }
        }
    }
    fill(tree, 1, data);
    int64_t sources[4] = {};
    int bad = 0, at_wall = 0, inside = 0;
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
                        continue;
                    }
                    double p[3];
                    centre(b, i, j, k, p);
                    bad += std::fabs(double(data[index(b, 0, 1, slot(i, j, k))]) - field(p)) > 1e-4;
                }
            }
        }
    }
    CHECK(bad == 0);
    // First order only against a wall, never inside the air.
    CHECK(inside == 0);
    CHECK(at_wall > 0);
    // The mountain's octree has every kind: the check above covers each rule.
    CHECK(sources[COPY] > 0);
    CHECK(sources[RESTRICT] > 0);
    CHECK(sources[PROLONG] > 0);
    CHECK(sources[OWN] > 0);
}

TEST_CASE("FluidApron: the apron adds no new extremum (means and limited extensions of the cells)") {
    using namespace FluidApron;
    const FluidOctree &tree = mountain_tree();
    const int bricks = int(tree.bricks().size());
    // A field that isn't linear: the bounds hold anyway (the limiter adds no new extremum).
    std::vector<float> data(size_t(bricks) * SLOTS, 0.0f);
    for (int b = 0; b < bricks; b++) {
        for (int c = 0; c < FluidOctree::BRICK_CELLS; c++) {
            const int i = c % BRICK, j = (c / BRICK) % BRICK, k = c / (BRICK * BRICK);
            data[index(b, 0, 1, slot(i, j, k))] = float(((b * 7919 + c * 104729) % 1000)) * 1e-3f;
        }
    }
    fill(tree, 1, data);
    int outside = 0, checked = 0;
    for (int b = 0; b < bricks; b++) {
        for (int k = -1; k <= BRICK; k++) {
            for (int j = -1; j <= BRICK; j++) {
                for (int i = -1; i <= BRICK; i++) {
                    if (!is_apron(i, j, k)) {
                        continue;
                    }
                    const float v = data[index(b, 0, 1, slot(i, j, k))];
                    // Every value is a mean or a limited extension of cells in [0, 1): it stays in [0, 1).
                    checked++;
                    outside += !(v >= -1e-6f && v < 1.0f + 1e-6f);
                }
            }
        }
    }
    CHECK(checked > 0);
    CHECK(outside == 0);
}
