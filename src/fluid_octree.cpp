#include "fluid_octree.hpp"

#include "parallel_for.hpp"

#include "ov/format.hpp"
#include "ov/math.hpp"
#include "ov/on_error.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {

// A cube's centre to its corner, in sides (sqrt(3) / 2).
constexpr double HALF_DIAGONAL = 0.8660254037844386;
// A brick's bound points a side: every 2 cells, the cut lattice's even points.
constexpr int SAMPLES = 5;
static_assert(FluidOctree::BRICK % (SAMPLES - 1) == 0, "the bound points sit on the cells' corners");

// A refusal: r_refusal set, or an error printed when the caller gave none (BaseSurface's way).
bool refuse(ov::str *r_refusal, const ov::str &p_why) {
    if (r_refusal != nullptr) {
        *r_refusal = p_why;
    } else {
        OV_ERR_PRINT(p_why);
    }
    return false;
}

// A point's share of the air: a smooth step over a sub-sample's width (a distance field cut by a plane along an axis,
// exactly).
double air_share(double p_phi, double p_sub_m) {
    return ov::clamp(0.5 + p_phi / p_sub_m, 0.0, 1.0);
}

// The open share of a face (p_dims 2, 4 corners) or a cell (3, 8 corners), corner bit a its axis a's high side: the
// corners' range when it decides, else SUB^p_dims multilinear sub-samples (the same value: an interpolant stays in its
// corners' range).
float open_share(const double *p_corners, int p_dims, double p_sub_m) {
    const int corners = 1 << p_dims;
    double lo = p_corners[0], hi = p_corners[0];
    for (int c = 1; c < corners; c++) {
        lo = ov::min(lo, p_corners[c]);
        hi = ov::max(hi, p_corners[c]);
    }
    if (lo >= 0.5 * p_sub_m) {
        return 1.0f;
    }
    if (hi <= -0.5 * p_sub_m) {
        return 0.0f;
    }
    const int samples = p_dims == 2 ? FluidOctree::SUB * FluidOctree::SUB : FluidOctree::SUB * FluidOctree::SUB * FluidOctree::SUB;
    double sum = 0.0;
    for (int s = 0; s < samples; s++) {
        double t[3];
        for (int a = 0, rest = s; a < p_dims; a++, rest /= FluidOctree::SUB) {
            t[a] = (double(rest % FluidOctree::SUB) + 0.5) / FluidOctree::SUB;
        }
        double phi = 0.0;
        for (int c = 0; c < corners; c++) {
            double w = 1.0;
            for (int a = 0; a < p_dims; a++) {
                w *= ((c >> a) & 1) ? t[a] : 1.0 - t[a];
            }
            phi += p_corners[c] * w;
        }
        sum += air_share(phi, p_sub_m);
    }
    return float(sum / double(samples));
}

} // namespace

std::unique_ptr<FluidGround> FluidGround::create(const BaseSurface &p_base, double p_voxel_m, Terrain p_terrain, double p_slope, ov::str *r_refusal) {
    if (!p_base.curved()) {
        refuse(r_refusal, "the fluid needs a sphere or a torus: a flat base needs the wrapped tile (not yet)");
        return nullptr;
    }
    if (!(p_voxel_m > 0.0)) {
        refuse(r_refusal, ov::format("the voxel size %f is not positive", p_voxel_m));
        return nullptr;
    }
    if (!(p_slope >= 1.0)) {
        refuse(r_refusal, ov::format("the terrain's slope bound %f is under 1 (the base's own)", p_slope));
        return nullptr;
    }
    return std::unique_ptr<FluidGround>(new FluidGround(p_base, p_voxel_m, std::move(p_terrain), p_slope));
}

FluidGround::Sample FluidGround::sample(const double p_m[3]) const {
    Sample s;
    s.height_m = altitude_m(p_m, s.up);
    s.terrain_m = terrain ? terrain(p_m, s.height_m) : s.height_m;
    return s;
}

double FluidGround::altitude_m(const double p_m[3], double r_up[3]) const {
    return base.altitude_m(p_m, voxel_m, r_up);
}

void FluidGround::bounds(double p_top_m, double r_min[3], double r_max[3]) const {
    // A sphere, or a torus round the y axis: its tube's reach along y, the ring's plus the tube's across.
    const double across = base.outer_radius() * voxel_m + p_top_m;
    const double along = base.get_radius() * voxel_m + p_top_m;
    const double half[3] = { across, along, across };
    for (int a = 0; a < 3; a++) {
        r_min[a] = -half[a];
        r_max[a] = half[a];
    }
}

// The build's working state: the leaves while they split, then the bricks' cells.
struct FluidOctree::Build {
    // A leaf, and a bound under the least air distance in it (its cut cells are skipped over it).
    struct Leaf {
        Brick brick;
        double air_low = 0.0;
    };
    using Leaves = ov::HashMap<Vector3i64, Leaf, Vector3i64Hasher>;

    const FluidGround &ground;
    FluidOctree &tree;
    size_t max_bricks;
    std::vector<Leaves> leaves; // per level
    size_t count = 0;
    bool too_many = false;
    std::vector<double> air_low; // per brick of tree.brick_list

    // The air's depth: the height over the terrain, closed by the lid.
    double air(const FluidGround::Sample &p_s) const { return ov::min(p_s.terrain_m, tree.settings.top_m - p_s.height_m); }

    // Brick p_pos of p_level's lattice corner (i, j, k), each 0 to BRICK.
    FluidGround::Sample corner(int p_level, const int32_t p_pos[3], int p_i, int p_j, int p_k) const {
        const double p[3] = { tree.metres(corner_fine(p_level, p_pos[0], p_i)), tree.metres(corner_fine(p_level, p_pos[1], p_j)),
            tree.metres(corner_fine(p_level, p_pos[2], p_k)) };
        return ground.sample(p);
    }

    // Bounds over a brick from SAMPLES^3 points (every point of it within `reach` of one, times the slope): the height
    // over the terrain is at least r_low, the air's depth at most r_air_high and at least r_air_low.
    void brick_range(int p_level, const int32_t p_pos[3], double &r_low, double &r_air_high, double &r_air_low) const {
        constexpr int STEP = BRICK / (SAMPLES - 1);
        const double reach = HALF_DIAGONAL * STEP * tree.cell_m(p_level) * ground.slope();
        r_low = r_air_low = 1e300;
        r_air_high = -1e300;
        for (int k = 0; k < SAMPLES; k++) {
            for (int j = 0; j < SAMPLES; j++) {
                for (int i = 0; i < SAMPLES; i++) {
                    const FluidGround::Sample s = corner(p_level, p_pos, i * STEP, j * STEP, k * STEP);
                    const double a = air(s);
                    r_low = ov::min(r_low, s.terrain_m);
                    r_air_high = ov::max(r_air_high, a);
                    r_air_low = ov::min(r_air_low, a);
                }
            }
        }
        r_low -= reach;
        r_air_high += reach;
        r_air_low -= reach;
    }

    // What becomes of a brick: dropped (no air can be in it), split (its lowest point needs finer cells) or a leaf with
    // a bound under its air's depth.
    struct Verdict {
        enum Kind : uint8_t { DROP,
            SPLIT,
            LEAF } kind = DROP;
        double air_low = 0.0;
    };
    using Pos = std::array<int32_t, 3>;

    // The brick of p_level at p_pos's verdict. The centre decides first (its bound is the brick's half diagonal); only an
    // undecided brick samples SAMPLES^3 points. Reads the ground only: thread-safe.
    Verdict classify(int p_level, const int32_t p_pos[3]) const {
        const double reach = HALF_DIAGONAL * tree.brick_m(p_level) * ground.slope();
        const FluidGround::Sample c = corner(p_level, p_pos, BRICK / 2, BRICK / 2, BRICK / 2);
        const double a = air(c);
        Verdict v;
        if (a + reach < 0.0) {
            return v;
        }
        v.air_low = a - reach;
        if (tree.level_for(ov::max(c.terrain_m - reach, 0.0)) < p_level) {
            if (tree.level_for(ov::max(c.terrain_m, 0.0)) < p_level) {
                v.kind = Verdict::SPLIT; // the centre itself needs finer cells
                return v;
            }
            double low, air_high;
            brick_range(p_level, p_pos, low, air_high, v.air_low);
            if (air_high < 0.0) {
                return v;
            }
            if (tree.level_for(ov::max(low, 0.0)) < p_level) {
                v.kind = Verdict::SPLIT;
                return v;
            }
        }
        v.kind = Verdict::LEAF;
        return v;
    }

    // The bricks p_todo of p_level and what they split into, breadth first: each level's bricks classified in parallel,
    // then their leaves kept and the split ones' children taken to the level under.
    void refine(int p_level, std::vector<Pos> p_todo) {
        for (int level = p_level; level >= 0 && !p_todo.empty() && !too_many; level--) {
            std::vector<Verdict> verdicts(p_todo.size());
            parallel_for(uint32_t(p_todo.size()), "FluidOctree::refine", [&](uint32_t p_i) { verdicts[p_i] = classify(level, p_todo[p_i].data()); });
            std::vector<Pos> next;
            for (size_t i = 0; i < p_todo.size() && !too_many; i++) {
                const Pos &pos = p_todo[i];
                if (verdicts[i].kind == Verdict::SPLIT) {
                    for (int c = 0; c < 8; c++) {
                        next.push_back({ 2 * pos[0] + (c & 1), 2 * pos[1] + ((c >> 1) & 1), 2 * pos[2] + ((c >> 2) & 1) });
                    }
                } else if (verdicts[i].kind == Verdict::LEAF) {
                    Leaf leaf;
                    leaf.brick.level = level;
                    std::copy(pos.begin(), pos.end(), leaf.brick.pos);
                    leaf.air_low = verdicts[i].air_low;
                    leaves[size_t(level)].insert(Vector3i64(pos[0], pos[1], pos[2]), leaf);
                    too_many = ++count > max_bricks;
                }
            }
            p_todo = std::move(next);
        }
    }

    // A leaf of p_level at p_pos replaced by its children, refined.
    void split(int p_level, const int32_t p_pos[3]) {
        count -= leaves[size_t(p_level)].erase(Vector3i64(p_pos[0], p_pos[1], p_pos[2])) ? 1 : 0;
        std::vector<Pos> children;
        for (int c = 0; c < 8; c++) {
            children.push_back({ 2 * p_pos[0] + (c & 1), 2 * p_pos[1] + ((c >> 1) & 1), 2 * p_pos[2] + ((c >> 2) & 1) });
        }
        refine(p_level - 1, std::move(children));
    }

    std::vector<Leaf> leaf_list() const {
        std::vector<Leaf> out;
        out.reserve(count);
        for (const Leaves &level : leaves) {
            for (const auto &e : level) {
                out.push_back(e.second);
            }
        }
        return out;
    }

    // The leaf covering level p_level's region p_region from a coarser level, or levels() if none.
    int coarser_cover(int p_level, const Vector3i64 &p_region, Vector3i64 &r_pos) const {
        for (int l = p_level + 1; l < tree.levels(); l++) {
            r_pos = WorldCoord::floor_div(p_region, int64_t(1) << (l - p_level));
            if (leaves[size_t(l)].has(r_pos)) {
                return l;
            }
        }
        return tree.levels();
    }

    // Splits every leaf more than one level coarser than a neighbour until none is (2:1 balance).
    void balance() {
        bool changed = true;
        while (changed && !too_many) {
            changed = false;
            for (const Leaf &leaf : leaf_list()) {
                const Brick &b = leaf.brick;
                if (!leaves[size_t(b.level)].has(Vector3i64(b.pos[0], b.pos[1], b.pos[2]))) {
                    continue; // split meanwhile
                }
                for (int d = 0; d < DIRS; d++) {
                    Vector3i64 cover;
                    const int l = coarser_cover(b.level, neighbour_pos(b.pos, d), cover);
                    if (l < tree.levels() && l > b.level + 1) {
                        const int32_t pos[3] = { int32_t(cover.x), int32_t(cover.y), int32_t(cover.z) };
                        split(l, pos);
                        changed = true;
                    }
                }
            }
        }
    }

    // The leaves as bricks, in a fixed order (level, then z, y, x), and their air bounds.
    void list_bricks() {
        std::vector<Leaf> sorted = leaf_list();
        std::sort(sorted.begin(), sorted.end(), [](const Leaf &a, const Leaf &b) {
            if (a.brick.level != b.brick.level) {
                return a.brick.level < b.brick.level;
            }
            return std::lexicographical_compare(std::rbegin(a.brick.pos), std::rend(a.brick.pos), std::rbegin(b.brick.pos), std::rend(b.brick.pos));
        });
        tree.brick_list.clear();
        air_low.clear();
        for (const Leaf &l : sorted) {
            tree.brick_list.push_back(l.brick);
            air_low.push_back(l.air_low);
        }
    }

    // A brick's cut cells into r_cut (BRICK_CELLS * CUT_FLOATS).
    void cut(const Brick &p_b, std::vector<float> &r_cut) const {
        constexpr int N = BRICK + 1;
        std::array<double, N * N * N> phi;
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < N; j++) {
                for (int i = 0; i < N; i++) {
                    phi[size_t(i + N * (j + N * k))] = air(corner(p_b.level, p_b.pos, i, j, k));
                }
            }
        }
        const double sub_m = tree.cell_m(p_b.level) / SUB;
        r_cut.resize(size_t(BRICK_CELLS) * CUT_FLOATS);
        for (int k = 0; k < BRICK; k++) {
            for (int j = 0; j < BRICK; j++) {
                for (int i = 0; i < BRICK; i++) {
                    double c[8]; // corner bit a: axis a's high side
                    for (int b = 0; b < 8; b++) {
                        c[b] = phi[size_t((i + (b & 1)) + N * ((j + ((b >> 1) & 1)) + N * (k + (b >> 2))))];
                    }
                    float *o = &r_cut[size_t(cell_index(i, j, k)) * CUT_FLOATS];
                    o[0] = open_share(c, 3, sub_m);
                    for (int axis = 0; axis < 3; axis++) {
                        // The face's corners over its two other axes in increasing order: the same from either side.
                        const int u = axis == 0 ? 1 : 0, v = axis == 2 ? 1 : 2;
                        for (int side = 0; side < 2; side++) {
                            double f[4];
                            for (int q = 0; q < 4; q++) {
                                f[q] = c[(side << axis) | ((q & 1) << u) | ((q >> 1) << v)];
                            }
                            o[1 + 2 * axis + side] = open_share(f, 2, sub_m);
                        }
                    }
                }
            }
        }
    }

    // The cut cells of the bricks the ground or the lid may cross (parallel); bricks with no open cell dropped.
    void cut_bricks() {
        const size_t n = tree.brick_list.size();
        std::vector<std::vector<float>> blocks(n);
        parallel_for(uint32_t(n), "FluidOctree::cut", [&](uint32_t p_b) {
            const Brick &b = tree.brick_list[p_b];
            if (air_low[p_b] < 0.5 * tree.cell_m(b.level) / SUB) {
                cut(b, blocks[p_b]);
            }
        });
        std::vector<Brick> kept;
        kept.reserve(n);
        tree.cut_list.clear();
        for (size_t b = 0; b < n; b++) {
            const std::vector<float> &block = blocks[b];
            bool any_open = block.empty(), all_open = true;
            for (size_t f = 0; f < block.size(); f++) {
                any_open = any_open || (f % CUT_FLOATS == 0 && block[f] > 0.0f);
                all_open = all_open && block[f] == 1.0f;
            }
            if (!any_open) {
                continue;
            }
            Brick brick = tree.brick_list[b];
            brick.cut = -1;
            if (!all_open) {
                brick.cut = int32_t(tree.cut_list.size() / (size_t(BRICK_CELLS) * CUT_FLOATS));
                tree.cut_list.insert(tree.cut_list.end(), block.begin(), block.end());
            }
            kept.push_back(brick);
        }
        tree.brick_list = std::move(kept);
    }

    void frames() {
        tree.frame_list.assign(tree.cells() * FRAME_FLOATS, 0.0f);
        parallel_for(uint32_t(tree.brick_list.size()), "FluidOctree::frames", [&](uint32_t p_b) {
            for (int cell = 0; cell < BRICK_CELLS; cell++) {
                double p[3];
                tree.cell_centre(int(p_b), cell % BRICK, (cell / BRICK) % BRICK, cell / (BRICK * BRICK), p);
                double up[3];
                const double height = ground.altitude_m(p, up); // the base's: no terrain read
                float *o = &tree.frame_list[(size_t(p_b) * BRICK_CELLS + size_t(cell)) * FRAME_FLOATS];
                o[0] = float(up[0]);
                o[1] = float(up[1]);
                o[2] = float(up[2]);
                o[3] = float(height);
            }
        });
    }

    // The children of p_brick's region p_dir (one level finer) touching it, appended to finer(): its FINER neighbour,
    // or NONE (the list rolled back) when the ground has none of them.
    Neighbour link_finer(const Brick &p_brick, int p_dir) {
        int off[3];
        dir_offset(p_dir, off);
        const Vector3i64 region = neighbour_pos(p_brick.pos, p_dir);
        const int64_t r[3] = { region.x, region.y, region.z };
        // Across +1 the region's low children touch the brick, across -1 its high ones; along 0 both.
        int lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            lo[a] = off[a] < 0 ? 1 : 0;
            hi[a] = off[a] > 0 ? 0 : 1;
        }
        const int32_t first = int32_t(tree.finer_list.size());
        bool any = false;
        for (int cz = lo[2]; cz <= hi[2]; cz++) {
            for (int cy = lo[1]; cy <= hi[1]; cy++) {
                for (int cx = lo[0]; cx <= hi[0]; cx++) {
                    const int32_t i = tree.brick_at(p_brick.level - 1, Vector3i64(2 * r[0] + cx, 2 * r[1] + cy, 2 * r[2] + cz));
                    tree.finer_list.push_back(i);
                    any = any || i >= 0;
                }
            }
        }
        if (!any) {
            tree.finer_list.resize(size_t(first));
            return Neighbour();
        }
        return Neighbour{ FINER, first };
    }

    void link() {
        tree.index_of.assign(size_t(tree.levels()), Index());
        for (size_t b = 0; b < tree.brick_list.size(); b++) {
            const Brick &brick = tree.brick_list[b];
            tree.index_of[size_t(brick.level)].insert(Vector3i64(brick.pos[0], brick.pos[1], brick.pos[2]), int32_t(b));
        }
        tree.neighbours.assign(tree.brick_list.size() * DIRS, Neighbour());
        tree.finer_list.clear();
        for (size_t b = 0; b < tree.brick_list.size(); b++) {
            const Brick &brick = tree.brick_list[b];
            for (int d = 0; d < DIRS; d++) {
                const Vector3i64 region = neighbour_pos(brick.pos, d);
                Neighbour &n = tree.neighbours[b * DIRS + size_t(d)];
                if ((n.index = tree.brick_at(brick.level, region)) >= 0) {
                    n.kind = SAME;
                } else if ((n.index = tree.brick_at(brick.level + 1, WorldCoord::floor_div(region, 2))) >= 0) {
                    n.kind = COARSER;
                } else {
                    n = brick.level > 0 ? link_finer(brick, d) : Neighbour();
                }
            }
        }
    }
};

bool FluidOctree::build(const FluidGround &p_ground, const Settings &p_settings, FluidOctree &r_tree, ov::str *r_refusal, size_t p_max_bricks) {
    r_tree = FluidOctree();
    const int levels = int(p_settings.bands_m.size()) + 1;
    if (!(p_settings.cell_m > 0.0) || !std::isfinite(p_settings.cell_m)) {
        return refuse(r_refusal, ov::format("the fluid's cell_m %f is not a positive width", p_settings.cell_m));
    }
    if (levels > MAX_LEVELS) {
        return refuse(r_refusal, ov::format("the fluid has %d levels, at most %d", levels, MAX_LEVELS));
    }
    for (size_t i = 0; i < p_settings.bands_m.size(); i++) {
        if (!(p_settings.bands_m[i] > (i == 0 ? 0.0 : p_settings.bands_m[i - 1]))) {
            return refuse(r_refusal, ov::format("the fluid's band %d (%f m) does not rise over the one under it", int(i), p_settings.bands_m[i]));
        }
    }
    if (!(p_settings.top_m > 0.0)) {
        return refuse(r_refusal, ov::format("the fluid's top_m %f is not over the base", p_settings.top_m));
    }
    r_tree.settings = p_settings;
    const int top = levels - 1;
    double lo[3], hi[3];
    p_ground.bounds(p_settings.top_m, lo, hi);
    int32_t from[3], to[3];
    for (int a = 0; a < 3; a++) {
        const double side = r_tree.brick_m(top);
        const double f = std::floor(lo[a] / side), t = std::ceil(hi[a] / side);
        // Brick positions are int32 at every level (a level-0 one is 2^top times a top one's).
        if (!(ov::max(std::fabs(f), std::fabs(t)) * double(int64_t(1) << top) < double(1 << 30))) {
            return refuse(r_refusal, ov::format("the fluid's box spans %f to %f m: too many %f m cells", lo[a], hi[a], p_settings.cell_m));
        }
        from[a] = int32_t(f);
        to[a] = int32_t(t);
    }
    Build b{ p_ground, r_tree, p_max_bricks, std::vector<Build::Leaves>(size_t(levels)), 0, false, {} };
    std::vector<Build::Pos> roots;
    for (int32_t z = from[2]; z < to[2]; z++) {
        for (int32_t y = from[1]; y < to[1]; y++) {
            for (int32_t x = from[0]; x < to[0]; x++) {
                roots.push_back({ x, y, z });
            }
        }
    }
    b.refine(top, std::move(roots));
    b.balance();
    if (b.too_many) {
        r_tree = FluidOctree();
        return refuse(r_refusal, ov::format("the fluid needs over %d bricks at %f m cells", int(p_max_bricks), p_settings.cell_m));
    }
    b.list_bricks();
    b.cut_bricks();
    b.link();
    b.frames();
    return true;
}

double FluidOctree::cell_m(int p_level) const {
    return settings.cell_m * double(int64_t(1) << p_level);
}

int FluidOctree::level_for(double p_m_over) const {
    for (size_t i = 0; i < settings.bands_m.size(); i++) {
        if (p_m_over < settings.bands_m[i]) {
            return int(i);
        }
    }
    return levels() - 1;
}

void FluidOctree::brick_lo_m(int p_brick, double r_m[3]) const {
    const Brick &b = brick_list[size_t(p_brick)];
    for (int a = 0; a < 3; a++) {
        r_m[a] = metres(corner_fine(b.level, b.pos[a], 0));
    }
}

void FluidOctree::cell_centre(int p_brick, int p_i, int p_j, int p_k, double r_m[3]) const {
    const Brick &b = brick_list[size_t(p_brick)];
    const int ijk[3] = { p_i, p_j, p_k };
    for (int a = 0; a < 3; a++) {
        r_m[a] = metres(corner_fine(b.level, b.pos[a], ijk[a])) + 0.5 * cell_m(b.level);
    }
}

int FluidOctree::find(const double p_m[3], int *r_cell) const {
    int64_t fine[3];
    for (int a = 0; a < 3; a++) {
        const double f = std::floor(p_m[a] / settings.cell_m);
        if (!(std::fabs(f) < 1e15)) {
            return -1;
        }
        fine[a] = int64_t(f);
    }
    for (int l = 0; l < levels(); l++) {
        const int64_t step = int64_t(1) << l;
        const Vector3i64 pos = WorldCoord::floor_div(Vector3i64(fine[0], fine[1], fine[2]), BRICK * step);
        const int32_t i = brick_at(l, pos);
        if (i < 0) {
            continue;
        }
        if (r_cell != nullptr) {
            const int64_t p[3] = { pos.x, pos.y, pos.z };
            int ijk[3];
            for (int a = 0; a < 3; a++) {
                ijk[a] = int((fine[a] - p[a] * BRICK * step) / step);
            }
            *r_cell = cell_index(ijk[0], ijk[1], ijk[2]);
        }
        return i;
    }
    return -1;
}

void FluidOctree::dir_offset(int p_dir, int r_d[3]) {
    const int n = p_dir < 13 ? p_dir : p_dir + 1; // skip (0, 0, 0), the 13th of the 27
    r_d[0] = n % 3 - 1;
    r_d[1] = (n / 3) % 3 - 1;
    r_d[2] = n / 9 - 1;
}

namespace {
constexpr int DIR_CENTRE = 13; // (0, 0, 0) in the 3^3 offsets: not a direction
} // namespace

int FluidOctree::dir_of(int p_dx, int p_dy, int p_dz) {
    const int n = (p_dx + 1) + 3 * (p_dy + 1) + 9 * (p_dz + 1);
    return n == DIR_CENTRE ? -1 : (n < DIR_CENTRE ? n : n - 1);
}

ov::str FluidOctree::dir_of_glsl() {
    return ov::format(R"glsl(int dir_of(ivec3 d) {
    int n = (d.x + 1) + 3 * (d.y + 1) + 9 * (d.z + 1);
    return n == %d ? -1 : (n < %d ? n : n - 1);
}
)glsl",
            DIR_CENTRE, DIR_CENTRE);
}

int FluidOctree::dir_children(int p_dir) {
    int d[3];
    dir_offset(p_dir, d);
    return 1 << ((d[0] == 0) + (d[1] == 0) + (d[2] == 0));
}

Vector3i64 FluidOctree::neighbour_pos(const int32_t p_pos[3], int p_dir) {
    int d[3];
    dir_offset(p_dir, d);
    return Vector3i64(int64_t(p_pos[0]) + d[0], int64_t(p_pos[1]) + d[1], int64_t(p_pos[2]) + d[2]);
}

const float *FluidOctree::cut_cell(int p_brick, int p_cell) const {
    const int32_t c = brick_list[size_t(p_brick)].cut;
    return c < 0 ? nullptr : &cut_list[(size_t(c) * BRICK_CELLS + size_t(p_cell)) * CUT_FLOATS];
}

float FluidOctree::open(int p_brick, int p_cell) const {
    const float *c = cut_cell(p_brick, p_cell);
    return c == nullptr ? 1.0f : c[0];
}

float FluidOctree::aperture(int p_brick, int p_cell, int p_face) const {
    const float *c = cut_cell(p_brick, p_cell);
    return c == nullptr ? 1.0f : c[1 + p_face];
}

int32_t FluidOctree::brick_at(int p_level, const Vector3i64 &p_pos) const {
    if (p_level < 0 || p_level >= int(index_of.size())) {
        return -1;
    }
    const int32_t *i = index_of[size_t(p_level)].getptr(p_pos);
    return i == nullptr ? -1 : *i;
}
