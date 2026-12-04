#include "fluid_apron.hpp"

#include "world_coord.hpp"

#include "ov/math.hpp"

#include <cmath>

namespace FluidApron {

namespace {

float at(const float *p_data, int p_fields, int p_brick, int p_field, const int p_c[3]) {
    return p_data[index(p_brick, p_field, p_fields, slot(p_c[0], p_c[1], p_c[2]))];
}

// The smaller slope when both agree in sign, else none (a linear field keeps its slope).
float minmod(float p_a, float p_b) {
    if (p_a * p_b <= 0.0f) {
        return 0.0f;
    }
    return std::fabs(p_a) < std::fabs(p_b) ? p_a : p_b;
}

// Whether a prolongation may read slot p_c of the coarse brick p_brick: a cell, or an apron slot phase 1 filled from data
// (a copy or a restriction; not a stand-in, not another prolongation).
bool readable(const FluidOctree &p_tree, int p_brick, const int p_c[3]) {
    if (!is_apron(p_c[0], p_c[1], p_c[2])) {
        return true;
    }
    const Source s = plan(p_tree, p_brick, p_c[0], p_c[1], p_c[2]).source;
    return s == COPY || s == RESTRICT;
}

template <typename F>
void each_apron_slot(int p_bricks, F &&p_fn) {
    for (int b = 0; b < p_bricks; b++) {
        for (int k = -1; k <= BRICK; k++) {
            for (int j = -1; j <= BRICK; j++) {
                for (int i = -1; i <= BRICK; i++) {
                    if (is_apron(i, j, k)) {
                        p_fn(b, i, j, k);
                    }
                }
            }
        }
    }
}

} // namespace

Plan plan(const FluidOctree &p_tree, int p_brick, int p_i, int p_j, int p_k) {
    const FluidOctree::Brick &brick = p_tree.bricks()[size_t(p_brick)];
    const int c[3] = { p_i, p_j, p_k };
    int d[3];
    for (int a = 0; a < 3; a++) {
        d[a] = c[a] < 0 ? -1 : (c[a] >= BRICK ? 1 : 0);
    }
    const FluidOctree::Neighbour &n = p_tree.neighbour(p_brick, FluidOctree::dir_of(d[0], d[1], d[2]));
    // The slot's cell on the global lattice of the brick's level.
    int64_t g[3];
    for (int a = 0; a < 3; a++) {
        g[a] = int64_t(brick.pos[a]) * BRICK + c[a];
    }
    Plan p;
    if (n.kind == FluidOctree::SAME) {
        p.source = COPY;
        p.brick = n.index;
        for (int a = 0; a < 3; a++) {
            p.cell[a] = (c[a] + BRICK) % BRICK;
        }
        return p;
    }
    if (n.kind == FluidOctree::COARSER) {
        // The coarse cell holding the slot; the slot's centre sits a quarter coarse cell off its centre.
        const FluidOctree::Brick &coarse = p_tree.bricks()[size_t(n.index)];
        p.source = PROLONG;
        p.brick = n.index;
        for (int a = 0; a < 3; a++) {
            const int64_t gc = WorldCoord::floor_div(g[a], int64_t(2));
            p.cell[a] = int(gc - int64_t(coarse.pos[a]) * BRICK);
            p.off[a] = g[a] - 2 * gc == 0 ? -0.25f : 0.25f;
        }
        return p;
    }
    if (n.kind == FluidOctree::FINER) {
        // The finer brick holding the slot's 8 children: which of the region's children it is (link_finer's order:
        // across +1 the low children, across -1 the high ones, along 0 both).
        int lo[3], count[3], child[3];
        int64_t fine_brick[3];
        for (int a = 0; a < 3; a++) {
            lo[a] = d[a] < 0 ? 1 : 0;
            count[a] = d[a] == 0 ? 2 : 1;
            fine_brick[a] = WorldCoord::floor_div(2 * g[a], int64_t(BRICK));
            child[a] = int(fine_brick[a] - 2 * (int64_t(brick.pos[a]) + d[a]));
        }
        const int offset = (child[0] - lo[0]) + count[0] * ((child[1] - lo[1]) + count[1] * (child[2] - lo[2]));
        const int32_t fine = p_tree.finer()[size_t(n.index + offset)];
        if (fine >= 0) {
            p.source = RESTRICT;
            p.brick = fine;
            for (int a = 0; a < 3; a++) {
                p.cell[a] = int(2 * g[a] - fine_brick[a] * BRICK);
            }
            return p;
        }
    }
    p.source = OWN;
    p.brick = p_brick;
    for (int a = 0; a < 3; a++) {
        p.cell[a] = ov::clamp(c[a], 0, BRICK - 1);
    }
    return p;
}

Extrapolation extrapolation(const FluidOctree &p_tree, int p_brick, int p_i, int p_j, int p_k) {
    const Plan p = plan(p_tree, p_brick, p_i, p_j, p_k);
    Extrapolation e = EXACT;
    if (p.source != PROLONG) {
        return e;
    }
    for (int a = 0; a < 3; a++) {
        int toward[3] = { p.cell[0], p.cell[1], p.cell[2] };
        toward[a] += p.off[a] > 0.0f ? 1 : -1;
        if (!readable(p_tree, p.brick, toward)) {
            const bool wall = plan(p_tree, p.brick, toward[0], toward[1], toward[2]).source == OWN;
            e = ov::max(e, wall ? AT_WALL : INSIDE);
        }
    }
    return e;
}

float apron_value(const FluidOctree &p_tree, const float *p_data, int p_fields, int p_brick, int p_field, int p_i, int p_j, int p_k) {
    const Plan p = plan(p_tree, p_brick, p_i, p_j, p_k);
    if (p.source == RESTRICT) {
        float sum = 0.0f;
        for (int e = 0; e < 8; e++) {
            const int q[3] = { p.cell[0] + (e & 1), p.cell[1] + ((e >> 1) & 1), p.cell[2] + ((e >> 2) & 1) };
            sum += at(p_data, p_fields, p.brick, p_field, q);
        }
        return sum * 0.125f;
    }
    const float v = at(p_data, p_fields, p.brick, p_field, p.cell);
    if (p.source != PROLONG) {
        return v;
    }
    float value = v, low = v, high = v;
    for (int a = 0; a < 3; a++) {
        int below[3] = { p.cell[0], p.cell[1], p.cell[2] }, above[3] = { p.cell[0], p.cell[1], p.cell[2] };
        below[a]--;
        above[a]++;
        const bool has_below = readable(p_tree, p.brick, below), has_above = readable(p_tree, p.brick, above);
        const float vb = has_below ? at(p_data, p_fields, p.brick, p_field, below) : v;
        const float va = has_above ? at(p_data, p_fields, p.brick, p_field, above) : v;
        const float down = v - vb, up = va - v;
        const float slope = has_below && has_above ? minmod(down, up) : (has_below ? down : up);
        value += slope * p.off[a];
        low = ov::min(low, ov::min(vb, va));
        high = ov::max(high, ov::max(vb, va));
    }
    return ov::clamp(value, low, high);
}

void fill(const FluidOctree &p_tree, int p_fields, std::vector<float> &r_data) {
    const int bricks = int(p_tree.bricks().size());
    for (const bool prolong : { false, true }) {
        each_apron_slot(bricks, [&](int p_b, int p_i, int p_j, int p_k) {
            if ((plan(p_tree, p_b, p_i, p_j, p_k).source == PROLONG) != prolong) {
                return;
            }
            for (int f = 0; f < p_fields; f++) {
                r_data[index(p_b, f, p_fields, slot(p_i, p_j, p_k))] = apron_value(p_tree, r_data.data(), p_fields, p_b, f, p_i, p_j, p_k);
            }
        });
    }
}

} // namespace FluidApron
