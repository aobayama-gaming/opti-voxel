#pragma once

#include "fluid_octree.hpp"

#include <cstddef>
#include <vector>

// The fluid's brick pool and its aprons (docs/fluid.md "The state"): each brick's cells are stored with a one-cell
// apron, APRON^3 slots, filled from its neighbours before a stencil reads them, in two phases:
// 1. a same-level neighbour's cell copied, a finer neighbour's 8 children averaged (restriction);
// 2. a coarser neighbour's cell extended along its limited slopes (prolongation), the slopes read across the coarse
//    brick's own apron as phase 1 left it (so across the transition the coarse cell sees the fine side's mean), then
//    clamped to the cells they came from: a linear field comes out exact, no slot holds a new extremum.
// Where no brick holds the slot (the ground, past the lid) the brick's own nearest cell stands in (zero gradient; the
// walls proper come with the cut cells' fluxes). This is the CPU form, the oracle of the GPU pass (FluidPool, its GLSL
// beside it in fluid_pool.cpp).
namespace FluidApron {

constexpr int BRICK = FluidOctree::BRICK;
constexpr int APRON = BRICK + 2; // slots a side: the brick's cells and one on each side
constexpr int SLOTS = APRON * APRON * APRON;

// The slot of a brick's cell (p_i, p_j, p_k), each -1 (the apron below) to BRICK (above).
inline int slot(int p_i, int p_j, int p_k) {
    return (p_i + 1) + APRON * ((p_j + 1) + APRON * (p_k + 1));
}
inline bool is_apron(int p_i, int p_j, int p_k) {
    return p_i < 0 || p_i >= BRICK || p_j < 0 || p_j >= BRICK || p_k < 0 || p_k >= BRICK;
}
// The pool: per brick, per field, its SLOTS floats.
inline size_t index(int p_brick, int p_field, int p_fields, int p_slot) {
    return (size_t(p_brick) * size_t(p_fields) + size_t(p_field)) * SLOTS + size_t(p_slot);
}

// p_fn(brick, i, j, k) for every apron slot of p_bricks bricks, in pool order.
template <typename F>
void for_each_apron_slot(int p_bricks, F &&p_fn) {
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

// Where an apron slot's value comes from.
enum Source : int {
    OWN, // no brick there: the brick's own nearest cell (phase 1)
    COPY, // a same-level brick's cell (phase 1)
    RESTRICT, // the mean of a finer brick's 8 cells (phase 1)
    PROLONG, // a coarser brick's cell along its limited slopes (phase 2)
};

// Where apron slot (p_i, p_j, p_k) of brick p_brick reads: the brick (`brick`), its cell (`cell`, a fine brick's lowest
// of the 8 for RESTRICT) and, for PROLONG, the slot's offset from the coarse cell's centre in coarse cells (+-1/4).
struct Plan {
    Source source = OWN;
    int brick = -1;
    int cell[3] = {};
    float off[3] = {};
};
Plan plan(const FluidOctree &p_tree, int p_brick, int p_i, int p_j, int p_k);

// Whether a slot's prolongation extrapolates: its offset points, along some axis, to a side its coarse cell can't read,
// so its slope there comes from the other side and the clamp may cut it (first order at that slot; a linear field is
// exact everywhere else). AT_WALL: every such side is a wall (no brick: the ground, the lid), where the cut cells' fluxes
// set the boundary; INSIDE: one is another prolongation, inside the air (the mountain's octree has none: tested).
enum Extrapolation : int { EXACT,
    AT_WALL,
    INSIDE };
Extrapolation extrapolation(const FluidOctree &p_tree, int p_brick, int p_i, int p_j, int p_k);

// The slot's value from p_data: phase 1's from the cells, a PROLONG slot's from the coarse brick's cells and apron as
// phase 1 filled it (fill's order).
float apron_value(const FluidOctree &p_tree, const float *p_data, int p_fields, int p_brick, int p_field, int p_i, int p_j, int p_k);
// Every apron slot of every brick and field of r_data (tree.bricks().size() * p_fields * SLOTS floats), both phases.
void fill(const FluidOctree &p_tree, int p_fields, std::vector<float> &r_data);

} // namespace FluidApron
