#pragma once

#include <cstdint>

// A chunk split in SUBCUBE_AXIS^3 sub-cubes, one bit each in a 64-bit mask: the coverage of a stalled chunk
// (VoxelState, ChunkMath::subcube_bits) and the hidden mask of its page rows (page_format.hpp).
namespace Subcube {

static constexpr uint32_t AXIS_BITS = 2;
static constexpr uint32_t AXIS = 1u << AXIS_BITS; // sub-cubes per axis
static_assert(AXIS * AXIS * AXIS == 64, "the sub-cubes are one 64-bit mask");

// Bit of sub-cube (x, y, z).
constexpr uint32_t bit(uint32_t p_x, uint32_t p_y, uint32_t p_z) {
    return p_x + AXIS * (p_y + AXIS * p_z);
}

// The chunk's octants (its halves along each axis, octant x | y << 1 | z << 2): the LOD fade's unit (VoxelState).
static constexpr uint32_t OCTANTS = 8;
static constexpr uint32_t OCTANT_AXIS = AXIS / 2; // sub-cubes per octant and axis
static constexpr uint32_t ALL_OCTANTS = (1u << OCTANTS) - 1;

// The octant holding sub-cube bit p_bit.
constexpr uint32_t octant_of_bit(uint32_t p_bit) {
    const uint32_t x = p_bit % AXIS, y = p_bit / AXIS % AXIS, z = p_bit / (AXIS * AXIS);
    return x / OCTANT_AXIS | (y / OCTANT_AXIS) << 1 | (z / OCTANT_AXIS) << 2;
}

// The sub-cubes of octant p_octant, as a mask.
constexpr uint64_t octant_bits(uint32_t p_octant) {
    uint64_t m = 0;
    for (uint32_t b = 0; b < AXIS * AXIS * AXIS; b++) {
        m |= octant_of_bit(b) == p_octant ? uint64_t(1) << b : 0;
    }
    return m;
}

namespace detail {
struct OctantMasks {
    uint64_t of[OCTANTS] = {};
    constexpr OctantMasks() {
        for (uint32_t k = 0; k < OCTANTS; k++) {
            of[k] = octant_bits(k);
        }
    }
};
inline constexpr OctantMasks OCTANT_MASKS{};
} // namespace detail

// The sub-cubes of the octants set in p_octants.
inline uint64_t octants_bits(uint32_t p_octants) {
    uint64_t m = 0;
    for (uint32_t k = 0; k < OCTANTS; k++) {
        m |= (p_octants >> k & 1u) != 0 ? detail::OCTANT_MASKS.of[k] : 0;
    }
    return m;
}

// The octants holding a sub-cube of p_bits.
inline uint32_t octants_of(uint64_t p_bits) {
    uint32_t o = 0;
    for (uint32_t k = 0; k < OCTANTS; k++) {
        o |= (p_bits & detail::OCTANT_MASKS.of[k]) != 0 ? 1u << k : 0;
    }
    return o;
}

} // namespace Subcube
