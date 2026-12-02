#pragma once

#include "chunk_math.hpp"
#include "world_coord.hpp"

#include <cstdint>

// What a drawn chunk has across each of its 6 faces, for the LOD band (the dithered blend over the overlap of two
// chunks' meshes, docs/discovery-lod.md "LOD band"): nothing, a chunk of its LOD, one coarser or finer. Two bits a
// face, in the order (-x, +x, -y, +y, -z, +z), in the row header (PageFormat::FadeHeader::borders).
namespace ChunkBorders {

static constexpr uint32_t FACE_BITS = 2;
static constexpr uint32_t FACES = 6;
static constexpr uint32_t FACE_MASK = (1u << FACE_BITS) - 1;
static constexpr uint32_t NONE = 0; // nothing drawn, a jump of 2+ LODs, or a face the probes disagree on: drawn whole
static constexpr uint32_t SAME = 1;
static constexpr uint32_t COARSER = 2;
static constexpr uint32_t FINER = 3;
static constexpr uint32_t PROBES = 4; // per face: one in each quadrant, where the 4 finer neighbours would be
static_assert(FACES * FACE_BITS <= 16, "the borders are one 16-bit header channel");

// Face f = 2 * axis + (side > 0).
constexpr uint32_t face(int p_axis, int p_side) {
    return uint32_t(2 * p_axis + (p_side > 0 ? 1 : 0));
}

constexpr uint32_t code(uint16_t p_borders, uint32_t p_face) {
    return (p_borders >> (FACE_BITS * p_face)) & FACE_MASK;
}

// The LOD-p_lod chunk holding the LOD0 chunk p_point (odd coordinates).
inline ChunkId chunk_at_lod(const ChunkId &p_point, int p_lod) {
    const int64_t span = int64_t(2) << p_lod; // a LOD-lod chunk spans 2^(lod+1) units
    auto centre = [span, p_lod](int64_t v) { return WorldCoord::floor_div(v, span) * span + (int64_t(1) << p_lod); };
    return ChunkId(centre(p_point.x), centre(p_point.y), centre(p_point.z));
}

// The LOD0 chunks just past face (p_axis, p_side) of p_chunk, one per quadrant of the face.
inline void face_probes(const ChunkId &p_chunk, int p_axis, int p_side, ChunkId r_probes[PROBES]) {
    const int lod = ChunkMath::get_lod(p_chunk);
    const int64_t half = int64_t(1) << lod;
    // The LOD0 chunk in the low and the high half of the chunk along an axis (the same one at LOD 0).
    auto low = [&](int64_t c) { return lod == 0 ? c : c - half + 1; };
    auto high = [&](int64_t c) { return lod == 0 ? c : c + 1; };
    const int a1 = (p_axis + 1) % 3;
    const int a2 = (p_axis + 2) % 3;
    for (uint32_t q = 0; q < PROBES; q++) {
        ChunkId p = p_chunk;
        p[p_axis] = p_chunk[p_axis] + p_side * (half + 1);
        p[a1] = (q & 1) ? high(p_chunk[a1]) : low(p_chunk[a1]);
        p[a2] = (q & 2) ? high(p_chunk[a2]) : low(p_chunk[a2]);
        r_probes[q] = p;
    }
}

// The 6 faces' codes of p_chunk. p_drawn_lod(LOD0 point) is the LOD of the chunk drawn there (the finest), -1 if none.
template <typename DrawnLod>
uint16_t compute(const ChunkId &p_chunk, DrawnLod &&p_drawn_lod) {
    const int lod = ChunkMath::get_lod(p_chunk);
    uint16_t borders = 0;
    for (int axis = 0; axis < 3; axis++) {
        for (int side = -1; side <= 1; side += 2) {
            ChunkId probes[PROBES];
            face_probes(p_chunk, axis, side, probes);
            const int first = p_drawn_lod(probes[0]);
            bool agree = first >= 0;
            for (uint32_t q = 1; q < PROBES && agree; q++) {
                agree = p_drawn_lod(probes[q]) == first;
            }
            uint32_t c = NONE;
            if (agree) {
                c = first == lod ? SAME : first == lod + 1 ? COARSER
                        : first == lod - 1                 ? FINER
                                                           : NONE;
            }
            borders |= uint16_t(c << (FACE_BITS * face(axis, side)));
        }
    }
    return borders;
}

} // namespace ChunkBorders
