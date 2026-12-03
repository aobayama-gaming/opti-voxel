#pragma once

#include "chunk_math.hpp"
#include "world_coord.hpp"

#include <cstdint>

// Where a drawn chunk has a chunk one LOD coarser around it, for the LOD blend (its normals turn into the coarser chunk's
// toward there, docs/discovery-lod.md "LOD blend"), in the row header (PageFormat::FadeHeader::borders). The chunk's
// neighbourhood is cut into half-chunk cells: SIDE cells per axis, indices -1 .. 2 (0 and 1 are the chunk's own halves,
// -1 and 2 just past its low and high faces), so the shell holds every face by quarter, the 12 edges and the 8 corners.
// Bit cell(i, j, k) is set when the chunk drawn at that cell's probe is exactly one LOD coarser; the chunk's own cells
// are never set. A cell is a sub-cube of the coarser chunk (Subcube: 4 per axis), so one probe tells it.
namespace ChunkBorders {

static constexpr int SIDE = 4; // half-chunk cells per axis: -1, 0, 1, 2
static constexpr uint32_t CELLS = SIDE * SIDE * SIDE;
static_assert(CELLS <= 64, "the borders are one 64-bit header texel");

constexpr uint32_t cell(int p_i, int p_j, int p_k) {
    return uint32_t((p_i + 1) + SIDE * ((p_j + 1) + SIDE * (p_k + 1)));
}

constexpr bool own_cell(int p_i, int p_j, int p_k) {
    return p_i >= 0 && p_i <= 1 && p_j >= 0 && p_j <= 1 && p_k >= 0 && p_k <= 1;
}

constexpr bool coarser(uint64_t p_borders, uint32_t p_cell) {
    return ((p_borders >> p_cell) & 1u) != 0;
}

// The LOD-p_lod chunk holding the LOD0 chunk p_point (odd coordinates).
inline ChunkId chunk_at_lod(const ChunkId &p_point, int p_lod) {
    const int64_t span = int64_t(2) << p_lod; // a LOD-lod chunk spans 2^(lod+1) units
    auto centre = [span, p_lod](int64_t v) { return WorldCoord::floor_div(v, span) * span + (int64_t(1) << p_lod); };
    return ChunkId(centre(p_point.x), centre(p_point.y), centre(p_point.z));
}

// The LOD0 chunk probing cell (i, j, k) of p_chunk: just past a face for -1 / 2, in the low / high half for 0 / 1 (at LOD 0
// both halves are the chunk itself).
inline ChunkId probe(const ChunkId &p_chunk, int p_i, int p_j, int p_k) {
    const int lod = ChunkMath::get_lod(p_chunk);
    const int64_t half = int64_t(1) << lod;
    auto along = [&](int64_t c, int i) -> int64_t {
        switch (i) {
            case -1:
                return lod == 0 ? c - 2 : c - half - 1;
            case 0:
                return lod == 0 ? c : c - half + 1;
            case 1:
                return lod == 0 ? c : c + 1;
            default:
                return lod == 0 ? c + 2 : c + half + 1;
        }
    };
    return ChunkId(along(p_chunk.x, p_i), along(p_chunk.y, p_j), along(p_chunk.z, p_k));
}

// Calls p_fn(i, j, k) for each of the shell's cells.
template <typename Fn>
void for_shell(Fn &&p_fn) {
    for (int k = -1; k < SIDE - 1; k++) {
        for (int j = -1; j < SIDE - 1; j++) {
            for (int i = -1; i < SIDE - 1; i++) {
                if (!own_cell(i, j, k)) {
                    p_fn(i, j, k);
                }
            }
        }
    }
}

// p_chunk's borders. p_drawn_lod(LOD0 point) is the LOD of the chunk drawn there (the finest), -1 if none; only whether it
// is lod + 1 counts.
template <typename DrawnLod>
uint64_t compute(const ChunkId &p_chunk, DrawnLod &&p_drawn_lod) {
    const int coarse = ChunkMath::get_lod(p_chunk) + 1;
    uint64_t borders = 0;
    for_shell([&](int i, int j, int k) {
        if (p_drawn_lod(probe(p_chunk, i, j, k)) == coarse) {
            borders |= uint64_t(1) << cell(i, j, k);
        }
    });
    return borders;
}

} // namespace ChunkBorders
