#include "test_common.hpp"

#include "chunk_borders.hpp"
#include "lod_structures.hpp"

#include <set>
#include <tuple>

namespace {

// The LOD of the finest chunk of p_drawn holding the LOD0 point, -1 if none.
int drawn_lod(const LODHashSet &p_drawn, const ChunkId &p_point) {
    for (int lod = 0; lod < 20; lod++) {
        if (p_drawn.has(ChunkBorders::chunk_at_lod(p_point, lod))) {
            return lod;
        }
    }
    return -1;
}

uint64_t borders(const LODHashSet &p_drawn, const ChunkId &p_chunk) {
    return ChunkBorders::compute(p_chunk, [&](const ChunkId &p) { return drawn_lod(p_drawn, p); });
}

// The LOD-p_lod chunk at grid cell (x, y, z) of that LOD.
ChunkId cell(int p_lod, int64_t p_x, int64_t p_y, int64_t p_z) {
    const int64_t span = int64_t(2) << p_lod;
    const int64_t half = int64_t(1) << p_lod;
    return ChunkId(p_x * span + half, p_y * span + half, p_z * span + half);
}

uint64_t bit(int p_i, int p_j, int p_k) {
    return uint64_t(1) << ChunkBorders::cell(p_i, p_j, p_k);
}

// The 4 cells of face (p_axis, p_side): index -1 or 2 on the axis, 0 or 1 on the others.
uint64_t face(int p_axis, int p_side) {
    uint64_t m = 0;
    for (int a = 0; a <= 1; a++) {
        for (int b = 0; b <= 1; b++) {
            int c[3];
            c[p_axis] = p_side < 0 ? -1 : 2;
            c[(p_axis + 1) % 3] = a;
            c[(p_axis + 2) % 3] = b;
            m |= bit(c[0], c[1], c[2]);
        }
    }
    return m;
}

// A cell index's neighbour along an axis: -1, the chunk (0) or +1.
int64_t side_of(int p_i) {
    return p_i < 0 ? -1 : (p_i > 1 ? 1 : 0);
}

} // namespace

TEST_CASE("Chunk borders: each shell probe is a LOD0 chunk in its neighbour and its own half-chunk cell") {
    for (int lod = 1; lod <= 3; lod++) {
        const ChunkId c = cell(lod, 2, -3, 5);
        const int64_t span = int64_t(2) << lod;
        std::set<std::tuple<int64_t, int64_t, int64_t>> halves;
        int shell = 0;
        ChunkBorders::for_shell([&](int i, int j, int k) {
            shell++;
            const ChunkId p = ChunkBorders::probe(c, i, j, k);
            CHECK(ChunkBorders::chunk_at_lod(p, 0) == p); // a LOD0 chunk
            CHECK(ChunkBorders::chunk_at_lod(p, lod) == c + ChunkId(side_of(i) * span, side_of(j) * span, side_of(k) * span));
            const ChunkId h = ChunkBorders::chunk_at_lod(p, lod - 1);
            halves.insert({ h.x, h.y, h.z });
        });
        CHECK(shell == int(ChunkBorders::CELLS) - 8);
        CHECK(halves.size() == size_t(shell)); // one finer chunk per cell
    }
}

TEST_CASE("Chunk borders: faces with the same LOD, finer, coarser, nothing and two LODs coarser") {
    const int L = 2;
    const ChunkId c = cell(L, 0, 0, 0);
    LODHashSet drawn;
    drawn.insert(c);
    drawn.insert(cell(L, -1, 0, 0)); // -x: same
    // +x: the neighbour split into its 8 children (finer)
    const ChunkId px = cell(L, 1, 0, 0);
    for (int i = 0; i < 8; i++) {
        drawn.insert(px + ChunkId((i & 1) ? 2 : -2, (i & 2) ? 2 : -2, (i & 4) ? 2 : -2));
    }
    drawn.insert(cell(L + 1, 0, -1, 0)); // -y: the coarser chunk holding the neighbour
    // +y: nothing; -z: two LODs coarser
    drawn.insert(cell(L + 2, 0, 0, -1));
    const uint64_t b = borders(drawn, c);
    CHECK((b & face(0, -1)) == 0);
    CHECK((b & face(0, 1)) == 0);
    CHECK((b & face(1, -1)) == face(1, -1));
    CHECK((b & face(1, 1)) == 0);
    CHECK((b & face(2, -1)) == 0);
    CHECK((b & face(2, 1)) == 0);
    // The -y coarser chunk spans x 0..2 chunks and z 0..2 chunks: it also holds the +x and +z edges below c.
    CHECK((b & bit(2, -1, 0)) != 0);
    CHECK((b & bit(0, -1, 2)) != 0);
    CHECK((b & bit(-1, -1, 0)) == 0);

    // And from the other side: a finer chunk facing c sees it coarser, the same-LOD neighbour sees it the same.
    const ChunkId fine = px + ChunkId(-2, -2, -2);
    CHECK((borders(drawn, fine) & face(0, -1)) == face(0, -1));
    CHECK((borders(drawn, cell(L, -1, 0, 0)) & face(0, 1)) == 0);
}

TEST_CASE("Chunk borders: a coarser chunk across a corner only, and a face half coarser") {
    const int L = 2;
    const ChunkId c = cell(L, 0, 0, 0);
    LODHashSet corner;
    corner.insert(c);
    corner.insert(cell(L + 1, -1, -1, -1)); // diagonal: touches c at its (-, -, -) corner
    CHECK(borders(corner, c) == bit(-1, -1, -1));

    // Across +x, the coarser chunk with the neighbour's low-y half drawn finer: only the high-y quarters blend.
    LODHashSet half;
    half.insert(c);
    const ChunkId n = cell(L, 1, 0, 0);
    half.insert(ChunkBorders::chunk_at_lod(n, L + 1));
    const int64_t q = int64_t(1) << (L - 1);
    half.insert(n + ChunkId(-q, -q, -q));
    half.insert(n + ChunkId(-q, -q, q));
    const uint64_t b = borders(half, c);
    CHECK((b & face(0, 1)) == (bit(2, 1, 0) | bit(2, 1, 1)));
}

TEST_CASE("Chunk borders: at LOD 0 a neighbour is one cell per side") {
    const ChunkId c = cell(0, 4, 1, -2);
    LODHashSet drawn;
    drawn.insert(c);
    drawn.insert(cell(0, 5, 1, -2));
    drawn.insert(cell(1, 1, 0, -1)); // the LOD 1 chunk holding the -x neighbour (cell (3, 1, -2) at LOD 0), not c
    const uint64_t b = borders(drawn, c);
    CHECK((b & face(0, 1)) == 0);
    CHECK((b & face(0, -1)) == face(0, -1));
}
