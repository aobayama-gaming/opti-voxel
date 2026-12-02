#include "test_common.hpp"

#include "chunk_borders.hpp"
#include "lod_structures.hpp"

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

uint16_t borders(const LODHashSet &p_drawn, const ChunkId &p_chunk) {
    return ChunkBorders::compute(p_chunk, [&](const ChunkId &p) { return drawn_lod(p_drawn, p); });
}

// The LOD-p_lod chunk at grid cell (x, y, z) of that LOD.
ChunkId cell(int p_lod, int64_t p_x, int64_t p_y, int64_t p_z) {
    const int64_t span = int64_t(2) << p_lod;
    const int64_t half = int64_t(1) << p_lod;
    return ChunkId(p_x * span + half, p_y * span + half, p_z * span + half);
}

uint32_t code(uint16_t p_borders, int p_axis, int p_side) {
    return ChunkBorders::code(p_borders, ChunkBorders::face(p_axis, p_side));
}

} // namespace

TEST_CASE("Chunk borders: each probe lies just past its face, one per quadrant, in the 4 finer neighbours") {
    for (int lod = 1; lod <= 3; lod++) {
        const ChunkId c = cell(lod, 2, -3, 5);
        for (int axis = 0; axis < 3; axis++) {
            for (int side = -1; side <= 1; side += 2) {
                ChunkId probes[ChunkBorders::PROBES];
                ChunkBorders::face_probes(c, axis, side, probes);
                const ChunkId neighbour = c + [&] {
                    ChunkId d(0, 0, 0);
                    d[axis] = side * (int64_t(2) << lod);
                    return d;
                }();
                LODHashSet finer;
                for (uint32_t q = 0; q < ChunkBorders::PROBES; q++) {
                    CHECK(ChunkBorders::chunk_at_lod(probes[q], lod) == neighbour); // in the neighbour
                    CHECK(ChunkBorders::chunk_at_lod(probes[q], 0) == probes[q]); // a LOD0 chunk
                    const ChunkId f = ChunkBorders::chunk_at_lod(probes[q], lod - 1);
                    // On the face: the finer chunk touches the shared plane.
                    CHECK(std::abs(f[axis] - c[axis]) == (int64_t(1) << lod) + (int64_t(1) << (lod - 1)));
                    finer.insert(f);
                }
                CHECK(finer.size() == ChunkBorders::PROBES);
            }
        }
    }
}

TEST_CASE("Chunk borders: same LOD, coarser, finer, nothing, a 2-LOD jump and a face half split") {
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
    // +z: the neighbour's 4 face children, half of them split further (the probes disagree)
    const ChunkId pz = cell(L, 0, 0, 1);
    for (int i = 0; i < 8; i++) {
        const ChunkId child = pz + ChunkId((i & 1) ? 2 : -2, (i & 2) ? 2 : -2, (i & 4) ? 2 : -2);
        if ((i & 1) && !(i & 4)) {
            for (int j = 0; j < 8; j++) {
                drawn.insert(child + ChunkId((j & 1) ? 1 : -1, (j & 2) ? 1 : -1, (j & 4) ? 1 : -1));
            }
        } else {
            drawn.insert(child);
        }
    }
    const uint16_t b = borders(drawn, c);
    CHECK(code(b, 0, -1) == ChunkBorders::SAME);
    CHECK(code(b, 0, 1) == ChunkBorders::FINER);
    CHECK(code(b, 1, -1) == ChunkBorders::COARSER);
    CHECK(code(b, 1, 1) == ChunkBorders::NONE);
    CHECK(code(b, 2, -1) == ChunkBorders::NONE);
    CHECK(code(b, 2, 1) == ChunkBorders::NONE);

    // And from the other side: a finer chunk facing c sees it coarser, the same-LOD neighbour sees it the same.
    const ChunkId fine = px + ChunkId(-2, -2, -2);
    CHECK(code(borders(drawn, fine), 0, -1) == ChunkBorders::COARSER);
    CHECK(code(borders(drawn, cell(L, -1, 0, 0)), 0, 1) == ChunkBorders::SAME);
}

TEST_CASE("Chunk borders: at LOD 0 the four probes are the one neighbour") {
    const ChunkId c = cell(0, 4, 1, -2);
    LODHashSet drawn;
    drawn.insert(c);
    drawn.insert(cell(0, 5, 1, -2));
    drawn.insert(cell(1, 1, 0, -1)); // the LOD 1 chunk holding the -x neighbour (cell (3, 1, -2) at LOD 0), not c
    const uint16_t b = borders(drawn, c);
    CHECK(code(b, 0, 1) == ChunkBorders::SAME);
    CHECK(code(b, 0, -1) == ChunkBorders::COARSER);
}
