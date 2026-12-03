#pragma once

// Compute passes of the direct mesher, the triangulation included:
//
//   1 sdf       per vertex sample
//   2 edges     per axis edge crossing t     (always written -> no clear needed)
//   3 vertices  dense per-cell vertex (chunk-local) + normal, per-chunk quad count (workgroup-reduced
//               atomics)
//   4 reserve   one thread packs chunks into the batch's pages, each chunk starting on a group
//               (texture row) boundary, no chunk straddling a page
//   5 emit      one quad per sign-changing edge, written at base + atomicAdd(cursor) as 4 corners
//               of 8 bytes, plus the group header for the first quad of each group, into the staging
//               image (layout: page_format.hpp); staging rows are then copied into the page textures
//
// The quad topology, corner order and winding: see the emit pass.

inline constexpr const char GLSL_DIRECT_BINDINGS[] = R"glsl(

// Per chunk of the batch, 4 words: quad count, emit cursor, base slot, flags. A flat uint array: WGSL atomics take a
// whole word, not a vector's component (Tint fails on atomicAdd(v.x)).
#define CHUNK_FLAG_OVERFLOW 1u
const uint DIR_QUADS = 0u;
const uint DIR_CURSOR = 1u;
const uint DIR_BASE = 2u;
const uint DIR_FLAGS = 3u;
layout(set = 0, binding = 0, std430) restrict buffer ChunkDirectory {
    uint chunk_dir[];
};

layout(set = 0, binding = 1, std430) restrict readonly buffer InputChunk {
    ChunkInput input_chunk[];
};

layout(set = 0, binding = 2, std430) restrict buffer SDFSample {
    vec4 sdf_sample[];
};

layout(set = 0, binding = 3, std430) restrict buffer EdgeIntersect {
    float edge_intersect[];
};

// Dense per cell: xyz the float bits of the position in the chunk's vertex grid, w = the corner word
// (octahedral normal | palette index << PAGE_NORMAL_BITS) + 1 (0 = no vertex)
layout(set = 0, binding = 4, std430) restrict buffer CellVertex {
    uvec4 cell_vertex[];
};

layout(set = 0, binding = 5, std140) uniform ChunkParamUniform {
    ChunkParam chunk_param;
};

// K pages stacked vertically, one group of quads per row (page_format.hpp).
layout(set = 0, binding = 6, rgba16ui) uniform restrict writeonly uimage2D staging;

/*GLSL_PAGE_FORMAT*/

// A cell_vertex entry as a page corner.
uvec4 encode_cell_vertex(uvec4 v, float pos_scale) {
    uint word = v.w - 1u;
    return encode_corner(uintBitsToFloat(v.xyz), word & ((1u << PAGE_NORMAL_BITS) - 1u), word >> PAGE_NORMAL_BITS, pos_scale);
}

// Debug/status counters + per page fill (instance count), read back asynchronously.
#define STATUS_TOTAL_QUADS 0
#define STATUS_OVERFLOW_CHUNKS 1
#define STATUS_MISSING_NEIGHBOR 2
#define STATUS_NAN_VERTICES 3
#define STATUS_PAGE_FILL 8
layout(set = 0, binding = 7, std430) restrict buffer Status {
    uint status[];
};

// sdf_material (per sample, its chunk palette index), the palette texture and the batch's palette payload
// (GPUDirectMesher::glsl_material_bindings).
/*GLSL_MATERIAL_BINDINGS*/

layout(push_constant, std430) uniform BatchParams {
    uint batch_count;
    uint page_count;
    uint page_capacity;
    uint pad;
} batch;

/*GLSL_PALETTE_BATCH*/

uint get_flat_index_z(uvec3 cell_coordinate) {
    return cell_coordinate.x + (cell_coordinate.y * chunk_param.chunk_size) + (cell_coordinate.z * chunk_param.chunk_size * chunk_param.chunk_size);
}

uint get_edge_index(uint chunk_idx, uint axis, uvec3 local_c) {
    uint cs = chunk_param.chunk_size;
    uint local_idx = local_c.x + (local_c.y * cs) + (local_c.z * cs * cs);
    return (chunk_idx * 3 * cs * cs * cs) + (axis * cs * cs * cs) + local_idx;
}

// A cell vertex's normal on the LOD above (the page's coarse texel, PageFormat::COARSE_TEXEL): the trilinear blend of the
// cascade's coarse normals (CascadeGLSL::glsl_coarse_buffer) at the 8 points of the LOD-above lattice around it, packed
// like a corner's. 0 (none) past COARSE_CELLS cells from every face, or where the cascade wrote none (the top LOD).
uint coarse_corner(uint chunk_base, uvec4 v) {
    vec3 g = uintBitsToFloat(v.xyz);
    int cs = chunk_param.chunk_size;
    float lo = float(chunk_param.skirt_size);
    vec3 inside = min(g - lo, float(cs - 1) - lo - g);
    if (min(inside.x, min(inside.y, inside.z)) > float(COARSE_CELLS)) {
        return 0u;
    }
    // The coarse lattice is the samples whose index has the skirt's parity (the anchor is even: Cascade::chunk_box).
    int par = chunk_param.skirt_size & 1;
    ivec3 k = clamp(ivec3(floor((g + float(par)) * 0.5)), ivec3(par), ivec3((cs - 3 + par) / 2));
    ivec3 p0 = 2 * k - par;
    vec3 h = clamp((g - vec3(p0)) * 0.5, 0.0, 1.0);
    vec3 n[8];
    for (int c = 0; c < 8; c++) {
        ivec3 p = p0 + 2 * ivec3(c & 1, (c >> 1) & 1, c >> 2);
        uint w = coarse_normal[chunk_base + uint(p.x + cs * (p.y + cs * p.z))];
        if (w == 0u) {
            return 0u;
        }
        n[c] = unpackSnorm4x8(w).xyz;
    }
    vec3 y0 = mix(mix(n[0], n[1], h.x), mix(n[2], n[3], h.x), h.y);
    vec3 y1 = mix(mix(n[4], n[5], h.x), mix(n[6], n[7], h.x), h.y);
    return max(pack_normal_oct(mix(y0, y1, h.z)), 1u);
}

)glsl";

// Writes 0.0 for edges without a crossing: every entry the later passes read is rewritten each
// batch, so the buffer needs no clear.
inline constexpr const char GLSL_DIRECT_PASS_EDGES[] = R"glsl(

uint axis = gl_GlobalInvocationID.y / chunk_param.chunk_size;

if (cell_chunk_coordinate[axis] < chunk_param.chunk_size - 1) {
    uvec3 global_cell = uvec3(gl_GlobalInvocationID.x, gl_GlobalInvocationID.y % chunk_param.chunk_size, gl_GlobalInvocationID.z);

    uvec3 offset = uvec3(0);
    offset[axis] = 1;

    vec4 center_sdf = sdf_sample[get_flat_index_z(global_cell)];
    vec4 offset_sdf = sdf_sample[get_flat_index_z(global_cell + offset)];

    // Solid is !(w > 0) in every pass. A crossing is t > 0 downstream, so a sample of exactly 0.0
    // must not give t = 0 (lost quad = hole); the signs differ, so the denominator is never 0.
    float t = 0.0;
    if ((center_sdf.w > 0.0) != (offset_sdf.w > 0.0)) {
        t = max(center_sdf.w / (center_sdf.w - offset_sdf.w), 1e-6);
    }
    uint chunk_idx = gl_GlobalInvocationID.z / chunk_param.chunk_size;
    edge_intersect[get_edge_index(chunk_idx, axis, uvec3(cell_chunk_coordinate))] = t;
}

)glsl";

// Vertex placement (mass point of edge crossings, normal from the SDF gradient at the vertex),
// stored densely per cell in chunk-local vertex coordinates; quantised only when written to the
// page (1/256 cell).
inline constexpr const char GLSL_DIRECT_PASS_VERTICES[] = R"glsl(

uint chunk_idx = gl_GlobalInvocationID.z / chunk_param.chunk_size;
uint flat_idx = get_flat_index_z(gl_GlobalInvocationID);
uint quads_here = 0u;
uvec4 out_vertex = uvec4(0u);

if (gl_LocalInvocationIndex == 0u) {
    wg_quad_count = 0u;
}
barrier();

if (all(lessThan(cell_chunk_coordinate, ivec3(chunk_param.chunk_size - 1)))) {

#define offset(x, y, z) (uvec3(cell_chunk_coordinate) + uvec3(x, y, z))
    float e0_t = edge_intersect[get_edge_index(chunk_idx, 0, offset(0,0,0))];
    float e2_t = edge_intersect[get_edge_index(chunk_idx, 0, offset(0,1,0))];
    float e4_t = edge_intersect[get_edge_index(chunk_idx, 0, offset(0,0,1))];
    float e6_t = edge_intersect[get_edge_index(chunk_idx, 0, offset(0,1,1))];
    float e3_t = edge_intersect[get_edge_index(chunk_idx, 1, offset(0,0,0))];
    float e1_t = edge_intersect[get_edge_index(chunk_idx, 1, offset(1,0,0))];
    float e7_t = edge_intersect[get_edge_index(chunk_idx, 1, offset(0,0,1))];
    float e5_t = edge_intersect[get_edge_index(chunk_idx, 1, offset(1,0,1))];
    float e8_t = edge_intersect[get_edge_index(chunk_idx, 2, offset(0,0,0))];
    float e9_t = edge_intersect[get_edge_index(chunk_idx, 2, offset(1,0,0))];
    float e11_t = edge_intersect[get_edge_index(chunk_idx, 2, offset(0,1,0))];
    float e10_t = edge_intersect[get_edge_index(chunk_idx, 2, offset(1,1,0))];
#undef offset

    vec3 local_vertex = vec3(0.0);
    int active_edge_count = 0;
    if (e0_t > 0.0) { local_vertex += vec3(e0_t, 0.0, 0.0); active_edge_count++; }
    if (e2_t > 0.0) { local_vertex += vec3(e2_t, 1.0, 0.0); active_edge_count++; }
    if (e4_t > 0.0) { local_vertex += vec3(e4_t, 0.0, 1.0); active_edge_count++; }
    if (e6_t > 0.0) { local_vertex += vec3(e6_t, 1.0, 1.0); active_edge_count++; }
    if (e3_t > 0.0) { local_vertex += vec3(0.0, e3_t, 0.0); active_edge_count++; }
    if (e1_t > 0.0) { local_vertex += vec3(1.0, e1_t, 0.0); active_edge_count++; }
    if (e7_t > 0.0) { local_vertex += vec3(0.0, e7_t, 1.0); active_edge_count++; }
    if (e5_t > 0.0) { local_vertex += vec3(1.0, e5_t, 1.0); active_edge_count++; }
    if (e8_t > 0.0) { local_vertex += vec3(0.0, 0.0, e8_t); active_edge_count++; }
    if (e9_t > 0.0) { local_vertex += vec3(1.0, 0.0, e9_t); active_edge_count++; }
    if (e11_t > 0.0) { local_vertex += vec3(0.0, 1.0, e11_t); active_edge_count++; }
    if (e10_t > 0.0) { local_vertex += vec3(1.0, 1.0, e10_t); active_edge_count++; }

    if (active_edge_count > 0) {
        local_vertex /= float(active_edge_count);
        vec3 chunk_vertex = local_vertex + vec3(cell_chunk_coordinate);
        vec3 surface_normal = vertex_normal(cascade_vertex_gradient(gl_GlobalInvocationID, local_vertex));
        // NaN or infinity: every exponent bit set (not isnan / isinf: WGSL has no NaN, Tint refuses them).
        uvec3 vertex_exponent = floatBitsToUint(chunk_vertex) & 0x7F800000u;
        uvec3 normal_exponent = floatBitsToUint(surface_normal) & 0x7F800000u;
        if (any(equal(vertex_exponent, uvec3(0x7F800000u))) || any(equal(normal_exponent, uvec3(0x7F800000u)))) {
            atomicAdd(status[STATUS_NAN_VERTICES], 1u);
        } else {
            // A chunk on the ground block (the base palette alone, or no room in the pool) takes the base's entries: none
            // but ground without a climate (no reads, and its samples' sdf_material isn't written: the cascade then only
            // writes chunks with a list), and a record's index past them is ground.
            bool on_base = palette_batch[chunk_idx] == PALETTE_GROUND_BLOCK;
            uint palette = on_base && !GROUND_MATERIALS ? 0u : cascade_vertex_material(gl_GlobalInvocationID);
            palette = on_base && palette >= PALETTE_BASE_ENTRIES ? 0u : palette;
            uint word = pack_normal_oct(surface_normal) | (palette << PAGE_NORMAL_BITS);
            out_vertex = uvec4(floatBitsToUint(chunk_vertex), word + 1u);
        }

        // Count exactly the quads the emit pass will produce (same rules as the CPU triangulation).
        ivec3 c = cell_chunk_coordinate;
        if (e0_t > 0.0 && c.y > 0 && c.z > 0) quads_here++;
        if (e3_t > 0.0 && c.x > 0 && c.z > 0) quads_here++;
        if (e8_t > 0.0 && c.x > 0 && c.y > 0) quads_here++;
    }
}

cell_vertex[flat_idx] = out_vertex;

if (quads_here > 0u) {
    atomicAdd(wg_quad_count, quads_here);
}
barrier();
// One global atomic per workgroup (all 8x8x8 invocations of a workgroup belong to the same chunk).
if (gl_LocalInvocationIndex == 0u && wg_quad_count > 0u) {
    atomicAdd(chunk_dir[4u * chunk_idx + DIR_QUADS], wg_quad_count);
}

)glsl";

inline constexpr const char GLSL_DIRECT_PASS_RESERVE[] = R"glsl(

if (gl_GlobalInvocationID == uvec3(0)) {
    uint page = 0u;
    uint fill = 0u;
    uint total = 0u;
    for (uint i = 0u; i < batch.batch_count; i++) {
        uint count = chunk_dir[4u * i + DIR_QUADS];
        chunk_dir[4u * i + DIR_CURSOR] = 0u;
        if (count == 0u) {
            chunk_dir[4u * i + DIR_BASE] = 0u;
            chunk_dir[4u * i + DIR_FLAGS] = 0u;
            continue;
        }
        // Chunks start on a group: each one is whole texture rows, so it can be moved or zeroed
        // with one copy. The tail of its last group stays zero (degenerate).
        uint padded = (count + QUAD_GROUP - 1u) / QUAD_GROUP * QUAD_GROUP;
        if (fill + padded > batch.page_capacity) { // never straddle pages: start the next one
            page++;
            fill = 0u;
        }
        if (count > batch.page_capacity || page >= batch.page_count) {
            chunk_dir[4u * i + DIR_BASE] = 0u;
            chunk_dir[4u * i + DIR_FLAGS] = CHUNK_FLAG_OVERFLOW;
            status[STATUS_OVERFLOW_CHUNKS] += 1u;
            continue;
        }
        chunk_dir[4u * i + DIR_BASE] = page * batch.page_capacity + fill;
        chunk_dir[4u * i + DIR_FLAGS] = 0u;
        fill += padded;
        total += count;
        status[STATUS_PAGE_FILL + page] = fill / QUAD_GROUP;
    }
    status[STATUS_TOTAL_QUADS] = total;
}

)glsl";

// Corner order of a quad (a, b, c, d), the page shader's triangles A,B,D / A,D,C: a = this cell's
// vertex, d = the diagonal neighbour's, b and c the two others (per axis below); a solid origin
// (positive winding) keeps them, a negative one swaps b and c.
inline constexpr const char GLSL_DIRECT_PASS_EMIT[] = R"glsl(

uint chunk_idx = gl_GlobalInvocationID.z / chunk_param.chunk_size;
uint flat_idx = get_flat_index_z(gl_GlobalInvocationID);
// The batch's new palettes, a texel per thread (the headers below name their blocks; the page shader reads them
// after this pass).
write_palette_texel(flat_idx);
uvec4 dir = uvec4(chunk_dir[4u * chunk_idx], chunk_dir[4u * chunk_idx + 1u], chunk_dir[4u * chunk_idx + 2u], chunk_dir[4u * chunk_idx + 3u]);
uvec4 v0 = cell_vertex[flat_idx];

if (v0.w > 0u && (dir.w & CHUNK_FLAG_OVERFLOW) == 0u && all(lessThan(cell_chunk_coordinate, ivec3(chunk_param.chunk_size - 1)))) {
    ivec3 c = cell_chunk_coordinate;
    bool origin_solid = !(sdf_sample[flat_idx].w > 0.0); // same side rule as the edge pass
    uint sx = 1u;
    uint sy = uint(chunk_param.chunk_size);
    uint sz = uint(chunk_param.chunk_size * chunk_param.chunk_size);

    for (uint axis = 0u; axis < 3u; axis++) {
        float t = edge_intersect[get_edge_index(chunk_idx, axis, uvec3(c))];
        if (!(t > 0.0)) continue;
        // The two other axes, and the neighbour cells sharing this edge.
        uint s1; uint s2; bool ok; bool a_first;
        if (axis == 0u) { ok = c.y > 0 && c.z > 0; s1 = sy; s2 = sz; a_first = false; } // (p0, p2, p1, p3)
        else if (axis == 1u) { ok = c.x > 0 && c.z > 0; s1 = sx; s2 = sz; a_first = true; } // (p0, p1, p2, p3)
        else { ok = c.x > 0 && c.y > 0; s1 = sx; s2 = sy; a_first = false; } // (p0, p2, p1, p3)
        if (!ok) continue;

        uvec4 v1 = cell_vertex[flat_idx - s1];
        uvec4 v2 = cell_vertex[flat_idx - s2];
        uvec4 v3 = cell_vertex[flat_idx - s1 - s2];
        if (!(v1.w > 0u && v2.w > 0u && v3.w > 0u)) {
            atomicAdd(status[STATUS_MISSING_NEIGHBOR], 1u);
            continue;
        }
        // The quad's corners (a, b, c, d)
        uvec4 qa = v0;
        uvec4 qb = a_first ? v1 : v2;
        uvec4 qc = a_first ? v2 : v1;
        uvec4 qd = v3;
        if (!origin_solid) { // negative winding: swap b and c
            uvec4 tmp = qb; qb = qc; qc = tmp;
        }
        uint slot = dir.z + atomicAdd(chunk_dir[4u * chunk_idx + DIR_CURSOR], 1u);
        // The chunk starts on a group (reserve pass), so its slots cover each of its groups' first
        // slot exactly once.
        if (slot % QUAD_GROUP == 0u) {
            store_group_header(slot / QUAD_GROUP, chunk_id, palette_batch[chunk_idx]);
        }
        float pos_scale = page_pos_scale(chunk_param.chunk_size);
        store_corner(slot, 0u, encode_cell_vertex(qa, pos_scale));
        store_corner(slot, 1u, encode_cell_vertex(qb, pos_scale));
        store_corner(slot, 2u, encode_cell_vertex(qc, pos_scale));
        store_corner(slot, 3u, encode_cell_vertex(qd, pos_scale));
        if (COARSE_CELLS > 0) {
            uint base = chunk_idx * uint(chunk_param.chunk_size * chunk_param.chunk_size * chunk_param.chunk_size);
            store_coarse(slot, uvec4(coarse_corner(base, qa), coarse_corner(base, qb), coarse_corner(base, qc), coarse_corner(base, qd)));
        }
    }
}

)glsl";
