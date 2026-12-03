#pragma once

#include "cascade.hpp"
#include "cascade_source.hpp"
#include "chunk_math.hpp"
#include "ov/bytes.hpp"
#include "ov/str.hpp"

// The Hermite cascade on the GPU (shared by GPUDirectMesher and CascadeSpike), bit for bit what
// Terrain::run computes on the CPU.
//
// One compute dispatch per level, every chunk of the batch in the same dispatch: level m = L + j of each
// chunk (its LOD L), j = J ... 0 with J = T - (the batch's smallest LOD). A chunk whose level m is above
// the spec's top T has nothing there (all zero: H(0) = +0 and 0 + o = o, so starting a chunk at T instead
// of the batch's highest level changes no bit) and returns. The level-m box of a chunk comes from its
// anchor in closed form, lo_m = floor(lo_L / 2^j), hi_m = ceil(hi_L / 2^j) (Cascade::level_box), on (lo, hi)
// words (GLSL_FRAME_INT64); a box has at most Cascade::level_bound(32, j) points per axis (17, 10, 6, ...).
//
// A child point is computed from its 2x2x2 parent corners, replaying the CPU's three axis passes on the
// same inputs in the same order: the x pass at the (up to) 4 (y, z) parent positions, the y pass at the
// 2 z positions, the z pass once (copy at even indices, midpoint at odd ones). Same ops on the same values,
// so the same bits as the CPU's box-wide passes, with no intermediate box stored. Then every channel is flushed below
// 2^-64 and the level's program runs (Terrain::run, op for op).
//
// Ping-pong scratch: odd j in buffer A (17^3 points per chunk), even j >= 2 in buffer B (10^3), 1 vec4 per
// point. j = 0 (Λ_L) stores no channel: it converts straight to the mesher's
// sdf_sample (SDF cascade_terrain_sdf -> metres -> skirt), the same 16 B per sample as the sdf pass it
// replaces. The level's own work is the program's (Terrain::level_run, level_glsl.hpp): its notes' bands reach the GPU
// as a table (Terrain::band_table, binding 5). Debug variant (CascadeSpike): the last level also stores its channels; the meshers' variant
// doesn't, so the channels the sample doesn't use are dead code there.
//
// Items: the meshers' are chunks (32 points per axis, box from the chunk's anchor minus the skirt). Point items
// (create_points: the discoverer's corners, the site walk's readings) are any points of Λ_L at any LODs in one batch
// (GPUFrame::encode_point_item: the point and its LOD, point_frame), with the point instance's ChunkParam (point_param:
// skirt 0), so an item's box is that one point and every level above it at most 2 points per axis (level_bound(1, j));
// the items are flattened over the workgroups' x (no 65,535 limit on y), and Λ_L writes the bare cascade's unit register
// (cascade_terrain_unit, 16 B per point). The meshers' shader text is the same as before point items.
namespace CascadeGLSL {

static constexpr uint32_t BAND_BYTES = 64;
static constexpr uint32_t PUSH_BYTES = 32;
static constexpr uint32_t LOCAL_SIZE = 64;
// The debug variant's vec4s per sample in debug_channels (level_shader's p_debug): the output channel (Cascade::Channel
// order), then the pick in x.
static constexpr uint32_t DEBUG_VEC4S = 2;
// The fold variant's workgroup: a cube of FOLD_CUBE^3 samples of level 0 (given a chunk size that is a multiple of it,
// else the fold runs per sample), the box arch_fold tests the chunk's list against once per workgroup.
static constexpr uint32_t FOLD_CUBE = 4;
static_assert(FOLD_CUBE * FOLD_CUBE * FOLD_CUBE == LOCAL_SIZE, "CascadeGLSL: a fold workgroup is one cube of samples.");
// The instance table's buffers in the level shader (after the cascade's own bindings 0-6).
static constexpr int TABLE_RECORD_BINDING = 7;
static constexpr int TABLE_LIST_BINDING = 8;
// The per-sample material (chunk palette index) the meshers give create(): uint per sample, next to sdf_sample.
static constexpr int MATERIAL_BINDING = 9;
// The numbers of the generated climate code (Cascade::ShaderParams: a uniform block), after the base regions' (10, 11).
static constexpr int PARAM_BINDING = 12;
// The biome pruning's per-item mask (Terrain::guard_biomes, Terrain::uses_biome_mask): uint per item of a batch.
static constexpr int BIOME_MASK_BINDING = 13;
// The meshers' coarse normals (glsl_coarse_buffer), uint per sample, indexed like sdf_sample.
static constexpr int COARSE_BINDING = 14;
// Its largest size, the size of every generic program's block (its records: level_glsl.hpp). Half the 64 KB of WebGPU's
// default maxUniformBufferBindingSize and of desktop Vulkan drivers' maxUniformBufferRange (Vulkan guarantees 16 KB only:
// mobile isn't a target); the 16 KB it was held the example table's generic records (17.7 KB) short.
static constexpr size_t MAX_PARAM_BYTES = 32768;

// Scratch points per chunk of buffer A (odd levels) and B (even levels >= 2), and vec4s per point (one per channel of
// the level that carries the most: Terrain::GpuLayout::channels).
uint32_t scratch_points_a(int p_item_size);
uint32_t scratch_points_b(int p_item_size);
uint32_t vec4s_per_point(const CascadeSource *p_sdf);
// The scratch buffers A and B of p_sdf's passes for p_items items of p_item_size points per axis (1: point items): what
// CascadePasses allocates, and what sizes a batch of point items.
void scratch_bytes(const CascadeSource *p_sdf, int p_item_size, uint64_t p_items, uint64_t &r_a, uint64_t &r_b);

// Whether p_sdf's samples carry a ground material (its base palette is longer than {GROUND}: the climate's biomes).
bool ground_materials(const CascadeSource *p_sdf);

// The level pass compute shader (one source for every level) for p_sdf's program (Terrain::level_glsl); p_debug: the
// variant whose level 0 also stores its channels (the output, the pick) in debug_channels; p_points: point items; p_fold:
// level 0 folds the chunks' instance lists (cascade_sample_sdf), its workgroups cubes of FOLD_CUBE^3 samples (level 0
// only; p_cubes false, for a chunk size that is not a multiple of FOLD_CUBE: per sample, the chunk's own workgroups).
// Without, it is the bare cascade_terrain_sdf: the same bits as the fold over empty lists, for the batches that have
// none. p_material: level 0 also writes each sample's material (the fold's winner's palette index, 0 = ground) to
// sdf_material at MATERIAL_BINDING; with ground materials (ground_materials), for every chunk, a ground sample's being
// cascade_ground_material's (its biome's). r_params: the values the text reads at PARAM_BINDING (Cascade::ShaderParams).
// Empty (an ERR) if the program doesn't fit the text (a generic program past its caps). p_upto (>= 0): the text runs
// levels m <= p_upto alone (Terrain::level_glsl; CascadePasses' fine variant); -1: every level. p_coarse_cells (>= 0, chunk
// items): level 1 also writes the LOD-above normal of its points within p_coarse_cells + 2 cells of a face to coarse_normal
// at COARSE_BINDING (glsl_coarse_buffer), and level 0 clears it where no level 1 runs (the top LOD); -1: no buffer.
ov::str level_shader(const CascadeSource *p_sdf, bool p_debug, bool p_points = false, bool p_fold = false, bool p_material = false, bool p_cubes = true,
        Cascade::ShaderParams *r_params = nullptr, int p_upto = -1, int p_coarse_cells = -1);

// The point items' ChunkParam: p_param with skirt 0 (with the items' extent 0, an item's box is its point alone).
ChunkParam point_param(const ChunkParam &p_param);

// The sdf_material declaration (uint per sample, indexed like sdf_sample) at p_binding, with p_access (readonly,
// writeonly): the cascade writes it, the meshers' vertex passes read it.
ov::str glsl_material_buffer(int p_binding, const char *p_access);

// The coarse normals for the LOD blend (World::Settings::lod_blend_cells): coarse_normal, uint per sample
// (indexed like sdf_sample), at the LOD-above lattice points near the chunk faces the chunk's own LOD-above run
// (last_code(L + 1), the bits a LOD L + 1 chunk samples there) as packSnorm4x8(normal, 1): 0 is none. And COARSE_CELLS.
ov::str glsl_coarse_buffer(int p_binding, const char *p_access, int p_cells);

// Whether a level shader variant declares and binds the instance table: the fold's, and every variant with the coarse
// normals (their level 1 folds per sample). level_shader's text and CascadePasses' bindings both ask it.
bool binds_table(bool p_fold, bool p_coarse);

// Fills /*GLSL_VERTEX_GRADIENT*/ and /*GLSL_ALGORITHM_PASS*/ of the mesher shader: the vertex
// passes take their normal from cascade_vertex_gradient, since the cascade has no off-lattice evaluation, and
// their material from cascade_vertex_material (the mesher declares sdf_material).
ov::str fill_mesher_pass(const ov::str &p_shader, const ov::str &p_pass);

} // namespace CascadeGLSL
