#include "cascade_passes.hpp"

#include "gpu_frame.hpp"
#include "gpu_shader.hpp"
#include "level_glsl.hpp"

#include "ov/bytes.hpp"
#include "ov/math.hpp"
#include "ov/on_error.hpp"

using namespace Cascade;
using namespace CascadeGLSL;
using ov::gpu::Binding;
using ov::gpu::BufferKind;

static_assert(BaseRegions::REGION_BINDING > CascadeGLSL::MATERIAL_BINDING && BaseRegions::REGION_BINDING > CascadeGLSL::TABLE_LIST_BINDING,
        "CascadePasses: the base regions' bindings follow the level shader's own.");
static_assert(CascadeGLSL::PARAM_BINDING > BaseRegions::INDEX_BINDING, "CascadePasses: the shader params follow the base regions.");
using CascadeGLSL::MAX_PARAM_BYTES;

bool CascadePasses::create(ov::gpu::Device *p_device, const SDFBase *p_sdf, const ChunkParam &p_param, uint32_t p_max_chunks, Buffer p_input,
        Buffer p_param_ubo, Buffer p_sdf_sample, Buffer p_debug, const CascadePasses *p_share_scratch, Buffer p_table_records, Buffer p_table_list,
        Buffer p_sdf_material, uint32_t p_batch_items, Buffer p_coarse, int p_coarse_cells) {
    item_param = p_param;
    return _create(p_device, p_sdf, p_param.chunk_size, p_max_chunks, p_input, p_param_ubo, p_sdf_sample, p_debug, p_share_scratch, p_table_records,
            p_table_list, p_sdf_material, p_batch_items, p_coarse, p_coarse_cells);
}

bool CascadePasses::create_points(ov::gpu::Device *p_device, const SDFBase *p_sdf, const ChunkParam &p_point_param, uint32_t p_max_points,
        Buffer p_input, Buffer p_param_ubo, Buffer p_values) {
    OV_ERR_FAIL_COND_V_MSG(p_point_param.skirt_size != 0, false, "CascadePasses: point items need CascadeGLSL::point_param (skirt 0).");
    item_param = p_point_param;
    return _create(p_device, p_sdf, 1, p_max_points, p_input, p_param_ubo, p_values, Buffer(), nullptr, Buffer(), Buffer(), Buffer(), 0);
}

bool CascadePasses::_create(ov::gpu::Device *p_device, const SDFBase *p_sdf, int p_item_size, uint32_t p_max_items, Buffer p_input,
        Buffer p_param_ubo, Buffer p_output, Buffer p_debug, const CascadePasses *p_share_scratch, Buffer p_table_records, Buffer p_table_list,
        Buffer p_material, uint32_t p_batch_items, Buffer p_coarse, int p_coarse_cells) {
    device = p_device;
    input = p_input;
    item_size = p_item_size;
    max_chunks = p_max_items;
    const bool points = item_size == 1;
    const Terrain::LevelProgram &prog = *p_sdf->get_program();
    top = prog.top;
    fine_cut = prog.generic ? -1 : prog.fine_cut(); // the generic text stays one (the mixer's: an edit compiles nothing)

    // Variant 2 * fine + fold (VARIANTS).
    const bool table = p_table_records.is_valid() && p_table_list.is_valid();
    OV_ERR_FAIL_COND_V_MSG((table || p_material.is_valid()) && points, false, "CascadePasses: point items don't fold or carry a material.");
    // The fold variant's workgroups are cubes of level-0 samples, given whole cubes; else it folds per sample.
    const bool cubes = item_size % int(CascadeGLSL::FOLD_CUBE) == 0;
    for (int v = 0; v < VARIANTS; v++) {
        const bool fold = (v & 1) != 0, fine = v >= 2;
        if ((fold && !table) || (fine && fine_cut < 0)) {
            continue;
        }
        Cascade::ShaderParams values;
        const ov::str code = CascadeGLSL::level_shader(p_sdf, p_debug.is_valid(), points, fold, p_material.is_valid(), cubes, &values, fine ? fine_cut : -1,
                p_coarse.is_valid() ? p_coarse_cells : -1);
        const ov::str name =
                ov::str(points ? "cascade_points" : (p_debug.is_valid() ? "cascade_levels_debug" : "cascade_levels")) + (fold ? "_fold" : "") + (fine ? "_fine" : "");
        pipeline[v] = code.empty() ? ov::gpu::Pipeline() : ov::gpu::compile(*device, name, code);
        // The bare text and the fold (the instances' only GPU path) must compile: no fold falls back to the bare cascade.
        // A fine text that fails leaves its coarse one serving the same bits (record_level).
        OV_ERR_FAIL_COND_V_MSG(!pipeline[v].is_valid() && !fine, false, "CascadePasses: the " + name + " text failed to compile.");
        values.values.resize(size_t(values.vec4s()) * 4);
        OV_ERR_FAIL_COND_V_MSG(values.values.size() * sizeof(float) > MAX_PARAM_BYTES, false, "CascadePasses: more shader params than a uniform block holds.");
        params[v] = device->create_buffer(BufferKind::UNIFORM, values.values.size() * sizeof(float), values.values.data());
    }

    uint64_t bytes_a = 0, bytes_b = 0;
    CascadeGLSL::scratch_bytes(p_sdf, item_size, max_chunks, bytes_a, bytes_b);
    if (p_share_scratch != nullptr) {
        OV_ERR_FAIL_COND_V(p_share_scratch->max_chunks < max_chunks || p_share_scratch->scratch_bytes_total < bytes_a + bytes_b, false);
        scratch_a = p_share_scratch->scratch_a;
        scratch_b = p_share_scratch->scratch_b;
        owns_scratch = false;
    } else {
        scratch_a = device->create_buffer(BufferKind::STORAGE, bytes_a);
        scratch_b = device->create_buffer(BufferKind::STORAGE, bytes_b);
        scratch_bytes_total = bytes_a + bytes_b;
    }
    const ov::bytes band_bytes = Terrain::band_table(*p_sdf->get_program());
    bands = device->create_buffer(BufferKind::STORAGE, band_bytes.size(), band_bytes.data());
    Buffer debug = p_debug;
    if (!debug.is_valid()) {
        debug_placeholder = device->create_buffer(BufferKind::STORAGE, 16);
        debug = debug_placeholder;
    }

    std::vector<Binding> bindings = {
        { 0, BufferKind::STORAGE, p_input },
        { 1, BufferKind::UNIFORM, p_param_ubo },
        { 2, BufferKind::STORAGE, p_output },
        { 3, BufferKind::STORAGE, scratch_a },
        { 4, BufferKind::STORAGE, scratch_b },
        { 5, BufferKind::STORAGE, bands },
        { 6, BufferKind::STORAGE, debug },
    };
    if (p_material.is_valid()) {
        bindings.push_back({ uint32_t(CascadeGLSL::MATERIAL_BINDING), BufferKind::STORAGE, p_material });
    }
    OV_ERR_FAIL_COND_V_MSG(p_coarse.is_valid() && !table, false, "CascadePasses: the coarse normals fold the instances: they need the table.");
    if (p_coarse.is_valid()) {
        bindings.push_back({ uint32_t(CascadeGLSL::COARSE_BINDING), BufferKind::STORAGE, p_coarse });
    }
    batch_items = ov::max(p_batch_items, max_chunks);
    curved = p_sdf->get_curved_base();
    if (curved != nullptr) {
        base_regions = device->create_buffer(BufferKind::STORAGE, uint64_t(max_regions()) * BaseRegions::REGION_BYTES);
        base_region_index = device->create_buffer(BufferKind::STORAGE, uint64_t(batch_items) * BaseRegions::SLOTS * sizeof(uint32_t));
        bindings.push_back({ uint32_t(BaseRegions::REGION_BINDING), BufferKind::STORAGE, base_regions });
        bindings.push_back({ uint32_t(BaseRegions::INDEX_BINDING), BufferKind::STORAGE, base_region_index });
    }
    // The biome pruning's mask, a uint per item of a batch (zeroed by upload_items).
    if (Terrain::uses_biome_mask(*p_sdf->get_program())) {
        biome_mask = device->create_buffer(BufferKind::STORAGE, uint64_t(batch_items) * sizeof(uint32_t));
        bindings.push_back({ uint32_t(CascadeGLSL::BIOME_MASK_BINDING), BufferKind::STORAGE, biome_mask });
    }
    // The fold variants also bind the table's buffers.
    std::vector<Binding> fold_bindings = bindings;
    if (table) {
        fold_bindings.push_back({ uint32_t(CascadeGLSL::TABLE_RECORD_BINDING), BufferKind::STORAGE, p_table_records });
        fold_bindings.push_back({ uint32_t(CascadeGLSL::TABLE_LIST_BINDING), BufferKind::STORAGE, p_table_list });
    }
    for (int v = 0; v < VARIANTS; v++) {
        if (pipeline[v].is_valid()) {
            // With the coarse normals every variant folds (the coarse store's per-sample fold, CascadeGLSL::level_shader).
            std::vector<Binding> own = (v & 1) || p_coarse.is_valid() ? fold_bindings : bindings;
            own.push_back({ uint32_t(CascadeGLSL::PARAM_BINDING), BufferKind::UNIFORM, params[v] });
            uniform_set[v] = device->create_bind_set(pipeline[v], own);
        }
    }
    return uniform_set[0].is_valid();
}

void CascadePasses::free() {
    if (device == nullptr) {
        return;
    }
    for (int v = 0; v < VARIANTS; v++) {
        for (const ov::gpu::Handle h : { ov::gpu::Handle(uniform_set[v]), ov::gpu::Handle(pipeline[v]), ov::gpu::Handle(params[v]) }) {
            if (h.is_valid()) {
                device->free(h);
            }
        }
    }
    for (const Buffer b : { bands, debug_placeholder, base_regions, base_region_index, biome_mask }) {
        if (b.is_valid()) {
            device->free(b);
        }
    }
    if (owns_scratch) {
        for (const Buffer b : { scratch_a, scratch_b }) {
            if (b.is_valid()) {
                device->free(b);
            }
        }
    }
    for (int v = 0; v < VARIANTS; v++) {
        uniform_set[v] = ov::gpu::BindSet();
        pipeline[v] = ov::gpu::Pipeline();
        params[v] = Buffer();
    }
    scratch_a = Buffer();
    scratch_b = Buffer();
    bands = Buffer();
    debug_placeholder = Buffer();
    base_regions = Buffer();
    base_region_index = Buffer();
    biome_mask = Buffer();
    batch_items = 0;
    input = Buffer();
    curved = nullptr;
    device = nullptr;
}

void CascadePasses::upload_items(const uint8_t *p_items, uint32_t p_count, uint32_t p_slots) {
    const uint32_t slots = ov::max(p_slots, p_count);
    if (slots == 0) {
        return;
    }
    OV_ERR_FAIL_COND_MSG(curved != nullptr && p_count > batch_items, "CascadePasses: more items than the passes were created for.");
    OV_ERR_FAIL_COND_MSG(biome_mask.is_valid() && slots > batch_items, "CascadePasses: more items than the biome mask holds.");
    device->update_buffer(input, 0, uint64_t(slots) * GPUFrame::CHUNK_INPUT_BYTES, p_items);
    if (biome_mask.is_valid()) {
        device->clear_buffer(biome_mask, 0, uint64_t(slots) * sizeof(uint32_t));
    }
    if (curved == nullptr || p_count == 0) {
        return;
    }
    BaseRegions::build(*curved, p_items, p_count, item_param, is_points(), regions);
    OV_ERR_FAIL_COND_MSG(regions.region_count() > max_regions(), "CascadePasses: more base regions than the buffer holds.");
    device->update_buffer(base_regions, 0, regions.regions.size(), regions.regions.data());
    device->update_buffer(base_region_index, 0, regions.index.size() * sizeof(uint32_t), regions.index.data());
}

int CascadePasses::level_count(int p_min_lod) const {
    return ov::max(top - p_min_lod, 0) + 1;
}

void CascadePasses::record_level(int p_j, uint32_t p_base, uint32_t p_count, const ov::ivec2 &p_lods, bool p_fold) {
    OV_ERR_FAIL_COND(p_count == 0 || p_count > max_chunks);
    const uint32_t n = uint32_t(level_bound(item_size, p_j));
    uint8_t push[CascadeGLSL::PUSH_BYTES] = {};
    ov::put_u32(push + 0, p_base);
    ov::put_u32(push + 4, p_count);
    ov::put_s32(push + 8, p_j);
    ov::put_s32(push + 12, top);
    ov::put_u32(push + 16, n);
    ov::put_u32(push + 20, uint32_t(level_bound(item_size, p_j + 1)));
    const bool fold = p_j == 0 && p_fold;
    OV_ERR_FAIL_COND_MSG(fold && !uniform_set[1].is_valid(), "CascadePasses: a fold on passes created without the table's buffers.");
    // A chunk's level is its LOD + j: the fine text serves the dispatch when the batch's coarsest one sits at fine_cut or below.
    const int fine = p_lods.y + p_j <= fine_cut && uniform_set[2 + (fold ? 1 : 0)].is_valid() ? 1 : 0;
    const int v = 2 * fine + (fold ? 1 : 0);
    if (is_points()) {
        // Items flattened over x: item c's points are threads c * n^3 ...
        device->dispatch(pipeline[v], uniform_set[v], push, sizeof(push), (p_count * n * n * n + CascadeGLSL::LOCAL_SIZE - 1) / CascadeGLSL::LOCAL_SIZE, 1, 1);
    } else {
        device->dispatch(pipeline[v], uniform_set[v], push, sizeof(push), (n * n * n + CascadeGLSL::LOCAL_SIZE - 1) / CascadeGLSL::LOCAL_SIZE, p_count, 1);
    }
}

void CascadePasses::record_all(const ov::ivec2 &p_lods, uint32_t p_count, bool p_fold) {
    for (uint32_t base = 0; base < p_count; base += max_chunks) {
        const uint32_t count = ov::min(max_chunks, p_count - base);
        for (int j = level_count(p_lods.x) - 1; j >= 0; j--) {
            record_level(j, base, count, p_lods, p_fold);
        }
    }
}
