#include "test_common.hpp"

#include "page_format.hpp"

#include "godot_conv.hpp"

#include <godot_cpp/variant/string.hpp>

#include <algorithm>
#include <random>
#include <vector>

using namespace PageFormat;

namespace {

// Test mirrors of the GLSL encoders in GLSL_PAGE_ENCODE (pack_normal_oct, encode_corner,
// store_group_header), written from the layout documented in page_format.hpp.
uint32_t pack_normal_oct(godot::Vector3 p_n) {
    p_n /= std::max(std::abs(p_n.x) + std::abs(p_n.y) + std::abs(p_n.z), 1e-20f);
    float ox = p_n.x;
    float oy = p_n.y;
    if (p_n.z < 0.0f) {
        ox = (1.0f - std::abs(p_n.y)) * (p_n.x >= 0.0f ? 1.0f : -1.0f);
        oy = (1.0f - std::abs(p_n.x)) * (p_n.y >= 0.0f ? 1.0f : -1.0f);
    }
    const uint32_t qx = uint32_t(std::round(std::clamp(ox * 0.5f + 0.5f, 0.0f, 1.0f) * float(NORMAL_AXIS_MAX)));
    const uint32_t qy = uint32_t(std::round(std::clamp(oy * 0.5f + 0.5f, 0.0f, 1.0f) * float(NORMAL_AXIS_MAX)));
    return qx | (qy << NORMAL_AXIS_BITS);
}

void encode_corner(uint16_t *r_corner, const godot::Vector3 &p_local, uint32_t p_normal, uint32_t p_palette, float p_pos_scale) {
    const float q[3] = { p_local.x, p_local.y, p_local.z };
    const uint32_t lane = (1u << PALETTE_LANE_BITS) - 1;
    for (int i = 0; i < 3; i++) {
        const uint32_t v = uint32_t(std::clamp(std::round(q[i] * p_pos_scale), 0.0f, float(POS_MASK)));
        r_corner[i] = uint16_t(v | ((p_palette >> (PALETTE_LANE_BITS * i)) & lane) << POS_BITS);
    }
    r_corner[3] = uint16_t(p_normal);
}

void store_group_header(uint16_t *r_row, const ov::ivec3 &p_chunk, uint32_t p_palette_block) {
    const uint32_t c[3] = { uint32_t(p_chunk.x), uint32_t(p_chunk.y), uint32_t(p_chunk.z) };
    const uint16_t texels[8] = { uint16_t(c[0] & 65535u), uint16_t(c[0] >> 16), uint16_t(c[1] & 65535u), uint16_t(c[1] >> 16),
        uint16_t(c[2] & 65535u), uint16_t(c[2] >> 16), uint16_t(p_palette_block & 65535u), uint16_t(p_palette_block >> 16) };
    for (int i = 0; i < 8; i++) {
        r_row[i] = texels[i];
    }
}

float angle_deg(const godot::Vector3 &p_a, const godot::Vector3 &p_b) {
    return std::acos(std::clamp(p_a.dot(p_b), -1.0f, 1.0f)) * 180.0f / float(WorldCoord::PI);
}

} // namespace

TEST_CASE("PageFormat: layout constants") {
    CHECK(TEX_WIDTH == 262);
    CHECK(ROW_BYTES == 262 * 8);
    CHECK(pos_frac_bits(32) == 8);
    CHECK(pos_scale(32) == 256.0f);
    CHECK(pos_frac_bits(16) == 9);
    CHECK(PALETTE_SIZE == 512);
}

TEST_CASE("PageFormat: the GLSL side uses the same constants") {
    const String encode = godot_str(glsl_encode());
    const String decode = godot_str(glsl_decode());
    for (const String &glsl : { encode, decode }) {
        CHECK(glsl.contains(vformat("const uint HEADER_TEXELS = %du;", HEADER_TEXELS)));
        CHECK(glsl.contains(vformat("const uint PAGE_POS_BITS = %du;", POS_BITS)));
        CHECK(glsl.contains(vformat("const uint PAGE_NORMAL_AXIS_BITS = %du;", NORMAL_AXIS_BITS)));
        CHECK(glsl.contains(vformat("const uint PAGE_PALETTE_LANE_BITS = %du;", PALETTE_LANE_BITS)));
        CHECK(glsl.contains(vformat("const uint PAGE_COVERAGE_TEXEL = %du;", COVERAGE_TEXEL)));
        CHECK(glsl.contains(vformat("const uint PAGE_COVERAGE_AXIS = %du;", Subcube::AXIS)));
        CHECK(glsl.contains(vformat("const uint QUAD_INDEX_BITS = %du;", QUAD_INDEX_BITS)));
        CHECK_FALSE(glsl.contains("#define"));
    }
    // GLSL page_pos_scale(32): POS_BITS - (findMSB(31) + 1) fractional bits, like pos_frac_bits.
    CHECK(encode.contains("int(PAGE_POS_BITS) - (findMSB(chunk_size - 1) + 1)"));
}

TEST_CASE("PageFormat: corner addressing") {
    std::vector<uint16_t> page(2 * TEX_WIDTH * TEXEL_CHANNELS, 0);
    // Quad 65 is the second quad of group 1: row 1, texel HEADER_TEXELS + 1 * 4 + k.
    CHECK(corner(page.data(), 65, 2) - page.data() == (1 * TEX_WIDTH + HEADER_TEXELS + 4 + 2) * TEXEL_CHANNELS);
    CHECK(row(page.data(), 1) - page.data() == TEX_WIDTH * TEXEL_CHANNELS);
    CHECK(is_zero(corner(page.data(), 0, 0)));
}

TEST_CASE("PageFormat: group header keeps the low words of the chunk id and the palette block") {
    uint16_t row_data[8];
    for (const ov::ivec3 chunk : { ov::ivec3(-3, 70000, -2147483647), ov::ivec3(1, -1, 2147483647), ov::ivec3(0, 0, 0) }) {
        for (const uint32_t block : { 0u, 16u, 0x12345670u }) {
            CAPTURE(chunk);
            store_group_header(row_data, chunk, block);
            CHECK(header_chunk(row_data) == chunk);
            CHECK(header_palette(row_data) == block);
        }
    }
}

TEST_CASE("PageFormat: the coverage texel holds the hidden mask, flagged in the palette word") {
    std::vector<uint16_t> row_data(TEX_WIDTH * TEXEL_CHANNELS, 0);
    const ov::ivec3 chunk(-3, 70000, -2147483647);
    const uint32_t block = 0x12345670u;
    store_group_header(row_data.data(), chunk, block);
    CHECK(header_hidden(row_data.data()) == 0);
    // What rt_set_hidden copies into texels 1 and 2: the chunk and palette unchanged, the flag, the mask.
    for (const uint64_t mask : { uint64_t(0x8000'0001'f00d'0002ull), uint64_t(1), uint64_t(0) }) {
        CAPTURE(mask);
        encode_coverage(row_data.data() + TEXEL_CHANNELS, chunk.z, block, mask);
        CHECK(header_chunk(row_data.data()) == chunk);
        CHECK(header_palette(row_data.data()) == block);
        CHECK(header_hidden(row_data.data()) == mask);
        CHECK(((row_data[7] & (COVERAGE_FLAG >> 16)) != 0) == (mask != 0));
    }
    // A hidden mask without the flag (a row the emit pass rewrote) reads as nothing hidden.
    row_data[COVERAGE_TEXEL * TEXEL_CHANNELS] = 1;
    CHECK(header_hidden(row_data.data()) == 0);
    CHECK(COVERAGE_TEXEL < HEADER_TEXELS);
    CHECK(godot_str(glsl_decode()).contains("& ~PAGE_PALETTE_WORD_FLAGS"));
    CHECK(Subcube::bit(1, 0, 0) == 1);
    CHECK(Subcube::bit(0, 1, 0) == Subcube::AXIS);
    CHECK(Subcube::bit(Subcube::AXIS - 1, Subcube::AXIS - 1, Subcube::AXIS - 1) == 63);
    // The GLSL test reads the same bit.
    CHECK(godot_str(glsl_decode()).contains("uint bit = s.x + PAGE_COVERAGE_AXIS * (s.y + PAGE_COVERAGE_AXIS * s.z);"));
}

TEST_CASE("PageFormat: the fade texels hold the fade-in start, the flags and the octants' fade-out starts") {
    std::vector<uint16_t> row_data(TEX_WIDTH * TEXEL_CHANNELS, 0);
    CHECK(header_fade(row_data.data()) == FadeHeader()); // a fresh or killed row: drawn
    FadeHeader f;
    f.in_ms = 0xFEDCBA98u;
    f.flags = FADE_IN;
    f.out_mask = 0xA5u;
    for (uint32_t k = 0; k < Subcube::OCTANTS; k++) {
        f.out_ms[k] = uint16_t(1000 * k + 7);
    }
    // What rt_set_header writes after the coverage texels: texels 1..5 in one run.
    uint16_t texels[HEADER_WRITE_TEXELS * TEXEL_CHANNELS];
    encode_coverage(texels, -2147483647, 0x12345670u, 5, true); // FADE_FLAG set: masked out of the palette block
    encode_fade(texels + (FADE_TEXEL - HEADER_WRITE_FIRST) * TEXEL_CHANNELS, f);
    std::copy(texels, texels + HEADER_WRITE_TEXELS * TEXEL_CHANNELS, row_data.begin() + HEADER_WRITE_FIRST * TEXEL_CHANNELS);
    CHECK(header_fade(row_data.data()) == f);
    CHECK(header_hidden(row_data.data()) == 5);
    CHECK(header_palette(row_data.data()) == 0x12345670u);
    CHECK(FADE_TEXEL + FADE_TEXELS == HEADER_TEXELS);
    CHECK((FADE_PENDING | FADE_IN) < (1u << FADE_OUT_SHIFT));
    CHECK(Subcube::OCTANTS + FADE_OUT_SHIFT <= 16);
    const String glsl = godot_str(glsl_decode());
    CHECK(glsl.contains(vformat("const uint PAGE_FADE_TEXEL = %du;", FADE_TEXEL)));
    CHECK(glsl.contains(vformat("const uint PAGE_FADE_OUT_SHIFT = %du;", FADE_OUT_SHIFT)));
    // The emit pass writes a fresh chunk pending.
    CHECK(godot_str(glsl_encode()).contains("uvec4(0u, 0u, PAGE_FADE_PENDING, 0u)"));
    CHECK(godot_str(glsl_encode()).contains("palette_block | PAGE_FADE_FLAG"));
}

TEST_CASE("PageFormat: the fade's dither is complementary: a pixel is drawn by exactly one side at any progress") {
    // page_fade_keep's 4x4 Bayer threshold, transcribed: every threshold once, so the drawn share is the progress.
    int seen = 0;
    for (uint32_t y = 0; y < 4; y++) {
        for (uint32_t x = 0; x < 4; x++) {
            const uint32_t b = ((x ^ y) & 1u) << 3u | (y & 1u) << 2u | ((x ^ y) & 2u) | (y & 2u) >> 1u;
            seen |= 1 << b;
            for (float f = 0.0f; f <= 1.0f; f += 1.0f / 64.0f) {
                const float h = (float(b) + 0.5f) / 16.0f;
                const bool in = h < f && h >= 0.0f; // the side fading in, at (f, 0)
                const bool out = h < 1.0f && h >= f; // the side fading out, at (1, f)
                CHECK(in != out);
            }
        }
    }
    CHECK(seen == 0xFFFF);
    CHECK(godot_str(glsl_fade()).contains("uint b = ((p.x ^ p.y) & 1u) << 3u | (p.y & 1u) << 2u | ((p.x ^ p.y) & 2u) | (p.y & 2u) >> 1u;"));
}

TEST_CASE("PageFormat: position, palette and normal fields don't leak into each other") {
    const float scale = pos_scale(32);
    uint16_t c[4];
    const godot::Vector3 n = godot::Vector3(-1, 2, -3).normalized();
    for (const godot::Vector3 local : { godot::Vector3(0, 0, 0), godot::Vector3(3.25, 0.001, 30.998), godot::Vector3(31, 31, 31) }) {
        for (const uint32_t palette : { 0u, 1u, 0x155u, PALETTE_SIZE - 1 }) {
            CAPTURE(local);
            CAPTURE(palette);
            encode_corner(c, local, pack_normal_oct(n), palette, scale);
            const Float3 back = decode_local(c, scale);
            CHECK(std::abs(back.x - local.x) <= 0.5f / scale);
            CHECK(std::abs(back.y - local.y) <= 0.5f / scale);
            CHECK(std::abs(back.z - local.z) <= 0.5f / scale);
            CHECK(decode_palette(c) == palette);
            CHECK(angle_deg(godot_v3(decode_normal(c)), n) <= NORMAL_MAX_ERROR_DEG);
        }
    }
}

TEST_CASE("PageFormat: octahedral normals survive within NORMAL_MAX_ERROR_DEG") {
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss;
    std::vector<godot::Vector3> normals = { godot::Vector3(0, 0, 1), godot::Vector3(0, 0, -1), godot::Vector3(1, 0, 0), godot::Vector3(0, -1, 0),
        godot::Vector3(1, 1, 1).normalized(), godot::Vector3(0.3, -0.9, -0.1).normalized() };
    for (int i = 0; i < 20000; i++) {
        normals.push_back(godot::Vector3(gauss(rng), gauss(rng), gauss(rng)).normalized());
    }
    uint16_t c[4];
    float worst = 0.0f;
    for (const godot::Vector3 &n : normals) {
        encode_corner(c, godot::Vector3(1, 2, 3), pack_normal_oct(n), 0, pos_scale(32));
        worst = std::max(worst, angle_deg(godot_v3(decode_normal(c)), n));
    }
    CHECK(worst <= NORMAL_MAX_ERROR_DEG);
    CHECK(worst >= 0.5f * NORMAL_MAX_ERROR_DEG); // the bound is tight, not stale
}
