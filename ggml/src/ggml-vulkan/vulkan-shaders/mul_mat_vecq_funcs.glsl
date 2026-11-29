#ifndef MMVQ_FUNCS_SECOND_PASS
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "types.glsl"
#endif

#ifndef MMVQ_DOT_FN
#define MMVQ_DOT_FN mmvq_dot_product
#define MMVQ_DATA_A data_a
#define MMVQ_DATA_A_PACKED16 data_a_packed16
#define MMVQ_DATA_A_PACKED32 data_a_packed32
#define MMVQ_DATA_A_U32 data_a_u32
#define MMVQ_GET_DM get_dm
#define MMVQ_REPACK repack
#define MMVQ_LOAD_Q3K load_q3k_u32x4
#define MMVQ_LOAD_Q6K load_q6k_u32x4
#define MMVQ_Q6K_UNPACK q6k_unpack_row
#define MMVQ_IQ4_UNPACK iq4_unpack_row
#endif

#if defined(DATA_A_Q2_0)
FLOAT_TYPE MMVQ_GET_DM(uint ib) {
    return FLOAT_TYPE(MMVQ_DATA_A[ib / 2].d);
}
#elif defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
FLOAT_TYPE MMVQ_GET_DM(uint ib) {
    return FLOAT_TYPE(MMVQ_DATA_A[ib].d);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
FLOAT_TYPEV2 get_dm(uint ib) {
    return FLOAT_TYPEV2(data_a_packed32[ib].dm);
}
#endif

#if defined(DATA_A_MXFP4)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(e8m0_to_fp32(data_a[ib].e));
}
#endif

#if defined(DATA_A_Q2_K)
FLOAT_TYPEV2 get_dm(uint ib) {
    const uint ib_k = ib / 8;
    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm);
}
#endif

// Each iqs value maps to a 32-bit integer
#if defined(DATA_A_Q2_0)
uint unpack_q2_0(uint bits) {
    // Move bit pairs [1:0], [3:2], [5:4], [7:6] to [1:0], [9:8], [17:16], [25:24].
    bits &= 0xffu;
    bits = (bits | (bits << 12u)) & 0x000f000fu;
    return (bits | (bits << 6u)) & 0x03030303u;
}

i32vec4 repack4(uint ib, uint iqs) {
    const uint qs_idx = (ib & 1u) * 4u + iqs * 2u;
    const uint bits = pack32(u16vec2(data_a_packed16[ib / 2].qs[qs_idx],
                                     data_a_packed16[ib / 2].qs[qs_idx + 1]));
    return i32vec4(unpack_q2_0(bits), unpack_q2_0(bits >> 8u),
                   unpack_q2_0(bits >> 16u), unpack_q2_0(bits >> 24u));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - dsb.y / float(sum_divisor)));
}
#endif

#if defined(DATA_A_Q4_0)
// 2-byte loads for Q4_0 blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (8 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q4_1)
// 4-byte loads for Q4_1 blocks (20 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t vui = data_a_packed32[ib].qs[iqs];
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q5_0)
// 2-byte loads for Q5_0 blocks (22 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t((uint32_t(data_a_packed16[ib].qh[1]) << 16 | data_a_packed16[ib].qh[0]) >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (16 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q5_1)
// 4-byte loads for Q5_1 blocks (24 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t(data_a_packed32[ib].qh >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q8_0)
// 2-byte loads for Q8_0 blocks (34 bytes)
int32_t MMVQ_REPACK(uint ib, uint iqs) {
    return pack32(i16vec2(MMVQ_DATA_A_PACKED16[ib].qs[iqs * 2    ],
                          MMVQ_DATA_A_PACKED16[ib].qs[iqs * 2 + 1]));
}

#ifndef MMVQ_FUNCS_SECOND_PASS
FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * da * dsb.x);
}
#endif
#endif

#if defined(DATA_A_MXFP4)
// 1-byte loads for mxfp4 blocks (17 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u8vec4(data_a[ib].qs[iqs * 4    ],
                                      data_a[ib].qs[iqs * 4 + 1],
                                      data_a[ib].qs[iqs * 4 + 2],
                                      data_a[ib].qs[iqs * 4 + 3]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_mxfp4[i_a0.x], kvalues_mxfp4[i_a0.y], kvalues_mxfp4[i_a0.z], kvalues_mxfp4[i_a0.w])),
                   pack32(i8vec4(kvalues_mxfp4[i_a1.x], kvalues_mxfp4[i_a1.y], kvalues_mxfp4[i_a1.z], kvalues_mxfp4[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum) * 0.5);
}
#endif

#if defined(DATA_A_Q2_0)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;
    const i32vec4 qs_a = repack4(ib_a, iqs);
    q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]);

    // 16 quants per call => divide sums by 32/16 = 2
    return mul_q8_1(q_sum, get_dm(ib_a), cache_b_ds, 2);
}
#elif defined(DATA_A_QUANT_LEGACY) || defined(DATA_A_MXFP4)
FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;
#if QUANT_R == 2
    const i32vec2 data_a_qs = MMVQ_REPACK(ib_a, iqs);
    q_sum += dotPacked4x8EXT(data_a_qs.x,
                             cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(data_a_qs.y,
                             cache_b_qs[1]);
#else
    int32_t data_a_qs = MMVQ_REPACK(ib_a, iqs * 2);
    q_sum += dotPacked4x8EXT(data_a_qs,
                             cache_b_qs[0]);
    data_a_qs = MMVQ_REPACK(ib_a, iqs * 2 + 1);
    q_sum += dotPacked4x8EXT(data_a_qs,
                             cache_b_qs[1]);
#endif

    // 2 quants per call => divide sums by 8/2 = 4
    return mul_q8_1(q_sum, MMVQ_GET_DM(ib_a), cache_b_ds, 4);
}
#endif

#if defined(DATA_A_Q2_K)
// 4-byte loads for Q2_K blocks (84 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;

    return i32vec4((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x03030303);
}

uint8_t get_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    return data_a[ib_k].scales[iqs_k / 4];
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t sum_d = 0;
    int32_t sum_m = 0;

    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const uint8_t scale = get_scale(ib_a, iqs * 4);
    const vec2 dm = vec2(get_dm(ib_a));
    const int32_t scale_m = int32_t(scale >> 4) * 0x01010101; // Duplicate 8-bit value across 32-bits.

    sum_d += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[0]);

    sum_d += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[1]);

    sum_d += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[2]);

    sum_d += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (float(dm.x) * float(sum_d) - float(dm.y) * float(sum_m)));
}
#endif

#if defined(DATA_A_Q3_K)
// 32-bit aligned loads for Q3_K blocks (110 bytes, 2-byte aligned).
uvec4 MMVQ_LOAD_Q3K(uint w, bool unaligned) {
    const uint v0 = MMVQ_DATA_A_U32[w + 0u];
    const uint v1 = MMVQ_DATA_A_U32[w + 1u];
    const uint v2 = MMVQ_DATA_A_U32[w + 2u];
    const uint v3 = MMVQ_DATA_A_U32[w + 3u];
    if (unaligned) {
        const uint v4 = MMVQ_DATA_A_U32[w + 4u];
        return uvec4((v0 >> 16u) | (v1 << 16u),
                     (v1 >> 16u) | (v2 << 16u),
                     (v2 >> 16u) | (v3 << 16u),
                     (v3 >> 16u) | (v4 << 16u));
    }
    return uvec4(v0, v1, v2, v3);
}

FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint lane_in_blk) {
#if defined(Q3_K_K32)
    // 8 lanes per 256-element Q3_K superblock (32 elements/lane):
    // each lane handles 2 subblocks (s_pair=0 -> s=0,1; s_pair=1 -> s=2,3), keeping all 16 lanes active at k=512.
    const uint ib_k = ib_a >> 3u;
    const bool unaligned = (ib_k & 1u) != 0u;
    const uint w_base = (ib_k >> 1u) * 55u + (unaligned ? 27u : 0u);
    const uint half128 = lane_in_blk >> 2u;
    const uint s_pair  = (lane_in_blk >> 1u) & 1u;
    const uint half16  = lane_in_blk & 1u;

    const uvec4 qs    = MMVQ_LOAD_Q3K(w_base + 8u + (half128 << 3u) + (half16 << 2u), unaligned);
    const uvec4 hmask = MMVQ_LOAD_Q3K(w_base + (half16 << 2u), unaligned);

    const uint sw0 = MMVQ_DATA_A_U32[w_base + 24u];
    const uint sw1 = MMVQ_DATA_A_U32[w_base + 25u];
    const uint sw2 = MMVQ_DATA_A_U32[w_base + 26u];
    uint sc0, sc1, sc2;
    float d_val;
    if (unaligned) {
        const uint sw3 = MMVQ_DATA_A_U32[w_base + 27u];
        sc0 = (sw0 >> 16u) | (sw1 << 16u);
        sc1 = (sw1 >> 16u) | (sw2 << 16u);
        sc2 = (sw2 >> 16u) | (sw3 << 16u);
        d_val = unpackHalf2x16(sw3).y;
    } else {
        sc0 = sw0;
        sc1 = sw1;
        sc2 = sw2;
        d_val = float(MMVQ_DATA_A[ib_k].d);
    }

    const uint s0_w = (s_pair != 0u) ? sc1 : sc0;
    float acc = 0.0f;
    [[unroll]] for (uint u = 0u; u < 2u; ++u) {
        const uint s = (s_pair << 1u) | u;
        const uint qs_shift = s << 1u;
        const uint hm_shift = (half128 << 2u) + s;

        const uint vals0 = ((qs.x >> qs_shift) & 0x03030303u) | (((hmask.x >> hm_shift) & 0x01010101u) << 2u);
        const uint vals1 = ((qs.y >> qs_shift) & 0x03030303u) | (((hmask.y >> hm_shift) & 0x01010101u) << 2u);
        const uint vals2 = ((qs.z >> qs_shift) & 0x03030303u) | (((hmask.z >> hm_shift) & 0x01010101u) << 2u);
        const uint vals3 = ((qs.w >> qs_shift) & 0x03030303u) | (((hmask.w >> hm_shift) & 0x01010101u) << 2u);

        const int32_t q_sum = dotPacked4x8EXT(int32_t(vals0), cache_b_qs_q3k[u][0])
                            + dotPacked4x8EXT(int32_t(vals1), cache_b_qs_q3k[u][1])
                            + dotPacked4x8EXT(int32_t(vals2), cache_b_qs_q3k[u][2])
                            + dotPacked4x8EXT(int32_t(vals3), cache_b_qs_q3k[u][3])
                            - 4 * cache_b_sum_q3k[u];

        const uint is = (half128 << 3u) | (s << 1u) | half16;
        const uint byte_sh = (is & 3u) << 3u;
        const uint s0_b = (s0_w >> byte_sh) & 0xFFu;
        const uint s1_b = (sc2  >> byte_sh) & 0xFFu;
        const int  sc   = int(((s0_b >> (4u * half128)) & 0xFu) |
                              (((s1_b >> (2u * (is >> 2u))) & 0x3u) << 4u)) - 32;
        acc += float(sc) * cache_b_ds_q3k[u] * float(q_sum);
    }

    return FLOAT_TYPE(d_val * acc);
#else
    // 4 lanes per 256-element Q3_K superblock (64 elements/lane):
    // each lane loads its qs[0..3], hmask[0..3], and scales+d ONCE and computes all 4 shifts (s=0..3).
    const uint ib_k = ib_a >> 3u;
    const bool unaligned = (ib_k & 1u) != 0u;
    const uint w_base = (ib_k >> 1u) * 55u + (unaligned ? 27u : 0u);
    const uint half128 = lane_in_blk >> 1u;
    const uint half16  = lane_in_blk & 1u;

    const uvec4 qs    = MMVQ_LOAD_Q3K(w_base + 8u + (half128 << 3u) + (half16 << 2u), unaligned);
    const uvec4 hmask = MMVQ_LOAD_Q3K(w_base + (half16 << 2u), unaligned);

    const uint sw0 = MMVQ_DATA_A_U32[w_base + 24u];
    const uint sw1 = MMVQ_DATA_A_U32[w_base + 25u];
    const uint sw2 = MMVQ_DATA_A_U32[w_base + 26u];
    uint sc0, sc1, sc2;
    float d_val;
    if (unaligned) {
        const uint sw3 = MMVQ_DATA_A_U32[w_base + 27u];
        sc0 = (sw0 >> 16u) | (sw1 << 16u);
        sc1 = (sw1 >> 16u) | (sw2 << 16u);
        sc2 = (sw2 >> 16u) | (sw3 << 16u);
        d_val = unpackHalf2x16(sw3).y;
    } else {
        sc0 = sw0;
        sc1 = sw1;
        sc2 = sw2;
        d_val = float(MMVQ_DATA_A[ib_k].d);
    }

    float acc = 0.0f;
    [[unroll]] for (uint s = 0u; s < 4u; ++s) {
        const uint qs_shift = s << 1u;
        const uint hm_shift = (half128 << 2u) + s;

        const uint vals0 = ((qs.x >> qs_shift) & 0x03030303u) | (((hmask.x >> hm_shift) & 0x01010101u) << 2u);
        const uint vals1 = ((qs.y >> qs_shift) & 0x03030303u) | (((hmask.y >> hm_shift) & 0x01010101u) << 2u);
        const uint vals2 = ((qs.z >> qs_shift) & 0x03030303u) | (((hmask.z >> hm_shift) & 0x01010101u) << 2u);
        const uint vals3 = ((qs.w >> qs_shift) & 0x03030303u) | (((hmask.w >> hm_shift) & 0x01010101u) << 2u);

        const int32_t q_sum = dotPacked4x8EXT(int32_t(vals0), cache_b_qs_q3k[s][0])
                            + dotPacked4x8EXT(int32_t(vals1), cache_b_qs_q3k[s][1])
                            + dotPacked4x8EXT(int32_t(vals2), cache_b_qs_q3k[s][2])
                            + dotPacked4x8EXT(int32_t(vals3), cache_b_qs_q3k[s][3])
                            - 4 * cache_b_sum_q3k[s];

        const uint is = (half128 << 3u) | (s << 1u) | half16;
        const uint s0_w = (s >= 2u) ? sc1 : sc0;
        const uint byte_sh = (is & 3u) << 3u;
        const uint s0_b = (s0_w >> byte_sh) & 0xFFu;
        const uint s1_b = (sc2  >> byte_sh) & 0xFFu;
        const int  sc   = int(((s0_b >> (4u * half128)) & 0xFu) |
                              (((s1_b >> (2u * (is >> 2u))) & 0x3u) << 4u)) - 32;
        acc += float(sc) * cache_b_ds_q3k[s] * float(q_sum);
    }

    return FLOAT_TYPE(d_val * acc);
#endif
}
#endif

#if defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// 8 lanes per 256-element superblock (32 elements/lane): loads qs (and qh) ONCE and serves both nibbles (s=0,1).
FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint lane_in_blk) {
    const uint ib_k    = ib_a >> 3u;
    const uint chunk64 = lane_in_blk >> 1u;
    const uint half16  = lane_in_blk & 1u;
    const uint qs_idx  = (chunk64 << 3u) + (half16 << 2u);

    const uint32_t qs0 = MMVQ_DATA_A_PACKED32[ib_k].qs[qs_idx + 0u];
    const uint32_t qs1 = MMVQ_DATA_A_PACKED32[ib_k].qs[qs_idx + 1u];
    const uint32_t qs2 = MMVQ_DATA_A_PACKED32[ib_k].qs[qs_idx + 2u];
    const uint32_t qs3 = MMVQ_DATA_A_PACKED32[ib_k].qs[qs_idx + 3u];
#if defined(DATA_A_Q5_K)
    const uint qh_idx = half16 << 2u;
    const uint32_t qh0 = MMVQ_DATA_A_PACKED32[ib_k].qh[qh_idx + 0u];
    const uint32_t qh1 = MMVQ_DATA_A_PACKED32[ib_k].qh[qh_idx + 1u];
    const uint32_t qh2 = MMVQ_DATA_A_PACKED32[ib_k].qh[qh_idx + 2u];
    const uint32_t qh3 = MMVQ_DATA_A_PACKED32[ib_k].qh[qh_idx + 3u];
#endif

    const vec2 dm = vec2(MMVQ_DATA_A_PACKED32[ib_k].dm);
    const uvec3 scales = uvec3(MMVQ_DATA_A_PACKED32[ib_k].scales[0],
                               MMVQ_DATA_A_PACKED32[ib_k].scales[1],
                               MMVQ_DATA_A_PACKED32[ib_k].scales[2]);

    float acc = 0.0f;
    [[unroll]] for (uint s = 0u; s < 2u; ++s) {
        const uint qs_shift = s << 2u;
        uint32_t v0 = (qs0 >> qs_shift) & 0x0F0F0F0Fu;
        uint32_t v1 = (qs1 >> qs_shift) & 0x0F0F0F0Fu;
        uint32_t v2 = (qs2 >> qs_shift) & 0x0F0F0F0Fu;
        uint32_t v3 = (qs3 >> qs_shift) & 0x0F0F0F0Fu;
#if defined(DATA_A_Q5_K)
        const uint qh_shift = (chunk64 << 1u) | s;
        v0 |= ((qh0 >> qh_shift) & 0x01010101u) << 4u;
        v1 |= ((qh1 >> qh_shift) & 0x01010101u) << 4u;
        v2 |= ((qh2 >> qh_shift) & 0x01010101u) << 4u;
        v3 |= ((qh3 >> qh_shift) & 0x01010101u) << 4u;
#endif

        const int32_t q_sum = dotPacked4x8EXT(int32_t(v0), cache_b_qs_k32[s][0])
                            + dotPacked4x8EXT(int32_t(v1), cache_b_qs_k32[s][1])
                            + dotPacked4x8EXT(int32_t(v2), cache_b_qs_k32[s][2])
                            + dotPacked4x8EXT(int32_t(v3), cache_b_qs_k32[s][3]);

        const uint is = (chunk64 << 1u) | s;
        const uint scalesoffs = (is & 3u) << 3u;
        const uint scidx0 = (is < 4u) ? 0u : 2u;
        const uint scidxshift1 = (is < 4u) ? scalesoffs : scalesoffs + 2u;
        const uint mbidx0 = (is < 4u) ? 1u : 2u;
        const uint mbidxshift0 = (is < 4u) ? scalesoffs : scalesoffs + 4u;

        const uint sc    = ((scales[scidx0] >> scalesoffs)  & 0xFu) | ((scales[0] >> scidxshift1) & 0x30u);
        const uint mbyte = ((scales[mbidx0] >> mbidxshift0) & 0xFu) | ((scales[1] >> scidxshift1) & 0x30u);

        acc += cache_b_ds_k32[s].x * (dm.x * float(sc)) * float(q_sum)
             - (dm.y * float(mbyte)) * (cache_b_ds_k32[s].y * 0.5f);
    }

    return FLOAT_TYPE(acc);
}
#endif

#if defined(DATA_A_Q6_K)
// 32-bit aligned loads for Q6_K blocks (210 bytes, 2-byte aligned).
uvec4 MMVQ_LOAD_Q6K(uint w, bool unaligned) {
    const uint v0 = MMVQ_DATA_A_U32[w + 0u];
    const uint v1 = MMVQ_DATA_A_U32[w + 1u];
    const uint v2 = MMVQ_DATA_A_U32[w + 2u];
    const uint v3 = MMVQ_DATA_A_U32[w + 3u];
    if (unaligned) {
        const uint v4 = MMVQ_DATA_A_U32[w + 4u];
        return uvec4((v0 >> 16u) | (v1 << 16u),
                     (v1 >> 16u) | (v2 << 16u),
                     (v2 >> 16u) | (v3 << 16u),
                     (v3 >> 16u) | (v4 << 16u));
    }
    return uvec4(v0, v1, v2, v3);
}

// 8 lanes per 256-element superblock (32 elements/lane): loads ql, qh, and d ONCE for both nibbles (s=0,1),
// converting unsigned [0..63] quants to signed [-32..+31] via ((raw + 0x60606060u) ^ 0x80808080u).
void MMVQ_Q6K_UNPACK(const uint ib_a, const uint lane_in_blk,
                     out i32vec4 v0, out i32vec4 v1, out float ds0, out float ds1) {
    const uint ib_k = ib_a >> 3u;
    const bool unaligned = (ib_k & 1u) != 0u;
    const uint w_base = (ib_k >> 1u) * 105u + (unaligned ? 52u : 0u);
    const uint half128 = lane_in_blk >> 2u;
    const uint sub4    = lane_in_blk & 3u;
    const uint half16  = sub4 & 1u;

    const uvec4 ql = MMVQ_LOAD_Q6K(w_base + (half128 << 4u) + (sub4 << 2u), unaligned);
    const uvec4 qh = MMVQ_LOAD_Q6K(w_base + 32u + (half128 << 3u) + (half16 << 2u), unaligned);
    const float d_val = unaligned ? unpackHalf2x16(MMVQ_DATA_A_U32[w_base + 52u]).y : float(MMVQ_DATA_A[ib_k].d);

    const uint qh_sh0 = (sub4 >> 1u) << 1u;
    const uvec4 raw0 = (ql & 0x0F0F0F0Fu) | (((qh >> qh_sh0) & 0x03030303u) << 4u);
    v0 = i32vec4((raw0 + 0x60606060u) ^ 0x80808080u);

    const uint qh_sh1 = 4u + qh_sh0;
    const uvec4 raw1 = ((ql >> 4u) & 0x0F0F0F0Fu) | (((qh >> qh_sh1) & 0x03030303u) << 4u);
    v1 = i32vec4((raw1 + 0x60606060u) ^ 0x80808080u);

    const uint is0 = (half128 << 3u) + sub4;
    const uint bo0 = (unaligned ? 194u : 192u) + is0;
    const uint bo1 = bo0 + 4u;
    const int sc0 = bitfieldExtract(int(MMVQ_DATA_A_U32[w_base + (bo0 >> 2u)]), int((bo0 & 3u) << 3u), 8);
    const int sc1 = bitfieldExtract(int(MMVQ_DATA_A_U32[w_base + (bo1 >> 2u)]), int((bo1 & 3u) << 3u), 8);
    ds0 = d_val * float(sc0);
    ds1 = d_val * float(sc1);
}
#endif

#if defined(DATA_A_IQ4_XS)
void MMVQ_IQ4_UNPACK(const uint ib_a, out i32vec2 w0, out i32vec2 w1, out i32vec2 w2, out i32vec2 w3, out float d) {
    const uint ib = ib_a >> 3u;
    const uint ib32 = ib_a & 7u;
    w0 = iq4nl_to_i8x8(MMVQ_DATA_A_PACKED32[ib].qs[4u * ib32 + 0u]);
    w1 = iq4nl_to_i8x8(MMVQ_DATA_A_PACKED32[ib].qs[4u * ib32 + 1u]);
    w2 = iq4nl_to_i8x8(MMVQ_DATA_A_PACKED32[ib].qs[4u * ib32 + 2u]);
    w3 = iq4nl_to_i8x8(MMVQ_DATA_A_PACKED32[ib].qs[4u * ib32 + 3u]);
    const uint sl = (MMVQ_DATA_A_PACKED32[ib].scales_l >> (4u * ib32)) & 0xFu;
    const uint sh = (MMVQ_DATA_A_PACKED32[ib].scales_h >> (2u * ib32)) & 3u;
    d = float(MMVQ_DATA_A[ib].d) * float(int(sl | (sh << 4u)) - 32);
}
#endif

#if defined(DATA_A_IQ4_NL)
void MMVQ_IQ4_UNPACK(const uint ib_a, out i32vec2 w0, out i32vec2 w1, out i32vec2 w2, out i32vec2 w3, out float d) {
    w0 = iq4nl_to_i8x8(pack32(u16vec2(MMVQ_DATA_A_PACKED16[ib_a].qs[0], MMVQ_DATA_A_PACKED16[ib_a].qs[1])));
    w1 = iq4nl_to_i8x8(pack32(u16vec2(MMVQ_DATA_A_PACKED16[ib_a].qs[2], MMVQ_DATA_A_PACKED16[ib_a].qs[3])));
    w2 = iq4nl_to_i8x8(pack32(u16vec2(MMVQ_DATA_A_PACKED16[ib_a].qs[4], MMVQ_DATA_A_PACKED16[ib_a].qs[5])));
    w3 = iq4nl_to_i8x8(pack32(u16vec2(MMVQ_DATA_A_PACKED16[ib_a].qs[6], MMVQ_DATA_A_PACKED16[ib_a].qs[7])));
    d = float(MMVQ_DATA_A[ib_a].d);
}
#endif

#if defined(DATA_A_IQ1_S)
void repack8(uint ib, uint iqs, out i32vec4 out0, out i32vec4 out1) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];

    const uint qs16_0 = data_a_packed16[ib].qs[(4 * ib32 + 0) / 2];
    const uint qs16_1 = data_a_packed16[ib].qs[(4 * ib32 + 2) / 2];

    const uint qs0 = qs16_0 & 0xFF;
    const uint qs1 = qs16_0 >> 8;
    const uint qs2 = qs16_1 & 0xFF;
    const uint qs3 = qs16_1 >> 8;

    const uint hi0 = bitfieldExtract(qh, 3 * int(0), 3);
    const uint hi1 = bitfieldExtract(qh, 3 * int(1), 3);
    const uint hi2 = bitfieldExtract(qh, 3 * int(2), 3);
    const uint hi3 = bitfieldExtract(qh, 3 * int(3), 3);

    const int32_t grid0 = int32_t(iq1s_grid_gpu[qs0 | (hi0 << 8)]);
    const int32_t grid1 = int32_t(iq1s_grid_gpu[qs1 | (hi1 << 8)]);
    const int32_t grid2 = int32_t(iq1s_grid_gpu[qs2 | (hi2 << 8)]);
    const int32_t grid3 = int32_t(iq1s_grid_gpu[qs3 | (hi3 << 8)]);

    out0 = i32vec4((grid0 >> 0) & 0x0F0F0F0F,
                   (grid0 >> 4) & 0x0F0F0F0F,
                   (grid1 >> 0) & 0x0F0F0F0F,
                   (grid1 >> 4) & 0x0F0F0F0F);
    out1 = i32vec4((grid2 >> 0) & 0x0F0F0F0F,
                   (grid2 >> 4) & 0x0F0F0F0F,
                   (grid3 >> 0) & 0x0F0F0F0F,
                   (grid3 >> 4) & 0x0F0F0F0F);
}

vec2 get_dm(uint ib, uint iqs) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;

    const float d = float(data_a[ib].d);
    const float dl = d * float(2 * bitfieldExtract(qh, 12, 3) + 1);

    // the -1 cancels out the bias in iq1s_grid_gpu
    return FLOAT_TYPEV2(dl, dl * (delta - 1));
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;

    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    i32vec4 qs_a0;
    i32vec4 qs_a1;
    repack8(ib_k, iqs_k, qs_a0, qs_a1);

    const vec2 dm = get_dm(ib_k, iqs_k);

    q_sum += dotPacked4x8EXT(qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(dm.x) * float(q_sum) + float(dm.y) * float(cache_b_ds.y));
}
#endif

#if defined(DATA_A_IQ1_M)
FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a >> 3u;
    const uint ib32 = (ib_a & 7u) + iqs;
    const uint ib64 = ib32 >> 1u;

    const uint sc_lo = MMVQ_DATA_A_PACKED32[ib_k].scales[0];
    const uint sc_hi = MMVQ_DATA_A_PACKED32[ib_k].scales[1];
    const uint d_bits = ((sc_lo >> 12u) & 0xFu)
                      | ((sc_lo >> 24u) & 0xF0u)
                      | ((sc_hi >> 4u)  & 0xF00u)
                      | ((sc_hi >> 16u) & 0xF000u);
    const float d = float(unpackHalf2x16(d_bits).x);

    const uint qs32 = MMVQ_DATA_A_PACKED32[ib_k].qs[ib32];
    const uint qh16 = MMVQ_DATA_A_PACKED32[ib_k].qh[ib64] >> ((ib32 & 1u) * 16u);
    const uint sc   = ((ib64 & 2u) != 0u ? sc_hi : sc_lo) >> ((ib64 & 1u) * 16u);
    const int sc_shift = int((ib32 & 1u) * 6u);
    const int32_t dl0 = int32_t(2u * bitfieldExtract(sc, sc_shift,     3) + 1u);
    const int32_t dl1 = int32_t(2u * bitfieldExtract(sc, sc_shift + 3, 3) + 1u);

    int32_t pair0 = 0;
    [[unroll]] for (int l = 0; l < 2; ++l) {
        const uint qh = qh16 >> (4 * l);
        const uint qs = (qs32 >> (8 * l)) & 0xFFu;
        const int32_t grid = int32_t(iq1s_grid_gpu[qs | ((qh & 7u) << 8u)]);
        const int32_t q_sum = dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0])
                            + dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);
        const int32_t s4 = cache_b_sum4[l];
        // IQ1M_DELTA == 0.125 == 1/8; -1 cancels the +1 bias in iq1s_grid_gpu
        pair0 += 8 * (q_sum - s4) + (((qh & 8u) != 0u) ? -s4 : s4);
    }

    int32_t pair1 = 0;
    [[unroll]] for (int l = 2; l < 4; ++l) {
        const uint qh = qh16 >> (4 * l);
        const uint qs = (qs32 >> (8 * l)) & 0xFFu;
        const int32_t grid = int32_t(iq1s_grid_gpu[qs | ((qh & 7u) << 8u)]);
        const int32_t q_sum = dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0])
                            + dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);
        const int32_t s4 = cache_b_sum4[l];
        pair1 += 8 * (q_sum - s4) + (((qh & 8u) != 0u) ? -s4 : s4);
    }

    const int32_t total = dl0 * pair0 + dl1 * pair1;
    return FLOAT_TYPE(float(total) * (d * IQ1M_DELTA * float(cache_b_ds.x)));
}
#endif

#if defined(DATA_A_IQ2_XXS)
FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8u;
    const uint ib32 = (ib_a & 7u) + iqs;

    const float d = float(MMVQ_DATA_A[ib_k].d);
    const uint qs32 = pack32(u16vec2(
        MMVQ_DATA_A_PACKED16[ib_k].qs[4u * ib32 + 0u],
        MMVQ_DATA_A_PACKED16[ib_k].qs[4u * ib32 + 1u]));
    const uint signscale = pack32(u16vec2(
        MMVQ_DATA_A_PACKED16[ib_k].qs[4u * ib32 + 2u],
        MMVQ_DATA_A_PACKED16[ib_k].qs[4u * ib32 + 3u]));
    const float db = d * 0.25f * (0.5f + float(signscale >> 28u));

    int32_t q_sum = 0;
    [[unroll]] for (int l = 0; l < 4; ++l) {
        const uint qs = (qs32 >> (8u * uint(l))) & 0xFFu;
        const uint sign7 = bitfieldExtract(signscale, 7 * l, 7);
        const uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7u);
        const uvec2 g = iq2xxs_grid[qs];
        // Grid bytes are strictly in {8, 25, 43} (non-zero, <128), so (g ^ mask) + sb is exact int8 negation without byte carry.
        const uint sb0 = ((sign8 & 0xFu) * 0x00204081u) & 0x01010101u;
        const int32_t w0 = int32_t((g.x ^ (sb0 * 0xFFu)) + sb0);
        const uint sb1 = ((sign8 >> 4u) * 0x00204081u) & 0x01010101u;
        const int32_t w1 = int32_t((g.y ^ (sb1 * 0xFFu)) + sb1);
        q_sum += dotPacked4x8EXT(w0, cache_b_qs[2 * l + 0]);
        q_sum += dotPacked4x8EXT(w1, cache_b_qs[2 * l + 1]);
    }
    return FLOAT_TYPE(db * float(cache_b_ds.x) * float(q_sum));
}
#endif

#if defined(DATA_A_IQ2_XS)
FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8u;
    const uint ib32 = (ib_a & 7u) + iqs;

    const float d = float(MMVQ_DATA_A[ib_k].d);
    const uint scale_raw = uint(MMVQ_DATA_A[ib_k].scales[ib32]);
    const float db0 = d * (0.125f + 0.25f * float(scale_raw & 0xFu));
    const float db1 = d * (0.125f + 0.25f * float(scale_raw >> 4u));

    int32_t q_sum0 = 0;
    [[unroll]] for (int l = 0; l < 2; ++l) {
        const uint qs = uint(MMVQ_DATA_A[ib_k].qs[4u * ib32 + uint(l)]);
        const uint sign7 = qs >> 9u;
        const uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7u);
        const uvec2 g = iq2xs_grid[qs & 511u];
        const uint sb0 = ((sign8 & 0xFu) * 0x00204081u) & 0x01010101u;
        const int32_t w0 = int32_t((g.x ^ (sb0 * 0xFFu)) + sb0);
        const uint sb1 = ((sign8 >> 4u) * 0x00204081u) & 0x01010101u;
        const int32_t w1 = int32_t((g.y ^ (sb1 * 0xFFu)) + sb1);
        q_sum0 += dotPacked4x8EXT(w0, cache_b_qs[2 * l + 0]);
        q_sum0 += dotPacked4x8EXT(w1, cache_b_qs[2 * l + 1]);
    }
    int32_t q_sum1 = 0;
    [[unroll]] for (int l = 2; l < 4; ++l) {
        const uint qs = uint(MMVQ_DATA_A[ib_k].qs[4u * ib32 + uint(l)]);
        const uint sign7 = qs >> 9u;
        const uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7u);
        const uvec2 g = iq2xs_grid[qs & 511u];
        const uint sb0 = ((sign8 & 0xFu) * 0x00204081u) & 0x01010101u;
        const int32_t w0 = int32_t((g.x ^ (sb0 * 0xFFu)) + sb0);
        const uint sb1 = ((sign8 >> 4u) * 0x00204081u) & 0x01010101u;
        const int32_t w1 = int32_t((g.y ^ (sb1 * 0xFFu)) + sb1);
        q_sum1 += dotPacked4x8EXT(w0, cache_b_qs[2 * l + 0]);
        q_sum1 += dotPacked4x8EXT(w1, cache_b_qs[2 * l + 1]);
    }
    return FLOAT_TYPE(float(cache_b_ds.x) * (db0 * float(q_sum0) + db1 * float(q_sum1)));
}
#endif

#if defined(DATA_A_IQ2_S)
FLOAT_TYPE MMVQ_DOT_FN(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8u;
    const uint ib32 = (ib_a & 7u) + iqs;

    const float d = float(MMVQ_DATA_A[ib_k].d);
    const uint scale_raw = uint(MMVQ_DATA_A[ib_k].scales[ib32]);
    const float db0 = d * (0.125f + 0.25f * float(scale_raw & 0xFu));
    const float db1 = d * (0.125f + 0.25f * float(scale_raw >> 4u));
    const uint qh = uint(MMVQ_DATA_A[ib_k].qh[ib32]);

    const uint qs01 = uint(MMVQ_DATA_A_PACKED16[ib_k].qs[2u * ib32 + 0u]);
    const uint s01  = uint(MMVQ_DATA_A_PACKED16[ib_k].qs[16u + 2u * ib32 + 0u]);
    int32_t q_sum0 = 0;
    [[unroll]] for (int l = 0; l < 2; ++l) {
        const uint q_lo = (qs01 >> (8u * uint(l))) & 0xFFu;
        const uint q_hi = ((qh >> (2u * uint(l))) & 3u) << 8u;
        const uint sign8 = (s01 >> (8u * uint(l))) & 0xFFu;
        const uvec2 g = iq2s_grid[q_lo | q_hi];
        const uint sb0 = ((sign8 & 0xFu) * 0x00204081u) & 0x01010101u;
        const int32_t w0 = int32_t((g.x ^ (sb0 * 0xFFu)) + sb0);
        const uint sb1 = ((sign8 >> 4u) * 0x00204081u) & 0x01010101u;
        const int32_t w1 = int32_t((g.y ^ (sb1 * 0xFFu)) + sb1);
        q_sum0 += dotPacked4x8EXT(w0, cache_b_qs[2 * l + 0]);
        q_sum0 += dotPacked4x8EXT(w1, cache_b_qs[2 * l + 1]);
    }
    const uint qs23 = uint(MMVQ_DATA_A_PACKED16[ib_k].qs[2u * ib32 + 1u]);
    const uint s23  = uint(MMVQ_DATA_A_PACKED16[ib_k].qs[16u + 2u * ib32 + 1u]);
    int32_t q_sum1 = 0;
    [[unroll]] for (int l = 2; l < 4; ++l) {
        const uint q_lo = (qs23 >> (8u * uint(l - 2))) & 0xFFu;
        const uint q_hi = ((qh >> (2u * uint(l))) & 3u) << 8u;
        const uint sign8 = (s23 >> (8u * uint(l - 2))) & 0xFFu;
        const uvec2 g = iq2s_grid[q_lo | q_hi];
        const uint sb0 = ((sign8 & 0xFu) * 0x00204081u) & 0x01010101u;
        const int32_t w0 = int32_t((g.x ^ (sb0 * 0xFFu)) + sb0);
        const uint sb1 = ((sign8 >> 4u) * 0x00204081u) & 0x01010101u;
        const int32_t w1 = int32_t((g.y ^ (sb1 * 0xFFu)) + sb1);
        q_sum1 += dotPacked4x8EXT(w0, cache_b_qs[2 * l + 0]);
        q_sum1 += dotPacked4x8EXT(w1, cache_b_qs[2 * l + 1]);
    }
    return FLOAT_TYPE(float(cache_b_ds.x) * (db0 * float(q_sum0) + db1 * float(q_sum1)));
}
#endif
