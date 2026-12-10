// Shared clustered deferred main lighting implementation for two fullscreen
// pixel shaders that differ only in the sheen/fuzz BRDF path:
//   - 1cd9bc634417a981 (LARP_SHEEN_FUZZ = 0): standard PBR
//   - 78a7a69c077ecfdc (LARP_SHEEN_FUZZ = 1): PBR with Charlie sheen and fuzz
//
// Interface (matches the translated console pixel shaders):
//   - Root constants b0 space0 (12 dwords: ud2.x = table0, ud2.y = table1)
//   - Host descriptor tables t252 (slot table) and t253 (raw view shifts) space1
//   - Immediate samplers s0..s4 space0
//   - Input: SV_Position; Outputs: SV_Target0 (float4), SV_Target1 (uint)
//
// Register-pressure structure:
//   - Phase 1 decodes the minimal G-buffer state and evaluates direct sun
//     lighting + 12-tap bilateral sun shadow filtering before entering the
//     clustered local-light loop, keeping non-loop buffer/texture handles out
//     of the loop live set.
//   - Phase 2 walks the 3D light grid using wave-uniform scalarized bounds
//     (WaveActiveMin/WaveActiveMax/WaveActiveBitOr) with per-lane [my_lo, my_hi]
//     range gating and per-lane mask gating (`if ((lane_mask & bit_m) == 0u) continue;`),
//     so every lane evaluates its exact light set in ascending order independently
//     of hardware wave width even if out-of-range slices are non-zero.
//     Cold handles, light fields, underwater absorption, and Type-3 rectangular
//     Girard solid-angle edges are loaded/computed strictly on demand.
//   - Phase 3 factors the loop-invariant albedo LUT lookup out of the local
//     subsurface accumulator and evaluates caustics, IBL, bent-normal specular
//     occlusion, rim/selection highlights, and MRT packing after the loop.

#ifndef LARP_DEFERRED_LIGHTING_COMMON_INCLUDED
#define LARP_DEFERRED_LIGHTING_COMMON_INCLUDED

#ifndef LARP_SHEEN_FUZZ
#define LARP_SHEEN_FUZZ 0
#endif

// Interface: user data b0 space0 12 dwords
//   [dword 8 (ud2.x): table0 byte offset * 8; dword 9 (ud2.y): table1 byte offset * 8]
cbuffer RootCB : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
    uint4 ud2;
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0); // clamp linear (0x0092 / 0x14500000)
SamplerState s1 : register(s1, space0); // clamp linear mip (0x0092 / 0x18500000)
SamplerState s2 : register(s2, space0); // wrap  linear mip (0x0000 / 0x18500000)
SamplerState s3 : register(s3, space0); // border linear    (0x01b6 / 0x18500000)
SamplerState s4 : register(s4, space0); // clamp indirect   (0x0092 / brev(40))

struct PSOut {
    float4 rt0 : SV_Target0;
    uint   rt1 : SV_Target1;
};

static const uint DL_MAX_BYTE     = 2147483584u;
static const uint DL_MAX_CB_BASE  = 2147418112u;
static const uint DL_MAX_BIAS_IDX = 2097151u;

static uint load_slot(uint byte_addr) {
    return t_views.Load((byte_addr >> 5u) << 2u);
}

static ByteAddressBuffer open_cbv(uint base, uint off, out uint shift) {
    uint word = load_slot(base + off);
    bool in_heap = (word >> 31u) != 0u;
    shift = min(in_heap ? (word << 4u) : 0u, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

static ByteAddressBuffer open_raw(uint base, uint off, out uint shift) {
    uint word = load_slot(base + off);
    bool in_heap = (word >> 31u) != 0u;
    uint sh = in_heap ? (word << 4u) : t_shifts.Load(min(word, DL_MAX_BIAS_IDX) << 2u);
    shift = min(sh, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

static uint raw_addr(uint shift, uint off) {
    return min(shift + off, DL_MAX_BYTE);
}

static Texture1D<float4> open_tex1d_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<float4> open_tex2d_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<uint4> open_tex2d_u(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2DArray<float4> open_tex2d_arr_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture3D<uint4> open_tex3d_u(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Buffer<float4> open_tbuf_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<float4> open_bindless_2d(uint slot) {
    return ResourceDescriptorHeap[NonUniformResourceIndex(min(slot, TITLE_LIMIT))];
}

static TextureCube<float4> open_bindless_cube(uint slot) {
    return ResourceDescriptorHeap[NonUniformResourceIndex(min(slot, TITLE_LIMIT))];
}

static float mul_zs(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static float rcp_pos_inf(float x) {
    float r = rcp(x);
    return isinf(r) ? abs(r) : r;
}

static uint f32_to_f16_rtne(float val) {
    uint bits = asuint(val);
    uint sign = (bits >> 16u) & 0x8000u;
    uint mag  = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) {
        return sign | 0x7e00u | ((mag >> 13u) & 0x3ffu);
    }
    if (mag >= 0x47800000u) {
        return sign | 0x7c00u;
    }
    uint exp_b = max(mag & 0x7f800000u, 0x38800000u);
    float scaled = round(asfloat(mag) * asfloat(0x84000000u - exp_b)) * asfloat(exp_b - 0x05000000u);
    return sign | (f32tof16(scaled) & 0xffffu);
}

static float3 decode_oct12(float3 enc) {
    uint b0 = (uint)(255.0f * enc.x);
    uint b1 = (uint)(255.0f * enc.y);
    uint b2 = (uint)(255.0f * enc.z);
    uint p01 = (b1 << 8u) | b0;
    uint p24 = (b2 << 16u) | p01;
    float ox = mad(asfloat(0x3a000801u), (float)(p01 & 0xfffu), -1.0f);
    float oy = mad(asfloat(0x3a000801u), (float)((p24 >> 12u) & 0xfffu), -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    float inv_l = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(mul_zs(nx, inv_l), mul_zs(ny, inv_l), mul_zs(oz, inv_l));
}

static float3 water_darken_fixed(float3 c) {
    float3 s = sqrt(c);
    float3 den = mad(asfloat(0xbea8f5c4u), s, asfloat(0x40151eb8u));
    float3 num = mad(asfloat(0x40151eb8u), s, asfloat(0xbea8f5c4u));
    float3 r = saturate(float3(mul_zs(num.x, rcp(den.x)), mul_zs(num.y, rcp(den.y)), mul_zs(num.z, rcp(den.z))));
    return r * r;
}

static float fast_acos(float x) {
    float ax = saturate(abs(x));
    float p = mad(asfloat(0xbb8edf71u), ax, asfloat(0x3c9f7a3du));
    p = mad(p, ax, asfloat(0xbd38da84u));
    p = mad(p, ax, asfloat(0x3db42b3cu));
    p = mad(p, ax, asfloat(0xbe5bae85u));
    p = mad(p, ax, asfloat(0x3fc90fdbu));
    float s = sqrt(saturate(1.0f - ax));
    return (x < 0.0f) ? mad(-p, s, asfloat(0x40490fdbu)) : (p * s);
}

// Compute underwater absorption coefficient on demand (invoked only for submerged local lights).
static float3 eval_water_sigma(uint t0, uint t1, float3 pos_cam) {
    uint sh_t1_180, sh_t0_1620;
    ByteAddressBuffer b_t1_180  = open_cbv(t1, 0x0180u, sh_t1_180);
    ByteAddressBuffer b_t0_1620 = open_cbv(t0, 0x1620u, sh_t0_1620);
    float3 pos_w = pos_cam - asfloat(b_t1_180.Load3(raw_addr(sh_t1_180, 0xc0u)));

    float4 w_c0 = asfloat(b_t0_1620.Load4(raw_addr(sh_t0_1620, 0x730u)));
    uint   w_fl = asuint(w_c0.w);
    float4 w_c1 = asfloat(b_t0_1620.Load4(raw_addr(sh_t0_1620, 0x740u)));
    float3 abs_a = w_c0.xyz;
    float3 abs_b = w_c1.xyz;
    if ((w_fl & 8u) != 0u) {
        uint sh_1680;
        ByteAddressBuffer b_1680 = open_cbv(t0, 0x1680u, sh_1680);
        float4 b0 = asfloat(b_1680.Load4(raw_addr(sh_1680, 0x00u)));
        float4 b1 = asfloat(b_1680.Load4(raw_addr(sh_1680, 0x10u)));
        float2 uv_lo = float2((pos_w.x - b1.x) * rcp(b1.z), mad(-(pos_w.y - b1.y), rcp(b1.w), 1.0f));
        float2 uv_hi = float2((pos_w.x - b0.x) * rcp(b0.z), mad(-(pos_w.y - b0.y), rcp(b0.w), 1.0f));
        float4 s_e80 = open_tex2d_f(t0, 0x0e80u).SampleLevel(s0, uv_lo, 0.0f);
        float4 s_860 = open_tex2d_f(t0, 0x0860u).SampleLevel(s0, uv_hi, 0.0f);
        float4 s_138 = open_tex2d_f(t0, 0x1380u).SampleLevel(s0, uv_lo, 0.0f);
        float4 s_6e0 = open_tex2d_f(t0, 0x06e0u).SampleLevel(s0, uv_hi, 0.0f);
        float2 half_s = 0.5f * b1.zw;
        float2 d_box = saturate(abs((pos_w.xy - half_s) - b1.xy) * rcp(half_s));
        float ed = saturate(asfloat(0x40a00001u) * (max(d_box.x, d_box.y) + asfloat(0xbf4ccccdu)));
        float sm = (ed * ed) * mad(-2.0f, ed, 3.0f);
        float4 m_a = mad(sm, s_860 - s_e80, s_e80);
        float4 m_b = mad(sm, s_6e0 - s_138, s_138);
        abs_a = m_a.xyz * m_a.w;
        abs_b = m_b.xyz * m_b.w;
    }
    if ((w_fl & 40u) == 40u) {
        abs_a *= w_c0.xyz;
        abs_b *= w_c1.xyz;
    }
    if ((w_fl & 16u) != 0u) {
        float4 o0 = asfloat(b_t0_1620.Load4(raw_addr(sh_t0_1620, 0x700u)));
        float4 o1 = asfloat(b_t0_1620.Load4(raw_addr(sh_t0_1620, 0x710u)));
        abs_a = mad(o0.w, o0.xyz - abs_a, abs_a);
        abs_b = mad(o0.w, o1.xyz - abs_b, abs_b);
    }
    return max(abs_b, abs_a);
}

#if LARP_SHEEN_FUZZ
static float charlie_lambda_exp(float x, float alpha) {
    float om = 1.0f - alpha;
    float r  = mad(-om, om, 1.0f);
    float a  = mad(r, asfloat(0xc071bda0u), asfloat(0x41ca9893u));
    float b  = mad(r, asfloat(0x3f0169c0u), asfloat(0x4054c227u));
    float c  = mad(r, asfloat(0x3cf78ff0u), asfloat(0x3e2c0ad0u));
    float d  = mad(r, asfloat(0xbf3423b8u), asfloat(0xbfa31023u));
    float e  = asfloat(0x3f0a0470u) * r;

    float lx;
    if (x < 0.5f) {
        float t = rcp(mad(exp2(log2(x) * c), b, 1.0f));
        lx = mad(a, t, mad(d, x, e + asfloat(0xc09b826bu)));
    } else {
        float x1 = 1.0f - x;
        float t05 = rcp(mad(exp2(-c), b, 1.0f));
        float l05 = mad(a, t05, mad(asfloat(0xbeb423b8u), r, e + asfloat(0xc0afe46fu)));
        float t1  = rcp(mad(exp2(log2(x1) * c), b, 1.0f));
        float sub = mad(-d, x1, asfloat(0x409b826bu) - e);
        lx = mad(-a, t1, mad(2.0f, l05, sub));
    }
    return exp2(asfloat(0x3fb8aa3bu) * lx);
}
#endif

static float2 eval_caustics(
    uint t0, uint t1,
    float2 screen_dims, float2 pzw, float2 px_f,
    uint px_u, uint py_u,
    float lin_d, float3 n_base, float3 pos_w,
    uint4 g_raw, float4 m_a, float4 m_b, float2 c_scales)
{
    Texture2D<float4> tex_d = open_tex2d_f(t0, 0x0dc0u);
    uint max_x = (uint)(screen_dims.x - 1.0f);
    uint max_y = (uint)(screen_dims.y - 1.0f);
    uint bx0 = px_u & ~1u;
    uint by0 = py_u & ~1u;
    uint bx1 = min(max_x, bx0 + 2u);
    uint by1 = min(max_y, by0 + 2u);
    bx0 = min(max_x, bx0);
    by0 = min(max_y, by0);

    float d11 = tex_d.Load(int3(bx1, by1, 0)).x;
    float d00 = tex_d.Load(int3(bx0, by0, 0)).x;
    float d01 = tex_d.Load(int3(bx0, by1, 0)).x;
    float d10 = tex_d.Load(int3(bx1, by0, 0)).x;

    float pdiff = pzw.y - pzw.x;
    float pprod = pzw.y * pzw.x;
    float thresh = 0.125f * max(asfloat(0x3727c5acu), lin_d);
    float fx = frac(0.5f * px_f.x);
    float fy = frac(0.5f * px_f.y);
    float omx = 1.0f - fx;
    float omy = 1.0f - fy;

    float ld11 = abs(mad(pprod, rcp(mad(pdiff, d11, pzw.x)), -lin_d));
    float ld00 = abs(mad(pprod, rcp(mad(pdiff, d00, pzw.x)), -lin_d));
    float ld01 = abs(mad(pprod, rcp(mad(pdiff, d01, pzw.x)), -lin_d));
    float ld10 = abs(mad(pprod, rcp(mad(pdiff, d10, pzw.x)), -lin_d));

    float w11 = (ld11 < thresh) ? (fy * fx)   : 0.0f;
    float w00 = (ld00 < thresh) ? (omy * omx) : 0.0f;
    float w01 = (ld01 < thresh) ? (omx * fy)  : 0.0f;
    float w10 = (ld10 < thresh) ? (omy * fx)  : 0.0f;

    float4 q = saturate(asfloat(0x3c820821u) * float4((float)(g_raw.x & 63u), (float)(g_raw.y & 63u), (float)(g_raw.z & 63u), (float)(g_raw.w & 63u)));
    float inv_w = rcp((w01 + w11) + (w10 + w00));
    float q_acc = q.y * w11 + q.x * w01 + q.w * w00 + q.z * w10;
    float a_acc = m_a.y * w11 + m_a.x * w01 + m_a.w * w00 + m_a.z * w10;
    float b_acc = m_b.y * w11 + m_b.x * w01 + m_b.w * w00 + m_b.z * w10;

    float depth_c = saturate(mul_zs(q_acc, inv_w));
    float om_dc   = saturate(mad(-q_acc, inv_w, 1.0f));
    float ca_a    = saturate(mul_zs(a_acc, inv_w));
    float ca_b    = saturate(mul_zs(b_acc, inv_w));

    uint sh_t0_1640;
    ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);
    float2 p1e4 = asfloat(b_t0_1640.Load2(raw_addr(sh_t0_1640, 0x1e4u)));
    float tmp = depth_c + 0.2f;
    float f_att = mad(rcp(tmp * tmp), asfloat(0x3d23d70au), asfloat(0xbcea4a8cu));
    float w_mix = mad(p1e4.y, f_att - om_dc, om_dc);
    float out_a = (c_scales.x * ca_a) * w_mix;
    float out_b = c_scales.y * (om_dc * ca_b);

    if (out_a > 0.0f || out_b > 0.0f) {
        uint sh_t0_300, sh_t0_1620;
        ByteAddressBuffer b_t0_300  = open_raw(t0, 0x0300u, sh_t0_300);
        ByteAddressBuffer b_t0_1620 = open_cbv(t0, 0x1620u, sh_t0_1620);
        uint  f5f0 = b_t0_300.Load(raw_addr(sh_t0_300, 0x5f0u));
        float f608 = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x608u)));
        float s75c = asfloat(b_t0_1620.Load(raw_addr(sh_t0_1620, 0x75cu)));
        float4 s764 = asfloat(b_t0_1620.Load4(raw_addr(sh_t0_1620, 0x764u)));
        float sacc = asfloat(b_t0_1620.Load(raw_addr(sh_t0_1620, 0xaccu)));

        float fk = asfloat(0x40b2d2d8u) * (float)(f5f0 & 63u);
        float ign = frac(asfloat(0x4253ee82u) * frac(mad(asfloat(0x3d897143u), px_f.x + fk, asfloat(0x3bbf4590u) * (px_f.y + fk))));
        float3 wn = saturate(2.0f * (abs(n_base) - 0.5f));
        float t_xy = wn.x + wn.y;
        float t_sum = t_xy + wn.z;
        float pick = t_sum * ign;
        float z_proj = exp2(mad(-p1e4.x, depth_c, -0.5f)) * pos_w.z;
        float u0 = (pick < wn.x) ? pos_w.y : pos_w.x;
        float v0 = (pick < wn.x || pick < t_xy) ? z_proj : pos_w.y;

        float anim = asfloat(0x3cc391d1u) * f608;
        float2 uv_n = float2(asfloat(0x3d99999au) * (s764.x * u0), asfloat(0x3d99999au) * mad(s764.x, v0, anim));
        float2 d_off = open_tex2d_f(t0, 0x0a80u).SampleLevel(s2, uv_n, 0.0f).yz;
        float mip = max(0.0f, log2(mad(sacc * depth_c, s764.z, 1.0f)));
        Texture2D<float4> tex_ca = open_tex2d_f(t0, 0x1360u);
        float2 uv1 = float2((mad(s764.x, u0, 0.5f) - anim) - d_off.x, mad(s764.x, v0, 0.5f) - d_off.y);
        float2 uv2 = float2(mad(s764.x, u0, anim) + d_off.x, mad(s764.x, v0, d_off.y));
        float c_val = 0.5f * (tex_ca.SampleLevel(s2, uv1, mip).z + tex_ca.SampleLevel(s2, uv2, mip).z);
        float sc = s75c * c_val;
        return float2(sc * out_b, sc * out_a);
    }
    return float2(0.0f, 0.0f);
}

static void eval_pbr_brdf(
    float ndv, float ndl_d, float ldh_d, float ndl_s, float ldh_s, float ndh,
    float alpha, float vis_v, float solid_angle_r,
    float3 f0, float f90,
#if LARP_SHEEN_FUZZ
    float sheen_a, float sheen_lv, float sheen_dfg, float3 sheen_col,
    float fuzz_w42, float fuzz_g43, float fuzz_s44, float vdl_fuzz,
    out float hg_fuzz_out,
#endif
    out float3 diff_out, out float3 spec_out)
{
    float fv = 1.0f - ndv; float fv2 = fv * fv; float fv5 = (fv2 * fv2) * fv;
    float fl = 1.0f - ndl_d; float fl2 = fl * fl; float fl5 = (fl2 * fl2) * fl;
    float ldh2 = 2.0f * (ldh_d * ldh_d);
    float fd_k = mad(alpha, 0.5f, -1.0f);
#if LARP_SHEEN_FUZZ
    if (fuzz_s44 != 0.0f) fd_k = -0.5f;
#endif
    float fd_v = mad(fd_k, fv5, 1.0f);
    float fd_l = mad(fd_k, fl5, 1.0f);
    float fd_m = mad(fv5 * fl5, mad(ldh2, alpha, -1.0f), fv5 + fl5);
    float fd_base = fd_v * fd_l;
    float diff_scalar = mad(asfloat(0xbddc2d7du), alpha, asfloat(0x3ea2f983u)) * mad(fd_m, ldh2 * alpha, fd_base);

#if LARP_SHEEN_FUZZ
    hg_fuzz_out = 0.0f;
    if (fuzz_s44 > 0.0f) {
        diff_scalar *= fuzz_w42;
        float hg_den = exp2(1.5f * log2(mad(2.0f * fuzz_g43, vdl_fuzz, mad(fuzz_g43, fuzz_g43, 1.0f))));
        float hg_num = mad(asfloat(0xbf6ba0d0u), fuzz_g43, 1.0f) * (asfloat(0x3ea2f983u) * fuzz_s44) * fd_base;
        hg_fuzz_out = hg_num * mad(mad(-fuzz_g43, fuzz_g43, 1.0f), rcp(hg_den), 2.0f);
    }
#endif

    float a2 = alpha * alpha;
    float d_den = mad(alpha * ndh, alpha * ndh, mad(-ndh, ndh, 1.0f));
    float d_t   = mul_zs(alpha, rcp(d_den));
    float d_ggx = (asfloat(0x3ea2f983u) * (d_t * d_t)) * ndl_s;

    float vis_l = sqrt(mad(ndl_s * ndl_s, 1.0f - a2, a2));
    float v_ggx = mul_zs(0.5f, rcp(mad(vis_l, ndv, vis_v * ndl_s)));

    float a_num = a2 * (ldh_s + asfloat(0x3a83126fu));
    float a_norm = mul_zs(a_num, rcp(mad(0.25f * solid_angle_r, mad(3.0f, alpha, solid_angle_r), a_num)));
    float dv = (d_ggx * v_ggx) * a_norm;

    float fls = 1.0f - ldh_s; float fls2 = fls * fls; float fls5 = (fls2 * fls2) * fls;
    float3 F = mad(fls5, f90 - f0, f0);

    float pa = mad(alpha, asfloat(0x3f3bc212u), asfloat(0xc02784cbu));
    pa = mad(pa, alpha, asfloat(0x403168f1u));
    pa = mad(pa, alpha, asfloat(0xbe4fa051u));
    float pn = mad(ndl_s, asfloat(0x4090924fu), asfloat(0xc15b4140u));
    pn = mad(pn, ndl_s, asfloat(0x417e370du));
    pn = mad(pn, ndl_s, asfloat(0xc111d1a2u));
    pn = mad(pn, ndl_s, asfloat(0x404615a0u));
    float ms_k = rcp(mad((asfloat(0xbfbacd9fu) * ndl_s * pn) * alpha, pa, 1.0f)) - 1.0f;
    float3 spec_ggx = (dv * F) * mad(ms_k, f0, 1.0f);
    float3 diff_c   = (1.0f - F) * diff_scalar;

#if LARP_SHEEN_FUZZ
    float inv_sa = rcp(sheen_a);
    float sin2_h = mad(-ndh, ndh, 1.0f);
    float d_sh = (2.0f + inv_sa) * exp2((0.5f * inv_sa) * log2(sin2_h)) * (0.15915494f * ndl_s);
    float sh_ll = charlie_lambda_exp(ndl_s, sheen_a);
    float v_sh = rcp(max(asfloat(0x38d1b717u), (4.0f * ndv * ndl_s) * ((1.0f + sheen_lv) + sh_ll)));
    float sa2 = asfloat(0x3f8020c5u) * (sheen_a * sheen_a);
    float sh_norm = mul_zs(sa2, rcp(mad(0.25f * solid_angle_r, mad(3.0f, sheen_a, solid_angle_r), sa2)));
    float sh_brdf = (d_sh * v_sh) * sh_norm;

    float sh_max = max(max(sheen_col.x, sheen_col.y), sheen_col.z);
    float base_sc = max(0.0f, mad(-sh_max, sheen_dfg, 1.0f));
    spec_out = mad(spec_ggx, base_sc, sh_brdf * sheen_col);
    diff_out = diff_c * base_sc;
#else
    spec_out = spec_ggx;
    diff_out = diff_c;
#endif
}

PSOut main(float4 sv_pos : SV_Position) {
    const uint t0 = ud2.x;
    const uint t1 = ud2.y;

    const uint  px_u  = (uint)sv_pos.x;
    const uint  py_u  = (uint)sv_pos.y;
    const float fpx_c = (float)px_u + 0.5f;
    const float fpy_c = (float)py_u + 0.5f;

    // === Phase 1: Minimal G-Buffer decode + Camera-space geometry ===
    // State carried across Phase 2 (local light loop): n_base, f0, rough_b, pos_cam, view_i,
    // ndv, ao_max, v17_mask, desat_w, misc_flags, acc_diff, acc_spec (plus sheen/fuzz terms).
    // Non-loop descriptor handles are reopened on demand in Phase 3.
    float3 n_base;
    float3 f0;
    float  rough_b;
    float3 pos_cam;
    float3 view_i;
    float  ndv;
    float  ao_max;
    float  v17_mask;
    float  desat_w;
    uint   misc_flags; // bit 0: no_tint_flag, bit 1: is_sub1, bit 2..17: obj_id, bit 18..20: g_6c0&7
#if LARP_SHEEN_FUZZ
    float  rough_raw;
    float3 sheen_col;
    float  fuzz_w42;
    float  fuzz_g43;
    float  fuzz_s44;
    float  sheen_dfg_b;
#endif

    // Evaluate direct sun contribution in Phase 1 so sun/screen temporaries retire before Phase 2.
    float3 acc_diff = float3(0.0f, 0.0f, 0.0f);
    float3 acc_spec = float3(0.0f, 0.0f, 0.0f);
    {
        uint sh_t0_300, sh_t1_080, sh_t0_1640;
        ByteAddressBuffer b_t0_300  = open_raw(t0, 0x0300u, sh_t0_300);
        ByteAddressBuffer b_t1_080  = open_raw(t1, 0x0080u, sh_t1_080);
        ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);

        float4 g_norm = open_tex2d_f(t0, 0x1240u).Load(int3(px_u, py_u, 0));
        uint   g_6c0  = open_tex2d_u(t0, 0x06c0u).Load(int3(px_u, py_u, 0)).y;
        float4 g_fa0  = open_tex2d_f(t0, 0x0fa0u).Load(int3(px_u, py_u, 0));
        float4 g_bc0  = open_tex2d_f(t0, 0x0bc0u).Load(int3(px_u, py_u, 0));
        float  g_d    = abs(open_tex2d_f(t0, 0x0f80u).Load(int3(px_u, py_u, 0)).x);

        n_base = decode_oct12(g_norm.yzw);
        uint  obj_id   = (((uint)(255.0f * g_fa0.w)) << 8u) | ((uint)(255.0f * g_fa0.z));
        float indoor_f = (((g_6c0 >> 3u) & 1u) == 1u) ? 1.0f : 0.0f;
        f0 = (g_bc0.xyz * g_bc0.xyz) * mad(-g_bc0.xyz, g_bc0.xyz, 2.0f);
        float rough_r0 = 1.0f - g_norm.x;
#if LARP_SHEEN_FUZZ
        rough_raw = rough_r0;
#endif

        float4 c_screen = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x44u)));
        float4 r0 = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x10u)));
        float4 r1 = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x1cu)));
        float4 r2 = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x2cu)));

        float ndc_x = mad(fpx_c + fpx_c, c_screen.z, -1.0f);
        float ndc_y = mad(-(fpy_c + fpy_c), c_screen.w, 1.0f);
        float3 ray = float3(
            mad(r0.x, ndc_x, mad(ndc_y, r0.y, r0.z)),
            mad(r1.x, ndc_x, mad(ndc_y, r1.y, r1.z)),
            mad(r1.w, ndc_x, mad(ndc_y, r2.x, r2.y)));

        float2 pzw   = r2.zw;
        float  pdiff = pzw.y - pzw.x;
        float  pprod = pzw.y * pzw.x;
        float  lin_d = mul_zs(pprod, rcp(mad(pdiff, g_d, pzw.x)));
        pos_cam = lin_d * ray;

        float inv_ray = rsqrt(mad(ray.z, ray.z, mad(ray.x, ray.x, ray.y * ray.y)));
        view_i = inv_ray * ray;
        float v_dot_n = dot(view_i, n_base);
        ndv = max(asfloat(0x38d1b717u), abs(-v_dot_n));

        bool no_tint_flag = ((b_t0_300.Load(raw_addr(sh_t0_300, 0x70cu)) & 0x00200000u) == 0u);
        v17_mask = 0.0f;
        if (!no_tint_flag) {
            uint sub7 = g_6c0 & 7u;
            if (sub7 == 2u) {
                float g_alb_w = open_tex2d_f(t0, 0x0920u).Load(int3(px_u, py_u, 0)).w;
                v17_mask = (float)((((uint)(255.0f * g_alb_w)) >> 7u) & 1u);
            } else if (sub7 == 0u || (g_6c0 & 3u) == 1u) {
                uint sh_540, sh_0e0;
                ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
                ByteAddressBuffer b_0e0 = open_raw(t0, 0x00e0u, sh_0e0);
                uint inst = b_540.Load(raw_addr(sh_540, obj_id * 48u + 12u)) >> 16u;
                uint w24  = b_0e0.Load(raw_addr(sh_0e0, inst * 32u + 24u));
                v17_mask = asfloat(0x3b808081u) * (float)(w24 & 0xffu);
            }
        }
        misc_flags = (no_tint_flag ? 1u : 0u)
                   | (((g_6c0 & 3u) == 1u) ? 2u : 0u)
                   | ((obj_id & 0xffffu) << 2u)
                   | ((g_6c0 & 7u) << 18u);

        // Water depth check (only needed for f0 darkening & sheen roughness)
        uint2 vis_dims = b_t0_300.Load2(raw_addr(sh_t0_300, 0x384u));
        uint  vis_word = open_tex2d_u(t0, 0x07a0u).Load(int3(min(vis_dims.x - 1u, px_u), min(vis_dims.y - 1u, py_u >> 4u), 0)).x;
        float water_d  = 0.0f;
        if ((vis_word & (1u << (py_u & 15u))) != 0u) {
            uint sh_t1_180, sh_t0_1620;
            ByteAddressBuffer b_t1_180  = open_cbv(t1, 0x0180u, sh_t1_180);
            ByteAddressBuffer b_t0_1620 = open_cbv(t0, 0x1620u, sh_t0_1620);
            float cam_z = asfloat(b_t1_180.Load(raw_addr(sh_t1_180, 0xc8u)));
            float w_ovr = asfloat(b_t0_1620.Load(raw_addr(sh_t0_1620, 0x930u)));
            float w_z   = (w_ovr != -1.0f) ? w_ovr : asfloat(b_t0_1620.Load(raw_addr(sh_t0_1620, 0x74cu)));
            float wd0   = open_tex2d_f(t0, 0x1480u).Load(int3(px_u, py_u, 0)).x;
            float wd1   = open_tex2d_f(t0, 0x0a60u).Load(int3(px_u, py_u, 0)).x;
            float w_hit = asfloat(0xc47a0000u);
            if (wd0 > 0.0f || wd1 > 0.0f) {
                if (wd1 > wd0) {
                    w_hit = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x370u)));
                } else {
                    w_hit = mad(mul_zs(pprod, rcp(mad(pdiff, wd0, pzw.x))), ray.z, -cam_z);
                }
            }
            if (w_hit != asfloat(0xc47a0000u)) w_z = w_hit;
            water_d = max(max((cam_z - pos_cam.z) + w_z, 0.0f), asfloat(0x38d1b717u));
        }

#if LARP_SHEEN_FUZZ
        float4 g_13c0 = open_tex2d_f(t0, 0x13c0u).Load(int3(px_u, py_u, 0));
        float sheen_mask = 1.0f - g_fa0.y;
        sheen_col = g_13c0.xyz * sheen_mask;
        fuzz_w42  = 1.0f;
        fuzz_g43  = 0.0f;
        fuzz_s44  = 0.0f;
        if (g_bc0.w > 0.0f) {
            float u_f = saturate(sheen_mask * g_bc0.w);
            float a_f = 0.2f * u_f;
            float b_f = saturate(u_f + u_f);
            if (a_f > 0.0f) {
                float e_f = exp2(mad(b_f * b_f, asfloat(0x3dbb208eu), asfloat(0xbdc4f9d9u)) * rcp(max(asfloat(0x38d1b717u), a_f)));
                fuzz_s44 = (0.25f * e_f) * mad(e_f, e_f, 3.0f);
            }
            fuzz_w42 = mad(asfloat(0xbf19999au), b_f, 1.0f);
            fuzz_g43 = asfloat(0x3f666666u) * saturate(2.0f * (u_f - 0.5f));
            misc_flags |= (1u << 21u); // has_fuzz bit
        }
        float r_13c0 = g_13c0.w;
        if (water_d <= 0.0f) {
            uint sh_2c0_init;
            ByteAddressBuffer b_2c0_i = open_raw(t0, 0x02c0u, sh_2c0_init);
            uint  w_1c0 = b_2c0_i.Load(raw_addr(sh_2c0_init, 0x1c0u));
            float s_1ac = asfloat(b_2c0_i.Load(raw_addr(sh_2c0_init, 0x1acu)));
            float f_lo  = f16tof32(w_1c0);
            float inv_s = rcp_pos_inf(f16tof32(w_1c0 >> 16u) - f_lo);
            float tw    = saturate(-mul_zs(inv_s, f_lo));
            r_13c0 = 1.0f - min(asfloat(0x3f666666u), mad(s_1ac, tw, 1.0f - r_13c0));
        }
        rough_b = mad(r_13c0 - rough_raw, sheen_mask, rough_raw);
        sheen_dfg_b = open_tex2d_f(t0, 0x1080u).SampleLevel(s1, float2(ndv, rough_raw), 0.0f).w;
#else
        float4 c634 = asfloat(b_t0_300.Load4(raw_addr(sh_t0_300, 0x634u)));
        float rough_t = saturate(rough_r0 + c634.x);
        rough_b = mad(c634.z, c634.y - rough_t, rough_t);
#endif
        if (water_d > 0.0f) {
            f0 = water_darken_fixed(f0);
        }

        desat_w = 0.0f;
        if (obj_id != 0xffffu) {
            uint sh_540, sh_0e0;
            ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
            ByteAddressBuffer b_0e0 = open_raw(t0, 0x00e0u, sh_0e0);
            uint inst = b_540.Load(raw_addr(sh_540, obj_id * 48u + 12u)) >> 16u;
            uint fl4  = b_0e0.Load(raw_addr(sh_0e0, inst * 32u + 4u));
            if (((fl4 >> 2u) & 1u) == 1u) {
                desat_w = asfloat(b_t0_1640.Load(raw_addr(sh_t0_1640, 0x1ecu)));
            }
        }

        float ao_1400 = open_tex2d_f(t0, 0x1400u).Load(int3(px_u, py_u, 0)).x;
        ao_max = max(indoor_f, ao_1400);

        // 12-tap depth-aware bilateral sun shadow filter
        float sun_sh = 0.0f;
        if (b_t0_1640.Load(raw_addr(sh_t0_1640, 0x30u)) != 0u) {
            uint tw = ((uint)c_screen.x + 15u) >> 4u;
            uint th = ((uint)c_screen.y + 15u) >> 4u;
            uint tidx = (py_u >> 4u) * tw + (px_u >> 4u) + ((tw * th) << 1u);
            uint tflg = asuint(open_tbuf_f(t0, 0x0080u)[min(tidx, 134217727u)].x);
            Texture2D<float4> tex_sh = open_tex2d_f(t0, 0x0be0u);
            float sh0 = tex_sh.Load(int3(px_u, py_u, 0)).x;
            sun_sh = sh0 * sh0;
            if (((tflg >> 14u) & 1u) == 1u) {
                Texture2D<float4> tex_d = open_tex2d_f(t0, 0x0dc0u);
                // Soft linear bilateral weight across a 4x depth window to eliminate
                // frame-to-frame foliage shadow crawling under Low GI (suggested by @Blumlaut).
                float d_tol = max(asfloat(0x3b343958u) * 4.0f * g_d, 1e-6f);
                float w_sum = 1.0f;
                static const int2 offs[12] = {
                    int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1),
                    int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
                    int2(-4,  0), int2( 4,  0), int2( 0, -4), int2( 0,  4)
                };
                [loop]
                for (uint k = 0u; k < 12u; ++k) {
                    int3 c_k = int3((int)px_u + offs[k].x, (int)py_u + offs[k].y, 0);
                    float dk = tex_d.Load(c_k).x;
                    float sk = tex_sh.Load(c_k).x;
                    float w_k = saturate(1.0f - abs(dk - g_d) / d_tol);
                    if (w_k > 0.0f) {
                        sun_sh = mad(sk * sk, w_k, sun_sh);
                        w_sum += w_k;
                    }
                }
                sun_sh = mul_zs(sun_sh, rcp(w_sum));
            }
        }

        // Direct sun light, cloud shadow, and sky SH9
        if (sun_sh > 0.0f) {
            uint sh_t0_2c0, sh_t1_160, sh_t0_2a0, sh_t0_3a0, sh_t1_000, sh_t1_180;
            ByteAddressBuffer b_t0_2c0 = open_raw(t0, 0x02c0u, sh_t0_2c0);
            ByteAddressBuffer b_t1_160 = open_cbv(t1, 0x0160u, sh_t1_160);
            float4 cm0 = asfloat(b_t1_160.Load4(raw_addr(sh_t1_160, 0x210u)));
            float4 cm1 = asfloat(b_t1_160.Load4(raw_addr(sh_t1_160, 0x220u)));
            float4 cm2 = asfloat(b_t1_160.Load4(raw_addr(sh_t1_160, 0x230u)));
            float2 c_244 = asfloat(b_t0_2c0.Load2(raw_addr(sh_t0_2c0, 0x244u)));
            float cu = dot(cm0.xyz, pos_cam) + cm0.w;
            float cv = dot(cm1.xyz, pos_cam) + cm1.w;
            float cz = dot(cm2.xyz, pos_cam) + cm2.w;
            float2 c_ndc = abs(mad(float2(cu, cv), 2.0f, -1.0f));
            float3 cld_s = float3(0.0f, 0.0f, 0.0f);
            float  cld_edge = 1.0f;
            if (c_ndc.x <= 1.0f && c_ndc.y <= 1.0f) {
                cld_s = open_tex2d_f(t0, 0x0ea0u).SampleLevel(s0, float2(cu, cv), 1.0f).xyz;
                cld_edge = saturate(10.0f * (max(c_ndc.x, c_ndc.y) + asfloat(0xbf666666u)));
            }
            float cld_od = min(cld_s.z, max(0.0f, mad(cld_s.y, cz, -cld_s.x)));
            float cld_tr = saturate(exp2(asfloat(0xbfb8aa3bu) * cld_od) + c_244.y);
            float cld_vis = mad(c_244.x - cld_tr, cld_edge, cld_tr);

            ByteAddressBuffer b_t0_2a0 = open_raw(t0, 0x02a0u, sh_t0_2a0);
            ByteAddressBuffer b_t0_3a0 = open_raw(t0, 0x03a0u, sh_t0_3a0);
            ByteAddressBuffer b_t1_000 = open_raw(t1, 0x0000u, sh_t1_000);
            ByteAddressBuffer b_t1_180 = open_cbv(t1, 0x0180u, sh_t1_180);

            float2 c_sun_r = asfloat(b_t0_2c0.Load2(raw_addr(sh_t0_2c0, 0x118u)));
            float4 c_108   = asfloat(b_t0_2c0.Load4(raw_addr(sh_t0_2c0, 0x108u)));
            float4 c_7cc   = asfloat(b_t0_2c0.Load4(raw_addr(sh_t0_2c0, 0x7ccu)));
            float4 c_0ec   = asfloat(b_t0_2c0.Load4(raw_addr(sh_t0_2c0, 0x0ecu)));
            float4 c_110   = asfloat(b_t1_000.Load4(raw_addr(sh_t1_000, 0x110u)));
            float4 c_12c   = asfloat(b_t1_000.Load4(raw_addr(sh_t1_000, 0x12cu)));
            float  c_054   = asfloat(b_t0_3a0.Load(raw_addr(sh_t0_3a0, 0x54u)));
            float  c_2a0_8 = asfloat(b_t0_2a0.Load(raw_addr(sh_t0_2a0, 0x08u)));
            float4 c_148   = asfloat(b_t1_000.Load4(raw_addr(sh_t1_000, 0x148u)));

            float3 L_sun   = -c_110.xyz;
            float  ndl_sun = dot(L_sun, n_base);
            float  u_c80   = mad((ndl_sun < 0.0f) ? -sqrt(abs(ndl_sun)) : sqrt(abs(ndl_sun)), 0.5f, 0.5f);

            float2 sh_uv = mad(c_7cc.z, pos_cam.xy, c_7cc.xy);
            Texture2DArray<float4> tex_sh9 = open_tex2d_arr_f(t0, 0x0900u);
            float4 sh0 = tex_sh9.SampleLevel(s0, float3(sh_uv, 0.0f), 0.0f);
            float4 sh1 = tex_sh9.SampleLevel(s0, float3(sh_uv, 1.0f), 0.0f);
            float4 sh2 = tex_sh9.SampleLevel(s0, float3(sh_uv, 2.0f), 0.0f);
            float4 sh3 = tex_sh9.SampleLevel(s0, float3(sh_uv, 3.0f), 0.0f);
            float4 sh4 = tex_sh9.SampleLevel(s0, float3(sh_uv, 4.0f), 0.0f);
            float4 sh5 = tex_sh9.SampleLevel(s0, float3(sh_uv, 5.0f), 0.0f);
            float3 sh6 = tex_sh9.SampleLevel(s0, float3(sh_uv, 6.0f), 0.0f).xyz;

            float3 d_sh = c_0ec.xyz;
            float3 irr = asfloat(0x3f62dfcfu) * sh0.xyz
                       + (asfloat(0x3f82fc67u) * d_sh.z) * sh2.xyz
                       + (asfloat(0x3f82fc67u) * d_sh.y) * sh1.xyz
                       + (asfloat(0x3f82fc67u) * d_sh.x) * float3(sh0.w, sh1.w, sh2.w)
                       + (asfloat(0x3f5bab79u) * d_sh.y * d_sh.z) * sh4.xyz
                       + (asfloat(0x3f5bab79u) * d_sh.x * d_sh.z) * sh3.xyz
                       + (asfloat(0x3f5bab79u) * d_sh.x * d_sh.y) * sh5.xyz
                       + mad(asfloat(0x3f3e3d6fu), d_sh.z * d_sh.z, asfloat(0xbe7da73eu)) * sh6
                       + (asfloat(0x3edbab79u) * (d_sh.x * d_sh.x - d_sh.y * d_sh.y)) * float3(sh3.w, sh4.w, sh5.w);
            irr = max(0.0f, c_2a0_8 * irr) * c_108.z * rcp(max(asfloat(0x3a83126fu), cld_vis));

            float  pos_w_z = pos_cam.z - asfloat(b_t1_180.Load(raw_addr(sh_t1_180, 0xc8u)));
            float  h_1d    = exp2(0.25f * log2(asfloat(0x3903126fu) * pos_w_z));
            float3 tr_1d   = open_tex1d_f(t0, 0x1320u).SampleLevel(s0, h_1d, 0.0f).xyz;
            float3 ca_scr  = open_tex2d_f(t0, 0x0ca0u).SampleLevel(s1, c_screen.zw * float2(fpx_c, fpy_c), 0.0f).xyz;
            Texture2D<float4> tex_c80 = open_tex2d_f(t0, 0x0c80u);
#if LARP_SHEEN_FUZZ
            float2 c80_sun = tex_c80.SampleLevel(s0, float2(u_c80, 1.0f), 0.0f).xy;
            float  sun_area_d = c80_sun.x;
            float  sun_area_f = c80_sun.y;
#else
            float  sun_area_d = tex_c80.SampleLevel(s0, float2(u_c80, 1.0f), 0.0f).x;
#endif
            float3 sun_dir_c  = (c_054 * c_12c.xyz) * tr_1d;
            float3 sun_col    = mad(c_108.w * (1.0f - cld_vis), irr - sun_dir_c, sun_dir_c) * sun_sh * ca_scr;
            float3 sun_tint   = sun_col * mad(c_148.xyz - 1.0f, ao_max, 1.0f);
            float  sun_lum    = mad(asfloat(0x3d93a92au), sun_tint.z, mad(asfloat(0x3e59999au), sun_tint.x, asfloat(0x3f372474u) * sun_tint.y));
            float3 sun_spec_c = mad(desat_w, sun_lum - sun_tint, sun_tint);

            float3 refl_v  = view_i - (2.0f * v_dot_n) * n_base;
            float  r_dot_l = saturate(dot(refl_v, L_sun));
            float3 L_spec  = refl_v;
            if (r_dot_l < c_sun_r.y) {
                float3 perp  = mad(L_sun, -r_dot_l, refl_v);
                float  inv_p = rsqrt(dot(perp, perp));
                float3 dir_s = mad(c_sun_r.x * inv_p, perp, L_sun);
                L_spec = dir_s * rsqrt(dot(dir_s, dir_s));
            }

            float3 H_s = normalize(L_spec - view_i);
            float3 H_d = normalize(L_sun  - view_i);
            float ndl_d = saturate(ndl_sun);
            float ndl_s = saturate(dot(n_base, L_spec));
            float ldh_d = saturate(dot(L_sun, H_d));
            float ldh_s = saturate(dot(L_spec, H_s));
            float ndh   = saturate(dot(n_base, H_s));

            float sun_r_bias = mad(c_108.x - c_108.y, cld_vis, c_108.y);
            float r_use  = (sun_r_bias > 0.0f) ? mad(sun_r_bias, 1.0f - rough_b, rough_b) : rough_b;
            float a_use  = max(asfloat(0x3a83126fu), r_use * r_use);
            float vv_use = sqrt(mad(ndv * ndv, 1.0f - a_use * a_use, a_use * a_use));
            float f90    = saturate(16.5f * (f0.x + f0.y + f0.z));

            float3 d_brdf, s_brdf;
#if LARP_SHEEN_FUZZ
            float sr_use   = (sun_r_bias > 0.0f) ? mad(sun_r_bias, 1.0f - rough_raw, rough_raw) : rough_raw;
            float sa_use   = max(asfloat(0x3a83126fu), sr_use * sr_use);
            float slv_use  = charlie_lambda_exp(ndv, sa_use);
            float sdfg_use = (sun_r_bias > 0.0f) ? open_tex2d_f(t0, 0x1080u).SampleLevel(s1, float2(ndv, sr_use), 0.0f).w : sheen_dfg_b;
            float vdl_fuzz = dot(-view_i, L_sun);
            float hg_sun;
            eval_pbr_brdf(ndv, ndl_d, ldh_d, ndl_s, ldh_s, ndh, a_use, vv_use, c_sun_r.x, f0, f90,
                          sa_use, slv_use, sdfg_use, sheen_col, fuzz_w42, fuzz_g43, fuzz_s44, vdl_fuzz, hg_sun,
                          d_brdf, s_brdf);
            acc_diff = (d_brdf * sun_area_d + hg_sun * sun_area_f) * sun_tint;
            acc_spec = s_brdf * sun_spec_c;
#else
            eval_pbr_brdf(ndv, ndl_d, ldh_d, ndl_s, ldh_s, ndh, a_use, vv_use, c_sun_r.x, f0, f90,
                          d_brdf, s_brdf);
            acc_diff = (d_brdf * sun_area_d) * sun_tint;
            acc_spec = s_brdf * sun_spec_c;
#endif
        }
    }

    // Phase 2: Clustered local light loop
    // `acc_sss_raw` accumulates `one_m_f * sss_w` (times `sh_b` for sheen); multiplied by `alb_lut` in Phase 3.
    float3 acc_sss_raw = float3(0.0f, 0.0f, 0.0f);
    {
        Texture3D<uint4> tex_grid = open_tex3d_u(t1, 0x0140u);
        uint gx = (uint)(0.125f * fpx_c);
        uint gy = (uint)(0.125f * fpy_c);
        uint grid_hdr = tex_grid.Load(int4(gx, gy, 0, 0)).x;

        if (grid_hdr != 0xffffffffu) {
            uint my_lo = grid_hdr & 0xffffu;
            uint my_hi = grid_hdr >> 16u;
            uint w_lo = WaveActiveMin(my_lo);
            uint w_hi = WaveActiveMax(my_hi);

            if (w_lo <= w_hi) {
                uint sh_t0_360;
                ByteAddressBuffer b_t0_360 = open_raw(t0, 0x0360u, sh_t0_360);
                bool no_tint_flag = (misc_flags & 1u) != 0u;
                bool is_sub1      = (misc_flags & 2u) != 0u;
#if LARP_SHEEN_FUZZ
                bool has_fuzz     = ((misc_flags >> 21u) & 1u) != 0u;
#endif
                float f90 = saturate(16.5f * (f0.x + f0.y + f0.z));

                for (uint w = w_lo; w <= w_hi; ++w) {
                    uint lane_mask = (w >= my_lo && w <= my_hi)
                        ? tex_grid.Load(int4(gx, gy, w + 1u, 0)).x
                        : 0u;
                    uint wave_mask = WaveActiveBitOr(lane_mask);
                    while (wave_mask != 0u) {
                        uint bit   = firstbitlow(wave_mask);
                        uint bit_m = 1u << bit;
                        wave_mask ^= bit_m;
                        if ((lane_mask & bit_m) == 0u) continue;

                        uint l_idx  = (w << 5u) + bit;
                        uint l_base = l_idx << 9u;

                        // Step 2.1: Position, flag gating, and clipping planes
                        uint4 l_00 = b_t0_360.Load4(raw_addr(sh_t0_360, l_base));
                        uint4 l_10 = b_t0_360.Load4(raw_addr(sh_t0_360, l_base + 16u));
                        uint  l_fl24 = l_10.z;

                        float3 to_l = asfloat(l_00.xyz) - pos_cam;
                        float  vis_w = 0.0f;
                        bool pass_sub = is_sub1 || ((l_fl24 & 0x00020000u) == 0u);
                        if (pass_sub && !(is_sub1 && (((l_fl24 >> 26u) & 1u) == 1u))) {
                            float vw = 1.0f;
                            if (!no_tint_flag) {
                                if (((l_fl24 >> 22u) & 1u) == 1u) vw = v17_mask;
                                if (((l_fl24 >> 23u) & 1u) == 1u) vw = 1.0f - v17_mask;
                            }
                            if (((l_fl24 >> 20u) & 1u) == 1u) vw *= ao_max;
                            if (((l_fl24 >> 21u) & 1u) == 1u) vw *= (1.0f - ao_max);
                            if ((l_fl24 & 0x01000000u) != 0u) {
                                uint n_planes = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 60u)) >> 24u;
                                float pl_w = 1.0f;
                                for (uint pi = 0u; pi < n_planes; ++pi) {
                                    float4 pl = asfloat(b_t0_360.Load4(raw_addr(sh_t0_360, l_base + ((pi << 5u) | 16u) + 0x90u)));
                                    float pd = saturate(dot(pl.xyz, -to_l) + pl.w);
                                    pl_w *= pd * pd;
                                }
                                if (((l_fl24 >> 27u) & 1u) == 1u) pl_w = 1.0f - pl_w;
                                vw *= pl_w;
                            }
                            vis_w = vw;
                        }
                        if (vis_w == 0.0f) continue;

                        // Step 2.2: Tiled compressed shadow map lookup
                        uint  l_50_y  = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x54u));
                        uint  sh_slot = l_50_y & 0x1ffu;
                        float sh_att  = 1.0f;
                        if (sh_slot != 0x1ffu) {
                            uint sh_t1_060, sh_t0_1640_s;
                            ByteAddressBuffer b_t1_060   = open_raw(t1, 0x0060u, sh_t1_060);
                            ByteAddressBuffer b_t0_1640s = open_cbv(t0, 0x1640u, sh_t0_1640_s);
                            uint sh_mode_flag = b_t0_1640s.Load(raw_addr(sh_t0_1640_s, 0x88u));
                            int2 sh_off = asint(b_t1_060.Load2(raw_addr(sh_t1_060, sh_slot << 3u)));
                            int2 q = int2((int)fpx_c, (int)fpy_c) + sh_off;
                            uint sh_v = open_tex2d_u(t0, 0x0f20u).Load(int3(q.x / 8, q.y / 8, 0)).x;
                            uint mbit = sh_mode_flag & 1u;
                            float s_lo, s_hi;
                            if (sh_v <= 255u) {
                                float sc = (float)sh_v * rcp((mbit == 1u) ? 15.0f : 255.0f);
                                s_lo = sc; s_hi = sc;
                            } else {
                                uint sh_tile_w = b_t0_1640s.Load(raw_addr(sh_t0_1640_s, 0x50u));
                                uint tid  = sh_v - 256u;
                                uint ty   = tid / sh_tile_w;
                                uint tx   = tid - ty * sh_tile_w;
                                uint divx = mbit + 1u;
                                uint sx   = (uint)((int)fpx_c) / divx;
                                uint lx   = tx * ((mbit != 0u) ? 4u : 8u) + (sx & ((mbit != 0u) ? 3u : 7u));
                                uint ly   = (ty << 3u) + ((uint)((int)fpy_c) & 7u);
                                uint rawp = open_tex2d_u(t0, 0x1220u).Load(int3(lx, ly, 0)).x;
                                if (mbit == 0u) {
                                    float sc = asfloat(0x3b808081u) * (float)rawp;
                                    s_lo = sc; s_hi = sc;
                                } else {
                                    s_lo = asfloat(0x3d888889u) * (float)(rawp & 15u);
                                    s_hi = asfloat(0x3d888889u) * (float)((rawp >> 4u) & 15u);
                                }
                            }
                            sh_att = ((((uint)((int)fpx_c)) & 1u) == 1u) ? s_hi : s_lo;
                        }
                        uint  l_60_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x60u));
                        float vis_sh = mad(asfloat(0x3b808081u) * (sh_att - 1.0f), (float)(l_60_x >> 24u), 1.0f) * vis_w;
                        if (vis_sh == 0.0f) continue;

                        // Step 2.3: Roughness override and light orthonormal frame
                        uint  l_type  = l_fl24 >> 30u;
                        uint  l_40_w  = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x4cu));
                        float r_ovr   = asfloat(0x3b808081u) * (float)(l_40_w >> 24u);
                        float r_l     = (r_ovr > 0.0f) ? mad(r_ovr, 1.0f - rough_b, rough_b) : rough_b;
                        float a_l     = max(asfloat(0x3a83126fu), r_l * r_l);
                        float clod    = saturate(asfloat(0x3f8b2164u) * (r_l + asfloat(0xbda3d70au)));

                        uint4 l_20 = b_t0_360.Load4(raw_addr(sh_t0_360, l_base + 32u));
                        float3 l_dir_r = float3(f16tof32(l_10.y), f16tof32(l_10.y >> 16u), f16tof32(l_fl24));
                        float3 l_dir   = l_dir_r * rsqrt(dot(l_dir_r, l_dir_r));
                        float3 l_up_r  = float3(f16tof32(l_20.x), f16tof32(l_20.x >> 16u), f16tof32(l_20.y));
                        float3 l_up    = l_up_r * rsqrt(dot(l_up_r, l_up_r));
                        float  l_rad   = f16tof32(l_20.w);
                        float  l_len   = f16tof32(l_20.w >> 16u);
                        float  l_rad2  = l_rad * l_rad;

                        float s73_f = (float)((l_10.x >> 18u) & 15u);
                        if (l_type == 1u) {
                            uint sh_300_l;
                            ByteAddressBuffer b_300_l = open_raw(t0, 0x0300u, sh_300_l);
                            uint  c_7fc_raw = b_300_l.Load(raw_addr(sh_300_l, 0x7fcu));
                            float t_lod = saturate(f16tof32(c_7fc_raw) + l_rad * f16tof32(c_7fc_raw >> 16u));
                            clod = mad(t_lod, clod - sqrt(clod), sqrt(clod));
                        }
                        clod *= s73_f;

                        float  d2_l   = dot(to_l, to_l);
                        float  inv_dl = rsqrt(d2_l);
                        float3 L_c    = to_l * inv_dl;
                        float  ndl_c  = dot(n_base, L_c);
                        float  l_proj = dot(l_dir, to_l);
                        float3 refl_v = view_i - (2.0f * dot(view_i, n_base)) * n_base;

                        uint  l_30_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 48u));
                        float s42_f  = asfloat(b_t0_360.Load(raw_addr(sh_t0_360, l_base + 56u)));
                        uint  l_30_w = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 60u));
                        float s38_f  = asfloat(b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x58u)));
                        float v90_f  = f16tof32(l_00.w);
                        float v91_f  = f16tof32(l_30_w);
                        uint  gobo_slot   = l_30_x & 0x00ffffffu;
                        uint  cookie_slot = l_40_w & 0x00ffffffu;

                        float  diff_att = 0.0f;
                        float  spec_att = 0.0f;
                        float  solid_k  = 1.0f;
                        float  valid_l  = 0.0f;
                        float3 L_d_use  = L_c;
                        float3 L_s_use  = L_c;
                        float3 gobo_c   = float3(1.0f, 1.0f, 1.0f);
                        float3 cook_d   = float3(1.0f, 1.0f, 1.0f);
                        float3 cook_s   = float3(1.0f, 1.0f, 1.0f);
#if LARP_SHEEN_FUZZ
                        float  fuzz_att = 0.0f;
                        float3 L_fuzz   = L_c;
#endif

                        if (l_type == 1u) {
                            // Type 1: Spot / disk area light
                            uint  l_40_x   = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x40u));
                            float disk_off = asfloat(0x3b808081u) * (float)(l_40_x >> 24u);
                            float3 to_dc   = to_l + l_dir * disk_off;
                            float  d2_dc   = dot(to_dc, to_dc);
                            float  inv_dc  = rsqrt(d2_dc);
                            float  rad_r   = mul_zs(l_rad2, rcp(l_rad2 + d2_dc));
                            float  u_c80   = mad((ndl_c < 0.0f) ? -sqrt(abs(ndl_c)) : sqrt(abs(ndl_c)), 0.5f, 0.5f);
                            float  v_c80   = sqrt(saturate(mad(rsqrt(rad_r), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u))));
                            Texture2D<float4> tex_c80 = open_tex2d_f(t0, 0x0c80u);
#if LARP_SHEEN_FUZZ
                            float2 c80_v = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).xy;
#else
                            float  c80_x = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).x;
#endif
                            uint sh_t0_140;
                            ByteAddressBuffer b_t0_140 = open_raw(t0, 0x0140u, sh_t0_140);
                            float  c_clip = asfloat(b_t0_140.Load(raw_addr(sh_t0_140, l_idx << 3u)));
                            float3 perp_a = mad(-l_dir, -l_proj, -to_l);
                            float  d_perp = sqrt(dot(perp_a, perp_a));

                            float  cone_c = saturate(dot(l_dir, -L_c));
                            float  cone_t = saturate(mad(cone_c, f16tof32(l_10.w), f16tof32(l_10.w >> 16u)));
                            float  cone_s = (cone_t * cone_t) * (cone_t * cone_t) * mad(-2.0f, cone_t * cone_t, 3.0f) + mad(-cone_t, cone_t, cone_t);
                            uint   l_50_w = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x5cu));
                            uint   l_40_y = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x44u));
                            float  rad_t  = saturate(max(0.0f, -l_proj - f16tof32(l_50_w >> 16u)) * f16tof32(l_50_w));
                            float  r_lo   = f16tof32(l_40_y >> 16u);
                            float  r_hi   = f16tof32(l_40_y);
                            float  r_cur  = mad((r_hi - r_lo) * (rad_t * rad_t), mad(-2.0f, rad_t, 3.0f), r_lo);
                            float  p_edge = saturate(r_cur * d_perp);
                            float  p_fade = mad(-(p_edge * p_edge), mad(-2.0f, p_edge, 3.0f), 1.0f);

                            float  dist_f = saturate(mad(-v90_f * d2_l, v90_f * d2_l, 1.0f));
                            float  dist_a = (dist_f * dist_f) * ((-l_proj <= c_clip) ? vis_sh : 0.0f) * saturate(mad(v91_f, d2_l, s42_f));
                            float  spot_w = (dist_a * cone_t * cone_s) * p_fade;

                            float  r_dot_d = saturate(dot(l_dir, refl_v)) + asfloat(0x3a83126fu);
                            float3 r_proj  = mad(l_dir, -r_dot_d, refl_v);
                            float  t_hit   = mul_zs(dot(l_dir, to_dc), rcp(dot(l_dir, r_proj)));
                            float3 hit_v   = mad(r_proj, t_hit, -to_dc);
                            float  k_rad   = saturate(l_rad * rsqrt(dot(hit_v, hit_v)));
                            float3 spec_v  = mad(k_rad, hit_v, to_dc);
                            float  inv_sp  = rsqrt(dot(spec_v, spec_v) + asfloat(0x358637bdu));

                            L_d_use  = to_dc * inv_dc;
                            L_s_use  = spec_v * inv_sp;
                            solid_k  = inv_sp;
                            spec_att = (inv_sp * inv_sp) * spot_w;
                            valid_l  = (s38_f * rad_r) * spot_w;
#if LARP_SHEEN_FUZZ
                            diff_att = valid_l * c80_v.x;
                            fuzz_att = valid_l * c80_v.y;
                            if (has_fuzz) {
                                float  f_d  = saturate(mad(dot(l_dir, view_i), asfloat(0x3f8ccccdu), 0.2f)) + asfloat(0x3a83126fu);
                                float3 f_pr = mad(l_dir, -f_d, view_i);
                                float  f_t  = mul_zs(dot(l_dir, to_dc), rcp(dot(l_dir, f_pr)));
                                float3 f_hv = mad(f_pr, f_t, -to_dc);
                                float  f_k  = saturate(l_rad * rsqrt(dot(f_hv, f_hv)));
                                float3 f_sv = mad(f_k, f_hv, to_dc);
                                float  f_l2 = dot(f_sv, f_sv);
                                L_fuzz = (f_l2 > asfloat(0x38d1b717u)) ? (f_sv * rsqrt(f_l2)) : L_c;
                            }
#else
                            diff_att = valid_l * c80_x;
#endif
                            if (gobo_slot != 0u) {
                                float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                        l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                        l_up.y * l_dir.x - l_up.x * l_dir.y);
                                uint  l_70_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x70u));
                                float g_z    = f16tof32(l_20.z >> 16u) * dot(l_dir, L_c);
                                float g_s    = f16tof32(l_20.z);
                                float inv_gz = rcp(g_z);
                                float g_u    = (g_s * dot(l_right, L_c)) * inv_gz;
                                float g_v    = (g_s * dot(l_up,    L_c)) * inv_gz;
                                float2 g_sc  = 0.5f * float2(f16tof32(l_70_x), f16tof32(l_70_x >> 16u));
                                gobo_c = open_bindless_2d(gobo_slot).SampleLevel(s3, float2(mad(g_sc.x, g_u, 0.5f), mad(-g_sc.y, g_v, 0.5f)), 0.0f).xyz;
                            }
                            if (cookie_slot != 0u) {
                                float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                        l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                        l_up.y * l_dir.x - l_up.x * l_dir.y);
                                uint  l_50_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x50u));
                                uint2 l_70yz = b_t0_360.Load2(raw_addr(sh_t0_360, l_base + 0x74u));
                                float s74_f  = f16tof32(l_50_x);
                                float s50_f  = f16tof32(l_70yz.x);
                                float s51_f  = f16tof32(l_70yz.x >> 16u);
                                float s36_f  = f16tof32(l_70yz.y);
                                float s49_f  = f16tof32(l_70yz.y >> 16u);
                                Texture2D<float4> t_ck = open_bindless_2d(cookie_slot);
                                float d_off_c = -l_proj - disk_off;
                                float inv_1p  = rcp(1.0f + d_off_c);
                                float ck_lod  = s73_f * saturate(d_off_c * s74_f);
                                float2 uv_d = float2(mad(s50_f * dot(l_right, -to_dc), inv_1p, s36_f),
                                                     mad(-(s51_f * dot(l_up,  -to_dc)), inv_1p, s49_f));
                                float2 uv_s = float2(mad(dot(l_right, hit_v), s50_f, s36_f),
                                                     mad(-dot(l_up,   hit_v), s51_f, s49_f));
                                cook_d = t_ck.SampleLevel(s1, uv_d, ck_lod).xyz;
                                cook_s = t_ck.SampleLevel(s1, uv_s, clod).xyz;
                            }
                        } else if (l_type == 2u) {
                            // Type 2: Capsule / tube area light
                            float3 seg_v = l_len * l_dir;
                            float3 p0_o  = to_l - 0.5f * seg_v; // seg_0 - pos_cam
                            float  t_seg = saturate(dot(seg_v, -p0_o) * rcp(dot(seg_v, seg_v)));
                            float3 to_cl = mad(t_seg, seg_v, p0_o);
                            float  d2_cl = dot(to_cl, to_cl);
                            float  inv_cl = rsqrt(d2_cl);
                            float3 L_cl  = to_cl * inv_cl;
                            float  ndl_cl = dot(n_base, L_cl);
                            float  rad_r = mul_zs(l_rad2, rcp(d2_cl));
                            float  u_c80 = mad((ndl_cl < 0.0f) ? -sqrt(abs(ndl_cl)) : sqrt(abs(ndl_cl)), 0.5f, 0.5f);
                            float  v_c80 = sqrt(saturate(mad(rsqrt(rad_r), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u))));
                            Texture2D<float4> tex_c80 = open_tex2d_f(t0, 0x0c80u);
#if LARP_SHEEN_FUZZ
                            float2 c80_v = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).xy;
#else
                            float  c80_x = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).x;
#endif
                            float3 rv_b  = mad(L_cl - refl_v, a_l * a_l, refl_v);
                            float  rv_s  = dot(seg_v, rv_b);
                            float  t_sp  = saturate(mad(rv_s, dot(rv_b, p0_o), -dot(seg_v, p0_o)) * rcp(mad(-rv_s, rv_s, l_len * l_len)));
                            float3 cp_l  = mad(t_sp, seg_v, p0_o);
                            float3 per_s = mad(dot(cp_l, rv_b), rv_b, -cp_l);
                            float  k_sp  = saturate(l_rad * rsqrt(dot(per_s, per_s) + asfloat(0x38d1b717u)));
                            float3 sp_v  = mad(k_sp, per_s, cp_l);
                            float  inv_sp = rsqrt(dot(sp_v, sp_v) + asfloat(0x38d1b717u));

                            float  dist_f = saturate(mad(-v90_f * d2_cl, v90_f * d2_cl, 1.0f));
                            float  cap_w  = (dist_f * dist_f) * vis_sh * saturate(mad(d2_cl, v91_f, s42_f));

                            L_d_use  = L_cl;
                            L_s_use  = sp_v * inv_sp;
                            solid_k  = inv_sp;
                            spec_att = (inv_sp * inv_sp) * cap_w;
                            valid_l  = (s38_f * rad_r) * cap_w;
#if LARP_SHEEN_FUZZ
                            diff_att = valid_l * c80_v.x;
                            fuzz_att = valid_l * c80_v.y;
                            if (has_fuzz) {
                                float  fv_s = dot(-view_i, seg_v);
                                float  t_f  = saturate(mad(fv_s, dot(p0_o, -view_i), -dot(seg_v, p0_o)) * rcp(mad(-fv_s, fv_s, l_len * l_len)));
                                float3 cf   = mad(t_f, seg_v, p0_o);
                                float3 pf   = mad(dot(-view_i, cf), -view_i, -cf);
                                float  kf   = saturate(l_rad * rsqrt(dot(pf, pf)));
                                float3 sf   = mad(kf, pf, cf);
                                L_fuzz = sf * rsqrt(dot(sf, sf));
                            }
#else
                            diff_att = valid_l * c80_x;
#endif
                            if (gobo_slot != 0u || cookie_slot != 0u) {
                                float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                        l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                        l_up.y * l_dir.x - l_up.x * l_dir.y);
                                float  t_off  = asfloat(0x3b808081u) * (float)(l_30_x >> 24u);
                                float3 p_cb   = mad(t_off, to_l - to_cl, to_cl);
                                float3 cb_dir = float3(dot(l_right, p_cb), -dot(l_up, p_cb), dot(l_dir, p_cb));
                                if (gobo_slot != 0u) {
                                    gobo_c = open_bindless_cube(gobo_slot).SampleLevel(s0, cb_dir, 0.0f).xyz;
                                }
                                if (cookie_slot != 0u) {
                                    TextureCube<float4> t_ck = open_bindless_cube(cookie_slot);
                                    cook_d = t_ck.SampleLevel(s2, cb_dir, 40.0f * l_rad).xyz;
                                    float3 sp_dir = (sp_v - (k_sp * per_s) * r_l) * inv_sp;
                                    float  b_dot  = dot(sp_dir, cp_l);
                                    float  t_int  = b_dot - sqrt(mad(b_dot, b_dot, l_rad2 - dot(cp_l, cp_l)));
                                    float3 hit_p  = mad(t_int, sp_dir, -to_l);
                                    float3 cb_s   = float3(-dot(l_right, hit_p), dot(l_up, hit_p), -dot(l_dir, hit_p));
                                    cook_s = t_ck.SampleLevel(s2, cb_s, clod).xyz;
                                }
                            }
                        } else if (l_type == 0u) {
                            // Type 0: Sphere / point area light
                            float  rad_r = mul_zs(l_rad2, rcp(d2_l));
                            float  u_c80 = mad((ndl_c < 0.0f) ? -sqrt(abs(ndl_c)) : sqrt(abs(ndl_c)), 0.5f, 0.5f);
                            float  v_c80 = sqrt(saturate(mad(rsqrt(rad_r), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u))));
                            Texture2D<float4> tex_c80 = open_tex2d_f(t0, 0x0c80u);
#if LARP_SHEEN_FUZZ
                            float2 c80_v = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).xy;
#else
                            float  c80_x = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).x;
#endif
                            float3 per_s = mad(dot(to_l, refl_v), refl_v, -to_l);
                            float  k_sp  = saturate(l_rad * rsqrt(dot(per_s, per_s)));
                            float3 sp_v  = mad(k_sp, per_s, to_l);
                            float  inv_sp = rsqrt(dot(sp_v, sp_v));

                            float  dist_f = saturate(mad(-v90_f * d2_l, v90_f * d2_l, 1.0f));
                            float  sph_w  = (dist_f * dist_f) * vis_sh * saturate(mad(v91_f, d2_l, s42_f));

                            L_d_use  = L_c;
                            L_s_use  = sp_v * inv_sp;
                            solid_k  = inv_sp;
                            spec_att = (inv_sp * inv_sp) * sph_w;
                            valid_l  = (s38_f * rad_r) * sph_w;
#if LARP_SHEEN_FUZZ
                            diff_att = valid_l * c80_v.x;
                            fuzz_att = valid_l * c80_v.y;
                            if (has_fuzz) {
                                float3 pf = mad(dot(-view_i, to_l), -view_i, -to_l);
                                float  kf = saturate(l_rad * rsqrt(dot(pf, pf)));
                                float3 sf = mad(kf, pf, to_l);
                                L_fuzz = sf * rsqrt(dot(sf, sf));
                            }
#else
                            diff_att = valid_l * c80_x;
#endif
                            if (gobo_slot != 0u || cookie_slot != 0u) {
                                float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                        l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                        l_up.y * l_dir.x - l_up.x * l_dir.y);
                                float3 cb_dir = float3(dot(l_right, L_c), -dot(l_up, L_c), dot(l_dir, L_c));
                                if (gobo_slot != 0u) {
                                    gobo_c = open_bindless_cube(gobo_slot).SampleLevel(s0, cb_dir, 0.0f).xyz;
                                }
                                if (cookie_slot != 0u) {
                                    TextureCube<float4> t_ck = open_bindless_cube(cookie_slot);
                                    cook_d = t_ck.SampleLevel(s2, cb_dir, 40.0f * l_rad).xyz;
                                    float3 sp_dir = mad(L_c - L_s_use, r_l, L_s_use);
                                    float  b_dot  = dot(sp_dir, to_l);
                                    float  t_int  = b_dot - sqrt(mad(b_dot, b_dot, l_rad2 - d2_l));
                                    float3 hit_p  = mad(t_int, sp_dir, -to_l);
                                    float3 cb_s   = float3(-dot(l_right, hit_p), dot(l_up, hit_p), -dot(l_dir, hit_p));
                                    cook_s = t_ck.SampleLevel(s2, cb_s, clod).xyz;
                                }
                            }
                        } else {
                            // Type 3: Rectangular area light (streaming Girard solid angle)
                            if (l_proj < 0.0f) {
                                float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                        l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                        l_up.y * l_dir.x - l_up.x * l_dir.y);
                                float w_h = l_rad;
                                float h_h = l_len;
                                float p_u = dot(l_up,    -to_l);
                                float p_r = dot(l_right, -to_l);
                                float cu_e = (p_u >= 0.0f) ? w_h : -w_h;
                                float cr_e = (p_r >= 0.0f) ? h_h : -h_h;

                                float3 e0 = normalize((-to_l) - p_r * l_right - cu_e * l_up);
                                float3 e1 = normalize((-to_l) - p_u * l_up    - cr_e * l_right);
                                float  a_u = dot(l_up,    e0) * ((p_u >= 0.0f) ? -1.0f : 1.0f);
                                float  a_r = dot(l_right, e1) * ((p_r >= 0.0f) ? -1.0f : 1.0f);
                                float  s_u = saturate(mad(a_u, f16tof32(l_10.w), f16tof32(l_10.w >> 16u)));
                                float  s_r = saturate(mad(a_r, f16tof32(l_20.z), f16tof32(l_20.z >> 16u)));

                                float  dist_f = saturate(mad(-v90_f * d2_l, v90_f * d2_l, 1.0f));
                                float  rect_w = ((vis_sh * saturate(mad(v91_f, d2_l, s42_f))) * mad(-2.0f, s_u, 3.0f) * mad(-2.0f, s_r, 3.0f))
                                              * ((dist_f * s_u * s_r) * (dist_f * s_u * s_r));

                                // Streaming 4-corner Girard solid angle (keeps only 2 corners and 2 edge normals live)
                                float3 ru = l_up * w_h;
                                float3 rr = l_right * h_h;
                                float3 c0 = normalize(to_l + ru + rr);
                                float3 c1 = normalize(to_l - ru + rr);
                                float3 n01 = normalize(cross(c0, c1));
                                float  pos_sum = saturate(dot(n_base, c0)) + saturate(dot(n_base, c1)) + 4.0f * saturate(ndl_c);
#if LARP_SHEEN_FUZZ
                                float  neg_sum = saturate(-dot(n_base, c0)) + saturate(-dot(n_base, c1));
#endif
                                float3 c2  = normalize(to_l - ru - rr);
                                float3 n12 = normalize(cross(c1, c2));
                                float  sa  = fast_acos(dot(n01, -n12));
                                float  d2c = dot(n_base, c2);
                                pos_sum += saturate(d2c);
#if LARP_SHEEN_FUZZ
                                neg_sum += saturate(-d2c);
#endif
                                float3 c3  = normalize(to_l + ru - rr);
                                float3 n23 = normalize(cross(c2, c3));
                                sa += fast_acos(dot(n12, -n23));
                                float  d3c = dot(n_base, c3);
                                pos_sum += saturate(d3c);
#if LARP_SHEEN_FUZZ
                                neg_sum += saturate(-d3c);
#endif
                                float3 n30 = normalize(cross(c3, c0));
                                sa = max(0.0f, sa + fast_acos(dot(n23, -n30)) + fast_acos(dot(n30, -n01)) - asfloat(0x40c90fdbu));

                                float  r_dot_d = saturate(dot(l_dir, refl_v)) + asfloat(0x3a83126fu);
                                float3 r_proj  = mad(l_dir, -r_dot_d, refl_v);
                                float  t_hit   = mul_zs(l_proj, rcp(dot(l_dir, r_proj)));
                                float3 hit_p   = mad(r_proj, t_hit, -to_l);
                                float  hu_raw  = dot(l_up,    hit_p);
                                float  hr_raw  = dot(l_right, hit_p);
                                float3 sp_v    = to_l + l_up * clamp(hu_raw, -w_h, w_h) + l_right * clamp(hr_raw, -h_h, h_h);
                                float  inv_sp  = rsqrt(dot(sp_v, sp_v) + asfloat(0x358637bdu));

                                L_s_use  = sp_v * inv_sp;
                                solid_k  = inv_sp;
                                spec_att = (inv_sp * inv_sp) * rect_w * saturate(-dot(l_dir, L_s_use));
                                valid_l  = (s38_f * rect_w) * sa;
                                diff_att = (asfloat(0x3d22f983u) * valid_l) * pos_sum;
#if LARP_SHEEN_FUZZ
                                fuzz_att = (asfloat(0x3da2f983u) * valid_l) * neg_sum;
                                if (has_fuzz) {
                                    float  f_d  = saturate(mad(dot(l_dir, view_i), asfloat(0x3f8ccccdu), 0.2f)) + asfloat(0x3a83126fu);
                                    float3 f_pr = mad(l_dir, -f_d, view_i);
                                    float  f_t  = mul_zs(l_proj, rcp(dot(l_dir, f_pr)));
                                    float3 f_hp = mad(f_pr, f_t, -to_l);
                                    float  fu   = clamp(dot(l_up,    f_hp), -w_h, w_h);
                                    float  fr   = clamp(dot(l_right, f_hp), -h_h, h_h);
                                    L_fuzz = normalize(to_l + l_up * fu + l_right * fr);
                                }
#endif
                                if (gobo_slot != 0u) {
                                    uint  l_50_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x50u));
                                    uint  l_70_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x70u));
                                    float s74_f  = f16tof32(l_50_x);
                                    float s28_f  = f16tof32(l_50_x >> 16u);
                                    float inv_den = 0.5f * rcp(1.0f - l_proj);
                                    float2 uv_g = float2(
                                        mad(f16tof32(l_70_x)       * (s28_f * p_r), inv_den, 0.5f),
                                        mad(-(f16tof32(l_70_x >> 16u) * (s74_f * p_u)), inv_den, 0.5f));
                                    gobo_c = open_bindless_2d(gobo_slot).SampleLevel(s0, uv_g, 0.0f).xyz;
                                }
                                if (cookie_slot != 0u) {
                                    uint  l_50_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x50u));
                                    uint2 l_70yz = b_t0_360.Load2(raw_addr(sh_t0_360, l_base + 0x74u));
                                    float s74_f  = f16tof32(l_50_x);
                                    float s28_f  = f16tof32(l_50_x >> 16u);
                                    float s50_f  = f16tof32(l_70yz.x);
                                    float s51_f  = f16tof32(l_70yz.x >> 16u);
                                    float s36_f  = f16tof32(l_70yz.y);
                                    float s49_f  = f16tof32(l_70yz.y >> 16u);
                                    Texture2D<float4> t_ck = open_bindless_2d(cookie_slot);
                                    float inv_1m = rcp(1.0f - l_proj);
                                    float ck_lod = s73_f * saturate((-0.5f * l_proj) * (s28_f + s74_f));
                                    float2 uv_d = float2(mad(s50_f * p_r, inv_1m, s36_f), mad(-(s51_f * p_u), inv_1m, s49_f));
                                    float2 uv_s = float2(mad(hr_raw, s50_f, s36_f), mad(-hu_raw, s51_f, s49_f));
                                    cook_d = t_ck.SampleLevel(s1, uv_d, ck_lod).xyz;
                                    cook_s = t_ck.SampleLevel(s1, uv_s, clod).xyz;
                                }
                            }
                        }

                        if (valid_l <= 0.0f) continue;

                        // Step 2.4: Light color, gobo tint, underwater absorption & PBR accumulate
                        uint sh_t0_3c0;
                        ByteAddressBuffer b_t0_3c0 = open_raw(t0, 0x03c0u, sh_t0_3c0);
                        float4 l_col4 = asfloat(b_t0_3c0.Load4(raw_addr(sh_t0_3c0, (l_10.x & 0x1ffu) << 4u)));
                        float3 l_rgb  = l_col4.xyz * l_col4.w;
                        uint   l_40_z = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x48u));
                        float  sss_k  = f16tof32((l_40_z << 5u) & 0x7fe0u);

                        if (gobo_slot != 0u) {
                            uint g_tint = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x40u)) & 0x00ffffffu;
                            if (g_tint != 0u) {
                                float3 gt = asfloat(0x3b808081u) * float3((float)(g_tint & 0xffu), (float)((g_tint >> 8u) & 0xffu), (float)((g_tint >> 16u) & 0xffu));
                                gobo_c = saturate(gt + (1.0f - gobo_c.y)) * gobo_c.x;
                            }
                            uint  l_30_y = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 52u));
                            float l_60_y = asfloat(b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x64u)));
                            float g_fade = saturate(mad(f16tof32(l_30_y), d2_l, l_60_y));
                            gobo_c = mad(g_fade, 1.0f - gobo_c, gobo_c);
                            l_rgb *= gobo_c;
                            sss_k = (asfloat(0x3eaaaaabu) * sss_k) * (gobo_c.x + gobo_c.y + gobo_c.z);
                        }

                        float3 abs_t = float3(1.0f, 1.0f, 1.0f);
                        if ((l_fl24 & 0x00040000u) != 0u) {
                            float3 water_sigma = eval_water_sigma(t0, t1, pos_cam);
                            abs_t = exp2((asfloat(0xbfb8aa3bu) * water_sigma) * sqrt(d2_l));
                            float up_l = max(-L_c.z, 0.0f);
                            abs_t *= (up_l * up_l) * up_l;
                        }

                        float3 l_d_col = abs_t * l_rgb;
                        float3 l_s_col = l_d_col;
                        if (cookie_slot != 0u) {
                            float  ck_str = asfloat(0x3b808081u) * (float)((l_50_y >> 9u) & 0xffu);
                            l_d_col *= mad(ck_str, cook_d - 1.0f, 1.0f);
                            l_s_col *= cook_s;
                        }
                        float ls_lum = mad(asfloat(0x3d93a92au), l_s_col.z, mad(asfloat(0x3e59999au), l_s_col.x, asfloat(0x3f372474u) * l_s_col.y));
                        l_s_col = mad(desat_w, ls_lum - l_s_col, l_s_col);

                        float3 H_d  = normalize(L_d_use - view_i);
                        float3 H_s  = normalize(L_s_use - view_i);
                        float ndl_d = saturate(dot(n_base, L_d_use));
                        float ndl_s = saturate(dot(n_base, L_s_use));
                        float ldh_d = saturate(dot(L_d_use, H_d));
                        float ldh_s = saturate(dot(L_s_use, H_s));
                        float ndh   = saturate(dot(n_base, H_s));

                        float vv_l    = sqrt(mad(ndv * ndv, 1.0f - a_l * a_l, a_l * a_l));
                        float solid_r = f16tof32(l_40_z >> 16u) * solid_k;
                        float sss_w   = (l_col4.w * diff_att) * sss_k;

                        float3 d_brdf, s_brdf;
#if LARP_SHEEN_FUZZ
                        float sr_l   = (r_ovr > 0.0f) ? mad(r_ovr, 1.0f - rough_raw, rough_raw) : rough_raw;
                        float sa_l   = max(asfloat(0x3a83126fu), sr_l * sr_l);
                        float slv_l  = charlie_lambda_exp(ndv, sa_l);
                        float sdfg_l = (r_ovr > 0.0f) ? open_tex2d_f(t0, 0x1080u).SampleLevel(s1, float2(ndv, sr_l), 0.0f).w : sheen_dfg_b;
                        float hg_l;
                        float vdl_f = dot(-view_i, L_fuzz);
                        eval_pbr_brdf(ndv, ndl_d, ldh_d, ndl_s, ldh_s, ndh, a_l, vv_l, solid_r, f0, f90,
                                      sa_l, slv_l, sdfg_l, sheen_col, fuzz_w42, fuzz_g43, fuzz_s44, vdl_f, hg_l,
                                      d_brdf, s_brdf);
                        float fz_s = (asfloat(0x3b808081u) * (float)((l_30_w >> 16u) & 0xffu)) * fuzz_att;
                        acc_diff = mad(mad(d_brdf, diff_att, hg_l * fz_s), l_d_col, acc_diff);
                        acc_spec = mad(s_brdf * spec_att, l_s_col, acc_spec);
                        float sh_m = max(max(sheen_col.x, sheen_col.y), sheen_col.z);
                        float sh_b = max(0.0f, mad(-sh_m, sdfg_l, 1.0f));
                        float fls  = 1.0f - ldh_s; float fls2 = fls * fls; float fls5 = (fls2 * fls2) * fls;
                        float3 one_m_f = 1.0f - mad(fls5, f90 - f0, f0);
                        acc_sss_raw = mad(one_m_f * sh_b, sss_w, acc_sss_raw);
#else
                        eval_pbr_brdf(ndv, ndl_d, ldh_d, ndl_s, ldh_s, ndh, a_l, vv_l, solid_r, f0, f90,
                                      d_brdf, s_brdf);
                        acc_diff = mad(d_brdf * diff_att, l_d_col, acc_diff);
                        acc_spec = mad(s_brdf * spec_att, l_s_col, acc_spec);
                        float fls = 1.0f - ldh_s; float fls2 = fls * fls; float fls5 = (fls2 * fls2) * fls;
                        float3 one_m_f = 1.0f - mad(fls5, f90 - f0, f0);
                        acc_sss_raw = mad(one_m_f, sss_w, acc_sss_raw);
#endif
                    }
                }
            }
        }
    }

    // Phase 3: Caustics, IBL, rim, bent-normal occlusion, selection highlight, and MRT pack
    uint sh_t1_080, sh_t1_180, sh_t0_1640, sh_t0_2a0;
    ByteAddressBuffer b_t1_080  = open_raw(t1, 0x0080u, sh_t1_080);
    ByteAddressBuffer b_t1_180  = open_cbv(t1, 0x0180u, sh_t1_180);
    ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);
    ByteAddressBuffer b_t0_2a0  = open_raw(t0, 0x02a0u, sh_t0_2a0);

    float4 c_screen = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x44u)));
    float2 pzw      = asfloat(b_t1_080.Load2(raw_addr(sh_t1_080, 0x34u)));
    float  g_d      = abs(open_tex2d_f(t0, 0x0f80u).Load(int3(px_u, py_u, 0)).x);
    float  lin_d    = mul_zs(pzw.y * pzw.x, rcp(mad(pzw.y - pzw.x, g_d, pzw.x)));
    float3 pos_w    = pos_cam - asfloat(b_t1_180.Load3(raw_addr(sh_t1_180, 0xc0u)));

    // Underwater caustics
    float2 c_scales  = asfloat(b_t0_1640.Load2(raw_addr(sh_t0_1640, 0x1d8u)));
    float  caust_ibl = 0.0f;
    if (c_scales.x > 0.0f || c_scales.y > 0.0f) {
        float2 uv_g = c_screen.zw * float2((float)px_u + 1.0f, (float)py_u + 1.0f);
        uint4 g_pk = asuint(open_tex2d_f(t1, 0x0120u).GatherRed(s0, uv_g));
        float4 m_a = saturate(asfloat(0x3d042108u) * float4((float)((g_pk.x >> 6u) & 31u), (float)((g_pk.y >> 6u) & 31u), (float)((g_pk.z >> 6u) & 31u), (float)((g_pk.w >> 6u) & 31u)));
        float4 m_b = saturate(asfloat(0x3d042108u) * float4((float)((g_pk.x >> 11u) & 31u), (float)((g_pk.y >> 11u) & 31u), (float)((g_pk.z >> 11u) & 31u), (float)((g_pk.w >> 11u) & 31u)));
        if (any(m_a > 0.0f) || any(m_b > 0.0f)) {
            float2 c_res = eval_caustics(t0, t1, c_screen.xy, pzw, float2((float)px_u, (float)py_u), px_u, py_u,
                                         lin_d, n_base, pos_w, g_pk, m_a, m_b, c_scales);
            caust_ibl = c_res.x;
            float caust_sun = c_res.y;
            if (caust_sun > 0.0f) {
                uint sh_t1_000, sh_t0_3a0;
                ByteAddressBuffer b_t1_000 = open_raw(t1, 0x0000u, sh_t1_000);
                ByteAddressBuffer b_t0_3a0 = open_raw(t0, 0x03a0u, sh_t0_3a0);
                float h_1d   = exp2(0.25f * log2(asfloat(0x3903126fu) * pos_w.z));
                float3 tr_1d = open_tex1d_f(t0, 0x1320u).SampleLevel(s0, h_1d, 0.0f).xyz;
                float3 c_12c = asfloat(b_t1_000.Load3(raw_addr(sh_t1_000, 0x12cu)));
                float3 c_110 = asfloat(b_t1_000.Load3(raw_addr(sh_t1_000, 0x110u)));
                float  c_054 = asfloat(b_t0_3a0.Load(raw_addr(sh_t0_3a0, 0x54u)));
                float  mz    = -c_110.z;
                float  ndl_c = saturate(dot(float3(-c_110.x, -c_110.y, -mz), n_base));
                float  om    = 1.0f - abs(-mz);
                float  om2   = om * om;
                float  fres  = mad(asfloat(0x3f7ae148u) * om, om2 * om2, asfloat(0x3ca3d70au));
                float  w_ca  = (asfloat(0x3ea2f983u) * caust_sun) * ndl_c * fres;
                acc_diff = mad((c_054 * c_12c) * tr_1d, w_ca, acc_diff);
            }
        }
    }

    // Multiply deferred loop-invariant `alb_lut` into `acc_sss_raw`
    float3 g_alb = open_tex2d_f(t0, 0x0920u).Load(int3(px_u, py_u, 0)).xyz;
    float3 acc_sss;
    {
        float lut_z  = max(0.0f, 15.0f * g_alb.z);
        float lut_z0 = floor(lut_z);
        float lut_zf = frac(lut_z);
        float lut_u  = mad(g_alb.x, asfloat(0x3d700000u), asfloat(0x3b000000u));
        float lut_v  = mad(g_alb.y, asfloat(0x3f700000u), asfloat(0x3d000000u));
        Texture2D<float4> tex_ba0 = open_tex2d_f(t0, 0x0ba0u);
        float3 lut_c0  = tex_ba0.SampleLevel(s1, float2(mad(asfloat(0x3d800000u), lut_z0, lut_u), lut_v), 0.0f).xyz;
        float3 lut_c1  = tex_ba0.SampleLevel(s1, float2(mad(asfloat(0x3d800000u), lut_z0 + 1.0f, lut_u), lut_v), 0.0f).xyz;
        float3 alb_lut = asfloat(0x3ea2f983u) * mad(lut_zf, lut_c1 - lut_c0, lut_c0);
#if LARP_SHEEN_FUZZ
        bool has_fuzz = ((misc_flags >> 21u) & 1u) != 0u;
        float3 sss_c  = (has_fuzz && fuzz_s44 > 0.0f) ? (fuzz_w42 * alb_lut) : alb_lut;
        acc_sss = acc_sss_raw * sss_c;
#else
        acc_sss = acc_sss_raw * alb_lut;
#endif
    }

    // Indirect Lighting (DFG LUT + IBL Diffuse/Specular + Optional Sheen IBL)
    float2 c_2a0  = asfloat(b_t0_2a0.Load2(raw_addr(sh_t0_2a0, 0x00u)));
    float2 uv_scr = c_screen.zw * float2(fpx_c, fpy_c);
    float  f90    = saturate(16.5f * (f0.x + f0.y + f0.z));
    float3 dfg    = open_tex2d_f(t0, 0x1080u).SampleLevel(s1, float2(ndv, rough_b), 0.0f).xyz;
    float3 ibl_diff_raw = open_tex2d_f(t0, 0x0fc0u).SampleLevel(s0, uv_scr, 0.0f).xyz;

    float3 f_env  = mad(dfg.x, f90 - f0, dfg.y * f0);
    float  ms_inv = rcp(dfg.y) - 1.0f;
    float3 f_ms   = mad(ms_inv, f0, 1.0f) * f_env;
    float3 kd_env = (1.0f - f_env) * dfg.z;

#if LARP_SHEEN_FUZZ
    bool has_sheen = (sheen_col.x > 0.0f || sheen_col.y > 0.0f || sheen_col.z > 0.0f);
    Texture2D<float4> tex_640 = open_tex2d_f(t0, 0x0640u);
    Texture2D<float4> tex_720 = open_tex2d_f(t0, 0x0720u);
    float3 ibl_spec_raw  = has_sheen ? tex_640.SampleLevel(s4, uv_scr, 0.0f).xyz : tex_720.SampleLevel(s4, uv_scr, 0.0f).xyz;
    float3 ibl_sheen_raw = has_sheen ? tex_720.SampleLevel(s4, uv_scr, 0.0f).xyz : tex_640.SampleLevel(s4, uv_scr, 0.0f).xyz;

    float3 ibl_s_sc  = c_2a0.x * ibl_spec_raw;
    float  ibl_s_lm  = mad(asfloat(0x3d93a92au), ibl_s_sc.z, mad(asfloat(0x3e59999au), ibl_s_sc.x, asfloat(0x3f372474u) * ibl_s_sc.y));
    float3 ibl_s_ds  = mad(desat_w, ibl_s_lm - ibl_s_sc, ibl_s_sc);

    float3 ibl_sh_sc = c_2a0.x * ibl_sheen_raw;
    float  ibl_sh_lm = mad(asfloat(0x3d93a92au), ibl_sh_sc.z, mad(asfloat(0x3e59999au), ibl_sh_sc.x, asfloat(0x3f372474u) * ibl_sh_sc.y));
    float3 ibl_sh_ds = mad(desat_w, ibl_sh_lm - ibl_sh_sc, ibl_sh_sc);

    float sh_m_b    = max(max(sheen_col.x, sheen_col.y), sheen_col.z);
    float sh_env_sc = max(0.0f, mad(-sh_m_b, sheen_dfg_b, 1.0f));

    float3 ind_diff = (c_2a0.x * (kd_env * ibl_diff_raw)) * sh_env_sc;
    float3 ind_spec = mad(sheen_dfg_b * sheen_col, ibl_sh_ds, (f_ms * ibl_s_ds) * sh_env_sc);
#else
    float3 ibl_spec_raw = open_tex2d_f(t0, 0x0720u).SampleLevel(s4, uv_scr, 0.0f).xyz;
    float3 ibl_s_sc = c_2a0.x * ibl_spec_raw;
    float  ibl_s_lm = mad(asfloat(0x3d93a92au), ibl_s_sc.z, mad(asfloat(0x3e59999au), ibl_s_sc.x, asfloat(0x3f372474u) * ibl_s_sc.y));
    float3 ibl_s_ds = mad(desat_w, ibl_s_lm - ibl_s_sc, ibl_s_sc);

    float3 ind_diff = c_2a0.x * (kd_env * ibl_diff_raw);
    float3 ind_spec = f_ms * ibl_s_ds;
#endif

    // Shared per-object inst/w4 lookup for Rim & Selection Pulse
    uint obj_id   = (misc_flags >> 2u) & 0xffffu;
    uint g_6c0_7  = (misc_flags >> 18u) & 7u;
    uint rim_flag = (misc_flags >> 1u) & 1u;
    uint obj_inst = 0u;
    uint obj_w4   = 0u;
    if (obj_id != 0xffffu) {
        uint sh_540, sh_0e0;
        ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
        ByteAddressBuffer b_0e0 = open_raw(t0, 0x00e0u, sh_0e0);
        obj_inst  = b_540.Load(raw_addr(sh_540, obj_id * 48u + 12u)) >> 16u;
        obj_w4    = b_0e0.Load(raw_addr(sh_0e0, obj_inst * 32u + 4u));
        rim_flag |= ((obj_w4 >> 1u) & 1u);
    }
    if (rim_flag != 0u) {
        uint sh_580;
        ByteAddressBuffer b_580 = open_raw(t0, 0x0580u, sh_580);
        float4 p90 = asfloat(b_580.Load4(raw_addr(sh_580, 0x90u)));
        float4 pa4 = asfloat(b_580.Load4(raw_addr(sh_580, 0xa4u)));
        float  p18 = asfloat(b_580.Load(raw_addr(sh_580, 0x18u)));
        float3 p00 = asfloat(b_580.Load3(raw_addr(sh_580, 0x00u)));
        float  r_d = mad(p90.z - p90.y, saturate(lin_d * rcp(p90.x)), p90.y);
        float  r_f = mad(pa4.y - pa4.x, exp2(p90.w * log2(saturate(1.0f - ndv))), pa4.x);
        float3 r_c = p00 * (p18 * ((saturate(pa4.z + n_base.z) * r_d) * r_f));
        ind_diff = mad(r_c, ind_diff, ind_diff);
        ind_spec = mad(r_c, ind_spec, ind_spec);
    }

    float3 tot_diff = mad(ind_diff, caust_ibl, ind_diff) + acc_diff;
    float3 tot_spec = ind_spec + acc_spec;

    // Bent-Normal Specular Cone Occlusion
    uint sh_t0_2c0;
    ByteAddressBuffer b_t0_2c0 = open_raw(t0, 0x02c0u, sh_t0_2c0);
    float bn_str = asfloat(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x228u)));
    if (bn_str > 0.0f && g_6c0_7 != 6u) {
        uint2 bn_dims = b_t0_1640.Load2(raw_addr(sh_t0_1640, 0x210u));
        uint  bx = (uint)((float)bn_dims.x * uv_scr.x);
        uint  by = (uint)((float)bn_dims.y * uv_scr.y);
        float3 bn_v  = mad(open_tex2d_f(t0, 0x10c0u).Load(int3(bx, by, 0)).xyz, 2.0f, -1.0f);
        float  bn_l2 = dot(bn_v, bn_v);
        float  bn_l  = saturate(sqrt(bn_l2));
        if (bn_l < 1.0f) {
            float3 refl_v = view_i - (2.0f * dot(view_i, n_base)) * n_base;
            float3 bn_dir = bn_v * rsqrt(bn_l2);
            float3 bn_mix = normalize(mad(n_base - bn_dir, bn_l, bn_dir));
            float  cos_a  = dot(bn_mix, refl_v) * rcp(max(asfloat(0x38d1b717u), bn_l));
            float  r_c    = max(0.1f, rough_b);
            float  ang_d  = abs(r_c - bn_l);
            float  den_a  = mad(asfloat(0x40490fdbu), r_c + bn_l, -(asfloat(0x40490fdbu) * ang_d));
            float  cone_c = mad(mad(cos_a * cos_a, asfloat(0xbf32b8b7u), asfloat(0xbf5f66e8u)), cos_a,
                                mad(ang_d, asfloat(0xc0490fdbu), asfloat(0x3fc90fdbu)));
            float  occ_0  = saturate(mad(-cone_c, rcp(den_a), 1.0f));
            float4 p44    = asfloat(b_t0_1640.Load4(raw_addr(sh_t0_1640, 0x44u)));
            float  occ_s  = saturate(mul_zs(rcp_pos_inf(p44.z - p44.y), occ_0 - p44.y));
            float  occ_w  = max(0.0f, mad(-p44.x, rough_b, bn_str));
            float  occ    = mad(occ_w, occ_s - 1.0f, 1.0f);
            tot_spec *= occ;
        }
    }

    tot_spec += acc_sss;

    // Interactive Object Selection Pulse Highlight
    if (obj_id != 0xffffu) {
        float p_m = (1.0f - asfloat(b_t0_1640.Load(raw_addr(sh_t0_1640, 0x1ecu)))) * (asfloat(0x3b808081u) * (float)(obj_w4 >> 24u));
        if (asuint(p_m) != 0u) {
            uint sh_0e0, sh_t0_300;
            ByteAddressBuffer b_0e0    = open_raw(t0, 0x00e0u, sh_0e0);
            ByteAddressBuffer b_t0_300 = open_raw(t0, 0x0300u, sh_t0_300);
            float  p_ph  = asfloat(b_0e0.Load(raw_addr(sh_0e0, obj_inst * 32u + 20u)));
            uint   p_ci  = (((obj_w4 >> 2u) & 14u) + 14u) * 16u;
            float3 p_col = asfloat(b_t0_1640.Load3(raw_addr(sh_t0_1640, p_ci)));
            float  t_608 = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x608u)));
            float4 pb0   = asfloat(b_t0_1640.Load4(raw_addr(sh_t0_1640, 0xb0u)));
            float4 pd0   = asfloat(b_t0_1640.Load4(raw_addr(sh_t0_1640, 0xd0u)));
            float  phase = (pos_w.x + p_ph) + pb0.x * t_608;
            float  s_val = abs(sin(asfloat(0x40c90fdbu) * (phase * 0.15915494f - trunc(phase * 0.15915494f))));
            float  wave  = s_val * rcp(max(asfloat(0x3c23d70au), mad(s_val, 1.0f - pd0.z, pd0.z)));
            float  fd    = mad(pd0.x, lin_d, pd0.y);
            float  fd_s  = saturate((fd * fd) * mad(-2.0f, fd, 3.0f));
            float  d_lum = max(0.2f, mad(asfloat(0x3d93a92au), tot_diff.z, mad(asfloat(0x3e59999au), tot_diff.x, asfloat(0x3f372474u) * tot_diff.y)));
            tot_spec = mad((p_col * p_m) * (wave * fd_s * pb0.w), d_lum, tot_spec);
        }
    }

    // Final Desaturation, Exposure & MRT0 (RGBA16F) + MRT1 (30-bit 3x10F uint) Pack
    float  dlum  = mad(asfloat(0x3d93a92au), tot_diff.z, mad(asfloat(0x3e59999au), tot_diff.x, asfloat(0x3f372474u) * tot_diff.y));
    float3 d_ds  = mad(desat_w, dlum - tot_diff, tot_diff) * c_2a0.y;
    float3 s_sc  = tot_spec * c_2a0.y;

    float  c_040 = asfloat(b_t0_1640.Load(raw_addr(sh_t0_1640, 0x40u)));
    float3 out_c = mad(d_ds, g_alb, s_sc);
    float3 lum_c = mad(c_040, d_ds, s_sc);
    float  out_a = mad(asfloat(0x3d93a92au), lum_c.z, mad(asfloat(0x3e59999au), lum_c.x, asfloat(0x3f372474u) * lum_c.y));

    uint hr = f32_to_f16_rtne(min(65504.0f, d_ds.x));
    uint hg = f32_to_f16_rtne(min(65504.0f, d_ds.y));
    uint hb = f32_to_f16_rtne(min(65504.0f, d_ds.z));
    uint pk = ((hr << 17u) & 0xffc00000u) | ((hg << 7u) & 0x003ff000u) | ((hb >> 3u) & 0x00000ffcu);

    PSOut o;
    o.rt0 = float4(out_c, out_a);
    o.rt1 = pk;
    return o;
}

#endif
