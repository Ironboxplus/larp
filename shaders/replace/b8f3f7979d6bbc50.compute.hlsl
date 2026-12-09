// b8f3f7979d6bbc50, compute: CS_WriteRasterClassificationResults_71bbdf9d_Wrapped. Sorts the screen's 16 x 16
// tiles into the lists of their classes: one thread a tile, 1024 a group (16 console waves of 64).
//
// Console-program provenance (addresses are the console program's listing, with the translation as reference):
//
// The tile: gid = (s6 << 10) + v0 (0x24; s6 the group, plus the first group of this part, Other(260)); its
// x = gid % s10 and y = gid / s10 (0x50-0xc4, the console's division by the reciprocal; s8, s9, s10 = dwords
// 0-2 of table 1 +0x60's constants, 0x2c-0x44). A thread with 16 x < f17 and 16 y < f18 (floats at bytes 68,
// 72 of table 1 +0x0, 0xa4, 0xdc-0xf4) and gid < s9 (0x10c) reads its word, element 2 s9 + gid of table 0
// +0x780's typed buffer (0x114, 0x124), and is live: the others leave EXEC for good (0x12c, 0x130), and a
// console wave with no live lane ends (0x134).
//
// Its classes (0x138-0x280), none unless bit 0 of the word is set: with A = !bit9 && (bit4 || bit 8 of s8),
//   bit1 == 0: bit11 ? (bit10 ? 15 : A ? 12 : 10) : (bit10 ? 6 : A ? 3 : 1)
//   bit1 == 1: bit11 ? (A ? (bit10 ? 14 : 11) : (bit10 ? 13 : 9)) : (A ? (bit10 ? 5 : 2) : (bit10 ? 4 : 0))
// and a second one, 18 + bit6 + (bit13 ? 2 : 0), when bit2 or bit13 is set; a mask of 25 bits (classes 0-24).
// Note: each live thread produces at most 2 disjoint classes: c0 in {0..6, 9..15} (14 classes) and optional
// c1 in {18..21} (4 classes); classes {7, 8, 16, 17, 22, 23, 24} are statically unreachable.
//
// The lists (0x28c-0x110c): on the console, thread 0, if live, clears group-shared dwords 0-799 (0x28c-0xf2c);
// a barrier (0xf34); per class c the console wave's count of its live lanes in c goes to dword c * 32 + w
// (w = v0 >> 6; the first live lane writes it, 0xf80-0xf9c) and each lane keeps the count of those below it
// (mbcnt, 0xf6c, 0xf7c); a barrier (0xfbc); thread 0, if live, makes the counts of each class exclusive sums
// over the 16 waves (0xfe8-0x1024) and puts the group's first element of class c, the dword at element s6,
// byte 4 c of table 1 +0x40, into dword 800 + c (0x1028-0x1048); a barrier (0x105c); then each live thread,
// per class c of its mask, stores (y << 8) | x | (word << 16) in the four components of table 0 +0x780's
// typed buffer at element (dword c of table 1 +0x20) + dword 800 + c + dword c * 32 + w + its count below
// (0x1060-0x110c). The program writes memory there alone.
//
// The interface is the translation's: user data b0 space0, 8 dwords (4: table 0, root parameter 0; 5: table 1,
// root parameter 1; 6: Other(260)); t252, t253 space1; views from the heap typed as the translation's handles
// (table 0 +0x780 RWBuffer<float4>, read .x and written whole; table 1 +0x0 a raw SRV; +0x20 and +0x40 raw
// UAVs, read only, their strides 8 and 100 the translation's, from the container's resource entries; +0x60 a
// constant view read as raw bytes, README "Descriptors"). [numthreads(1024, 1, 1)], wave-size parameterized via
// WaveGetLaneCount() (no [WaveSize(32)] attribute).
//
// What the translation had and this file does not (inherited from `main`'s listing breakdown):
// - its meetings: the barriers around each of thread 0's clears (0x2ac-0xf24) and each pass of its sums
//   (0xfe8-0x1024), and the exchanges of the two host waves of a console wave in each pass of the counts
//   (0xf3c-0xfb4). Here, `xch[18][129]` fuses the counts and prefix sums across 3 group-shared barriers.
// - its whole-group tests (WaveActiveAnyTrue and the exchange of the host waves' flags) for the console's
//   skips: each lane's own branch. 0xfc (the load) and 0x1090 (a class's store): no operation across lanes
//   between the branch and its target. 0x28c and 0xfc4: thread 0 alone ran the code they skip on the console.
//   0x134 (a console wave with no live lane ends; in the translation both its host waves return): here its
//   threads go on to the barriers but are not live, and every operation after 0x134 that crosses lanes
//   masks with `live` (via sentinel `k0/k1 = 255u`), so non-live threads add nothing, as lanes out of EXEC
//   add nothing on the console.
// - the first-lane read of the reciprocal (0x68; made from s10 alone at 0x44-0x64) and first-lane /
//   first-live-lane reads in the sums (0x1014): each lane computes from s10, and prefix sums run per class.
// - the guard of 4,096 passes on each loop. The loops' own stops: the counts at 25 classes (0xfb0
//   s_cmp_eq_u32 s5, 25), the sums at 16 waves (0xffc s_cmp_gt_u32 s10, 15) and 25 classes (0x1034), the
//   stores at 25 classes (0x1108); the reachable 18 classes are unrolled statically.
// - each slot read from its list at every use: read once, where the console loads the descriptor (table 1
//   +0x60 0x2c, table 0 +0x780 0x38, table 1 +0x0 0x80, table 1 +0x40 0xfc8, table 1 +0x20 0x1060), and the
//   shifts with them; table 0 +0x780 is one handle for the load (0x124) and the stores (0x10f4), as the
//   console's one descriptor s[12:15].
// - thread 0's clears and sums done by thread 0: here no 800-dword clear is needed because each wave writes
//   its own `xch[k][host_wave]` entries, and 18 threads (one per reachable class) compute each class's
//   prefix sum and hoisted `first_c + group_base` independently.
// - the barriers' order of all memory (AllMemoryBarrierWithGroupSync): each orders group-shared memory alone.
//   Every buffer read before a barrier has its value used before it, and every buffer write follows the last
//   barrier.
// - bounds: the read of a table's list, none; the shift's index into t253, min MAX_BIAS_IDX (2097151) alone;
//   table 1 +0x0's offsets, none: the console's are the literal 0x44 and 0x48 (0xa4); table 1 +0x20's, none:
//   8 c with c up to 24 (0x1108) and the shift at most 12.
// Bounds kept: a slot from a list, min NULL_SLOT (via view_heap_layout.hlsli for 1M and 2M builds); the
// constant view's offset, min MAX_BYTE (2147483584); table 1 +0x40's offset, 100 * group + 4 * c (group not
// bounded in the listing), the wrap test and min MAX_BYTE; the typed buffer's elements, 2 * count + gid and
// the scatter index at 0x10ec (count and the dwords of table 1 +0x20 and +0x40 not bounded in the listing),
// min MAX_ELEMENT (134217727).
// - the legacy multiply's test for a zero operand in the division (0x5c): replaced together with the
//   reciprocal division (0x50-0xc4) by guarded 32-bit unsigned division below.
//
// Changes over the previous `main` replacement:
//   1. Parameterizes wave math via `WaveGetLaneCount()` instead of `[WaveSize(32)]`:
//      - Removes `[WaveSize(32)]` and hardcoded 32-lane arithmetic (`nwaves = min(1024u / wsize, 128u)`,
//        `xch[18][129]` sized for any wave width >= 8 with +1 stride padding against LDS bank conflicts).
//      - Runtime gate: until hardware validation passes on AMD Wave64 and at least one additional
//        wave-size implementation, `shader_replace.rs` enables this replacement by default only on discrete
//        NVIDIA Wave32 hosts (`is_discrete_nvidia && host_uses_wave32`; runtime evidence so far
//        is Linux/Proton RTX 5090 only). Other hosts fall back to the translator unless opted in
//        with `LARP_B8F3F797_REPLACE=1`.
//   2. Replaces `uint64_t` reciprocal division (0x50-0xc4, which required optional `Int64ShaderOps`)
//      with exact 32-bit unsigned division guarded by `width != 0u`.
//   3. Fuses the console-wave merge and 16-wave prefix sum into a single per-host-wave exclusive
//      prefix sum directly over `xch[18][129]`, cutting GroupMemoryBarrierWithGroupSync from 4 to 3
//      and eliminating `lds[929]` (TGSM = 9,292 B, safe down to Wave8).
//   4. Counts only the 18 reachable classes with scalar ranks `below0` / `below1` (sentinel `255u`
//      keeps wave ballot/prefix ops in uniform CFG) and guards per-class base loading with
//      `class_total != 0u` while hoisting `first_c + group_base` once per non-empty class.
//
// Not established (load-bearing assumptions & intentional divergences):
// - Thread numbering and wave arrival order: `t = (host_wave * wsize + lane) & 1023u` assigns each host
//   wave a contiguous slice of `wsize` console threads in `InterlockedAdd(wave_ctr, 1u, wave_idx)` arrival
//   order (matching the translation's wave-counter numbering, generalized from 32 to `wsize`). This assumes
//   each host wave's lanes correspond to a contiguous slice of the group's 1024 threads and only preserves
//   relative tile ordering within each host wave, while inter-wave order depends on wave arrival order.
// - Thread 0 / `live0 == false`: the console cleared and summed only when thread 0 was live (0x28c, 0xfc4);
//   when thread 0 was not live while a later thread was (possible only if thread 0 failed the x edge test while
//   a later row wrapped to x = 0), the console left dwords 0-824 uninitialized/raw. This replacement instead
//   gates each class's prefix sum and base loads on `class_total != 0u`, so live threads in any class still
//   get well-defined prefix sums and base offsets (and empty classes skip global `bv`/`fv` loads).
// - `width == 0` divergence from `main`'s previous host replacement: the console's `v_rcp_iflag_f32` (0x58)
//   + corrections (0x98-0xc4) produced exact quotient/remainder for `s10 != 0`; for `s10 == 0`, the previous
//   `main` host replacement (and the translation) evaluated `1.0 / 0.0` and passed `+inf` through host `uint`
//   conversion (implementation-defined on the host, rather than an established console behavior). Here, the
//   32-bit integer division path explicitly forces `live = false` when `width == 0u` to avoid divide-by-zero
//   UB; for all valid screen resolutions (`width = ceil(screen_w / 16) > 0`), the 32-bit unsigned division is
//   bit-exact with the console's quotient and remainder.
// - The typed buffer is read and written as the translation types it, `RWBuffer<float4>`, the word as the bits
//   of `.x`: that the bits reach the texel unchanged rests on the format of the host's view.
// - The strides of table 1 +0x40 and +0x20 (100, 8) are the translation's, not read in the listing (they are
//   the console descriptors').
// - The bounds kept above, for want of a bound in the listing.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0 (dw4), ud[1].y = table 1 (dw5), ud[1].z = Other(260)
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE     = 2147483584u;
static const uint MAX_ELEMENT  = 134217727u;
static const uint MAX_BIAS_IDX = 2097151u;

// 18 reachable classes x up to 128 host waves (Wave8/16/32/64/128 -> nwaves = 128/64/32/16/8).
// Stride 129 avoids 32/64/128-way LDS bank conflicts (18 * 129 * 4 = 9,288 B + 4 B counter).
groupshared uint wave_ctr;
groupshared uint xch[18][129];

uint list_word(uint table, uint b)
{
    return table_lists.Load(((table + b) >> 5u) << 2u);
}

uint view_shift(uint e)
{
    return view_shifts.Load(min(e, MAX_BIAS_IDX) << 2u);
}

[numthreads(1024, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gidx : SV_GroupIndex)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group  = group_id.x + u.z;

    // Vendor-safe dynamic host-wave numbering (zero assumption on SV_GroupIndex wave layout
    // or fixed wave width; supports Wave8/16/32/64/128).
    if (gidx == 0u)
        wave_ctr = 0u;
    GroupMemoryBarrierWithGroupSync(); // Barrier #1

    uint lane   = WaveGetLaneIndex();
    uint wsize  = WaveGetLaneCount();
    uint nwaves = min(1024u / wsize, 128u);
    uint wave_idx = 0u;
    if (WaveIsFirstLane())
        InterlockedAdd(wave_ctr, 1u, wave_idx);
    uint host_wave = min(WaveReadLaneFirst(wave_idx), 127u); // 0 .. nwaves - 1
    uint t         = (host_wave * wsize + lane) & 1023u;
    uint gid       = (group << 10u) + t;

    // Table 1 +0x60 (CBV): k.x = flags, k.y = count, k.z = width
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[ce_heap ? HEAP_VIEW_SLOT : min(ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = k.z;

    RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];

    // Exact 32-bit tile coordinates (avoids uint64_t / Int64ShaderOps requirement).
    uint x = 0u, y = 0u;
    if (width != 0u)
    {
        y = gid / width;
        x = gid - y * width;
    }

    // Table 1 +0x0: screen tile edge bounds (+68, +72)
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float2 edge = asfloat(sv.Load2(68u + ss));

    // Intentional divergence from `main` for width == 0 (see header "Not established"):
    // forcing `live = false` avoids divide-by-zero / implementation-defined `+inf`->`uint` conversion.
    bool live = (width != 0u) && (edge.x > float(x << 4u)) && (edge.y > float(y << 4u)) && (gid < count);
    uint word = 0u;
    if (live)
        word = asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x);

    // Classify into compact indices k0 in 0..13 (classes 0..6, 9..15) and optional k1 in 14..17 (18..21).
    // Inactive threads hold sentinel 255u so wave ballot/prefix ops stay in straight-line uniform CFG
    // (avoids HLSL 2021 short-circuit `&&` splitting WavePrefixCountBits across divergent branches).
    bool has_c0 = live && ((word & 1u) != 0u);
    uint k0 = 255u;
    uint k1 = 255u;
    if (has_c0)
    {
        bool b10 = ((word >> 10u) & 1u) != 0u;
        bool b11 = ((word >> 11u) & 1u) != 0u;
        bool b13 = ((word >> 13u) & 1u) != 0u;
        bool a   = ((word & 0x200u) == 0u) && (((word & 16u) | ((k.x >> 8u) & 1u)) != 0u);
        uint c0;
        if ((word & 2u) == 0u)
        {
            c0 = b11 ? (b10 ? 15u : (a ? 12u : 10u)) : (b10 ? 6u : (a ? 3u : 1u));
        }
        else
        {
            c0 = b11 ? (a ? (b10 ? 14u : 11u) : (b10 ? 13u : 9u)) : (a ? (b10 ? 5u : 2u) : (b10 ? 4u : 0u));
        }
        k0 = (c0 >= 9u) ? (c0 - 2u) : c0;

        if ((word & 0x2004u) != 0u)
            k1 = 14u + ((word >> 6u) & 1u) + (b13 ? 2u : 0u);
    }

    // Per-wave counts & within-wave exclusive rank for the 18 reachable classes.
    uint below0 = 0u;
    uint below1 = 0u;
    bool first_lane = WaveIsFirstLane();

    [unroll]
    for (uint ki = 0u; ki < 14u; ++ki)
    {
        bool in_k = (k0 == ki);
        uint pre  = WavePrefixCountBits(in_k);
        if (in_k) below0 = pre;
        uint cnt  = WaveActiveCountBits(in_k);
        if (first_lane)
            xch[ki][host_wave] = cnt;
    }

    [unroll]
    for (uint ki = 14u; ki < 18u; ++ki)
    {
        bool in_k = (k1 == ki);
        uint pre  = WavePrefixCountBits(in_k);
        if (in_k) below1 = pre;
        uint cnt  = WaveActiveCountBits(in_k);
        if (first_lane)
            xch[ki][host_wave] = cnt;
    }

    GroupMemoryBarrierWithGroupSync(); // Barrier #2

    // 18 parallel threads compute dynamic nwaves exclusive prefix sums and preload
    // first_c + group_base once per non-empty class.
    if (t < 18u)
    {
        uint ki = t;
        uint class_total = 0u;
        [loop]
        for (uint hw = 0u; hw < nwaves; ++hw)
            class_total += xch[ki][hw];

        if (class_total != 0u)
        {
            uint c = (ki < 7u) ? ki : ((ki < 14u) ? (ki + 2u) : (ki + 4u));

            uint be = list_word(table1, 64u);
            uint bs = view_shift(be);
            RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
            uint off   = group * 100u + (c << 2u);
            uint off_s = off + bs;
            uint group_base = bv.Load(min(off_s < bs ? off : off_s, MAX_BYTE));

            uint fe = list_word(table1, 32u);
            uint fs = view_shift(fe);
            RWByteAddressBuffer fv = ResourceDescriptorHeap[min(fe, NULL_SLOT)];
            uint first_c = fv.Load((c << 3u) + fs);

            uint sum = first_c + group_base;
            [loop]
            for (uint hw = 0u; hw < nwaves; ++hw)
            {
                uint n = xch[ki][hw];
                xch[ki][hw] = sum;
                sum += n;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync(); // Barrier #3

    // Direct O(1) scatter (1 or 2 stores per active thread).
    if (has_c0)
    {
        uint value = (y << 8u) | x | (word << 16u);
        float4 vf  = asfloat(uint4(value, value, value, value));
        words[min(xch[k0][host_wave] + below0, MAX_ELEMENT)] = vf;
        if (k1 != 255u)
            words[min(xch[k1][host_wave] + below1, MAX_ELEMENT)] = vf;
    }
}
