//! Zero-cascade incremental shader & pipeline cache controller (v3).
//!
//! Replaces monolithic whole-source (`larp_shader::sources`) and whole-binary
//! (`exe_hash`) cache invalidation with:
//! 1. **Hot-First Tiered Promotion** (`PASS_VERSION` global mandatory fixes vs
//!    `HOT_PASS_VERSION` performance optimizations applied immediately to active
//!    `drawn-pipelines.txt` + compute + quad shaders while keeping ~81k cold
//!    never-drawn pipelines at `Warm::Skip` with zero recompile).
//! 2. **On-Demand Static GFX10 Container Classification** (`classify_programs_static`)
//!    so previously unseen cold shaders resolve their exact capability vector
//!    instead of falling back to `ALL_CAPABILITY_BITS`.
//! 3. **`by_hash::rules_for` & `SCOPED_*` Change Detection** gated behind an O(1)
//!    aggregate `rules_sources_fingerprint()`.
//! 4. **True Content-Hash Early Cutoff** (`try_early_cutoff`) using canonical
//!    `HostShader` output hashes (`shader_cache::content_hash16`) to bypass
//!    downstream D3D12 PSO compilation when shader outputs did not change.
//! 5. **Per-shader replacement fingerprinting** (`diff_replacements`) and local
//!    explicit overrides (`recompile-targets.txt`).
//!
//! Default ON (`LARP_INCREMENTAL_CACHE=0` or `strict` restores upstream strict
//! whole-build invalidation).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use larp_shader::emit::HostShader;
use larp_shader::native::StageIo;
use larp_shader::{Container, FourCC, HwStage, NativeProgram, RootType};

/// Verified 256-bit BLAKE3 `shader_cache::build()` digest of commit `f74d75bc`
/// on native Wave32 NVIDIA RTX 4060 (`views=1_000_000`, `host_float_bits=7`,
/// `native_f16=true`, `hw_f16_rtz=true`, `w32_opt=true`, `shader_opt=ALL`,
/// `loop_limit=1<<20`, default switches).
///
/// Used strictly as a first-launch bootstrap fallback so existing `f74d75bc`
/// on-disk caches inherit 100% of translated DXILs and PSO blobs with zero
/// cascade invalidation; once saved in `incremental-index-v1.bin`, `baseline_build`
/// is carried forward self-sufficiently.
pub(crate) const BASELINE_F74D75BC_BUILD: [u8; 32] = [
    0x16, 0xfd, 0xb3, 0xb3, 0x7e, 0x2a, 0x46, 0xe2,
    0x7e, 0x44, 0x4a, 0xa9, 0x59, 0xee, 0x0d, 0x1a,
    0xc4, 0x05, 0x1d, 0xd3, 0xbb, 0x47, 0x9e, 0x56,
    0xb0, 0x48, 0x68, 0x61, 0x40, 0xf7, 0xbf, 0xa1,
];

const INDEX_FILE: &str = "incremental-index-v1.bin";
const INDEX_MAGIC: &[u8; 8] = b"LARPINC1";
const INDEX_VERSION_V2: u32 = 2;
const INDEX_VERSION: u32 = 3;
const TARGETS_FILE: &str = "recompile-targets.txt";

pub(crate) const VARIANT_NORMAL: u8 = 0;
pub(crate) const VARIANT_QUAD_MASKED: u8 = 1;
pub(crate) const VARIANT_LISTS: u8 = 2;

const ALL_STAGE_BITS: u64 =
    FEAT_STAGE_VERTEX | FEAT_STAGE_PIXEL | FEAT_STAGE_COMPUTE | FEAT_STAGE_MESH;

// --- Fine-grained shader feature bitmask (`u64`) ---
// Bits 0..=17 are kept stable for v2 -> v3 index migration compatibility.
#[allow(dead_code)]
pub(crate) const FEAT_STAGE_VERTEX: u64 = 1 << 0;
#[allow(dead_code)]
pub(crate) const FEAT_STAGE_PIXEL: u64 = 1 << 1;
#[allow(dead_code)]
pub(crate) const FEAT_STAGE_COMPUTE: u64 = 1 << 2;
#[allow(dead_code)]
pub(crate) const FEAT_STAGE_MESH: u64 = 1 << 3;
#[allow(dead_code)]
pub(crate) const FEAT_USED_FP16: u64 = 1 << 4;
#[allow(dead_code)]
pub(crate) const FEAT_USED_BFE: u64 = 1 << 5;
#[allow(dead_code)]
pub(crate) const FEAT_USED_LDS: u64 = 1 << 6;
#[allow(dead_code)]
pub(crate) const FEAT_USED_WAVE64_CROSS_HALF: u64 = 1 << 7;
#[allow(dead_code)]
pub(crate) const FEAT_USED_DIRECT_CONSTANTS: u64 = 1 << 8;
#[allow(dead_code)]
pub(crate) const FEAT_USED_MESH_ALLOC_REQ: u64 = 1 << 9;
#[allow(dead_code)]
pub(crate) const FEAT_USED_BUFFER_USHORT: u64 = 1 << 10;
#[allow(dead_code)]
pub(crate) const FEAT_USED_RAYQUERY: u64 = 1 << 11;
#[allow(dead_code)]
pub(crate) const FEAT_USED_QUAD_MASK: u64 = 1 << 12;
#[allow(dead_code)]
pub(crate) const FEAT_USED_STATIC_SAMPLERS: u64 = 1 << 13;
#[allow(dead_code)]
pub(crate) const FEAT_USED_MEMORY_VM: u64 = 1 << 14;
#[allow(dead_code)]
pub(crate) const FEAT_USED_DIV_SCALE: u64 = 1 << 15;
#[allow(dead_code)]
pub(crate) const FEAT_USED_CMP_CLASS: u64 = 1 << 16;
#[allow(dead_code)]
pub(crate) const FEAT_USED_CNDMASK: u64 = 1 << 17;
// v3 precise capability bits (18..=23)
#[allow(dead_code)]
pub(crate) const FEAT_USED_MESH_FOLDABLE: u64 = 1 << 18;
#[allow(dead_code)]
pub(crate) const FEAT_USED_TABLE_LOADS: u64 = 1 << 19;
#[allow(dead_code)]
pub(crate) const FEAT_USED_BACKWARD_BRANCH: u64 = 1 << 20;
#[allow(dead_code)]
pub(crate) const FEAT_USED_BRANCH_CFG: u64 = 1 << 21;
#[allow(dead_code)]
pub(crate) const FEAT_USED_MUL24: u64 = 1 << 22;
#[allow(dead_code)]
pub(crate) const FEAT_USED_NORM_UNPACK: u64 = 1 << 23;

/// Schema marker bit set once full v3 static GFX10 classification has run.
/// Never hashed into pass digests.
const FEAT_STATIC_V3: u64 = 1 << 63;

/// All non-stage capability bits (fail-closed fallback only when container
/// decoding fails).
const ALL_CAPABILITY_BITS: u64 = (!0xFu64) & !FEAT_STATIC_V3;

/// Global (All-tier) mandatory pass version table.
///
/// Bumping a bit here invalidates BOTH hot and cold pipelines whose shaders use
/// that feature (reserve for correctness/crash fixes that must never reuse old
/// baseline blobs even on cold pipelines). Kept at `0` so ~81k cold never-drawn
/// pipelines stay 100% `Warm::Skip`.
pub(crate) const PASS_VERSION: [u16; 64] = [0; 64];

/// Hot-First performance optimization pass version table.
///
/// Applied immediately to active gameplay shaders (`drawn-pipelines.txt` +
/// compute + `quad-pipelines.txt`) and when `LARP_PREWARM_MODE=all` is asked,
/// while leaving ~81k cold never-drawn graphics pipelines at `Warm::Skip`.
///
/// Version promotion is monotonic via `PASS_VERSION[b].max(HOT_PASS_VERSION[b])`
/// so later promoting a hot pass version `v` to global `PASS_VERSION[b] = v`
/// yields the exact same digest and never recompiles already-promoted hot shaders.
pub(crate) const HOT_PASS_VERSION: [u16; 64] = {
    let mut v = [0u16; 64];
    // Wave 2 Ada Wave32 promotion (hot active shaders only):
    // - `DEFAULT_ALL` disables HOIST/LICM (VGPR pressure bloat) & MASKED_SELECT/BARRIERS
    // - `t252` `packed_shifts=true` (eliminates `t253` loads & `draw.rs` strip_shifts copy)
    // - 1-Wave32 mesh folding, bit-exact `fdiv`/`norm_quotient`/`cmp_class`/`Ubfe`/`Ibfe`
    // - `simplify_cfg` Phase 4 trampoline threading + moving white water FP16 fix
    v[0] = 1; // FEAT_STAGE_VERTEX
    v[1] = 1; // FEAT_STAGE_PIXEL
    v[2] = 1; // FEAT_STAGE_COMPUTE
    v[3] = 2; // FEAT_STAGE_MESH (v2: 1-Wave32 fold with loop-limit abort_block + intra-wave32 ops)
    v
};

// --- Fine-grained root-signature feature bitmask (`u32`) ---
#[allow(dead_code)]
pub(crate) const ROOT_STAGE_MESH: u32 = 1 << 0;
#[allow(dead_code)]
pub(crate) const ROOT_STAGE_VERTEX: u32 = 1 << 1;
#[allow(dead_code)]
pub(crate) const ROOT_STAGE_PIXEL: u32 = 1 << 2;
#[allow(dead_code)]
pub(crate) const ROOT_STAGE_COMPUTE: u32 = 1 << 3;
#[allow(dead_code)]
pub(crate) const ROOT_HAS_DIRECT_CONSTANTS: u32 = 1 << 4;
#[allow(dead_code)]
pub(crate) const ROOT_HAS_STATIC_SAMPLERS: u32 = 1 << 5;
#[allow(dead_code)]
pub(crate) const ROOT_USES_SLOT_STRIDES: u32 = 1 << 6;
#[allow(dead_code)]
pub(crate) const ROOT_USES_SLOT_SHIFTS: u32 = 1 << 7;
#[allow(dead_code)]
pub(crate) const ROOT_UNIFIED_NV: u32 = 1 << 8;

const ALL_ROOT_CAPABILITY_BITS: u32 = !0xFu32;

/// Per-feature root-signature version table.
///
/// Every entry starts at `0` (frozen `f74d75bc` baseline). Bumping e.g.
/// `ROOT_STAGE_MESH` invalidates ONLY Mesh pipelines.
pub(crate) const ROOT_VERSION: [u16; 32] = [0; 32];

/// Startup prewarm scheduling mode (`LARP_PREWARM_MODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrewarmMode {
    /// Fast-iteration mode: `HOLD` only waits for Compute + `drawn-pipelines.txt`
    /// + `quad-pipelines.txt`; never-drawn cold graphics pipelines stay `Warm::Skip`.
    Hot,
    /// Full release precompile mode: `HOLD` waits for all listed pipelines and
    /// promotes `HOT_PASS_VERSION` across all shaders.
    All,
}

/// Whether the zero-cascade incremental cache is enabled (`LARP_INCREMENTAL_CACHE`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("LARP_INCREMENTAL_CACHE").ok().as_deref());
        tracing::info!(on, "pipeline incremental cache (LARP_INCREMENTAL_CACHE)");
        on
    })
}

fn parse_enabled(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
            || v.eq_ignore_ascii_case("strict")
    })
}

/// Effective startup prewarm mode (`LARP_PREWARM_MODE=hot|drawn|all|full`).
/// Defaults to `All` when `LARP_PRELOAD=1`, otherwise `Hot`.
pub(crate) fn prewarm_mode(preload: bool) -> PrewarmMode {
    static MODE: OnceLock<PrewarmMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_prewarm_mode(std::env::var("LARP_PREWARM_MODE").ok().as_deref(), preload);
        tracing::info!(?mode, preload, "pipelines: prewarm mode (LARP_PREWARM_MODE)");
        mode
    })
}

fn parse_prewarm_mode(value: Option<&str>, preload: bool) -> PrewarmMode {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) if v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("full") => PrewarmMode::All,
        Some(v) if v.eq_ignore_ascii_case("hot") || v.eq_ignore_ascii_case("drawn") => PrewarmMode::Hot,
        Some(other) => {
            tracing::warn!(value = other, "LARP_PREWARM_MODE: expected hot|drawn|all|full; using default");
            if preload { PrewarmMode::All } else { PrewarmMode::Hot }
        }
        None => {
            if preload {
                PrewarmMode::All
            } else {
                PrewarmMode::Hot
            }
        }
    }
}

/// Stage name (`"vertex"`, `"pixel"`, `"compute"`, `"mesh"`) -> stage bit & numeric code.
pub(crate) fn stage_bit_of_name(stage: &str) -> u64 {
    match stage {
        "vertex" => FEAT_STAGE_VERTEX,
        "pixel" => FEAT_STAGE_PIXEL,
        "compute" => FEAT_STAGE_COMPUTE,
        "mesh" => FEAT_STAGE_MESH,
        _ => 0,
    }
}

pub(crate) fn stage_code_of_name(stage: &str) -> u8 {
    match stage {
        "vertex" => 1,
        "pixel" => 2,
        "compute" => 3,
        "mesh" => 4,
        _ => 0,
    }
}

pub(crate) fn stage_bit_of_hw(stage: HwStage) -> u64 {
    match stage {
        HwStage::Vs => FEAT_STAGE_VERTEX,
        HwStage::Ps => FEAT_STAGE_PIXEL,
        HwStage::Cs => FEAT_STAGE_COMPUTE,
        HwStage::Ms => FEAT_STAGE_MESH,
        _ => 0,
    }
}

pub(crate) fn root_stage_bit_of_name(stage: &str) -> u32 {
    match stage {
        "mesh" => ROOT_STAGE_MESH,
        "vertex" => ROOT_STAGE_VERTEX,
        "pixel" => ROOT_STAGE_PIXEL,
        "compute" => ROOT_STAGE_COMPUTE,
        _ => 0,
    }
}

/// Computes a deterministic 64-bit digest of ONLY the `versions[bit]` entries
/// whose bit is set in `features`. Returns `0` when all active bits have
/// version `0` (fast zero-cascade path for the frozen baseline).
pub(crate) fn feature_version_digest(features: u64, versions: &[u16; 64]) -> u64 {
    feature_version_digest_tiered(features, versions, &[0; 64], false)
}

/// Computes a deterministic 64-bit digest over `global` and (when `is_hot`)
/// `hot` using `global[bit].max(hot[bit])`, guaranteeing seamless promotion
/// from hot-only to global without recompiling already-promoted hot shaders.
pub(crate) fn feature_version_digest_tiered(
    features: u64,
    global: &[u16; 64],
    hot: &[u16; 64],
    is_hot: bool,
) -> u64 {
    let mut mask = features & !FEAT_STATIC_V3;
    let mut any_nonzero = false;
    let mut h = blake3::Hasher::new();
    h.update(b"SFV1");
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let ver = if is_hot {
            global[bit].max(hot[bit])
        } else {
            global[bit]
        };
        if ver != 0 {
            any_nonzero = true;
            h.update(&[bit as u8]);
            h.update(&ver.to_le_bytes());
        }
        mask &= mask - 1;
    }
    if !any_nonzero {
        return 0;
    }
    let out = h.finalize();
    u64::from_le_bytes(out.as_bytes()[..8].try_into().unwrap())
}

/// Effective pass version digest for a shader given its feature mask and tier.
pub(crate) fn effective_pass_digest(features: u64, is_hot: bool) -> u64 {
    feature_version_digest_tiered(features, &PASS_VERSION, &HOT_PASS_VERSION, is_hot)
}

/// Computes a deterministic 64-bit digest of ONLY the `versions[bit]` entries
/// whose bit is set in `features`. Returns `0` when all active bits have
/// version `0`.
pub(crate) fn root_version_digest(features: u32, versions: &[u16; 32]) -> u64 {
    let mut mask = features;
    let mut any_nonzero = false;
    let mut h = blake3::Hasher::new();
    h.update(b"RFV1");
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let ver = versions[bit];
        if ver != 0 {
            any_nonzero = true;
            h.update(&[bit as u8]);
            h.update(&ver.to_le_bytes());
        }
        mask &= mask - 1;
    }
    if !any_nonzero {
        return 0;
    }
    let out = h.finalize();
    u64::from_le_bytes(out.as_bytes()[..8].try_into().unwrap())
}

/// Parses the 16-hex shader hash used across `pipeline::Shader` and `shader_replace`.
pub(crate) fn parse_hash16(hex: &str) -> Option<u64> {
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Computes the canonical 64-bit shader container hash (first 8 bytes of BLAKE3,
/// matching `Shader::hash` and `by_hash::hash`).
pub(crate) fn container_hash64(container: &[u8]) -> u64 {
    let digest = blake3::hash(container);
    u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap())
}

/// First 8 bytes of `larp_shader::emit::rules_for(container)` for compact
/// per-shader tracking in `DiskIndex`.
pub(crate) fn rules_hash8(container: &[u8]) -> [u8; 8] {
    if container.is_empty() {
        return [0u8; 8];
    }
    let full = larp_shader::emit::rules_for(container);
    let mut out = [0u8; 8];
    out.copy_from_slice(&full[..8]);
    out
}

/// Combines canonical `HostShader` content hashes across all stages of a pipeline
/// for true output-hash Early Cutoff.
pub(crate) fn combine_shader_outputs(hosts: &[&HostShader]) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"LARP-PIP-OUT-V1");
    for host in hosts {
        let sh = crate::shader_cache::content_hash16(host);
        h.update(&sh);
    }
    let digest = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    out
}

/// Cheaply inspects a console DXBC container to extract its hardware stage bit.
/// Fails closed (`ALL_STAGE_BITS`) on parse failure or unknown stage so stage
/// target rules and stage pass version bumps are never silently bypassed.
fn container_stage_bit(container: &[u8]) -> u64 {
    let Ok(c) = Container::parse(container) else {
        return ALL_STAGE_BITS;
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return ALL_STAGE_BITS;
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return ALL_STAGE_BITS;
    };
    programs
        .iter()
        .map(|p| stage_bit_of_hw(p.stage))
        .find(|&b| b != 0)
        .unwrap_or(ALL_STAGE_BITS)
}

/// Pure-CPU static GFX10 classification of `programs` without invoking DXIL
/// emission or D3D12. Sets `FEAT_STATIC_V3` on clean decode; fails closed to
/// `ALL_CAPABILITY_BITS` on decode error.
pub(crate) fn classify_programs_static(programs: &[NativeProgram], quad_masked: bool) -> u64 {
    use larp_shader::gfx10::{Encoding, Fields, decode};

    let mut f = if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    let mut any_decode_err = programs.is_empty();

    for prog in programs {
        f |= stage_bit_of_hw(prog.stage);
        if prog.wave64 {
            f |= FEAT_USED_WAVE64_CROSS_HALF;
        }
        if prog.layout.iter().any(|p| matches!(p.root, RootType::Table { .. })) {
            f |= FEAT_USED_TABLE_LOADS;
        }
        let mut prog_uses_lds = false;
        let mut prog_uses_lane_sync = false;
        match decode(&prog.code) {
            Ok(insts) => {
                for inst in &insts {
                    if inst.encoding == Encoding::Ds {
                        f |= FEAT_USED_LDS;
                        prog_uses_lds = true;
                    }
                    if inst.encoding == Encoding::Vop3p {
                        f |= FEAT_USED_FP16;
                    }
                    if let Some(name) = inst.name() {
                        if name.ends_with("_f16") || name.contains("_f16_") {
                            f |= FEAT_USED_FP16;
                        }
                        if name.starts_with("v_bfe_") || name.starts_with("s_bfe_") {
                            f |= FEAT_USED_BFE;
                        }
                        if name == "s_sendmsg"
                            && let Fields::Sopp { imm } = inst.fields(prog.wave64)
                            && (imm & 0xF) == 9
                        {
                            f |= FEAT_USED_MESH_ALLOC_REQ;
                        }
                        if name.starts_with("v_readlane")
                            || name.starts_with("v_writelane")
                            || name.starts_with("v_permlane")
                            || name.starts_with("ds_swizzle")
                            || name.starts_with("ds_bpermute")
                            || name.starts_with("ds_permute")
                        {
                            prog_uses_lane_sync = true;
                        }
                        if name == "s_branch" || name.starts_with("s_cbranch") {
                            if name.starts_with("s_cbranch") {
                                f |= FEAT_USED_BRANCH_CFG;
                            }
                            if let Fields::Sopp { imm } = inst.fields(prog.wave64)
                                && (imm as i16) < 0
                            {
                                f |= FEAT_USED_BACKWARD_BRANCH;
                            }
                        }
                        if name.starts_with("buffer_load_ushort") || name.starts_with("buffer_load_sshort") {
                            f |= FEAT_USED_BUFFER_USHORT;
                        }
                        if name.starts_with("image_bvh") {
                            f |= FEAT_USED_RAYQUERY;
                        }
                        if name.starts_with("v_div_scale") || name.starts_with("v_div_fmas") {
                            f |= FEAT_USED_DIV_SCALE;
                        }
                        if name.starts_with("v_cmp_class") {
                            f |= FEAT_USED_CMP_CLASS;
                        }
                        if name.starts_with("v_cndmask") {
                            f |= FEAT_USED_CNDMASK;
                        }
                        if name.ends_with("_i24") || name.ends_with("_u24") {
                            f |= FEAT_USED_MUL24;
                        }
                        if name.starts_with("v_cvt_f32_u32")
                            || name.starts_with("v_cvt_f32_i32")
                            || name.starts_with("v_cvt_f32_ubyte")
                        {
                            f |= FEAT_USED_NORM_UNPACK;
                        }
                    }
                }
                if let StageIo::Ms(ms) = &prog.io
                    && ms.topology == 2
                    && ms.lds_bytes == 0
                    && ms.threads > 32
                    && ms.threads <= 128
                    && ms.threads % 32 == 0
                    && !prog_uses_lds
                    && !prog_uses_lane_sync
                {
                    f |= FEAT_USED_MESH_FOLDABLE;
                }
            }
            Err(_) => {
                any_decode_err = true;
                f |= ALL_CAPABILITY_BITS;
            }
        }
    }

    if !any_decode_err {
        f |= FEAT_STATIC_V3;
    }
    f
}

/// Static classification directly from raw console DXBC container bytes.
/// Eliminates the unclassified cold-shader fallback cascade on capability bumps.
pub(crate) fn classify_container_static(container: &[u8], quad_masked: bool) -> u64 {
    let Ok(c) = Container::parse(container) else {
        return ALL_STAGE_BITS | ALL_CAPABILITY_BITS | if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return ALL_STAGE_BITS | ALL_CAPABILITY_BITS | if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return ALL_STAGE_BITS | ALL_CAPABILITY_BITS | if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    };
    classify_programs_static(&programs, quad_masked)
}

/// Statically classifies which compiler feature bits a translated shader uses.
pub(crate) fn classify_shader_features(
    host: &HostShader,
    programs: &[NativeProgram],
    quad_masked: bool,
) -> u64 {
    use larp_shader::emit::SLOT_MEMORY;
    use larp_shader::emit::sites::{SLOT_RTAS, is_rtas_slot};

    let mut f = stage_bit_of_hw(host.stage) | classify_programs_static(programs, quad_masked);
    if !host.direct_constants.is_empty() {
        f |= FEAT_USED_DIRECT_CONSTANTS;
    }
    if !host.static_samplers.is_empty() {
        f |= FEAT_USED_STATIC_SAMPLERS;
    }
    if host.root_srvs.iter().any(|&s| s == SLOT_MEMORY) || host.root_uavs.iter().any(|&s| s == SLOT_MEMORY) {
        f |= FEAT_USED_MEMORY_VM;
    }
    if host.root_srvs.iter().any(|&s| is_rtas_slot(s) || s == SLOT_RTAS) {
        f |= FEAT_USED_RAYQUERY;
    }
    f
}

/// Statically classifies which root-signature feature bits a pipeline uses.
pub(crate) fn classify_root_features(stage_names: &[&str], host_shaders: &[&HostShader]) -> u32 {
    use larp_shader::emit::{SLOT_SHIFTS, SLOT_STRIDES};
    let mut f = 0u32;
    for &s in stage_names {
        f |= root_stage_bit_of_name(s);
    }
    for h in host_shaders {
        if !h.direct_constants.is_empty() {
            f |= ROOT_HAS_DIRECT_CONSTANTS;
        }
        if !h.static_samplers.is_empty() {
            f |= ROOT_HAS_STATIC_SAMPLERS;
        }
        if h.root_srvs.contains(&SLOT_STRIDES) {
            f |= ROOT_USES_SLOT_STRIDES;
        }
        if h.root_srvs.contains(&SLOT_SHIFTS) {
            f |= ROOT_USES_SLOT_SHIFTS;
        }
    }
    f
}

/// Local explicit recompile target rules (`recompile-targets.txt`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Targets {
    pub(crate) by_hash: HashMap<u64, u32>,
    pub(crate) by_stage: HashMap<u64, u32>,
    pub(crate) all_rev: u32,
}

impl Targets {
    pub(crate) fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(selector) = parts.next() else { continue };
            let rev = parts
                .find_map(|tok| tok.strip_prefix("rev=").and_then(|v| v.parse::<u32>().ok()))
                .unwrap_or(1)
                .max(1);
            if selector.eq_ignore_ascii_case("all") {
                out.all_rev = out.all_rev.max(rev);
            } else if let Some(stage_name) = selector.strip_prefix("stage:") {
                let bit = stage_bit_of_name(&stage_name.to_ascii_lowercase());
                if bit != 0 {
                    let entry = out.by_stage.entry(bit).or_insert(0);
                    *entry = (*entry).max(rev);
                }
            } else if let Some(h) = parse_hash16(selector) {
                let entry = out.by_hash.entry(h).or_insert(0);
                *entry = (*entry).max(rev);
            }
        }
        out
    }

    pub(crate) fn rev_for(&self, shader_hash: u64, stage_mask: u64) -> u32 {
        let h_rev = self.by_hash.get(&shader_hash).copied().unwrap_or(0);
        let s_rev = self
            .by_stage
            .iter()
            .filter(|&(&bit, _)| stage_mask & bit != 0)
            .map(|(_, &rev)| rev)
            .max()
            .unwrap_or(0);
        self.all_rev.max(h_rev).max(s_rev)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.all_rev == 0 && self.by_hash.is_empty() && self.by_stage.is_empty()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShaderEntry {
    pub(crate) used_features: u64,
    /// Effective pass digest (including `HOT_PASS_VERSION` when promoted).
    pub(crate) pass_digest: u64,
    /// Global-only (`PASS_VERSION`) digest tracked separately so cold pipelines
    /// sharing a hot shader are never spuriously marked dirty by `HOT_PASS_VERSION`.
    pub(crate) global_pass_digest: u64,
    /// Canonical `HostShader` output content hash (128-bit) for Early Cutoff.
    pub(crate) output_hash: [u8; 16],
    /// First 8 bytes of `larp_shader::emit::rules_for(container)` (`[0; 8]` if unseeded).
    pub(crate) rules_hash: [u8; 8],
    pub(crate) target_rev: u32,
    /// `0` = baseline/global, `1` = hot-tier promoted.
    pub(crate) tier: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PipelineRootEntry {
    pub(crate) used_root_features: u32,
    pub(crate) root_digest: u64,
    /// Combined canonical `HostShader` output hash of all stages (`[0; 16]` if unseeded).
    pub(crate) shader_outputs_hash: [u8; 16],
}

#[derive(Debug, Default, PartialEq, Eq)]
struct DiskIndex {
    baseline_build: [u8; 32],
    env_identity: [u8; 32],
    global_rules_fp: [u8; 8],
    replacements: HashMap<(u64, u8), [u8; 16]>,
    shaders: HashMap<(u64, u8), ShaderEntry>,
    pipelines: HashMap<[u8; 16], PipelineRootEntry>,
    hot_shaders: HashSet<u64>,
}

impl DiskIndex {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            8 + 4
                + 64
                + 8
                + 16
                + self.replacements.len() * 25
                + self.shaders.len() * 62
                + self.pipelines.len() * 44
                + self.hot_shaders.len() * 8,
        );
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&self.baseline_build);
        out.extend_from_slice(&self.env_identity);
        out.extend_from_slice(&self.global_rules_fp);

        let mut reps: Vec<((u64, u8), [u8; 16])> = self.replacements.iter().map(|(&k, &v)| (k, v)).collect();
        reps.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(reps.len() as u32).to_le_bytes());
        for ((h, sc), fp) in reps {
            out.extend_from_slice(&h.to_le_bytes());
            out.push(sc);
            out.extend_from_slice(&fp);
        }

        let mut shs: Vec<((u64, u8), ShaderEntry)> = self.shaders.iter().map(|(&k, &v)| (k, v)).collect();
        shs.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(shs.len() as u32).to_le_bytes());
        for ((h, var), e) in shs {
            out.extend_from_slice(&h.to_le_bytes());
            out.push(var);
            out.extend_from_slice(&e.used_features.to_le_bytes());
            out.extend_from_slice(&e.pass_digest.to_le_bytes());
            out.extend_from_slice(&e.global_pass_digest.to_le_bytes());
            out.extend_from_slice(&e.output_hash);
            out.extend_from_slice(&e.rules_hash);
            out.extend_from_slice(&e.target_rev.to_le_bytes());
            out.push(e.tier);
        }

        let mut pips: Vec<([u8; 16], PipelineRootEntry)> = self.pipelines.iter().map(|(&k, &v)| (k, v)).collect();
        pips.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(pips.len() as u32).to_le_bytes());
        for (k, e) in pips {
            out.extend_from_slice(&k);
            out.extend_from_slice(&e.used_root_features.to_le_bytes());
            out.extend_from_slice(&e.root_digest.to_le_bytes());
            out.extend_from_slice(&e.shader_outputs_hash);
        }

        let mut hots: Vec<u64> = self.hot_shaders.iter().copied().collect();
        hots.sort_unstable();
        out.extend_from_slice(&(hots.len() as u32).to_le_bytes());
        for h in hots {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out
    }

    /// Decodes v3 or transparently migrates v2 (`1113b6e3` format) without
    /// discarding `baseline_build`, `env_identity`, or cached metadata.
    fn decode(bytes: &[u8]) -> Option<(Self, bool)> {
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Option<&[u8]> {
            let end = at.checked_add(n)?;
            let slice = bytes.get(*at..end)?;
            *at = end;
            Some(slice)
        };
        if take(&mut at, 8)? != INDEX_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
        if ver != INDEX_VERSION && ver != INDEX_VERSION_V2 {
            return None;
        }
        let migrated = ver == INDEX_VERSION_V2;
        let baseline_build: [u8; 32] = take(&mut at, 32)?.try_into().ok()?;
        let env_identity: [u8; 32] = take(&mut at, 32)?.try_into().ok()?;
        let global_rules_fp: [u8; 8] = if migrated {
            [0u8; 8]
        } else {
            take(&mut at, 8)?.try_into().ok()?
        };

        let rep_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut replacements = HashMap::with_capacity(rep_count.min(4096));
        for _ in 0..rep_count {
            let h = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let sc = take(&mut at, 1)?[0];
            let fp: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            replacements.insert((h, sc), fp);
        }

        let sh_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut shaders = HashMap::with_capacity(sh_count.min(65536));
        for _ in 0..sh_count {
            let h = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let var = take(&mut at, 1)?[0];
            let used_features = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let pass_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let (global_pass_digest, output_hash, rules_hash, target_rev, tier) = if migrated {
                let dxil_hash: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
                let target_rev = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
                (pass_digest, dxil_hash, [0u8; 8], target_rev, 0u8)
            } else {
                let global_pass_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
                let output_hash: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
                let rules_hash: [u8; 8] = take(&mut at, 8)?.try_into().ok()?;
                let target_rev = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
                let tier = take(&mut at, 1)?[0];
                (global_pass_digest, output_hash, rules_hash, target_rev, tier)
            };
            shaders.insert(
                (h, var),
                ShaderEntry {
                    used_features,
                    pass_digest,
                    global_pass_digest,
                    output_hash,
                    rules_hash,
                    target_rev,
                    tier,
                },
            );
        }

        let pip_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut pipelines = HashMap::with_capacity(pip_count.min(131072));
        for _ in 0..pip_count {
            let k: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            let used_root_features = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
            let root_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let shader_outputs_hash: [u8; 16] = if migrated {
                [0u8; 16]
            } else {
                take(&mut at, 16)?.try_into().ok()?
            };
            pipelines.insert(k, PipelineRootEntry { used_root_features, root_digest, shader_outputs_hash });
        }

        let hot_shaders = if migrated {
            HashSet::new()
        } else {
            let hot_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
            let mut hots = HashSet::with_capacity(hot_count.min(65536));
            for _ in 0..hot_count {
                let h = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
                hots.insert(h);
            }
            hots
        };

        Some((
            Self {
                baseline_build,
                env_identity,
                global_rules_fp,
                replacements,
                shaders,
                pipelines,
                hot_shaders,
            },
            migrated,
        ))
    }
}

struct Runtime {
    path: PathBuf,
    targets: Targets,
    /// Whether the loaded disk index (or bootstrap host profile) matches the
    /// current non-exe environment identity (`manifest::Parts::env_identity`),
    /// gating cross-build `warm-manifest-v1.bin` reuse.
    env_matches_disk: bool,
    /// True if any saved shader/pipeline entry carries a non-zero global
    /// `target_rev`, `global_pass_digest`, or `root_digest`, preventing the
    /// O(1) cold clean fast path from skipping reversion back to `0`.
    has_saved_global_nonzero: AtomicBool,
    /// True when `PrewarmMode::All` promotes `HOT_PASS_VERSION` to all shaders.
    promote_all: AtomicBool,
    /// True iff `larp_shader::emit::rules_sources_fingerprint()` changed since
    /// the last saved v3 index, enabling per-shader `rules_for` dirty checks.
    rules_sources_changed: bool,
    current_rules_fp: [u8; 8],
    /// Fast concurrent set of hot-tier shader hashes (`drawn-pipelines.txt` +
    /// compute + `quad-pipelines.txt`), persisted in `DiskIndex::hot_shaders`.
    hot_shaders: RwLock<HashSet<u64>>,
    /// Per-shader `(hash, stage_code)` whose replacement file was added,
    /// modified, or removed since the last saved run.
    dirty_replacements: HashSet<(u64, u8)>,
    /// Current session's active replacement fingerprints (persisted only once
    /// startup `HOLD` drains so crashes mid-compile remain fail-closed).
    current_replacements: HashMap<(u64, u8), [u8; 16]>,
    replacements_committed: AtomicBool,
    index: Mutex<(DiskIndex, bool)>,
}

static STATE: OnceLock<Runtime> = OnceLock::new();
static FLUSHING: Mutex<()> = Mutex::new(());
pub(crate) static EARLY_CUTOFF_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DIRTY_PIPELINES: AtomicU64 = AtomicU64::new(0);

/// Exact `larp_shader::emit::bitcode::opt::ALL` mask (`0x1FFF`) at `f74d75bc`.
pub(super) const BASELINE_SHADER_OPT: u32 = 0x1FFF;

/// Checks whether the current host's translation settings match the verified
/// `f74d75bc` RTX 4060 baseline profile (so `BASELINE_F74D75BC_BUILD` is 100%
/// sound without serving mismatched env-override translations).
pub(crate) fn matches_f74d75bc_host_profile_with(
    limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    wave32: bool,
    w32_opt: bool,
    ieee_mul: bool,
    host_float_bits: u32,
    host_nvidia: bool,
    host_native_f16: bool,
    host_hw_f16_rtz: bool,
    shader_opt: u32,
    mut env_var: impl FnMut(&str) -> Option<std::ffi::OsString>,
) -> bool {
    const EXPECTED_VIEWS: u32 = 1_000_000;
    const EXPECTED_TITLE_LIMIT: u32 = EXPECTED_VIEWS - (2 + (1 << 17) + (1 << 18));
    let default_opt = shader_opt == BASELINE_SHADER_OPT || shader_opt == larp_shader::emit::DEFAULT_SHADER_OPT;
    if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT
        || view_heap_limit != EXPECTED_VIEWS - 1
        || view_title_limit != EXPECTED_TITLE_LIMIT
        || !wave32
        || !w32_opt
        || ieee_mul
        || host_float_bits != 7
        || !host_nvidia
        || !host_native_f16
        || !host_hw_f16_rtz
        || !default_opt
    {
        return false;
    }
    for name in larp_shader::SWITCHES {
        if env_var(name).is_some() {
            return false;
        }
    }
    true
}

fn matches_f74d75bc_host_profile() -> bool {
    crate::descriptor::host::probe_view_limit();
    matches_f74d75bc_host_profile_with(
        larp_shader::emit::loop_limit(),
        larp_shader::emit::view_heap_limit(),
        larp_shader::emit::view_title_limit(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::w32_barrier_opt(),
        larp_shader::emit::ieee_mul(),
        larp_shader::emit::host_float_bits(),
        larp_shader::emit::host_nvidia(),
        larp_shader::emit::host_uses_native_f16(),
        larp_shader::emit::host_uses_hw_f16_rtz(),
        larp_shader::emit::shader_opt(),
        |name| std::env::var_os(name),
    )
}

fn diff_replacements(
    saved: &HashMap<(u64, u8), [u8; 16]>,
    current: &HashMap<(u64, u8), [u8; 16]>,
) -> HashSet<(u64, u8)> {
    let mut dirty = HashSet::new();
    for (&k, &fp) in current {
        if saved.get(&k) != Some(&fp) {
            dirty.insert(k);
        }
    }
    for &k in saved.keys() {
        if !current.contains_key(&k) {
            dirty.insert(k);
        }
    }
    dirty
}

fn load_targets(blobs_entries_dir: &Path) -> Targets {
    let path = std::env::var_os("LARP_RECOMPILE_TARGETS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            super::blobs::dir()
                .and_then(|p| p.parent())
                .unwrap_or_else(|| {
                    blobs_entries_dir
                        .parent()
                        .and_then(Path::parent)
                        .unwrap_or(blobs_entries_dir)
                })
                .join(TARGETS_FILE)
        });
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let targets = Targets::parse(&text);
            if !targets.is_empty() {
                tracing::info!(
                    path = %path.display(),
                    hashes = targets.by_hash.len(),
                    stages = targets.by_stage.len(),
                    all_rev = targets.all_rev,
                    "pipeline incremental cache: loaded recompile targets"
                );
            }
            targets
        }
        Err(_) => Targets::default(),
    }
}

fn choose_baseline(matches_f74: bool, stored: Option<[u8; 32]>, strict_build: impl FnOnce() -> [u8; 32]) -> [u8; 32] {
    if matches_f74 {
        BASELINE_F74D75BC_BUILD
    } else if let Some(b) = stored
        && b != [0u8; 32]
        && b != BASELINE_F74D75BC_BUILD
    {
        b
    } else {
        strict_build()
    }
}

/// Ensures the incremental index and `recompile-targets.txt` are loaded
/// synchronously before any pipeline worker queues or translates a shader,
/// regardless of `LARP_WARM_MANIFEST` or `LARP_PIPELINE_BLOBS`.
pub(crate) fn ensure_loaded() {
    if !enabled() || STATE.get().is_some() {
        return;
    }
    let _ = crate::host::host();
    let Some(dir) = super::blobs::entries_dir().or_else(|| super::blobs::dir().map(PathBuf::as_path)) else {
        return;
    };
    let env_id = super::manifest::env_identity_for_dir(dir);
    let _ = load(dir, *crate::shader_cache::strict_build(), env_id);
}

/// Sets whether `HOT_PASS_VERSION` should promote all shaders (`PrewarmMode::All`).
pub(crate) fn set_promote_all(all: bool) {
    if let Some(rt) = STATE.get() {
        rt.promote_all.store(all, Relaxed);
    }
}

/// Registers every shader in `shaders` as belonging to the active Hot tier
/// (`drawn-pipelines.txt` + compute + `quad-pipelines.txt`) before queueing so
/// workers immediately resolve `HOT_PASS_VERSION` without startup races.
pub(crate) fn mark_hot_shaders(shaders: &[Arc<super::Shader>]) {
    let Some(rt) = STATE.get() else { return };
    let mut to_add = Vec::new();
    {
        let hot = rt.hot_shaders.read().unwrap_or_else(|e| e.into_inner());
        for s in shaders {
            if let Some(h) = parse_hash16(&s.hash)
                && !hot.contains(&h)
            {
                to_add.push(h);
            }
        }
    }
    if to_add.is_empty() {
        return;
    }
    {
        let mut hot = rt.hot_shaders.write().unwrap_or_else(|e| e.into_inner());
        for &h in &to_add {
            hot.insert(h);
        }
    }
    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    let mut changed = false;
    for h in to_add {
        if guard.0.hot_shaders.insert(h) {
            changed = true;
        }
    }
    if changed {
        guard.1 = true;
    }
}

fn is_shader_hot_in(rt: &Runtime, shader_hash: u64) -> bool {
    rt.promote_all.load(Relaxed)
        || rt
            .hot_shaders
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&shader_hash)
}

/// Initializes the incremental dependency index beside `warm-manifest-v1.bin`.
/// Returns whether the non-exe environment identity matches the on-disk cache
/// (gating cross-build `warm-manifest-v1.bin` reuse in `manifest::load`).
pub(crate) fn load(entries_dir: &Path, strict_baseline: [u8; 32], current_env_identity: [u8; 32]) -> bool {
    if !enabled() {
        return false;
    }
    if let Some(rt) = STATE.get() {
        return rt.env_matches_disk;
    }
    let path = entries_dir.join(INDEX_FILE);
    let current_replacements = crate::shader_replace::active_fingerprints();
    let targets = load_targets(entries_dir);
    let matches_f74 = matches_f74d75bc_host_profile();
    let current_rules_fp = larp_shader::emit::rules_sources_fingerprint();

    let (disk, dirty, dirty_replacements, bootstrapped, env_matches_disk, migrated, rules_changed) =
        match std::fs::read(&path).ok().and_then(|b| DiskIndex::decode(&b)) {
            Some((mut disk, migrated)) if disk.env_identity == current_env_identity => {
                disk.baseline_build = choose_baseline(matches_f74, Some(disk.baseline_build), || strict_baseline);
                let dirty_reps = diff_replacements(&disk.replacements, &current_replacements);
                let rules_changed = disk.global_rules_fp != [0u8; 8] && disk.global_rules_fp != current_rules_fp;
                let is_dirty = migrated || !dirty_reps.is_empty() || rules_changed || disk.global_rules_fp == [0u8; 8];
                (disk, is_dirty, dirty_reps, false, true, migrated, rules_changed)
            }
            Some(_) => {
                let baseline_build = choose_baseline(matches_f74, None, || strict_baseline);
                let disk = DiskIndex {
                    baseline_build,
                    env_identity: current_env_identity,
                    global_rules_fp: current_rules_fp,
                    replacements: current_replacements.clone(),
                    shaders: HashMap::new(),
                    pipelines: HashMap::new(),
                    hot_shaders: HashSet::new(),
                };
                tracing::info!(
                    matches_f74,
                    "pipeline incremental cache: environment settings changed, resetting cross-env reuse"
                );
                (disk, true, HashSet::new(), true, false, false, false)
            }
            None => {
                let baseline_build = choose_baseline(matches_f74, None, || strict_baseline);
                let disk = DiskIndex {
                    baseline_build,
                    env_identity: current_env_identity,
                    global_rules_fp: current_rules_fp,
                    replacements: current_replacements.clone(),
                    shaders: HashMap::new(),
                    pipelines: HashMap::new(),
                    hot_shaders: HashSet::new(),
                };
                (disk, true, HashSet::new(), true, matches_f74, false, false)
            }
        };

    let has_saved_global_nonzero = disk
        .shaders
        .values()
        .any(|e| e.target_rev != 0 || e.global_pass_digest != 0)
        || disk.pipelines.values().any(|e| e.root_digest != 0);
    let hot_shaders = disk.hot_shaders.clone();

    tracing::info!(
        bootstrapped,
        migrated,
        env_matches_disk,
        rules_changed,
        shaders = disk.shaders.len(),
        pipelines = disk.pipelines.len(),
        hot_shaders = hot_shaders.len(),
        replacements = current_replacements.len(),
        dirty_replacements = dirty_replacements.len(),
        targets_active = !targets.is_empty(),
        "pipeline incremental cache: ready"
    );

    let _ = STATE.set(Runtime {
        path,
        targets,
        env_matches_disk,
        has_saved_global_nonzero: AtomicBool::new(has_saved_global_nonzero),
        promote_all: AtomicBool::new(false),
        rules_sources_changed: rules_changed,
        current_rules_fp,
        hot_shaders: RwLock::new(hot_shaders),
        dirty_replacements,
        current_replacements,
        replacements_committed: AtomicBool::new(bootstrapped),
        index: Mutex::new((disk, dirty)),
    });
    STATE.get().is_some_and(|rt| rt.env_matches_disk)
}

/// Resolves the shader-cache build key for `(container, variant)`:
/// - Uses the frozen baseline build key whenever no active pass version or
///   target rule invalidates this shader (100% disk HIT on `f74d75bc` cache).
/// - Uses `HOT_PASS_VERSION` for hot-tier shaders (and all shaders under
///   `PrewarmMode::All`), while cold shaders stay on `PASS_VERSION` (`0`).
/// - Statically classifies unclassified containers on demand so capability-bit
///   bumps only affect shaders that actually use those features.
pub(crate) fn resolve_shader_build_key(
    container: &[u8],
    variant: u8,
    strict_build: impl FnOnce() -> &'static [u8; 32],
) -> [u8; 32] {
    if !enabled() {
        return *strict_build();
    }
    if STATE.get().is_none() && crate::host::host_if_initialized().is_some() {
        ensure_loaded();
    }
    let matches_f74 = matches_f74d75bc_host_profile();
    let stored_baseline = STATE.get().map(|rt| {
        rt.index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .baseline_build
    });
    let baseline = choose_baseline(matches_f74, stored_baseline, || *strict_build());

    let shader_hash = container_hash64(container);
    let stage_bit = container_stage_bit(container);
    let quad_bit = if variant == VARIANT_QUAD_MASKED { FEAT_USED_QUAD_MASK } else { 0 };

    let (used_features, target_rev, is_hot) = match STATE.get() {
        Some(rt) => {
            let rev = rt.targets.rev_for(shader_hash, stage_bit);
            let is_hot = is_shader_hot_in(rt, shader_hash);
            let saved_features = rt
                .index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .shaders
                .get(&(shader_hash, variant))
                .map(|e| e.used_features);
            let features = match saved_features {
                Some(f) if (f & FEAT_STATIC_V3) != 0 => f | stage_bit | quad_bit,
                Some(old_f) => {
                    // Upgrade v2 feature mask lazily with full v3 static GFX10 classification.
                    let static_f = classify_container_static(container, variant == VARIANT_QUAD_MASKED);
                    old_f | static_f | stage_bit | quad_bit
                }
                None => classify_container_static(container, variant == VARIANT_QUAD_MASKED) | stage_bit | quad_bit,
            };
            (features, rev, is_hot)
        }
        None => (
            classify_container_static(container, variant == VARIANT_QUAD_MASKED) | stage_bit | quad_bit,
            0,
            false,
        ),
    };

    let pass_digest = effective_pass_digest(used_features, is_hot);
    if pass_digest == 0 && target_rev == 0 {
        return baseline;
    }

    let mut h = blake3::Hasher::new();
    h.update(b"LARP-INC-SHADER-V1");
    h.update(&baseline);
    h.update(&pass_digest.to_le_bytes());
    h.update(&target_rev.to_le_bytes());
    *h.finalize().as_bytes()
}

/// Records the translated shader's feature vector, `rules_for` digest, and
/// canonical output hash, tracking shader-level Early Cutoff hits.
pub(crate) fn note_shader_translated(
    shader_hash: u64,
    variant: u8,
    container: &[u8],
    host: &HostShader,
    programs: &[NativeProgram],
) {
    let Some(rt) = STATE.get() else { return };
    let quad_masked = variant == VARIANT_QUAD_MASKED;
    let used_features = classify_shader_features(host, programs, quad_masked);
    let stage_bit = stage_bit_of_hw(host.stage);
    let is_hot = is_shader_hot_in(rt, shader_hash);
    let pass_digest = effective_pass_digest(used_features, is_hot);
    let global_pass_digest = feature_version_digest(used_features, &PASS_VERSION);
    let target_rev = rt.targets.rev_for(shader_hash, stage_bit);
    let output_hash = crate::shader_cache::content_hash16(host);
    let rules_hash = rules_hash8(container);
    let tier = u8::from(is_hot);

    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    let next = ShaderEntry {
        used_features,
        pass_digest,
        global_pass_digest,
        output_hash,
        rules_hash,
        target_rev,
        tier,
    };
    if let Some(prev) = guard.0.shaders.get(&(shader_hash, variant)).copied() {
        if prev == next {
            return;
        }
        if prev.output_hash == output_hash
            && (prev.pass_digest != pass_digest
                || prev.target_rev != target_rev
                || (prev.rules_hash != [0u8; 8] && prev.rules_hash != rules_hash))
        {
            EARLY_CUTOFF_HITS.fetch_add(1, Relaxed);
        }
    }
    if next.target_rev != 0 || next.global_pass_digest != 0 {
        rt.has_saved_global_nonzero.store(true, Relaxed);
    }
    guard.0.shaders.insert((shader_hash, variant), next);
    guard.1 = true;
}

/// Records a pipeline's root-signature feature vector and combined canonical
/// stage output hash after description (powering `try_early_cutoff`).
pub(crate) fn note_pipeline_root(key_hex: &str, stage_names: &[&str], host_shaders: &[&HostShader]) {
    let Some(rt) = STATE.get() else { return };
    let Some(key) = hex16(key_hex) else { return };
    let used_root_features = classify_root_features(stage_names, host_shaders);
    let root_digest = root_version_digest(used_root_features, &ROOT_VERSION);
    let shader_outputs_hash = combine_shader_outputs(host_shaders);
    let next = PipelineRootEntry {
        used_root_features,
        root_digest,
        shader_outputs_hash,
    };
    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    if guard.0.pipelines.get(&key).copied() == Some(next) {
        return;
    }
    if next.root_digest != 0 {
        rt.has_saved_global_nonzero.store(true, Relaxed);
    }
    guard.0.pipelines.insert(key, next);
    guard.1 = true;
}

/// True Early Cutoff for warming pipelines marked dirty by a pass, rule, or
/// target change: translates/loads only the pipeline's shaders (fast CPU/cache)
/// and compares their combined canonical output hash against the saved manifest
/// pipeline's `shader_outputs_hash`. When identical (and root version unchanged),
/// returns `true` so `Pending::make` skips `HostPipeline::new` and D3D12 PSO
/// compilation completely.
pub(crate) fn try_early_cutoff(
    key_hex: &str,
    shaders: &[Arc<super::Shader>],
    is_quad: bool,
    _is_hot: bool,
) -> bool {
    let Some(rt) = STATE.get() else { return false };
    let Some(key) = hex16(key_hex) else { return false };
    let saved_root = {
        let guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        guard.0.pipelines.get(&key).copied()
    };
    let Some(saved_root) = saved_root else {
        return false;
    };
    if saved_root.shader_outputs_hash == [0u8; 16] {
        return false;
    }
    let want_root_digest = root_version_digest(saved_root.used_root_features, &ROOT_VERSION);
    if want_root_digest != saved_root.root_digest {
        return false;
    }
    let mut hosts = Vec::with_capacity(shaders.len());
    for s in shaders {
        let translated = if is_quad && s.stage == "pixel" {
            s.quad_translated()
        } else {
            s.translated()
        };
        let Some(t) = translated else {
            return false;
        };
        if s.used_lists_fallback() {
            return false;
        }
        hosts.push(&t.host);
    }
    if hosts.len() != shaders.len() || hosts.is_empty() {
        return false;
    }
    if combine_shader_outputs(&hosts) == saved_root.shader_outputs_hash {
        EARLY_CUTOFF_HITS.fetch_add(1, Relaxed);
        return true;
    }
    false
}

/// O(1)-fast-path per-pipeline dirty check before `Warm::Skip`.
///
/// - Cold pipelines (`is_hot == false`) are ONLY invalidated by global changes
///   (`dirty_replacements`, `recompile-targets.txt`, `PASS_VERSION`, `ROOT_VERSION`,
///   or changed `by_hash::rules_for`), NEVER by `HOT_PASS_VERSION`.
/// - Hot pipelines (`is_hot == true`) additionally check `HOT_PASS_VERSION`.
/// - When a capability bit is active and a shader has not yet been v3-classified,
///   its in-memory `Shader::container` is statically classified once and cached,
///   avoiding false-positive cascades on unrelated cold pipelines.
pub(crate) fn is_pipeline_dirty(
    key_hex: &str,
    shaders: &[Arc<super::Shader>],
    is_quad: bool,
    is_hot: bool,
) -> bool {
    let Some(rt) = STATE.get() else { return false };
    let effective_hot = is_hot || rt.promote_all.load(Relaxed);
    let has_any_global_pass = PASS_VERSION.iter().any(|&v| v != 0);
    let has_any_hot_pass = effective_hot && HOT_PASS_VERSION.iter().any(|&v| v != 0);
    let has_any_pass_bump = has_any_global_pass || has_any_hot_pass;
    let has_any_root_bump = ROOT_VERSION.iter().any(|&v| v != 0);
    let rules_changed = rt.rules_sources_changed;

    // Fast path: no dirty replacements, no target rules, no applicable pass/root
    // bumps, no rules_for source changes, and no previously saved global overrides
    // to revert.
    if rt.dirty_replacements.is_empty()
        && rt.targets.is_empty()
        && !has_any_pass_bump
        && !has_any_root_bump
        && !rules_changed
        && !rt.has_saved_global_nonzero.load(Relaxed)
    {
        return false;
    }

    let mut pending_static_updates: Vec<((u64, u8), u64, [u8; 8])> = Vec::new();
    let mut dirty = false;

    {
        let guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        let mut root_stage_mask = 0u32;
        for s in shaders {
            let Some(h) = parse_hash16(&s.hash) else {
                dirty = true;
                break;
            };
            let sc = stage_code_of_name(s.stage);
            let sb = stage_bit_of_name(s.stage);
            root_stage_mask |= root_stage_bit_of_name(s.stage);

            // 1. Per-shader replacement added / modified / removed.
            if rt.dirty_replacements.contains(&(h, sc)) {
                dirty = true;
                break;
            }

            // 2. Targeted override (`recompile-targets.txt`) per variant.
            let want_rev = rt.targets.rev_for(h, sb);
            let primary_variant = if is_quad && s.stage == "pixel" {
                VARIANT_QUAD_MASKED
            } else if crate::shader_replace::has(&s.hash, s.stage) {
                VARIANT_LISTS
            } else {
                VARIANT_NORMAL
            };
            let saved_entry = guard.0.shaders.get(&(h, primary_variant)).copied();
            let saved_rev = saved_entry.map_or(0, |e| e.target_rev);
            if want_rev != saved_rev {
                dirty = true;
                break;
            }

            // 3. `by_hash::rules_for` / `SCOPED_*` change detection (only when
            //    aggregate fingerprint actually changed since previous run).
            if rules_changed
                && !s.container.is_empty()
                && let Some(e) = saved_entry
                && e.rules_hash != [0u8; 8]
            {
                if rules_hash8(&s.container) != e.rules_hash {
                    dirty = true;
                    break;
                }
            }

            // 4. Fine-grained compiler pass version check (tier-isolated).
            let saved_digest = match saved_entry {
                Some(e) if effective_hot => e.pass_digest,
                Some(e) => e.global_pass_digest,
                None => 0,
            };
            if has_any_pass_bump || saved_digest != 0 {
                let quad_bit = if primary_variant == VARIANT_QUAD_MASKED {
                    FEAT_USED_QUAD_MASK
                } else {
                    0
                };
                let features = match saved_entry {
                    Some(e) if (e.used_features & FEAT_STATIC_V3) != 0 => e.used_features | sb | quad_bit,
                    other => {
                        let static_f = if !s.container.is_empty() {
                            classify_container_static(&s.container, primary_variant == VARIANT_QUAD_MASKED)
                        } else {
                            ALL_CAPABILITY_BITS
                        };
                        let merged = other.map_or(0, |e| e.used_features) | static_f | sb | quad_bit;
                        if !s.container.is_empty() {
                            pending_static_updates.push((
                                (h, primary_variant),
                                merged,
                                rules_hash8(&s.container),
                            ));
                        }
                        merged
                    }
                };
                let want_digest = effective_pass_digest(features, effective_hot);
                if want_digest != saved_digest {
                    dirty = true;
                    break;
                }
            }

            // Also check any saved `lists` variant entry if primary is NORMAL.
            if primary_variant == VARIANT_NORMAL
                && let Some(lists_entry) = guard.0.shaders.get(&(h, VARIANT_LISTS)).copied()
            {
                if want_rev != lists_entry.target_rev {
                    dirty = true;
                    break;
                }
                let lists_saved = if effective_hot {
                    lists_entry.pass_digest
                } else {
                    lists_entry.global_pass_digest
                };
                if has_any_pass_bump || lists_saved != 0 {
                    let want_digest = effective_pass_digest(lists_entry.used_features | sb, effective_hot);
                    if want_digest != lists_saved {
                        dirty = true;
                        break;
                    }
                }
            }
        }

        // 5. Fine-grained root-signature version bump (or reversion back to 0).
        if !dirty {
            let saved_root = hex16(key_hex).and_then(|k| guard.0.pipelines.get(&k).copied());
            let saved_root_digest = saved_root.map_or(0, |e| e.root_digest);
            if has_any_root_bump || saved_root_digest != 0 {
                let features = saved_root.map_or(root_stage_mask | ALL_ROOT_CAPABILITY_BITS, |e| {
                    e.used_root_features | root_stage_mask
                });
                let want_digest = root_version_digest(features, &ROOT_VERSION);
                if want_digest != saved_root_digest {
                    dirty = true;
                }
            }
        }
    }

    // Persist newly classified static features so subsequent checks are O(1).
    if !pending_static_updates.is_empty() {
        let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        for ((h, var), merged_features, rh) in pending_static_updates {
            let entry = guard.0.shaders.entry((h, var)).or_default();
            entry.used_features |= merged_features;
            if entry.rules_hash == [0u8; 8] {
                entry.rules_hash = rh;
            }
        }
        guard.1 = true;
    }

    if dirty {
        DIRTY_PIPELINES.fetch_add(1, Relaxed);
    }
    dirty
}

/// Persists `incremental-index-v1.bin` atomically when dirty.
/// Replacement fingerprints and `global_rules_fp` are committed once startup
/// `HOLD` finishes so a crash mid-compile remains fail-closed.
pub(crate) fn flush(hold_finished: bool) -> Option<io::Result<usize>> {
    let rt = STATE.get()?;
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let (bytes, shader_count) = {
        let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        if hold_finished && !rt.replacements_committed.swap(true, Relaxed) {
            if guard.0.replacements != rt.current_replacements {
                guard.0.replacements = rt.current_replacements.clone();
                guard.1 = true;
            }
            if guard.0.global_rules_fp != rt.current_rules_fp {
                guard.0.global_rules_fp = rt.current_rules_fp;
                guard.1 = true;
            }
        } else if guard.0.global_rules_fp == [0u8; 8] {
            guard.0.global_rules_fp = rt.current_rules_fp;
            guard.1 = true;
        }
        if !guard.1 {
            return None;
        }
        guard.1 = false;
        (guard.0.encode(), guard.0.shaders.len())
    };
    match write_whole(&rt.path, &bytes) {
        Ok(()) => {
            tracing::debug!(
                shaders = shader_count,
                early_cutoff = EARLY_CUTOFF_HITS.load(Relaxed),
                dirty_pipelines = DIRTY_PIPELINES.load(Relaxed),
                "pipeline incremental cache: index saved"
            );
            Some(Ok(shader_count))
        }
        Err(e) => {
            rt.index.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
            Some(Err(e))
        }
    }
}

fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_file_name(format!("incremental-index-v1.{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_version_digest_isolates_unrelated_passes() {
        let mut versions = [0u16; 64];
        assert_eq!(feature_version_digest(FEAT_STAGE_MESH | FEAT_USED_FP16, &versions), 0);

        versions[FEAT_STAGE_MESH.trailing_zeros() as usize] = 1;
        assert_ne!(feature_version_digest(FEAT_STAGE_MESH | FEAT_USED_FP16, &versions), 0);
        assert_eq!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &versions), 0);
        assert_eq!(feature_version_digest(FEAT_STAGE_COMPUTE | FEAT_USED_LDS, &versions), 0);

        versions[FEAT_USED_FP16.trailing_zeros() as usize] = 2;
        assert_ne!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &versions), 0);
        assert_eq!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_BFE, &versions), 0);

        // FEAT_STATIC_V3 marker bit must never affect digest values.
        assert_eq!(
            feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &versions),
            feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16 | FEAT_STATIC_V3, &versions)
        );
    }

    #[test]
    fn tiered_hot_promotion_keeps_cold_at_zero_and_matches_global_promotion() {
        let mut global = [0u16; 64];
        let mut hot = [0u16; 64];
        hot[FEAT_USED_MESH_FOLDABLE.trailing_zeros() as usize] = 1;

        let mesh_fold_feats = FEAT_STAGE_MESH | FEAT_USED_MESH_FOLDABLE | FEAT_STATIC_V3;
        let mesh_other_feats = FEAT_STAGE_MESH | FEAT_USED_LDS | FEAT_STATIC_V3;

        // Cold shaders stay at 0 even when HOT_PASS_VERSION is bumped.
        assert_eq!(feature_version_digest_tiered(mesh_fold_feats, &global, &hot, false), 0);
        // Hot foldable mesh shader gets non-zero digest; hot non-foldable mesh stays at 0.
        let hot_digest = feature_version_digest_tiered(mesh_fold_feats, &global, &hot, true);
        assert_ne!(hot_digest, 0);
        assert_eq!(feature_version_digest_tiered(mesh_other_feats, &global, &hot, true), 0);

        // Promoting the same pass version to global keeps the EXACT same digest for hot shaders!
        global[FEAT_USED_MESH_FOLDABLE.trailing_zeros() as usize] = 1;
        assert_eq!(
            feature_version_digest_tiered(mesh_fold_feats, &global, &hot, true),
            hot_digest
        );
        assert_eq!(
            feature_version_digest_tiered(mesh_fold_feats, &global, &hot, false),
            hot_digest
        );
    }

    #[test]
    fn root_version_digest_isolates_stages() {
        let mut versions = [0u16; 32];
        assert_eq!(root_version_digest(ROOT_STAGE_MESH | ROOT_HAS_DIRECT_CONSTANTS, &versions), 0);
        versions[ROOT_STAGE_MESH.trailing_zeros() as usize] = 1;
        assert_ne!(root_version_digest(ROOT_STAGE_MESH | ROOT_HAS_DIRECT_CONSTANTS, &versions), 0);
        assert_eq!(root_version_digest(ROOT_STAGE_COMPUTE | ROOT_HAS_DIRECT_CONSTANTS, &versions), 0);
        assert_eq!(root_version_digest(ROOT_STAGE_VERTEX | ROOT_STAGE_PIXEL, &versions), 0);
    }

    #[test]
    fn targets_parse_handles_hashes_stages_all_and_comments() {
        let text = "\
            # Target only top 2 shaders + mesh stage\n\
            adc5c689b0552cc2 rev=3 # mesh gbuffer\n\
            2dc364df5d3278b8\n\
            stage:mesh rev=2\n\
            not-a-valid-line\n\
        ";
        let t = Targets::parse(text);
        assert!(!t.is_empty());
        assert_eq!(t.rev_for(0xadc5_c689_b055_2cc2, FEAT_STAGE_MESH), 3);
        assert_eq!(t.rev_for(0x2dc3_64df_5d32_78b8, FEAT_STAGE_COMPUTE), 1);
        assert_eq!(t.rev_for(0x1111_2222_3333_4444, FEAT_STAGE_MESH), 2);
        assert_eq!(t.rev_for(0x1111_2222_3333_4444, FEAT_STAGE_PIXEL), 0);
        assert_eq!(t.rev_for(0x1111_2222_3333_4444, FEAT_STAGE_COMPUTE), 0);
        assert_eq!(t.rev_for(0x1111_2222_3333_4444, ALL_STAGE_BITS), 2);
        assert_eq!(container_stage_bit(b"not a dxbc container"), ALL_STAGE_BITS);
    }

    #[test]
    fn disk_index_v3_round_trips_and_migrates_v2() {
        let mut idx = DiskIndex {
            baseline_build: BASELINE_F74D75BC_BUILD,
            env_identity: [0x5A; 32],
            global_rules_fp: [0x11; 8],
            replacements: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            hot_shaders: HashSet::from([0xadc5_c689_b055_2cc2, 0x2dc3_64df_5d32_78b8]),
        };
        idx.replacements.insert((0x381e_f164_94cc_782d, 3), [0xAB; 16]);
        idx.shaders.insert(
            (0xadc5_c689_b055_2cc2, VARIANT_NORMAL),
            ShaderEntry {
                used_features: FEAT_STAGE_MESH | FEAT_USED_MESH_FOLDABLE | FEAT_STATIC_V3,
                pass_digest: 42,
                global_pass_digest: 0,
                output_hash: [0xCD; 16],
                rules_hash: [0x77; 8],
                target_rev: 1,
                tier: 1,
            },
        );
        idx.pipelines.insert(
            [0xEF; 16],
            PipelineRootEntry {
                used_root_features: ROOT_STAGE_MESH | ROOT_STAGE_PIXEL | ROOT_HAS_DIRECT_CONSTANTS,
                root_digest: 7,
                shader_outputs_hash: [0x33; 16],
            },
        );
        let bytes = idx.encode();
        assert_eq!(DiskIndex::decode(&bytes), Some((idx, false)));
        assert_eq!(DiskIndex::decode(&bytes[..bytes.len() - 3]), None);
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(DiskIndex::decode(&bad_magic), None);

        // Verify seamless v2 -> v3 migration preserves baseline_build & env_identity!
        let mut v2 = Vec::new();
        v2.extend_from_slice(INDEX_MAGIC);
        v2.extend_from_slice(&INDEX_VERSION_V2.to_le_bytes());
        v2.extend_from_slice(&BASELINE_F74D75BC_BUILD);
        v2.extend_from_slice(&[0x5A; 32]);
        v2.extend_from_slice(&1u32.to_le_bytes()); // 1 replacement
        v2.extend_from_slice(&0x1234u64.to_le_bytes());
        v2.push(3);
        v2.extend_from_slice(&[0xAA; 16]);
        v2.extend_from_slice(&1u32.to_le_bytes()); // 1 shader
        v2.extend_from_slice(&0x5678u64.to_le_bytes());
        v2.push(VARIANT_NORMAL);
        v2.extend_from_slice(&(FEAT_STAGE_PIXEL | FEAT_USED_FP16).to_le_bytes());
        v2.extend_from_slice(&0u64.to_le_bytes());
        v2.extend_from_slice(&[0xBB; 16]);
        v2.extend_from_slice(&0u32.to_le_bytes());
        v2.extend_from_slice(&1u32.to_le_bytes()); // 1 pipeline
        v2.extend_from_slice(&[0xCC; 16]);
        v2.extend_from_slice(&ROOT_STAGE_PIXEL.to_le_bytes());
        v2.extend_from_slice(&0u64.to_le_bytes());

        let (migrated_idx, was_migrated) = DiskIndex::decode(&v2).expect("v2 decode");
        assert!(was_migrated);
        assert_eq!(migrated_idx.baseline_build, BASELINE_F74D75BC_BUILD);
        assert_eq!(migrated_idx.env_identity, [0x5A; 32]);
        assert_eq!(migrated_idx.global_rules_fp, [0u8; 8]);
        assert_eq!(migrated_idx.shaders[&(0x5678, VARIANT_NORMAL)].rules_hash, [0u8; 8]);
        assert_eq!(migrated_idx.pipelines[&[0xCC; 16]].shader_outputs_hash, [0u8; 16]);
    }

    #[test]
    fn choose_baseline_never_reuses_f74_key_on_mismatched_host_profile() {
        let strict = [0x99u8; 32];
        assert_eq!(
            choose_baseline(true, Some(strict), || strict),
            BASELINE_F74D75BC_BUILD
        );
        assert_eq!(
            choose_baseline(false, Some(BASELINE_F74D75BC_BUILD), || strict),
            strict
        );
        let custom = [0x42u8; 32];
        assert_eq!(choose_baseline(false, Some(custom), || strict), custom);
    }

    #[test]
    fn diff_replacements_marks_only_added_changed_or_removed_shaders() {
        let mut saved = HashMap::new();
        saved.insert((0x1111, 3), [1u8; 16]);
        saved.insert((0x2222, 2), [2u8; 16]);
        saved.insert((0x3333, 3), [3u8; 16]);

        let mut current = HashMap::new();
        current.insert((0x1111, 3), [1u8; 16]);
        current.insert((0x2222, 2), [9u8; 16]);
        current.insert((0x4444, 4), [4u8; 16]);

        let dirty = diff_replacements(&saved, &current);
        assert!(!dirty.contains(&(0x1111, 3)));
        assert!(dirty.contains(&(0x2222, 2)));
        assert!(dirty.contains(&(0x3333, 3)));
        assert!(dirty.contains(&(0x4444, 4)));
        assert_eq!(dirty.len(), 3);
    }

    #[test]
    fn prewarm_mode_respects_explicit_values_and_preload_default() {
        assert_eq!(parse_prewarm_mode(None, false), PrewarmMode::Hot);
        assert_eq!(parse_prewarm_mode(None, true), PrewarmMode::All);
        assert_eq!(parse_prewarm_mode(Some("hot"), true), PrewarmMode::Hot);
        assert_eq!(parse_prewarm_mode(Some("drawn"), true), PrewarmMode::Hot);
        assert_eq!(parse_prewarm_mode(Some("all"), false), PrewarmMode::All);
        assert_eq!(parse_prewarm_mode(Some("full"), false), PrewarmMode::All);
    }

    #[test]
    fn combine_shader_outputs_distinguishes_packed_shifts_abi() {
        let mut a = larp_shader::emit::host::stub_ps();
        let mut b = a.clone();
        assert_eq!(combine_shader_outputs(&[&a]), combine_shader_outputs(&[&b]));
        b.packed_shifts = true;
        assert_ne!(combine_shader_outputs(&[&a]), combine_shader_outputs(&[&b]));
        a.packed_shifts = true;
        assert_eq!(combine_shader_outputs(&[&a]), combine_shader_outputs(&[&b]));
    }

    #[test]
    fn f74d75bc_profile_rejects_shader_env_overrides() {
        let title_limit = 1_000_000 - (2 + (1 << 17) + (1 << 18));
        assert!(matches_f74d75bc_host_profile_with(
            larp_shader::emit::DEFAULT_LOOP_LIMIT,
            999_999,
            title_limit,
            true,
            true,
            false,
            7,
            true,
            true,
            true,
            BASELINE_SHADER_OPT,
            |_| None,
        ));
        assert!(matches_f74d75bc_host_profile_with(
            larp_shader::emit::DEFAULT_LOOP_LIMIT,
            999_999,
            title_limit,
            true,
            true,
            false,
            7,
            true,
            true,
            true,
            larp_shader::emit::DEFAULT_SHADER_OPT,
            |_| None,
        ));
        assert!(!matches_f74d75bc_host_profile_with(
            larp_shader::emit::DEFAULT_LOOP_LIMIT,
            999_999,
            title_limit,
            true,
            true,
            true,
            7,
            true,
            true,
            true,
            larp_shader::emit::DEFAULT_SHADER_OPT,
            |_| None,
        ));
        assert!(!matches_f74d75bc_host_profile_with(
            larp_shader::emit::DEFAULT_LOOP_LIMIT,
            999_999,
            title_limit,
            true,
            true,
            false,
            0,
            true,
            true,
            true,
            BASELINE_SHADER_OPT,
            |_| None,
        ));
        assert!(!matches_f74d75bc_host_profile_with(
            larp_shader::emit::DEFAULT_LOOP_LIMIT,
            999_999,
            title_limit,
            true,
            true,
            false,
            7,
            true,
            true,
            true,
            BASELINE_SHADER_OPT,
            |name| (name == "LARP_SHADER_OPT").then(|| "0".into()),
        ));
    }
}
