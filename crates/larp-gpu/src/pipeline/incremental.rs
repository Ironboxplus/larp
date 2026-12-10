//! Zero-cascade incremental shader & pipeline cache controller.
//!
//! Replaces monolithic whole-source (`larp_shader::sources`) and whole-binary
//! (`exe_hash`) cache invalidation with a fine-grained feature dependency graph
//! (`rustc`/Salsa-style), output content-hash Early Cutoff, per-shader
//! replacement fingerprinting, explicit local target overrides
//! (`recompile-targets.txt`), and dual `hot` / `all` startup prewarm modes.
//!
//! Default ON (`LARP_INCREMENTAL_CACHE=0` or `strict` restores upstream strict
//! whole-build invalidation).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use larp_shader::emit::HostShader;
use larp_shader::{Container, FourCC, HwStage, NativeProgram};

/// Verified 256-bit BLAKE3 `shader_cache::build()` digest of commit `f74d75bc`
/// on native Wave32 NVIDIA RTX 4060 (`views=1_000_000`, `host_float_bits=7`,
/// `native_f16=true`, `hw_f16_rtz=true`, `w32_opt=true`, `shader_opt=ALL`,
/// `loop_limit=1<<20`, default switches).
///
/// Verified directly against existing files in `Larp/cache/shaders/` so this
/// build inherits 100% of `f74d75bc`'s translated DXILs and PSO blobs with
/// zero re-translation or recompilation.
pub(crate) const BASELINE_F74D75BC_BUILD: [u8; 32] = [
    0x16, 0xfd, 0xb3, 0xb3, 0x7e, 0x2a, 0x46, 0xe2,
    0x7e, 0x44, 0x4a, 0xa9, 0x59, 0xee, 0x0d, 0x1a,
    0xc4, 0x05, 0x1d, 0xd3, 0xbb, 0x47, 0x9e, 0x56,
    0xb0, 0x48, 0x68, 0x61, 0x40, 0xf7, 0xbf, 0xa1,
];

const INDEX_FILE: &str = "incremental-index-v1.bin";
const INDEX_MAGIC: &[u8; 8] = b"LARPINC1";
const INDEX_VERSION: u32 = 1;
const TARGETS_FILE: &str = "recompile-targets.txt";

// --- Fine-grained shader feature bitmask (`u64`) ---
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

/// All non-stage capability bits (used conservatively when a shader has not yet
/// been classified in the sidecar index).
const ALL_CAPABILITY_BITS: u64 = !0xFu64;

/// Per-feature compiler pass version table.
///
/// Every entry starts at `0` (frozen `f74d75bc` baseline). Future compiler
/// optimizations bump ONLY the specific feature bit(s) they modify; shaders
/// without those feature bits set are never invalidated.
pub(crate) const PASS_VERSION: [u16; 64] = [0; 64];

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
    /// + `quad-pipelines.txt`; never-drawn cold graphics pipelines compile on demand.
    Hot,
    /// Full release precompile mode: `HOLD` waits for all listed pipelines.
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
    let mut mask = features;
    let mut any_nonzero = false;
    let mut h = blake3::Hasher::new();
    h.update(b"SFV1");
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

/// Cheaply inspects a console DXBC container to extract its hardware stage bit.
fn container_stage_bit(container: &[u8]) -> u64 {
    let Ok(c) = Container::parse(container) else {
        return 0;
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return 0;
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return 0;
    };
    programs
        .iter()
        .map(|p| stage_bit_of_hw(p.stage))
        .find(|&b| b != 0)
        .unwrap_or(0)
}

/// Statically classifies which compiler feature bits a translated shader uses.
/// Fail-closed on GFX10 decode error (sets all capability bits so no future
/// pass version bump is ever missed).
pub(crate) fn classify_shader_features(
    host: &HostShader,
    programs: &[NativeProgram],
    quad_masked: bool,
) -> u64 {
    use larp_shader::emit::SLOT_MEMORY;
    use larp_shader::emit::sites::{SLOT_RTAS, is_rtas_slot};
    use larp_shader::gfx10::{Encoding, Fields, decode};

    let mut f = stage_bit_of_hw(host.stage);
    if !host.direct_constants.is_empty() {
        f |= FEAT_USED_DIRECT_CONSTANTS;
    }
    if !host.static_samplers.is_empty() {
        f |= FEAT_USED_STATIC_SAMPLERS;
    }
    if quad_masked {
        f |= FEAT_USED_QUAD_MASK;
    }
    if host.root_srvs.iter().any(|&s| s == SLOT_MEMORY) || host.root_uavs.iter().any(|&s| s == SLOT_MEMORY) {
        f |= FEAT_USED_MEMORY_VM;
    }
    if host.root_srvs.iter().any(|&s| is_rtas_slot(s) || s == SLOT_RTAS) {
        f |= FEAT_USED_RAYQUERY;
    }

    for prog in programs {
        f |= stage_bit_of_hw(prog.stage);
        if prog.wave64 {
            f |= FEAT_USED_WAVE64_CROSS_HALF;
        }
        match decode(&prog.code) {
            Ok(insts) => {
                for inst in &insts {
                    if inst.encoding == Encoding::Ds {
                        f |= FEAT_USED_LDS;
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
                            && let Ok(Fields::Sopp { imm }) = inst.fields()
                            && (imm & 0xF) == 9
                        {
                            f |= FEAT_USED_MESH_ALLOC_REQ;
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
                    }
                }
            }
            Err(_) => {
                f |= ALL_CAPABILITY_BITS;
            }
        }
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

    pub(crate) fn rev_for(&self, shader_hash: u64, stage_bit: u64) -> u32 {
        let h_rev = self.by_hash.get(&shader_hash).copied().unwrap_or(0);
        let s_rev = self.by_stage.get(&stage_bit).copied().unwrap_or(0);
        self.all_rev.max(h_rev).max(s_rev)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.all_rev == 0 && self.by_hash.is_empty() && self.by_stage.is_empty()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShaderEntry {
    pub(crate) used_features: u64,
    pub(crate) pass_digest: u64,
    pub(crate) dxil_hash: [u8; 16],
    pub(crate) target_rev: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PipelineRootEntry {
    pub(crate) used_root_features: u32,
    pub(crate) root_digest: u64,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct DiskIndex {
    baseline_build: [u8; 32],
    replacements: HashMap<(u64, u8), [u8; 16]>,
    shaders: HashMap<u64, ShaderEntry>,
    pipelines: HashMap<[u8; 16], PipelineRootEntry>,
}

impl DiskIndex {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            8 + 4 + 32 + 12 + self.replacements.len() * 25 + self.shaders.len() * 44 + self.pipelines.len() * 28,
        );
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&self.baseline_build);

        let mut reps: Vec<((u64, u8), [u8; 16])> = self.replacements.iter().map(|(&k, &v)| (k, v)).collect();
        reps.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(reps.len() as u32).to_le_bytes());
        for ((h, sc), fp) in reps {
            out.extend_from_slice(&h.to_le_bytes());
            out.push(sc);
            out.extend_from_slice(&fp);
        }

        let mut shs: Vec<(u64, ShaderEntry)> = self.shaders.iter().map(|(&k, &v)| (k, v)).collect();
        shs.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(shs.len() as u32).to_le_bytes());
        for (h, e) in shs {
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&e.used_features.to_le_bytes());
            out.extend_from_slice(&e.pass_digest.to_le_bytes());
            out.extend_from_slice(&e.dxil_hash);
            out.extend_from_slice(&e.target_rev.to_le_bytes());
        }

        let mut pips: Vec<([u8; 16], PipelineRootEntry)> = self.pipelines.iter().map(|(&k, &v)| (k, v)).collect();
        pips.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(pips.len() as u32).to_le_bytes());
        for (k, e) in pips {
            out.extend_from_slice(&k);
            out.extend_from_slice(&e.used_root_features.to_le_bytes());
            out.extend_from_slice(&e.root_digest.to_le_bytes());
        }
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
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
        if ver != INDEX_VERSION {
            return None;
        }
        let baseline_build: [u8; 32] = take(&mut at, 32)?.try_into().ok()?;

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
            let used_features = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let pass_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let dxil_hash: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            let target_rev = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
            shaders.insert(h, ShaderEntry { used_features, pass_digest, dxil_hash, target_rev });
        }

        let pip_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut pipelines = HashMap::with_capacity(pip_count.min(131072));
        for _ in 0..pip_count {
            let k: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            let used_root_features = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
            let root_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            pipelines.insert(k, PipelineRootEntry { used_root_features, root_digest });
        }

        Some(Self { baseline_build, replacements, shaders, pipelines })
    }
}

struct Runtime {
    path: PathBuf,
    targets: Targets,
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
const BASELINE_SHADER_OPT: u32 = 0x1FFF;

/// Checks whether the current host's translation settings match the verified
/// `f74d75bc` RTX 4060 baseline profile (so `BASELINE_F74D75BC_BUILD` is 100%
/// sound without serving mismatched env-override translations).
pub(crate) fn matches_f74d75bc_host_profile_with(
    limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    wave32: bool,
    w32_opt: bool,
    host_float_bits: u32,
    host_nvidia: bool,
    host_native_f16: bool,
    host_hw_f16_rtz: bool,
    shader_opt: u32,
    mut env_var: impl FnMut(&str) -> Option<std::ffi::OsString>,
) -> bool {
    const EXPECTED_VIEWS: u32 = 1_000_000;
    const EXPECTED_TITLE_LIMIT: u32 = EXPECTED_VIEWS - (2 + (1 << 17) + (1 << 18));
    if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT
        || view_heap_limit != EXPECTED_VIEWS - 1
        || view_title_limit != EXPECTED_TITLE_LIMIT
        || !wave32
        || !w32_opt
        || host_float_bits != 7
        || !host_nvidia
        || !host_native_f16
        || !host_hw_f16_rtz
        || shader_opt != BASELINE_SHADER_OPT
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
            blobs_entries_dir
                .parent()
                .and_then(Path::parent)
                .unwrap_or(blobs_entries_dir)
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

/// Initializes the incremental dependency index beside `warm-manifest-v1.bin`.
pub(crate) fn load(entries_dir: &Path, strict_baseline: [u8; 32]) {
    if !enabled() || STATE.get().is_some() {
        return;
    }
    let path = entries_dir.join(INDEX_FILE);
    let current_replacements = crate::shader_replace::active_fingerprints();
    let targets = load_targets(entries_dir);

    let (disk, dirty, dirty_replacements, bootstrapped) = match std::fs::read(&path).ok().and_then(|b| DiskIndex::decode(&b)) {
        Some(mut disk) => {
            // Upgrade baseline to verified `f74d75bc` hash if this host matches
            // its profile and the index stored a zero placeholder.
            if disk.baseline_build == [0u8; 32] {
                disk.baseline_build = if matches_f74d75bc_host_profile() {
                    BASELINE_F74D75BC_BUILD
                } else {
                    strict_baseline
                };
            }
            let dirty_reps = diff_replacements(&disk.replacements, &current_replacements);
            let is_dirty = !dirty_reps.is_empty();
            (disk, is_dirty, dirty_reps, false)
        }
        None => {
            // Seamless first-launch bootstrap: inherit existing `f74d75bc`
            // cache & current `shader-replace/` set with zero false invalidations.
            let baseline_build = if matches_f74d75bc_host_profile() {
                BASELINE_F74D75BC_BUILD
            } else {
                strict_baseline
            };
            let disk = DiskIndex {
                baseline_build,
                replacements: current_replacements.clone(),
                shaders: HashMap::new(),
                pipelines: HashMap::new(),
            };
            (disk, true, HashSet::new(), true)
        }
    };

    tracing::info!(
        bootstrapped,
        shaders = disk.shaders.len(),
        pipelines = disk.pipelines.len(),
        replacements = current_replacements.len(),
        dirty_replacements = dirty_replacements.len(),
        targets_active = !targets.is_empty(),
        "pipeline incremental cache: ready"
    );

    let _ = STATE.set(Runtime {
        path,
        targets,
        dirty_replacements,
        current_replacements,
        replacements_committed: AtomicBool::new(bootstrapped),
        index: Mutex::new((disk, dirty)),
    });
}

/// Resolves the shader-cache build key for `container`:
/// - Uses the frozen baseline build key whenever no active pass version or
///   target rule invalidates this shader (100% disk HIT on `f74d75bc` cache).
/// - Derives a scoped key `blake3(domain || baseline || pass_digest || target_rev)`
///   when a matching pass version or target override applies.
pub(crate) fn resolve_shader_build_key(
    container: &[u8],
    strict_build: impl FnOnce() -> &'static [u8; 32],
) -> [u8; 32] {
    if !enabled() {
        return *strict_build();
    }
    let matches_f74 = matches_f74d75bc_host_profile();
    let baseline = if matches_f74 {
        BASELINE_F74D75BC_BUILD
    } else if let Some(rt) = STATE.get() {
        let guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0.baseline_build != [0u8; 32] {
            guard.0.baseline_build
        } else {
            *strict_build()
        }
    } else {
        *strict_build()
    };

    let shader_hash = container_hash64(container);
    let stage_bit = container_stage_bit(container);
    let (used_features, target_rev) = match STATE.get() {
        Some(rt) => {
            let rev = rt.targets.rev_for(shader_hash, stage_bit);
            let features = rt
                .index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .shaders
                .get(&shader_hash)
                .map_or(stage_bit | ALL_CAPABILITY_BITS, |e| e.used_features | stage_bit);
            (features, rev)
        }
        None => (stage_bit | ALL_CAPABILITY_BITS, 0),
    };

    let pass_digest = feature_version_digest(used_features, &PASS_VERSION);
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

/// Records the translated shader's feature vector and checks for Early Cutoff
/// (unchanged output DXIL bytes).
pub(crate) fn note_shader_translated(
    shader_hash: u64,
    host: &HostShader,
    programs: &[NativeProgram],
    quad_masked: bool,
) {
    let Some(rt) = STATE.get() else { return };
    let used_features = classify_shader_features(host, programs, quad_masked);
    let stage_bit = stage_bit_of_hw(host.stage);
    let pass_digest = feature_version_digest(used_features, &PASS_VERSION);
    let target_rev = rt.targets.rev_for(shader_hash, stage_bit);
    let dxil_full = blake3::hash(&host.dxil);
    let mut dxil_hash = [0u8; 16];
    dxil_hash.copy_from_slice(&dxil_full.as_bytes()[..16]);

    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    let next = ShaderEntry { used_features, pass_digest, dxil_hash, target_rev };
    if let Some(prev) = guard.0.shaders.get(&shader_hash).copied() {
        if prev == next {
            return;
        }
        if prev.dxil_hash == dxil_hash && (prev.pass_digest != pass_digest || prev.target_rev != target_rev) {
            EARLY_CUTOFF_HITS.fetch_add(1, Relaxed);
        }
    }
    guard.0.shaders.insert(shader_hash, next);
    guard.1 = true;
}

/// Records a pipeline's root-signature feature vector after description.
pub(crate) fn note_pipeline_root(key_hex: &str, stage_names: &[&str], host_shaders: &[&HostShader]) {
    let Some(rt) = STATE.get() else { return };
    let Some(key) = hex16(key_hex) else { return };
    let used_root_features = classify_root_features(stage_names, host_shaders);
    let root_digest = root_version_digest(used_root_features, &ROOT_VERSION);
    let next = PipelineRootEntry { used_root_features, root_digest };
    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    if guard.0.pipelines.get(&key).copied() == Some(next) {
        return;
    }
    guard.0.pipelines.insert(key, next);
    guard.1 = true;
}

/// O(1) per-pipeline dirty check before `Warm::Skip`.
///
/// Returns `true` ONLY when at least one shader in `shaders` had its individual
/// replacement file changed, matched an active `recompile-targets.txt` rule
/// whose `rev` differs from last run, had a bumped `PASS_VERSION`, or this
/// pipeline had a bumped `ROOT_VERSION`.
pub(crate) fn is_pipeline_dirty(key_hex: &str, shaders: &[Arc<super::Shader>]) -> bool {
    let Some(rt) = STATE.get() else { return false };
    let has_any_pass_bump = PASS_VERSION.iter().any(|&v| v != 0);
    let has_any_root_bump = ROOT_VERSION.iter().any(|&v| v != 0);

    // Fast path: no dirty replacements, no target rules, no bumped pass/root versions.
    if rt.dirty_replacements.is_empty() && rt.targets.is_empty() && !has_any_pass_bump && !has_any_root_bump {
        return false;
    }

    let guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    let mut root_stage_mask = 0u32;
    for s in shaders {
        let Some(h) = parse_hash16(&s.hash) else {
            return true;
        };
        let sc = stage_code_of_name(s.stage);
        let sb = stage_bit_of_name(s.stage);
        root_stage_mask |= root_stage_bit_of_name(s.stage);

        // 1. Per-shader replacement added / modified / removed.
        if rt.dirty_replacements.contains(&(h, sc)) {
            DIRTY_PIPELINES.fetch_add(1, Relaxed);
            return true;
        }

        // 2. Targeted override (`recompile-targets.txt`).
        let want_rev = rt.targets.rev_for(h, sb);
        let saved_entry = guard.0.shaders.get(&h).copied();
        let saved_rev = saved_entry.map_or(0, |e| e.target_rev);
        if want_rev != saved_rev {
            DIRTY_PIPELINES.fetch_add(1, Relaxed);
            return true;
        }

        // 3. Fine-grained compiler pass version bump.
        if has_any_pass_bump {
            let features = saved_entry.map_or(sb | ALL_CAPABILITY_BITS, |e| e.used_features | sb);
            let want_digest = feature_version_digest(features, &PASS_VERSION);
            let saved_digest = saved_entry.map_or(0, |e| e.pass_digest);
            if want_digest != saved_digest {
                DIRTY_PIPELINES.fetch_add(1, Relaxed);
                return true;
            }
        }
    }

    // 4. Fine-grained root-signature version bump.
    if has_any_root_bump {
        let saved_root = hex16(key_hex).and_then(|k| guard.0.pipelines.get(&k).copied());
        let features = saved_root.map_or(root_stage_mask | ALL_ROOT_CAPABILITY_BITS, |e| {
            e.used_root_features | root_stage_mask
        });
        let want_digest = root_version_digest(features, &ROOT_VERSION);
        let saved_digest = saved_root.map_or(0, |e| e.root_digest);
        if want_digest != saved_digest {
            DIRTY_PIPELINES.fetch_add(1, Relaxed);
            return true;
        }
    }

    false
}

/// Persists `incremental-index-v1.bin` atomically when dirty.
/// Replacement fingerprints are committed once startup `HOLD` finishes so a
/// crash mid-compile never loses track of remaining dirty replacement pipelines.
pub(crate) fn flush(hold_finished: bool) -> Option<io::Result<usize>> {
    let rt = STATE.get()?;
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let (bytes, shader_count) = {
        let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        if hold_finished
            && !rt.replacements_committed.swap(true, Relaxed)
            && guard.0.replacements != rt.current_replacements
        {
            guard.0.replacements = rt.current_replacements.clone();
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

        // Bump only MESH pass version: pixel & compute shaders stay at 0!
        versions[FEAT_STAGE_MESH.trailing_zeros() as usize] = 1;
        assert_ne!(feature_version_digest(FEAT_STAGE_MESH | FEAT_USED_FP16, &versions), 0);
        assert_eq!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &versions), 0);
        assert_eq!(feature_version_digest(FEAT_STAGE_COMPUTE | FEAT_USED_LDS, &versions), 0);

        // Bump only FP16 pass version: non-FP16 shaders stay unaffected!
        versions[FEAT_USED_FP16.trailing_zeros() as usize] = 2;
        assert_ne!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &versions), 0);
        assert_eq!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_BFE, &versions), 0);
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
    }

    #[test]
    fn disk_index_round_trips_and_rejects_corrupt_data() {
        let mut idx = DiskIndex {
            baseline_build: BASELINE_F74D75BC_BUILD,
            replacements: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
        };
        idx.replacements.insert((0x381e_f164_94cc_782d, 3), [0xAB; 16]);
        idx.shaders.insert(
            0xadc5_c689_b055_2cc2,
            ShaderEntry {
                used_features: FEAT_STAGE_MESH | FEAT_USED_MESH_ALLOC_REQ,
                pass_digest: 42,
                dxil_hash: [0xCD; 16],
                target_rev: 1,
            },
        );
        idx.pipelines.insert(
            [0xEF; 16],
            PipelineRootEntry {
                used_root_features: ROOT_STAGE_MESH | ROOT_STAGE_PIXEL | ROOT_HAS_DIRECT_CONSTANTS,
                root_digest: 7,
            },
        );
        let bytes = idx.encode();
        assert_eq!(DiskIndex::decode(&bytes), Some(idx));
        assert_eq!(DiskIndex::decode(&bytes[..bytes.len() - 3]), None);
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(DiskIndex::decode(&bad_magic), None);
    }

    #[test]
    fn diff_replacements_marks_only_added_changed_or_removed_shaders() {
        let mut saved = HashMap::new();
        saved.insert((0x1111, 3), [1u8; 16]);
        saved.insert((0x2222, 2), [2u8; 16]);
        saved.insert((0x3333, 3), [3u8; 16]);

        let mut current = HashMap::new();
        current.insert((0x1111, 3), [1u8; 16]); // unchanged
        current.insert((0x2222, 2), [9u8; 16]); // modified
        current.insert((0x4444, 4), [4u8; 16]); // added (0x3333 removed)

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
    fn f74d75bc_profile_rejects_shader_env_overrides() {
        let title_limit = 1_000_000 - (2 + (1 << 17) + (1 << 18));
        assert!(matches_f74d75bc_host_profile_with(
            larp_shader::emit::DEFAULT_LOOP_LIMIT,
            999_999,
            title_limit,
            true,
            true,
            7,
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
            0, // LARP_HOST_FLOAT=0!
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
            7,
            true,
            true,
            true,
            BASELINE_SHADER_OPT,
            |name| (name == "LARP_SHADER_OPT").then(|| "0".into()),
        ));
    }
}
