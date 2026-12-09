//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`HOIST`]: a `dx.op.createHandleFromHeap` of a uniform index, its
//!   `dx.op.annotateHandle`, and the pure instructions that cannot trap
//!   its index is made from move up to a block that dominates them: out of
//!   a loop whose blocks do not make the index, or to the nearest common
//!   dominator of the blocks that make the same handle, where [`REUSE`]
//!   makes the copies one. A handle is made, not read: making it on paths
//!   that never use it reads and writes nothing.
//! - [`LICM`]: an instruction of a natural loop whose operands are all
//!   computed before the loop is computed once, in a preheader block.
//! - [`COALESCE`]: merges contiguous provably non-wrapping intra-block scalar
//!   `rawBufferLoad.f32` calls (`mask = 1`, `align = 4`) on the same
//!   `(handle, base, shift)` into wide `mask = 3/7/15` loads.
//! - [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
//!   whenever sound float interval analysis proves `0 * Inf` / `0 * NaN`
//!   cannot occur and `-0.0` is impossible or unobservable.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::lower::host_max_wave;
use crate::emit::shader::{
    CONSTANTS_REACH, ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_TABLES,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Uniform heap handles, and the pure instructions their index is made
/// from, made once in a block above the loops and branches that use them.
pub const HOIST: u32 = 128;
/// Loop-invariant instructions computed once, before their natural loop.
pub const LICM: u32 = 256;
/// Merges contiguous provably non-wrapping scalar `rawBufferLoad.{f32,i32}` calls into wide loads.
pub const COALESCE: u32 = 512;
/// Eliminates or narrows provably redundant `v_mul_legacy_f32` zero-guards and non-NaN checks.
pub const FINITE_MUL: u32 = 1024;
/// Backward intra-block elision of dead-when-false masked selects.
/// Currently gated to Wave32 hosts in `shader::Shader::finish` until AMD RDNA
/// Wave64 runtime validation is added.
pub const MASKED_SELECT: u32 = 2048;
/// Intra-block Wave32 dead / redundant `dx.op.barrier` elimination
/// (`LARP_W32_BARRIER_OPT`): drops covered adjacent barriers, read-after-read
/// TGSM-only `barrier(9)` between LDS loads, and dead trailing TGSM-only
/// `barrier(9)` before `Term::Ret`.
pub const BARRIERS: u32 = 4096;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | HOIST | LICM | COALESCE | FINITE_MUL | MASKED_SELECT | BARRIERS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit value (`half` or `i16`), as a result or an operand.
    pub native_low_precision: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// (`c0..c(N-1), c0..c(N-1)`) cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// Maximum instruction-ID hole tolerated inside a single dense [`SpanLut`] run.
/// Keeping gaps `<= 16` guarantees `lut.len() <= 16 * tracked_len` strictly
/// (`O(M)`, independent of `Module::insts.len()`) while turning candidate ID
/// lookups from `O(log M)` binary searches into a single L1-cached array load.
const SPAN_LUT_MAX_GAP: u32 = 16;

/// Segmented direct-indexed lookup table mapping sorted tracked instruction IDs
/// to compact local indices `0..tracked_len`.
#[derive(Default)]
struct SpanLut {
    /// Sorted disjoint `(base_id, end_id_inclusive, lut_offset)` runs.
    runs: Vec<(u32, u32, u32)>,
    /// Direct lookup slots holding `local_idx` or [`EMPTY_SLOT`].
    lut: Vec<u32>,
}

impl SpanLut {
    fn build(&mut self, sorted_insts: &[(u32, u32)]) {
        self.runs.clear();
        self.lut.clear();
        let Some(&(first_id, first_li)) = sorted_insts.first() else {
            return;
        };
        let last_id = sorted_insts[sorted_insts.len() - 1].0;
        let total_span = (last_id - first_id) as usize + 1;
        // Pack into one direct-indexed table whenever total span fits within the
        // same O(M) budget (`<= SPAN_LUT_MAX_GAP * M`), avoiding multi-run dispatch
        // across intra-block impure gaps or nearby candidate blocks.
        if total_span <= (SPAN_LUT_MAX_GAP as usize).saturating_mul(sorted_insts.len()) {
            self.lut.resize(total_span, EMPTY_SLOT);
            for &(id, li) in sorted_insts {
                self.lut[(id - first_id) as usize] = li;
            }
            self.runs.push((first_id, last_id, 0));
            return;
        }
        let mut run_base = first_id;
        let mut run_end = first_id;
        let mut run_off = 0u32;
        self.lut.push(first_li);
        for &(id, li) in &sorted_insts[1..] {
            let gap = id - run_end;
            if gap <= SPAN_LUT_MAX_GAP {
                if gap > 1 {
                    self.lut.resize(self.lut.len() + (gap - 1) as usize, EMPTY_SLOT);
                }
                self.lut.push(li);
                run_end = id;
            } else {
                self.runs.push((run_base, run_end, run_off));
                run_base = id;
                run_end = id;
                run_off = self.lut.len() as u32;
                self.lut.push(li);
            }
        }
        self.runs.push((run_base, run_end, run_off));
    }

    #[inline(always)]
    fn get(&self, id: u32) -> Option<u32> {
        let runs = self.runs.as_slice();
        match runs {
            [] => None,
            &[(base, end, off)] => {
                let delta = id.wrapping_sub(base);
                if delta <= end - base {
                    let v = self.lut[(off + delta) as usize];
                    if v != EMPTY_SLOT {
                        return Some(v);
                    }
                }
                None
            }
            _ if runs.len() <= 4 => {
                for &(base, end, off) in runs {
                    if id < base {
                        return None;
                    }
                    if id <= end {
                        let v = self.lut[(off + (id - base)) as usize];
                        return (v != EMPTY_SLOT).then_some(v);
                    }
                }
                None
            }
            _ => {
                let idx = runs.partition_point(|&(base, ..)| base <= id);
                if idx == 0 {
                    return None;
                }
                let (base, end, off) = runs[idx - 1];
                if id <= end {
                    let v = self.lut[(off + (id - base)) as usize];
                    if v != EMPTY_SLOT {
                        return Some(v);
                    }
                }
                None
            }
        }
    }
}

/// Reusable, hash-free scratch arena for [`Module::elide_masked_selects`].
///
/// Every container is a plain `Vec` (so per-block `clear()` is strictly `O(1)`)
/// reused across fixpoint rounds of [`Module::optimise`] with zero whole-module
/// `self.insts.len()` arrays. Peak scratch scales as
/// `O(M + max S_blk + B_total + F)` — tracked pure span instructions (`M`),
/// maximum per-block `Select` count across inspected blocks including rejected
/// ones (`max S_blk`), total block count (`B_total`, including unreachable
/// blocks in the reachability bitmap), and declared functions (`F`) — keeping
/// unrelated non-select ALU filler instructions out of heap allocation.
#[derive(Default)]
struct ElideSelectScratch {
    reached: Vec<bool>,
    reach_stack: Vec<usize>,
    /// Precomputed per-function purity tag (`0` = impure, `1..=5` = pure DXIL op class)
    /// sized to `self.funcs.len()` to avoid string matching inside hot loops.
    func_pure_kind: Vec<u8>,
    /// `(blk_id, first_sel_pos, last_sel_pos, sels_start, sels_end, local_start, local_end)`
    /// for reachable blocks with at least one triggerable predicate (`sel_count >= 2`
    /// or intra-block `i1 and` predicate implication).
    cand_blocks: Vec<(usize, u32, u32, u32, u32, u32, u32)>,
    /// Sorted `(inst_id, local_idx)` pairs for tracked pure instructions inside
    /// candidate `[first_sel..=last_sel]` spans, indexed via [`SpanLut`].
    sorted_insts: Vec<(u32, u32)>,
    span_lut: SpanLut,
    total_uses: Vec<u32>,
    /// Pre-sorted per-candidate-block selects `(cond_id, body_pos, sid)` collected
    /// once in Step 1 (`[sels_start..sels_end]` per block) so Step 4 never re-scans
    /// or re-sorts block bodies.
    all_sels: Vec<(u32, u32, u32)>,
    /// Distinct sorted predicate instruction IDs in the current block (`0..P`).
    blk_cond_ids: Vec<u32>,
    /// `(first_body_pos, ci)` ordering predicates deterministically by first use.
    blk_cond_order: Vec<(u32, u32)>,
    /// Contiguous `[start, end)` slices into `blk_sels` for each `ci in 0..P`.
    sel_range: Vec<(u32, u32)>,
    /// Per-block `i1 and` predicate descendant pairs `(anc_ci, depth, k_ci)`
    /// sorted by `(anc_ci, depth, k_ci)` so the 63-descendant cap always keeps
    /// shallowest descendants first.
    desc_pairs: Vec<(u32, u8, u32)>,
    /// Contiguous `[start, end)` slices into `desc_pairs` for each `anc_ci in 0..P`
    /// (length capped at 63 so `valid_cs.len() <= 64`).
    desc_range: Vec<(u32, u32)>,
    in_valid: Vec<u32>,
    valid_cs: Vec<u32>,
    /// Per-block backward-walk state sized only to `local_end - local_start`.
    rem_gen: Vec<u32>,
    rem_val: Vec<u32>,
    masked_gen: Vec<u32>,
    replaced_in_blk: Vec<bool>,
    queue: Vec<u32>,
    /// Indices into `cand_blocks` that committed at least one replacement.
    modified_cands: Vec<usize>,
    /// Sparse replacement & path-compression tables sized only to replaced selects.
    repl_pairs: Vec<(u32, V)>,
    resolved: Vec<Option<V>>,
    resolve_mark: Vec<u32>,
    chain: Vec<u32>,
    /// Dense local-index map (`0..tracked_len`) populated only when `repl_pairs`
    /// is non-empty for `O(1)` scoped operand rewrites.
    resolved_by_local: Vec<Option<V>>,
}


/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Per block: its immediate dominator (the entry's own; `usize::MAX`
    /// for a block not reached).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` (both reached; see [`Tree::idom`]).
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// [`HOIST`]: the shape of a handle and of the instructions its index is
/// made from, so that copies in different blocks compare equal. A value
/// [`Module::hoistable_index`] does not look through stays itself
/// ([`HandleSig::Inst`]).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum HandleSig {
    Global(u32),
    Func(u32),
    Int(u32, u64),
    Const(u32),
    Inst(u32),
    Bin(u8, Ty, Box<HandleSig>, Box<HandleSig>),
    Cast(u8, Ty, Box<HandleSig>),
    Extract(Box<HandleSig>, u32),
    Call(u32, Vec<HandleSig>),
}

/// A natural loop: its header and the blocks that reach a back edge to it
/// without passing it.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// [`LICM`]: the cheap instructions (neither calls nor loads) moved out of
/// one loop at most: each holds a register for the whole loop.
const LICM_CHEAP: usize = 32;

/// [`LICM`]: the rows of 16 bytes a constant buffer can hold
/// (`D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT`). A row at a constant index
/// below it may be read before the branch that guarded it.
const CBUFFER_ROWS: u64 = 4096;


/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// [`LICM`]: whether a call with an effect may end the lane's run, so that
/// what follows it is not run on every entry into its loop: a discard, and
/// any call but a barrier, an output or a store to a resource.
fn may_end_lane(f: &Func) -> bool {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    !(name == "barrier"
        || name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(name, "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream")
        || name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange"))
}


/// Root address space of a pointer operand traced through `Op::Gep` chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrRoot {
    /// Initialized constant table global (immutable).
    ConstGlobal,
    /// Thread-group shared memory global (`space == 3`, LDS/TGSM).
    SharedGlobal,
    /// Any other pointer (conservative).
    Unknown,
}

/// Intra-block `dx.op.barrier(mode)` state machine for [`BARRIERS`]:
/// 1. Adjacent covered barrier: `B1(m1) -> [Effect::Pure*] -> B2(m2)` with
///    `(m2 & m1) == m2` drops `B2`.
/// 2. Read-after-read TGSM-only middle barrier:
///    `B_anchor(m & 9 == 9) -> [>=1 LDS load] -> B_mid(9) -> [>=1 LDS load] -> B_end(m & 9 == 9) | Ret`
///    (with only pure ops, proven read-only SRV loads, or lane ops in between) drops `B_mid`.
/// 3. Dead trailing TGSM-only barrier before `Term::Ret`:
///    `B_tail(mode)` with `(mode & 1) != 0 && (mode & !(1 | 8)) == 0` (explicitly
///    excluding UAV/device fence bits `2 | 4` and fence-only `mode == 8`) followed
///    only by pure ops / const-table loads / proven read-only SRV reads / non-LDS
///    non-atomic sink stores and ending in `Term::Ret` drops `B_tail`.
#[derive(Default)]
struct BarrierState {
    adj: Option<u64>,
    rar: RarState,
    dead_tail: Option<usize>,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
        self.dead_tail = None;
    }

    fn is_group_tgsm_only(mode: u64) -> bool {
        (mode & 1) != 0 && (mode & !(1 | 8)) == 0
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal => {}
            PtrRoot::SharedGlobal => {
                self.dead_tail = None;
                match &mut self.rar {
                    RarState::AfterAnchor { saw_lds_load, .. }
                    | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                    RarState::TailBeforeRet { .. } | RarState::None => {}
                }
            }
            PtrRoot::Unknown => self.reset(),
        }
    }

    fn on_readonly_srv_read(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if mid_mode & (2 | 4) == 0 =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_lanes(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid { mid_mode, mid_pos, saw_lds_load: true, .. }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}


impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let mut effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS | DEAD | HOIST | LICM | COALESCE | FINITE_MUL) != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        let mut masked_select_clean = false;
        let mut masked_select_scratch = ElideSelectScratch::default();
        let merges = passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS) != 0;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS | HOIST | LICM | MASKED_SELECT) != 0 {
            let mut licm_loops = passes & LICM != 0;
            let mut licm_cheap = FxHashMap::<usize, usize>::default();
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and a value
            // moved out of a loop meets its copies before the loop.
            // `merge`, `retype_float_phis`, `split_i64_pair_eq`,
            // `drop_dead_insts`, and `elide_masked_selects_with_scratch` change
            // no branch target, so the dominator tree holds until `prune`,
            // `simplify_cfg`, or `licm` changes the CFG.
            let mut tree = None;
            for _ in 0..4 {
                // Handles first: the copies lifted to one block are one
                // value for this round's [`REUSE`].
                let mut changed = passes & HOIST != 0 && self.hoist_handles();
                if merges {
                    let eff = effects.as_deref().expect("effects computed");
                    changed |= self.merge(passes, eff, &mut tree);
                }
                let mut reached = None;
                if passes & FOLD != 0 {
                    let eff = effects.as_deref().expect("effects computed");
                    changed |= self.retype_float_phis();
                    changed |= self.split_i64_pair_eq();
                    let pruned = self.prune();
                    if pruned && passes & LICM != 0 {
                        licm_loops = true;
                    }
                    changed |= pruned;
                    if changed {
                        dead_clean = false;
                        masked_select_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`, and so
                        // `elide_masked_selects` sees dead-free use counts while
                        // reusing `reached` without a second CFG walk.
                        reached = Some(self.drop_dead_insts(eff));
                        dead_clean = true;
                    }
                    if passes & MASKED_SELECT != 0 && !masked_select_clean {
                        if self.elide_masked_selects_with_scratch(
                            &mut masked_select_scratch,
                            reached.as_deref(),
                        ) {
                            changed = true;
                            dead_clean = false;
                            masked_select_clean = false;
                        } else {
                            masked_select_clean = true;
                        }
                    }
                    let simplified = self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                        masked_select_clean = false;
                    }
                    if pruned || simplified {
                        tree = None;
                    }
                    changed |= simplified;
                } else {
                    if changed {
                        dead_clean = false;
                        masked_select_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        let eff = effects.as_deref().expect("effects computed");
                        reached = Some(self.drop_dead_insts(eff));
                        dead_clean = true;
                    }
                    if passes & MASKED_SELECT != 0 && !masked_select_clean {
                        if self.elide_masked_selects_with_scratch(
                            &mut masked_select_scratch,
                            reached.as_deref(),
                        ) {
                            changed = true;
                            dead_clean = false;
                            masked_select_clean = false;
                        } else {
                            masked_select_clean = true;
                        }
                    }
                }
                if licm_loops {
                    let eff = effects.as_deref().expect("effects computed");
                    match self.licm(eff, &mut licm_cheap) {
                        Some(moved) => {
                            if moved {
                                changed = true;
                                masked_select_clean = false;
                                tree = None;
                            }
                        }
                        None => licm_loops = false,
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & COALESCE != 0 {
            let coalesced = self.coalesce_raw_loads() | self.coalesce_raw_stores();
            if coalesced {
                dead_clean = false;
                effects = Some(self.effects());
                if merges {
                    let eff = effects.as_deref().expect("effects computed");
                    let mut tree = None;
                    self.merge(passes, eff, &mut tree);
                }
            }
        }
        if passes & FINITE_MUL != 0 && self.simplify_legacy_mul() {
            dead_clean = false;
            if merges {
                let eff = effects.as_deref().expect("effects computed");
                let mut tree = None;
                self.merge(passes, eff, &mut tree);
            }
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let eff = effects.as_deref().expect("effects computed");
                self.drop_dead_insts(eff);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
    }

    /// Splits 64-bit equality/inequality comparisons over packed 32-bit pairs
    /// `icmp eq/ne i64 ((zext hi1 << 32) | zext lo1), ((zext hi2 << 32) | zext lo2)`
    /// (including `zext`-only halves, `shl 32`-only halves, carry-free `add`,
    /// and 64-bit constants) into native 32-bit comparisons combined by `and`/`or`:
    /// - `eq`: `(lo1 == lo2) & (hi1 == hi2)`
    /// - `ne`: `(lo1 != lo2) | (hi1 != hi2)`
    ///
    /// Eliminates synthetic 64-bit pair packing (`zext` + `shl 32` + `or` +
    /// `icmp i64`) while leaving true 64-bit arithmetic and relational
    /// comparisons untouched.
    fn split_i64_pair_eq(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Half32 {
            Val(V),
            Const(u32),
        }

        let zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, src) if m.int_bits(m.type_of(src)) == Some(32) => Some(src),
                _ => None,
            }
        };
        let shl32_zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, base, sh) if m.int_k(sh) == Some((64, 32)) => zext_i32(m, base),
                _ => None,
            }
        };
        let unpack = |m: &Module, v: V| -> Option<(Half32, Half32)> {
            if let Some((64, k)) = m.int_k(v) {
                return Some((Half32::Const(k as u32), Half32::Const((k >> 32) as u32)));
            }
            if let Some(lo) = zext_i32(m, v) {
                return Some((Half32::Val(lo), Half32::Const(0)));
            }
            if let Some(hi) = shl32_zext_i32(m, v) {
                return Some((Half32::Const(0), Half32::Val(hi)));
            }
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Or | Bin::Add, x, y) = m.insts[id as usize].op else {
                return None;
            };
            let match_ordered = |a: V, b: V| -> Option<(Half32, Half32)> {
                if let (Some(lo), Some(hi)) = (zext_i32(m, a), shl32_zext_i32(m, b)) {
                    return Some((Half32::Val(lo), Half32::Val(hi)));
                }
                if let (Some(hi), Some((64, k))) = (shl32_zext_i32(m, a), m.int_k(b))
                    && (k >> 32) == 0
                {
                    return Some((Half32::Const(k as u32), Half32::Val(hi)));
                }
                if let (Some(lo), Some((64, k))) = (zext_i32(m, a), m.int_k(b))
                    && (k & 0xffff_ffff) == 0
                {
                    return Some((Half32::Val(lo), Half32::Const((k >> 32) as u32)));
                }
                None
            };
            match_ordered(x, y).or_else(|| match_ordered(y, x))
        };

        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for inst_id in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, b_val) = self.insts[inst_id as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && let (Some((lo1, hi1)), Some((lo2, hi2))) = (unpack(self, a), unpack(self, b_val))
                {
                    let to_v = |m: &mut Module, h: Half32| match h {
                        Half32::Val(v) => v,
                        Half32::Const(k) => m.i32(k),
                    };
                    if hi1 == hi2 {
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, l1, l2);
                        new_body.push(inst_id);
                    } else if lo1 == lo2 {
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, h1, h2);
                        new_body.push(inst_id);
                    } else {
                        let i1t = self.insts[inst_id as usize].ty;
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        let cmp_lo_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, l1, l2),
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
                        });
                        let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[inst_id as usize].op =
                            Op::Bin(comb, V::Inst(cmp_lo_id), V::Inst(cmp_hi_id));
                        new_body.push(cmp_lo_id);
                        new_body.push(cmp_hi_id);
                        new_body.push(inst_id);
                    }
                    changed = true;
                } else {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }
        changed
    }


    fn fill_func_pure_kind(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.funcs.len());
        for f in &self.funcs {
            let kind = match f.name.as_str() {
                "dx.op.unary.f32" | "dx.op.unary.f16" => 1,
                "dx.op.unaryBits.i32" => 2,
                "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => 3,
                "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => 4,
                "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => 5,
                _ => 0,
            };
            out.push(kind);
        }
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant or out-of-range shifts.
    #[inline]
    fn is_pure_lane_scalar_op(&self, id: u32, func_pure_kind: &[u8]) -> bool {
        let inst = &self.insts[id as usize];
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => {
                    matches!(
                        self.types[inst.ty.0 as usize],
                        TypeDef::Half | TypeDef::Float | TypeDef::Double
                    )
                }
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp
                | Cast::FpExt
                | Cast::FpTrunc,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let kind = func_pure_kind[*f as usize];
                if kind == 0 {
                    return false;
                }
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match kind {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86). Enforce exact arity
                    // so every queued pure op visits at most 4 operands.
                    1 => args.len() == 2 && (6..=29).contains(&code),
                    2 => args.len() == 2 && (30..=34).contains(&code),
                    3 => args.len() == 3 && (35..=40).contains(&code),
                    4 => args.len() == 4 && (46..=53).contains(&code),
                    5 => args.len() == 2 && matches!(code, 130 | 131),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Confining propagation strictly to intra-block uses guarantees
    /// `delta cross-block live-in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and collapsing chained predicated
    /// arithmetic directly).
    #[cfg(test)]
    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut scratch = ElideSelectScratch::default();
        self.elide_masked_selects_with_scratch_stats(&mut scratch, None)
    }

    fn elide_masked_selects_with_scratch(
        &mut self,
        scratch: &mut ElideSelectScratch,
        known_reached: Option<&[bool]>,
    ) -> bool {
        self.elide_masked_selects_with_scratch_stats(scratch, known_reached)
            .changed
    }

    #[inline(never)]
    fn elide_masked_selects_with_scratch_stats(
        &mut self,
        scratch: &mut ElideSelectScratch,
        known_reached: Option<&[bool]>,
    ) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        let single_block = self.blocks.len() == 1;
        let reached_slice: &[bool] = if single_block {
            &[true]
        } else {
            match known_reached {
                Some(r) if r.len() == self.blocks.len() => r,
                _ => {
                    self.fill_reached(&mut scratch.reached, &mut scratch.reach_stack);
                    &scratch.reached
                }
            }
        };

        // 1. Identify reachable candidate blocks that actually have at least one
        //    triggerable predicate (`sel_count >= 2` or an intra-block `i1 and`
        //    implication edge). Filtering unrelated-predicate blocks here avoids
        //    both Step 2 span indexing and the Step 3 module-wide use scan, and
        //    retains pre-sorted `all_sels` slices so Step 4 never re-scans or re-sorts.
        scratch.cand_blocks.clear();
        scratch.all_sels.clear();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached_slice[b] || blk.body.len() < 2 {
                continue;
            }
            let sels_start = scratch.all_sels.len();
            let mut first_sel = u32::MAX;
            let mut last_sel = 0u32;
            for (pos, &id) in blk.body.iter().enumerate() {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    let p = pos as u32;
                    if first_sel == u32::MAX {
                        first_sel = p;
                    }
                    last_sel = p;
                    scratch.all_sels.push((c, p, id));
                }
            }
            if scratch.all_sels.len() - sels_start < 2 {
                scratch.all_sels.truncate(sels_start);
                continue;
            }
            let blk_sels = &mut scratch.all_sels[sels_start..];
            blk_sels.sort_unstable_by_key(|&(c, pos, _)| (c, pos));
            let mut has_trigger = false;
            for w in blk_sels.windows(2) {
                if w[0].0 == w[1].0 {
                    has_trigger = true;
                    break;
                }
            }
            if !has_trigger {
                // Distinct predicates only: check whether any `i1 and` condition
                // has an ancestor (depth <= 4) among the block's predicates.
                scratch.blk_cond_ids.clear();
                let mut any_and = false;
                for &(c, _, _) in blk_sels.iter() {
                    scratch.blk_cond_ids.push(c);
                    if matches!(self.insts[c as usize].op, Op::Bin(Bin::And, _, _))
                        && self.int_bits(self.insts[c as usize].ty) == Some(1)
                    {
                        any_and = true;
                    }
                }
                if any_and {
                    'probe: for &k_id in &scratch.blk_cond_ids {
                        if !matches!(self.insts[k_id as usize].op, Op::Bin(Bin::And, _, _)) {
                            continue;
                        }
                        let mut anc_q: [(u32, u8); 31] = [(0, 0); 31];
                        anc_q[0] = (k_id, 0);
                        let mut q_head = 0usize;
                        let mut q_len = 1usize;
                        while q_head < q_len {
                            let (cur, depth) = anc_q[q_head];
                            q_head += 1;
                            if depth >= 4 || self.int_bits(self.insts[cur as usize].ty) != Some(1) {
                                continue;
                            }
                            let Op::Bin(Bin::And, a, b_op) = self.insts[cur as usize].op else {
                                continue;
                            };
                            for op in [a, b_op] {
                                let V::Inst(parent) = op else { continue };
                                if scratch.blk_cond_ids.binary_search(&parent).is_ok() {
                                    has_trigger = true;
                                    break 'probe;
                                }
                                if !anc_q[..q_len].iter().any(|&(id, _)| id == parent)
                                    && q_len < anc_q.len()
                                {
                                    anc_q[q_len] = (parent, depth + 1);
                                    q_len += 1;
                                }
                            }
                        }
                    }
                }
            }
            if has_trigger {
                scratch.cand_blocks.push((
                    b,
                    first_sel,
                    last_sel,
                    sels_start as u32,
                    scratch.all_sels.len() as u32,
                    0,
                    0,
                ));
            } else {
                scratch.all_sels.truncate(sels_start);
            }
        }
        if scratch.cand_blocks.is_empty() {
            return stats;
        }

        // 2. Index ONLY pure instructions inside candidate `[first_sel..=last_sel]`
        //    spans in exact block-body order, and build the segmented O(M) `SpanLut`.
        if scratch.func_pure_kind.len() != self.funcs.len() {
            self.fill_func_pure_kind(&mut scratch.func_pure_kind);
        }
        scratch.sorted_insts.clear();
        let mut next_local = 0u32;
        let mut min_cand_id = u32::MAX;
        let mut max_cand_id = 0u32;
        let mut is_sorted = true;
        let mut prev_id = 0u32;
        for entry in &mut scratch.cand_blocks {
            let (b, first_sel, last_sel, _, _, ref mut local_start, ref mut local_end) = *entry;
            *local_start = next_local;
            for &id in &self.blocks[b].body[first_sel as usize..=last_sel as usize] {
                if self.is_pure_lane_scalar_op(id, &scratch.func_pure_kind) {
                    if next_local > 0 && id < prev_id {
                        is_sorted = false;
                    }
                    prev_id = id;
                    scratch.sorted_insts.push((id, next_local));
                    next_local += 1;
                    min_cand_id = min_cand_id.min(id);
                    max_cand_id = max_cand_id.max(id);
                }
            }
            *local_end = next_local;
        }
        if !is_sorted {
            scratch.sorted_insts.sort_unstable_by_key(|&(id, _)| id);
        }
        scratch.span_lut.build(&scratch.sorted_insts);

        let tracked_len = next_local as usize;
        scratch.total_uses.clear();
        scratch.total_uses.resize(tracked_len, 0);

        // 3. Count exact module-wide uses ONLY for tracked candidate instructions
        //    using O(1) `SpanLut` indexing (specializing the dominant single-run case
        //    and skipping the unreachable prefix `[0..first_sel]` on acyclic
        //    single-block modules).
        let single_acyclic_start = if single_block {
            let blk0 = &self.blocks[0];
            let self_edge = matches!(
                blk0.term,
                Some(Term::Br(0) | Term::CondBr(_, 0, _) | Term::CondBr(_, _, 0))
            );
            if !self_edge && blk0.phis.is_empty() {
                Some(scratch.cand_blocks[0].1 as usize)
            } else {
                None
            }
        } else {
            None
        };
        if let &[(base, end, off)] = scratch.span_lut.runs.as_slice() {
            let lut =
                &scratch.span_lut.lut[off as usize..off as usize + (end - base) as usize + 1];
            let total_uses = &mut scratch.total_uses;
            let mut bump = |v: V| {
                if let V::Inst(id) = v
                    && let Some(&li) = lut.get(id.wrapping_sub(base) as usize)
                    && li != EMPTY_SLOT
                {
                    total_uses[li as usize] = total_uses[li as usize].saturating_add(1);
                }
            };
            if let Some(start_pos) = single_acyclic_start {
                let blk = &self.blocks[0];
                for &id in &blk.body[start_pos..] {
                    for_each_operand(&self.insts[id as usize].op, &mut bump);
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    bump(c);
                }
            } else {
                for (b, blk) in self.blocks.iter().enumerate() {
                    if !reached_slice[b] {
                        continue;
                    }
                    for &p in &blk.phis {
                        for_each_operand(&self.insts[p as usize].op, &mut bump);
                    }
                    for &id in &blk.body {
                        for_each_operand(&self.insts[id as usize].op, &mut bump);
                    }
                    if let Some(Term::CondBr(c, ..)) = blk.term {
                        bump(c);
                    }
                }
            }
        } else {
            let span_lut = &scratch.span_lut;
            let total_uses = &mut scratch.total_uses;
            let mut bump = |v: V| {
                if let V::Inst(id) = v
                    && id >= min_cand_id
                    && id <= max_cand_id
                    && let Some(li) = span_lut.get(id)
                {
                    total_uses[li as usize] = total_uses[li as usize].saturating_add(1);
                }
            };
            if let Some(start_pos) = single_acyclic_start {
                let blk = &self.blocks[0];
                for &id in &blk.body[start_pos..] {
                    for_each_operand(&self.insts[id as usize].op, &mut bump);
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    bump(c);
                }
            } else {
                for (b, blk) in self.blocks.iter().enumerate() {
                    if !reached_slice[b] {
                        continue;
                    }
                    for &p in &blk.phis {
                        for_each_operand(&self.insts[p as usize].op, &mut bump);
                    }
                    for &id in &blk.body {
                        for_each_operand(&self.insts[id as usize].op, &mut bump);
                    }
                    if let Some(Term::CondBr(c, ..)) = blk.term {
                        bump(c);
                    }
                }
            }
        }

        scratch.repl_pairs.clear();
        scratch.modified_cands.clear();
        let mut min_repl_id = u32::MAX;
        let mut max_repl_id = 0u32;

        // 4. Process each candidate block independently using compact, hash-free
        //    per-block tables (`Vec::clear()` is O(1) across blocks).
        for cand_i in 0..scratch.cand_blocks.len() {
            let (blk_id, _first_sel, _last_sel, sels_start, sels_end, local_start, local_end) =
                scratch.cand_blocks[cand_i];
            let blk_pure = (local_end - local_start) as usize;
            let blk = &self.blocks[blk_id];

            scratch.blk_cond_ids.clear();
            scratch.blk_cond_order.clear();
            scratch.sel_range.clear();

            // `all_sels[sels_start..sels_end]` is already grouped by `(cond_id, body_pos)` from Step 1.
            let mut sel_pos = sels_start as usize;
            let sel_limit = sels_end as usize;
            while sel_pos < sel_limit {
                let (c, first_pos, _) = scratch.all_sels[sel_pos];
                let start = sel_pos;
                sel_pos += 1;
                while sel_pos < sel_limit && scratch.all_sels[sel_pos].0 == c {
                    sel_pos += 1;
                }
                let ci = scratch.blk_cond_ids.len() as u32;
                scratch.blk_cond_ids.push(c);
                scratch.blk_cond_order.push((first_pos, ci));
                scratch.sel_range.push((start as u32, sel_pos as u32));
            }
            // Preserve block-body predicate encounter order deterministically.
            scratch.blk_cond_order.sort_unstable_by_key(|&(pos, _)| pos);

            let cond_len = scratch.blk_cond_ids.len();
            scratch.desc_pairs.clear();
            scratch.desc_range.clear();
            scratch.desc_range.resize(cond_len, (0, 0));

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            // Build per-block `i1 and` implication edges (depth <= 4) by walking
            // upward from each select condition in `blk_id` (<= 31 nodes on stack,
            // zero module-sized adjacency arrays, O(log P) sorted lookup). Sorting
            // by `(anc_ci, depth, k_ci)` ensures the 63-descendant cap prefers
            // shallowest descendants over deeper ones regardless of instruction ID.
            let mut block_exhausted = false;
            for k_ci in 0..cond_len {
                let k_id = scratch.blk_cond_ids[k_ci];
                let mut anc_q: [(u32, u8); 31] = [(0, 0); 31];
                anc_q[0] = (k_id, 0);
                let mut q_head = 0usize;
                let mut q_len = 1usize;
                while q_head < q_len {
                    let (cur, depth) = anc_q[q_head];
                    q_head += 1;
                    if depth >= 4 {
                        continue;
                    }
                    if self.int_bits(self.insts[cur as usize].ty) != Some(1) {
                        continue;
                    }
                    let Op::Bin(Bin::And, a, b_op) = self.insts[cur as usize].op else {
                        continue;
                    };
                    for op in [a, b_op] {
                        let V::Inst(parent) = op else {
                            continue;
                        };
                        if !consume() {
                            block_exhausted = true;
                            break;
                        }
                        if anc_q[..q_len].iter().any(|&(id, _)| id == parent) {
                            continue;
                        }
                        let next_depth = depth + 1;
                        if q_len < anc_q.len() {
                            anc_q[q_len] = (parent, next_depth);
                            q_len += 1;
                        }
                        if let Ok(anc) = scratch.blk_cond_ids.binary_search(&parent) {
                            scratch.desc_pairs.push((anc as u32, next_depth, k_ci as u32));
                        }
                    }
                    if block_exhausted {
                        break;
                    }
                }
                if block_exhausted {
                    break;
                }
            }
            if block_exhausted {
                stats.budget_exhausted_blocks += 1;
                continue;
            }
            scratch.desc_pairs.sort_unstable();
            let mut dp = 0usize;
            while dp < scratch.desc_pairs.len() {
                let anc = scratch.desc_pairs[dp].0 as usize;
                let start = dp;
                dp += 1;
                while dp < scratch.desc_pairs.len() && scratch.desc_pairs[dp].0 as usize == anc {
                    dp += 1;
                }
                let end = start + (dp - start).min(63);
                scratch.desc_range[anc] = (start as u32, end as u32);
            }

            scratch.in_valid.clear();
            scratch.in_valid.resize(cond_len, 0);
            scratch.rem_gen.clear();
            scratch.rem_gen.resize(blk_pure, 0);
            scratch.rem_val.clear();
            scratch.rem_val.resize(blk_pure, 0);
            scratch.masked_gen.clear();
            scratch.masked_gen.resize(blk_pure, 0);
            scratch.replaced_in_blk.clear();
            scratch.replaced_in_blk.resize(blk_pure, false);
            let mut stamp = 0u32;

            let mut blk_modified = false;
            for order_i in 0..scratch.blk_cond_order.len() {
                let ci = scratch.blk_cond_order[order_i].1 as usize;
                let (sel_start, sel_end) = scratch.sel_range[ci];
                let (desc_start, desc_end) = scratch.desc_range[ci];
                if sel_end - sel_start < 2 && desc_start == desc_end {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    scratch.in_valid.fill(0);
                    scratch.rem_gen.fill(0);
                    scratch.masked_gen.fill(0);
                    stamp = 1;
                }
                scratch.valid_cs.clear();
                scratch.in_valid[ci] = stamp;
                scratch.valid_cs.push(ci as u32);

                let mut exhausted = false;
                for di in desc_start..desc_end {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    let k_ci = scratch.desc_pairs[di as usize].2;
                    if scratch.in_valid[k_ci as usize] != stamp {
                        scratch.in_valid[k_ci as usize] = stamp;
                        scratch.valid_cs.push(k_ci);
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                scratch.queue.clear();
                // `blk_sels[sel_start..sel_end]` is sorted in block-body order,
                // so `first_sid` is the earliest instruction in `blk_id` that
                // can be rewritten for `c`. Since non-phi operands in a basic
                // block strictly precede their users, walking before `min_local`
                // can never reach any target select of `c`.
                let first_sid = scratch.all_sels[sel_start as usize].2;
                let min_local = scratch
                    .span_lut
                    .get(first_sid)
                    .expect("select in candidate span");

                // Strict intra-block guard: only decrement uses of pure
                // instructions defined in `blk_id` within `[min_local..local_end)`.
                // Any cross-block use is never decremented, so instructions with
                // cross-block uses (or defined outside `blk_id`) can never reach
                // `rem == 0` -> guarantees delta cross-block live-in <= 0.
                let dec_use = |op_id: u32,
                               span_lut: &SpanLut,
                               total_uses: &[u32],
                               local_start: u32,
                               local_end: u32,
                               min_local: u32,
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<u32>,
                               stamp: u32| {
                    if op_id < min_cand_id || op_id > max_cand_id {
                        return;
                    }
                    let Some(li) = span_lut.get(op_id) else {
                        return;
                    };
                    if li < min_local || li >= local_end {
                        return;
                    }
                    let total = total_uses[li as usize];
                    if total == 0 || total == u32::MAX {
                        return;
                    }
                    let bi = (li - local_start) as usize;
                    if rem_gen[bi] != stamp {
                        rem_gen[bi] = stamp;
                        rem_val[bi] = total;
                    }
                    if rem_val[bi] > 0 {
                        rem_val[bi] -= 1;
                        if rem_val[bi] == 0 && masked_gen[bi] != stamp {
                            masked_gen[bi] = stamp;
                            if li > min_local {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                // Seed direct `Select(uc, t, _)` mask sinks within `blk_id`
                // (each edge visited once). Only `Select` is a poison barrier in
                // LLVM IR (`select(false, poison, f) == f`), so `and i1 c, x` is
                // intentionally NOT treated as a mask sink.
                'seed: for &uci in &scratch.valid_cs {
                    let (u_start, u_end) = scratch.sel_range[uci as usize];
                    for sel_i in u_start..u_end {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let sid = scratch.all_sels[sel_i as usize].2;
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id,
                                &scratch.span_lut,
                                &scratch.total_uses,
                                local_start,
                                local_end,
                                min_local,
                                &mut scratch.rem_gen,
                                &mut scratch.rem_val,
                                &mut scratch.masked_gen,
                                &mut scratch.queue,
                                stamp,
                            );
                        }
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Propagate backward through strictly pure intra-block per-lane
                // scalar ops (each queued op has <= 4 operands).
                while let Some(u) = scratch.queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u as usize].op {
                        Op::Select(uc, _, uf)
                            if matches!(
                                *uc,
                                V::Inst(k)
                                    if scratch
                                        .blk_cond_ids
                                        .binary_search(&k)
                                        .is_ok_and(|ki| scratch.in_valid[ki] == stamp)
                            ) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k,
                                    &scratch.span_lut,
                                    &scratch.total_uses,
                                    local_start,
                                    local_end,
                                    min_local,
                                    &mut scratch.rem_gen,
                                    &mut scratch.rem_val,
                                    &mut scratch.masked_gen,
                                    &mut scratch.queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi,
                                    &scratch.span_lut,
                                    &scratch.total_uses,
                                    local_start,
                                    local_end,
                                    min_local,
                                    &mut scratch.rem_gen,
                                    &mut scratch.rem_val,
                                    &mut scratch.masked_gen,
                                    &mut scratch.queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id,
                                        &scratch.span_lut,
                                        &scratch.total_uses,
                                        local_start,
                                        local_end,
                                        min_local,
                                        &mut scratch.rem_gen,
                                        &mut scratch.rem_val,
                                        &mut scratch.masked_gen,
                                        &mut scratch.queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    // Keep original operands for this predicate and the rest of the block.
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Commit replacements ONLY for `c`'s own selects (`sel_start..sel_end`),
                // never for stronger descendant predicates in `valid_cs`.
                // `masked_gen[bi] == stamp` proves `sid` is unobservable when
                // `c == false`; since `sid` itself tests `c`, replacing `sid`
                // with its true arm is exact for both `c == true` and `c == false`.
                for sel_i in sel_start..sel_end {
                    let sid = scratch.all_sels[sel_i as usize].2;
                    let bi = (scratch
                        .span_lut
                        .get(sid)
                        .expect("select in candidate span")
                        - local_start) as usize;
                    if scratch.masked_gen[bi] == stamp
                        && !scratch.replaced_in_blk[bi]
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                    {
                        scratch.replaced_in_blk[bi] = true;
                        scratch.repl_pairs.push((sid, t));
                        min_repl_id = min_repl_id.min(sid);
                        max_repl_id = max_repl_id.max(sid);
                        blk_modified = true;
                    }
                }
            }
            if blk_modified {
                scratch.modified_cands.push(cand_i);
            }
        }

        let r_len = scratch.repl_pairs.len();
        if r_len == 0 {
            return stats;
        }
        scratch.repl_pairs.sort_unstable_by_key(|&(sid, _)| sid);
        // Resolve each replacement chain once with path compression so every
        // operand rewrite below uses a scoped `SpanLut` lookup (`O(1)` for
        // bounded run counts, `O(log runs)` fallback) rather than whole-module
        // scans or `O(N^2)` prefix walks on chained replacements.
        scratch.resolved.clear();
        scratch.resolved.resize(r_len, None);
        scratch.resolve_mark.clear();
        scratch.resolve_mark.resize(r_len, 0);
        let mut resolve_stamp = 0u32;
        for start_idx in 0..r_len {
            if scratch.resolved[start_idx].is_some() {
                continue;
            }
            resolve_stamp = resolve_stamp.wrapping_add(1);
            if resolve_stamp == 0 {
                scratch.resolve_mark.fill(0);
                resolve_stamp = 1;
            }
            scratch.chain.clear();
            let mut cur_idx = start_idx;
            let target = loop {
                if let Some(done) = scratch.resolved[cur_idx] {
                    break done;
                }
                if scratch.resolve_mark[cur_idx] == resolve_stamp {
                    // Defensive cycle break (SSA intra-block chains are acyclic).
                    break V::Inst(scratch.repl_pairs[cur_idx].0);
                }
                scratch.resolve_mark[cur_idx] = resolve_stamp;
                scratch.chain.push(cur_idx as u32);
                stats.resolve_steps += 1;
                match scratch.repl_pairs[cur_idx].1 {
                    V::Inst(nid) if nid >= min_repl_id && nid <= max_repl_id => {
                        if let Ok(next_idx) =
                            scratch.repl_pairs.binary_search_by_key(&nid, |&(sid, _)| sid)
                        {
                            cur_idx = next_idx;
                        } else {
                            break V::Inst(nid);
                        }
                    }
                    other => break other,
                }
            };
            for &idx in &scratch.chain {
                scratch.resolved[idx as usize] = Some(target);
            }
        }

        // Every replaced select `sid` reached `rem_val == 0` strictly from
        // intra-block consumers inside `blk.body[first_sel..=last_sel]`, so
        // zero reachable uses exist in other blocks, phis, terminators, or
        // outside the modified candidate spans.
        scratch.resolved_by_local.clear();
        scratch.resolved_by_local.resize(tracked_len, None);
        for (idx, &(sid, _)) in scratch.repl_pairs.iter().enumerate() {
            if let Some(li) = scratch.span_lut.get(sid) {
                scratch.resolved_by_local[li as usize] = scratch.resolved[idx];
            }
        }
        let span_lut = &scratch.span_lut;
        let resolved_by_local = &scratch.resolved_by_local;
        let resolve = |v: V| match v {
            V::Inst(id) if id >= min_repl_id && id <= max_repl_id => span_lut
                .get(id)
                .and_then(|li| resolved_by_local[li as usize])
                .unwrap_or(v),
            _ => v,
        };
        for &cand_i in &scratch.modified_cands {
            let (blk_id, first_sel, last_sel, ..) = scratch.cand_blocks[cand_i];
            for &id in &self.blocks[blk_id].body[first_sel as usize..=last_sel as usize] {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        stats.changed = true;
        stats
    }

    fn fill_reached(&self, seen: &mut Vec<bool>, stack: &mut Vec<usize>) {
        seen.clear();
        seen.resize(self.blocks.len(), false);
        if self.blocks.is_empty() {
            return;
        }
        stack.clear();
        stack.push(0);
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
    }


    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        let to_half = matches!(to_ty, TypeDef::Half);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Int(bits)) if to_half && self.int_bits(from) == Some(16) => {
                let b16 = *bits as u16;
                !((b16 & 0x7e00) == 0x7c00 && (b16 & 0x01ff) != 0)
            }
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
            Some(Const::Half(_)) if self.int_bits(to) == Some(16) => true,
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_ty = self.types.get(to.0 as usize)?;
        let to_float = matches!(to_ty, TypeDef::Float);
        let to_half = matches!(to_ty, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                let b16 = bits as u16;
                if (b16 & 0x7e00) == 0x7c00 && (b16 & 0x01ff) != 0 {
                    return None;
                }
                Some(self.f16(b16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => {
                Some(self.int_const(to, i64::from(bits as i16)))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    #[cfg(test)]
    pub(crate) fn bin_const_count(&self, target: Bin, rhs: u64) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(
                    self.insts[i as usize].op,
                    Op::Bin(op, _, k) if op == target && self.int_k(k).is_some_and(|(_, v)| v == rhs)
                )
            })
            .count()
    }

    /// Returns `(entry_lshr5_for_base, load_offsets)` for a hoisted entry-block
    /// `base_byte = (user_data >> 5) << 2` in the post-optimisation IR:
    /// - `entry_lshr5_for_base`: `1` iff the entry block retains `base_byte = Shl(slot, 2)`
    ///   fed directly by `slot = LShr(_, 5)` in the entry block.
    /// - `load_offsets`: sorted, deduplicated constant byte offsets `k` observed on
    ///   actual `dx.op.rawBufferLoad.*` calls reading `table_handle` (`t<SLOT_TABLES>`)
    ///   whose byte-offset operand (unwrapping `Shader::op`'s `UMin(..., 0x7fff_ffc0)`
    ///   bounds clamp) is `base_byte` (`k = 0`) or `Add(base_byte, k)`.
    #[cfg(test)]
    pub(crate) fn entry_table_base_stats(
        &self,
        base_byte: V,
        table_handle: Option<V>,
    ) -> (usize, Vec<u32>) {
        let V::Inst(base_id) = base_byte else {
            return (0, Vec::new());
        };
        let entry = &self.blocks[0].body;
        let entry_lshr5 = if entry.contains(&base_id)
            && let Op::Bin(Bin::Shl, V::Inst(slot_id), k2) = self.insts[base_id as usize].op
            && self.int_k(k2).is_some_and(|(_, v)| v == 2)
            && entry.contains(&slot_id)
            && let Op::Bin(Bin::LShr, _, k5) = self.insts[slot_id as usize].op
            && self.int_k(k5).is_some_and(|(_, v)| v == 5)
        {
            1
        } else {
            0
        };
        let Some(handle) = table_handle else {
            return (entry_lshr5, Vec::new());
        };
        let mut offsets: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&i| {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    return None;
                };
                if !self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad")
                    || args.get(1) != Some(&handle)
                {
                    return None;
                }
                let mut byte_arg = *args.get(2)?;
                // `Shader::op` wraps `rawBufferLoad` byte offsets in
                // `dx.op.binary.i32(40 /* UMin */, byte, 0x7fff_ffc0)`.
                if let V::Inst(clamp_id) = byte_arg
                    && let Op::Call(cf, cargs) = &self.insts[clamp_id as usize].op
                    && self.funcs[*cf as usize].name == "dx.op.binary.i32"
                    && cargs.len() == 3
                    && self.int_k(cargs[0]).is_some_and(|(_, op)| op == 40)
                    && self.int_k(cargs[2]).is_some_and(|(_, m)| m == 0x7fff_ffc0)
                {
                    byte_arg = cargs[1];
                }
                if byte_arg == base_byte {
                    return Some(0);
                }
                let V::Inst(add_id) = byte_arg else {
                    return None;
                };
                match self.insts[add_id as usize].op {
                    Op::Bin(Bin::Add, a, b) if a == base_byte => {
                        self.int_k(b).map(|(_, v)| v as u32)
                    }
                    Op::Bin(Bin::Add, a, b) if b == base_byte => {
                        self.int_k(a).map(|(_, v)| v as u32)
                    }
                    _ => None,
                }
            })
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        (entry_lshr5, offsets)
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::LShr, _, Some(sh)) if sh > 0 && sh < u64::from(bits) => {
                        // Extracting the upper half of a packed pair `lo | (hi << 16)` where
                        // `lo` fits strictly in the lower `sh` bits gives `hi` directly when
                        // `hi` already fits in `bits - sh` bits.
                        let sh32 = sh as u32;
                        let fits_below = |v: V, width: u32| -> bool {
                            let limit = mask(width);
                            if let Some((_, k)) = self.int_k(v) {
                                return k <= limit;
                            }
                            let V::Inst(idx) = v else { return false };
                            match self.insts[idx as usize].op {
                                Op::Cast(Cast::ZExt, inner) => {
                                    self.int_bits(self.type_of(inner)).is_some_and(|w| w <= width)
                                }
                                Op::Bin(Bin::And, lhs, rhs) => {
                                    self.int_k(lhs).is_some_and(|(_, k)| k <= limit)
                                        || self.int_k(rhs).is_some_and(|(_, k)| k <= limit)
                                }
                                _ => false,
                            }
                        };
                        if let V::Inst(oi) = a
                            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
                        {
                            let check_pair = |lo: V, hi: V| -> Option<V> {
                                if !fits_below(lo, sh32) {
                                    return None;
                                }
                                let V::Inst(si) = hi else { return None };
                                let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else {
                                    return None;
                                };
                                (self.int_k(s).is_some_and(|(_, k)| k == sh)
                                    && fits_below(val, bits - sh32))
                                .then_some(val)
                            };
                            if let Some(v) = check_pair(x, y).or_else(|| check_pair(y, x)) {
                                return Some(v);
                            }
                        }
                        self.fold_int_bin(i, op, a, b, bits, changed)
                    }
                    _ => self.fold_int_bin(i, op, a, b, bits, changed),
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                self.fold_int_cmp(i, p, a, b, changed)
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // On a condition's opposite: the operands the other way round.
                let mut inner = false;
                while let Some(x) = self.bool_not(c) {
                    (c, t, f, inner) = (x, f, t, true);
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                // A bit chosen by a bit: the condition, its opposite, or
                // an `or` or `and` with it.
                if self.int_bits(ty) == Some(1) {
                    let op = match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => Some(Op::Bin(Bin::Xor, c, self.bool(true))),
                        (Some(1), _) => Some(Op::Bin(Bin::Or, c, f)),
                        (_, Some(0)) => Some(Op::Bin(Bin::And, c, t)),
                        _ => None,
                    };
                    if let Some(op) = op {
                        return self.rewrite(i, op, changed);
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Call(f, ref args) if self.funcs[f as usize].name == "dx.op.legacyF16ToF32" => {
                // The conversion reads only the low 16 bits. Other users of
                // the same masked dword may still need its upper bits clear.
                let [_, V::Inst(input)] = args.as_slice() else { return None };
                let Op::Bin(Bin::And, a, b) = self.insts[*input as usize].op else { return None };
                let keeps_low_half = |v| self.int_k(v).is_some_and(|(_, value)| value & 0xffff == 0xffff);
                let raw = if keeps_low_half(b) {
                    a
                } else if keeps_low_half(a) {
                    b
                } else {
                    return None;
                };
                let Op::Call(_, args) = &mut self.insts[i as usize].op else { unreachable!() };
                args[1] = raw;
                *changed = true;
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        if is_i32_f32_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Truncating a packed pair `lo | (hi << k)` (with `k >= to`) or a value
                        // masked with all low `to` bits set preserves only `lo`.
                        if op == Cast::Trunc
                            && let V::Inst(y) = x
                        {
                            let to_mask = mask(to);
                            let inner = match self.insts[y as usize].op {
                                Op::Bin(Bin::And, v, m)
                                    if self.int_k(m).is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::And, m, v)
                                    if self.int_k(m).is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::Or, a, b) => {
                                    let high_only = |v: V| -> bool {
                                        let V::Inst(si) = v else { return false };
                                        match self.insts[si as usize].op {
                                            Op::Bin(Bin::Shl, _, s) => {
                                                self.int_k(s).is_some_and(|(_, k)| k >= u64::from(to))
                                            }
                                            Op::Bin(Bin::And, lhs, rhs) => {
                                                self.int_k(lhs).is_some_and(|(_, k)| k & to_mask == 0)
                                                    || self.int_k(rhs).is_some_and(|(_, k)| k & to_mask == 0)
                                            }
                                            _ => false,
                                        }
                                    };
                                    if high_only(b) {
                                        Some(a)
                                    } else if high_only(a) {
                                        Some(b)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(inner) = inner {
                                if let V::Inst(z) = inner
                                    && let Op::Cast(Cast::ZExt | Cast::SExt, src) = self.insts[z as usize].op
                                    && self.type_of(src) == ty
                                {
                                    return Some(src);
                                }
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, inner);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            // A ballot's words above the host's lanes.
            Op::Extract(V::Inst(r), n) => {
                let Op::Call(f, _) = self.insts[r as usize].op else {
                    return None;
                };
                (n >= 1
                    && self.funcs[f as usize].name == "dx.op.waveActiveBallot"
                    && host_max_wave() == 32)
                    .then(|| self.k(ty, 32, 0))
            }
            Op::Call(f, ref args)
                if args.len() == 3 && self.funcs[f as usize].name == "dx.op.binary.i32" =>
            {
                let (a0, a1, a2) = (args[0], args[1], args[2]);
                let (_, code) = self.int_k(a0)?;
                let (ka, kb) = (
                    self.int_k(a1).map(|k| k.1 as u32),
                    self.int_k(a2).map(|k| k.1 as u32),
                );
                if let (Some(x), Some(y)) = (ka, kb) {
                    return match code {
                        37 => Some(self.i32((x as i32).max(y as i32) as u32)),
                        38 => Some(self.i32((x as i32).min(y as i32) as u32)),
                        39 => Some(self.i32(x.max(y))),
                        40 => Some(self.i32(x.min(y))),
                        _ => None,
                    };
                }
                if a1 == a2 && matches!(code, 37..=40) {
                    return Some(a1);
                }
                let (dyn_v, k) = match (ka, kb) {
                    (Some(k), None) => (a2, k),
                    (None, Some(k)) => (a1, k),
                    _ => return None,
                };
                match (code, k) {
                    (39, 0) => Some(dyn_v),
                    (39, u32::MAX) => Some(self.i32(u32::MAX)),
                    (40, 0) => Some(self.i32(0)),
                    (40, u32::MAX) => Some(dyn_v),
                    (40, k)
                        if self.max_u32_bound(dyn_v, 4) <= k
                            || self.u32_upper_bound(dyn_v, 4) <= k =>
                    {
                        Some(dyn_v)
                    }
                    _ => None,
                }
            }
            Op::Call(..) => self.fold_call(i, changed),
            _ => None,
        }
    }

    /// Gives instruction `i` the operation `op` (simpler, of the same value).
    fn rewrite(&mut self, i: u32, op: Op, changed: &mut bool) -> Option<V> {
        self.insts[i as usize].op = op;
        *changed = true;
        None
    }

    /// `x` where `v` is `x ^ true`.
    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Xor, x, k) | Op::Bin(Bin::Xor, k, x) if self.int_k(k) == Some((1, 1)) => {
                Some(x)
            }
            _ => None,
        }
    }

    /// A bound the 32-bit integer `v` does not pass (`u32::MAX`: none
    /// known).
    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else {
            return u32::MAX;
        };
        let of = |v: V| self.u32_upper_bound(v, depth);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => of(*a).min(of(*b)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((32, s)) if s < 32 => of(*a) >> s,
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => of(*a).saturating_add(of(*b)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => mask(bits) as u32,
                _ => u32::MAX,
            },
            Op::Select(_, t, f) => match self.mbcnt_excess(v) {
                Some(x) if of(x) < u32::MAX => of(x).saturating_sub(32),
                _ => of(*t).max(of(*f)),
            },
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                // UMin
                ("dx.op.binary.i32", [op, a, b]) if self.int_k(*op) == Some((32, 40)) => {
                    of(*a).min(of(*b))
                }
                // Ubfe(width, offset, value)
                ("dx.op.tertiary.i32", [op, w, off, a]) if self.int_k(*op) == Some((32, 52)) => {
                    match self.int_k(*w) {
                        Some((_, width)) => {
                            let width = (width as u32) & 31;
                            if width == 0 {
                                0
                            } else {
                                let w_mask = (1u32 << width) - 1;
                                match self.int_k(*off) {
                                    Some((_, o)) => (of(*a) >> ((o as u32) & 31)).min(w_mask),
                                    None => w_mask,
                                }
                            }
                        }
                        None => u32::MAX,
                    }
                }
                // (The cache keys on a host of 32 lanes, not on other widths.)
                ("dx.op.waveGetLaneIndex", _) if host_max_wave() == 32 => 31,
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// How many of the 32-bit integer `v`'s low bits are known zero.
    fn low_zero_bits(&self, v: V) -> u32 {
        let zeros = |k: V| {
            self.int_k(k)
                .map_or(0, |(_, k)| (k as u32).trailing_zeros())
        };
        if self.int_k(v).is_some() {
            return zeros(v);
        }
        let V::Inst(i) = v else { return 0 };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, s) => match self.int_k(s) {
                Some((_, s)) if s < 32 => s as u32,
                _ => 0,
            },
            Op::Bin(Bin::Mul | Bin::And, a, b) => zeros(a).max(zeros(b)),
            _ => 0,
        }
    }

    /// `(x, k)` where `v` is `x + k` or `x - (-k)`, `k` a constant of `bits`
    /// bits.
    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(i) = v else { return None };
        let k = |v: V| self.int_k(v).filter(|k| k.0 == bits).map(|k| k.1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, x, y) => match (k(x), k(y)) {
                (_, Some(k)) => Some((x, k)),
                (Some(k), _) => Some((y, k)),
                _ => None,
            },
            Op::Bin(Bin::Sub, x, y) => Some((x, k(y)?.wrapping_neg())),
            _ => None,
        }
    }

    /// `x` where `v` is `x` at most 32: `UMin(x, 32)` or its select (the
    /// count of a `v_mbcnt` over the low half).
    fn mbcnt_clamped(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let k32 = |v: V| self.int_k(v) == Some((32, 32));
        match &self.insts[i as usize].op {
            Op::Select(c, t, f) => {
                let V::Inst(c) = *c else { return None };
                let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
                    return None;
                };
                let clamped = k32(k)
                    && match p {
                        pred::IUGE => k32(*t) && *f == x,
                        pred::IULT => k32(*f) && *t == x,
                        _ => false,
                    };
                clamped.then_some(x)
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                match &args[..] {
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*b) => Some(*a),
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*a) => Some(*b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `x` where `v` is what `x` passes 32 by, 0 below it (the lane a
    /// `v_mbcnt` over the high half counts to).
    fn mbcnt_excess(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Select(V::Inst(c), t, f) = self.insts[i as usize].op else {
            return None;
        };
        let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
            return None;
        };
        let less = |v: V| {
            let V::Inst(s) = v else { return false };
            matches!(self.insts[s as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32)))
        };
        let zero = |v: V| self.int_k(v) == Some((32, 0));
        let excess = self.int_k(k) == Some((32, 32))
            && match p {
                pred::IULT => zero(t) && less(f),
                pred::IUGE => zero(f) && less(t),
                _ => false,
            };
        excess.then_some(x)
    }

    /// `s` where `v` is `(1 << s) - 1`.
    fn low_mask_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::Sub, shl, one) = self.insts[i as usize].op else {
            return None;
        };
        let V::Inst(shl) = shl else { return None };
        let Op::Bin(Bin::Shl, one2, s) = self.insts[shl as usize].op else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && self.int_k(one2) == Some((32, 1))).then_some(s)
    }

    /// Whether `s` is `x & 31`.
    fn is_m31_of(&self, s: V, x: V) -> bool {
        let V::Inst(s) = s else { return false };
        matches!(self.insts[s as usize].op,
            Op::Bin(Bin::And, a, k) if a == x && self.int_k(k) == Some((32, 31)))
    }

    /// [`FOLD`] of an integer operation `i` (`op` of `a` and `b`, of `bits`
    /// bits, not both constants) beyond [`Module::simplify`]'s identities.
    fn fold_int_bin(
        &mut self,
        i: u32,
        op: Bin,
        a: V,
        b: V,
        bits: u32,
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
        match (op, ka, kb) {
            (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
            (Bin::And | Bin::Or, _, _)
                if bits == 1 && (self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a)) =>
            {
                Some(self.bool(op == Bin::Or))
            }
            // Constants added in a row: one sum.
            (Bin::Add | Bin::Sub, _, Some(k)) | (Bin::Add, Some(k), _) => {
                let (x, k) = match (op, kb) {
                    (Bin::Sub, _) => (a, k.wrapping_neg()),
                    (_, Some(_)) => (a, k),
                    _ => (b, k),
                };
                let (y, inner) = self.split_add_sub_k(bits, x)?;
                let net = inner.wrapping_add(k) & mask(bits);
                if net == 0 {
                    return Some(y);
                }
                let net = self.k(ty, bits, net);
                self.rewrite(i, Op::Bin(Bin::Add, y, net), changed)
            }
            // Unsigned division by a power of two: a shift, a mask.
            (Bin::UDiv, _, Some(k)) if k.is_power_of_two() => {
                let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                self.rewrite(i, Op::Bin(Bin::LShr, a, s), changed)
            }
            (Bin::URem, _, Some(k)) if k.is_power_of_two() => {
                let m = self.k(ty, bits, k - 1);
                self.rewrite(i, Op::Bin(Bin::And, a, m), changed)
            }
            (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                let (x, m_v) = if kb.is_some() { (a, b) } else { (b, a) };
                self.fold_and_mask(i, x, m_v, m as u32, changed)
            }
            // A shift back that drops no bit the shift there kept.
            (Bin::LShr, _, Some(s)) if bits == 32 && s < 32 => {
                let V::Inst(l) = a else { return None };
                let Op::Bin(Bin::Shl, x, s1) = self.insts[l as usize].op else {
                    return None;
                };
                let Some((32, s1)) = self.int_k(s1) else {
                    return None;
                };
                if s1 == 0 || s1 > s || self.u32_upper_bound(x, 4) > u32::MAX >> s1 {
                    return None;
                }
                if s1 == s {
                    return Some(x);
                }
                let s = self.k(ty, 32, s - s1);
                self.rewrite(i, Op::Bin(Bin::LShr, x, s), changed)
            }
            (Bin::Add, None, None) => {
                // The counts of a `v_mbcnt` over both halves: the lane.
                for (lo, hi) in [(a, b), (b, a)] {
                    if let (Some(x), Some(y)) = (self.mbcnt_clamped(lo), self.mbcnt_excess(hi))
                        && x == y
                    {
                        return Some(x);
                    }
                }
                // countbits(c ? 0 : x) + countbits(c ? x : 0): countbits(x).
                let count_of_select = |v: V| -> Option<(u32, V, V, V, bool)> {
                    let V::Inst(n) = v else { return None };
                    let Op::Call(f, args) = &self.insts[n as usize].op else {
                        return None;
                    };
                    let &[op, V::Inst(s)] = &args[..] else {
                        return None;
                    };
                    if self.funcs[*f as usize].name != "dx.op.unaryBits.i32"
                        || self.int_k(op) != Some((32, 31))
                    {
                        return None;
                    }
                    let Op::Select(c, t, e) = self.insts[s as usize].op else {
                        return None;
                    };
                    if self.int_k(t) == Some((32, 0)) {
                        Some((*f, op, c, e, false))
                    } else if self.int_k(e) == Some((32, 0)) {
                        Some((*f, op, c, t, true))
                    } else {
                        None
                    }
                };
                let (Some((f, op, c, x, on)), Some((_, _, c2, x2, on2))) =
                    (count_of_select(a), count_of_select(b))
                else {
                    return None;
                };
                if c != c2 || x != x2 || on == on2 {
                    return None;
                }
                self.rewrite(i, Op::Call(f, vec![op, x]), changed)
            }
            _ => None,
        }
    }

    /// [`FOLD`] of `i`, `x & m` with the constant `m_v` (`m`, neither 0 nor
    /// all ones).
    fn fold_and_mask(&mut self, i: u32, x: V, m_v: V, m: u32, changed: &mut bool) -> Option<V> {
        // ((y << s) >> s) & m, with no bit of m above 32 - s: y & m.
        if let V::Inst(l) = x
            && let Op::Bin(Bin::LShr, shl, s) = self.insts[l as usize].op
            && let Some((32, s)) = self.int_k(s)
            && (1..32).contains(&s)
            && let V::Inst(shl) = shl
            && let Op::Bin(Bin::Shl, y, s2) = self.insts[shl as usize].op
            && self.int_k(s2) == Some((32, s))
            && m >> (32 - s) == 0
        {
            return self.rewrite(i, Op::Bin(Bin::And, y, m_v), changed);
        }
        // The low bits alone, of a value with no other.
        if !m.wrapping_add(1).is_power_of_two() {
            return None;
        }
        if self.u32_upper_bound(x, 4) <= m {
            return Some(x);
        }
        // Of a sum/or/xor with a term whose low bits are zero: the other term's.
        let V::Inst(s) = x else { return None };
        let Op::Bin(Bin::Add | Bin::Or | Bin::Xor, y, z) = self.insts[s as usize].op else {
            return None;
        };
        let low = (m + 1).trailing_zeros();
        let rest = if self.low_zero_bits(y) >= low {
            z
        } else if self.low_zero_bits(z) >= low {
            y
        } else {
            return None;
        };
        if self.u32_upper_bound(rest, 4) <= m {
            return Some(rest);
        }
        self.rewrite(i, Op::Bin(Bin::And, rest, m_v), changed)
    }

    /// [`FOLD`] of the integer comparison `i` (`p` of `a` and `b`) beyond
    /// [`Module::simplify`]'s.
    fn fold_int_cmp(&mut self, i: u32, p: u8, a: V, b: V, changed: &mut bool) -> Option<V> {
        // Of a value below the constant it is compared with.
        if let Some((32, k)) = self.int_k(b)
            && self.u32_upper_bound(a, 4) < k as u32
        {
            match p {
                pred::IULT | pred::IULE | pred::NE => return Some(self.bool(true)),
                pred::IUGE | pred::IUGT | pred::EQ => return Some(self.bool(false)),
                _ => {}
            }
        }
        if !matches!(p, pred::EQ | pred::NE) {
            return None;
        }
        for (x, k_v) in [(a, b), (b, a)] {
            let (Some((_, k)), V::Inst(xi)) = (self.int_k(k_v), x) else {
                continue;
            };
            // countbits(y) and UMin(y, nonzero) are zero where y is.
            if k == 0
                && let Op::Call(f, args) = &self.insts[xi as usize].op
            {
                let name = self.funcs[*f as usize].name.as_str();
                let nonzero = |v: V| self.int_k(v).is_some_and(|k| k.1 != 0);
                let y = match (name, &args[..]) {
                    ("dx.op.unaryBits.i32", &[op, y]) if self.int_k(op) == Some((32, 31)) => {
                        Some(y)
                    }
                    ("dx.op.binary.i32", &[op, y, n]) if self.int_k(op) == Some((32, 40)) => {
                        if nonzero(n) {
                            Some(y)
                        } else {
                            nonzero(y).then_some(n)
                        }
                    }
                    _ => None,
                };
                if let Some(y) = y {
                    return self.rewrite(i, Op::Cmp(p, y, k_v), changed);
                }
            }
            // A select of two constants compared with a constant: its
            // condition, the opposite, or a constant.
            if let Op::Select(c, t, f) = self.insts[xi as usize].op
                && let (Some((_, kt)), Some((_, kf))) = (self.int_k(t), self.int_k(f))
                && self.int_bits(self.type_of(c)) == Some(1)
            {
                let eq = p == pred::EQ;
                return match (k == kt, k == kf) {
                    (true, false) | (false, true) if eq == (k == kt) => Some(c),
                    (true, false) | (false, true) => {
                        let yes = self.bool(true);
                        self.rewrite(i, Op::Bin(Bin::Xor, c, yes), changed)
                    }
                    (false, false) => Some(self.bool(!eq)),
                    (true, true) => None,
                };
            }
        }
        None
    }

    /// [`FOLD`] of the call `i`: `dx.op` integer arithmetic on constants,
    /// and bit counts of masks.
    fn fold_call(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let k = |v: V| self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1 as u32);
        let r = match (name, &args[..]) {
            // Countbits, FirstbitLo (-1 for none), Bfrev.
            ("dx.op.unaryBits.i32", &[op, x]) => match (k(op), k(x)) {
                (Some(31), Some(x)) => Some(x.count_ones()),
                (Some(32), Some(0)) => Some(u32::MAX),
                (Some(32), Some(x)) => Some(x.trailing_zeros()),
                (Some(31), None) => return self.fold_count_of_mask(i, x, changed),
                _ => None,
            },
            ("dx.op.unary.i32", &[op, x]) if k(op) == Some(30) => k(x).map(u32::reverse_bits),
            // IMax, IMin, UMax, UMin.
            ("dx.op.binary.i32", &[op, a, b]) => match (k(op), k(a), k(b)) {
                (Some(37), Some(a), Some(b)) => Some((a as i32).max(b as i32) as u32),
                (Some(38), Some(a), Some(b)) => Some((a as i32).min(b as i32) as u32),
                (Some(39), Some(a), Some(b)) => Some(a.max(b)),
                (Some(40), Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            },
            // Ibfe (51), Ubfe (52): (opcode, width, offset, value).
            ("dx.op.tertiary.i32", &[op, w, off, a]) => match k(op) {
                Some(op @ (51 | 52)) => {
                    if k(w).is_some_and(|width| (width & 31) == 0) {
                        Some(0)
                    } else if let (Some(width), Some(offset), Some(val)) = (k(w), k(off), k(a)) {
                        let width = width & 31;
                        let offset = offset & 31;
                        let m = (1u32 << width) - 1;
                        if op == 52 {
                            Some((val >> offset) & m)
                        } else {
                            let shifted = ((val as i32) >> offset) as u32;
                            let field = shifted & m;
                            let sh = 32 - width;
                            Some((((field << sh) as i32) >> sh) as u32)
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        };
        r.map(|r| self.k(ty, 32, u64::from(r)))
    }

    /// [`FOLD`] of `i`, countbits(`x`): of `(1 << s) - 1` with `s` below
    /// 32, `s`; of such a mask that is all ones from `s` = 32 on, `s`
    /// clamped to 32 (`v_mbcnt`).
    fn fold_count_of_mask(&mut self, i: u32, x: V, changed: &mut bool) -> Option<V> {
        if let Some(s) = self.low_mask_of(x) {
            let below_32 = match s {
                V::Inst(m) => matches!(self.insts[m as usize].op,
                    Op::Bin(Bin::And, _, k) if self.int_k(k) == Some((32, 31))),
                _ => false,
            };
            return (below_32 || self.u32_upper_bound(s, 4) < 32).then_some(s);
        }
        let V::Inst(sel) = x else { return None };
        let Op::Select(c, t, f) = self.insts[sel as usize].op else {
            return None;
        };
        let V::Inst(cmp) = c else { return None };
        let Op::Cmp(p, s, k32) = self.insts[cmp as usize].op else {
            return None;
        };
        if self.int_k(k32) != Some((32, 32)) {
            return None;
        }
        let ones = |v: V| self.int_k(v) == Some((32, 0xffff_ffff));
        let mask_of_s = |v: V| {
            self.low_mask_of(v)
                .is_some_and(|m| m == s || self.is_m31_of(m, s))
        };
        let op = match p {
            pred::IUGE if ones(t) && mask_of_s(f) => Op::Select(c, k32, s),
            pred::IULT if ones(f) && mask_of_s(t) => Op::Select(c, s, k32),
            _ => return None,
        };
        self.rewrite(i, op, changed)
    }


    /// If `v` is a dword read from one of the host's own root SRV tables
    /// (`SLOT_TABLES` or `SLOT_SHIFTS` in `ROOT_CBV_SPACE`, SRV class 0),
    /// returns that table's register slot.
    fn host_table_slot(&self, v: V) -> Option<u8> {
        let V::Inst(bc) = v else { return None };
        let Op::Cast(Cast::Bitcast, ext) = self.insts[bc as usize].op else {
            return None;
        };
        let V::Inst(ei) = ext else { return None };
        let Op::Extract(V::Inst(load), 0) = self.insts[ei as usize].op else {
            return None;
        };
        let Op::Call(f, args) = &self.insts[load as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return None;
        }
        let call = |val: V, want: &str| -> Option<&[V]> {
            let V::Inst(a) = val else { return None };
            let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*cf as usize].name == want).then_some(&cargs[..])
        };
        let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
            return None;
        }
        let slot = field(0)?;
        if slot == u64::from(SLOT_SHIFTS) {
            Some(SLOT_SHIFTS)
        } else if slot == u64::from(SLOT_TABLES) {
            Some(SLOT_TABLES)
        } else {
            None
        }
    }

    /// Upper bound on an unsigned 32-bit integer value (`u32::MAX` if unknown).
    fn max_u32_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        if self.host_table_slot(v) == Some(SLOT_SHIFTS) {
            return SHIFT_STRUCTURE;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Or, x, y) => self
                .max_u32_bound(*x, depth - 1)
                .checked_add(self.max_u32_bound(*y, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::And, x, y) => {
                self.max_u32_bound(*x, depth - 1).min(self.max_u32_bound(*y, depth - 1))
            }
            Op::Bin(Bin::LShr, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    self.max_u32_bound(*x, depth - 1) >> (sh as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Shl, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    let mx = self.max_u32_bound(*x, depth - 1);
                    if mx <= (u32::MAX >> (sh as u32)) {
                        mx << (sh as u32)
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(b) if b < 32 => (1u32 << b) - 1,
                _ => u32::MAX,
            },
            Op::Select(cond, t, f) => {
                let is_in_heap_offset = |c: V, arm: V| -> bool {
                    let V::Inst(ci) = c else { return false };
                    let Op::Cmp(pred::NE, lhs, rhs) = self.insts[ci as usize].op else {
                        return false;
                    };
                    let flag = if self.int_k(rhs) == Some((32, 0)) {
                        lhs
                    } else if self.int_k(lhs) == Some((32, 0)) {
                        rhs
                    } else {
                        return false;
                    };
                    let V::Inst(fi) = flag else { return false };
                    let Op::Bin(Bin::LShr, entry, top) = self.insts[fi as usize].op else {
                        return false;
                    };
                    if self.int_k(top) != Some((32, 31))
                        || self.host_table_slot(entry) != Some(SLOT_TABLES)
                    {
                        return false;
                    }
                    let V::Inst(ai) = arm else { return false };
                    matches!(
                        self.insts[ai as usize].op,
                        Op::Bin(Bin::Shl, e2, sh) if e2 == entry && self.int_k(sh) == Some((32, 4))
                    )
                };
                if is_in_heap_offset(*cond, *t) {
                    (CONSTANTS_REACH as u32).max(self.max_u32_bound(*f, depth - 1))
                } else {
                    self.max_u32_bound(*t, depth - 1)
                        .max(self.max_u32_bound(*f, depth - 1))
                }
            }
            Op::Call(f, args)
                if args.len() == 3
                    && self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && self.int_k(args[0]) == Some((32, 40)) =>
            {
                self.max_u32_bound(args[1], depth - 1)
                    .min(self.max_u32_bound(args[2], depth - 1))
            }
            Op::Call(f, args)
                if args.len() == 4
                    && self.funcs[*f as usize].name == "dx.op.tertiary.i32"
                    && self.int_k(args[0]) == Some((32, 52)) =>
            {
                match self.int_k(args[1]) {
                    Some((_, width)) => {
                        let width = (width as u32) & 31;
                        if width == 0 {
                            0
                        } else {
                            let w_mask = (1u32 << width) - 1;
                            match self.int_k(args[2]) {
                                Some((_, o)) => (self.max_u32_bound(args[3], depth - 1)
                                    >> ((o as u32) & 31))
                                    .min(w_mask),
                                None => w_mask,
                            }
                        }
                    }
                    None => u32::MAX,
                }
            }
            _ => u32::MAX,
        }
    }


    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether instruction `i` is a pure operation whose value is the same
    /// wherever it runs, and which does not trap on a value a branch
    /// excluded: [`HOIST`] moves the instructions a handle's index is made
    /// from above the branches that make it, so they run on paths that
    /// never reached them.
    fn hoistable_index(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => false,
            // A shift by the width or more has no defined result.
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount) => self
                .int_k(*amount)
                .zip(self.int_bits(self.insts[i as usize].ty))
                .is_some_and(|((_, k), bits)| k < u64::from(bits)),
            Op::Bin(..) | Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match name {
                    // A constant buffer's row at a constant index only.
                    name if name.starts_with("cbufferLoadLegacy") => {
                        args.get(2).is_some_and(|&ix| self.int_k(ix).is_some())
                    }
                    name if name.starts_with("createHandleForLib")
                        || name == "createHandleFromBinding" =>
                    {
                        true
                    }
                    // `IMax`, `IMin`, `UMax`, `UMin` (37-40): the clamps of
                    // a heap index.
                    "binary.i32" => args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, op)| matches!(op, 37..=40)),
                    // `Ibfe` (51), `Ubfe` (52): total, non-trapping 5-bit-masked extracts.
                    "tertiary.i32" => args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, op)| matches!(op, 51 | 52)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// [`HOIST`]: the [`HandleSig`] of `v`, looking through at most
    /// `rem_depth` instructions [`Self::hoistable_index`] takes.
    fn handle_sig(&self, v: V, rem_depth: u8, memo: &mut [Option<HandleSig>]) -> Option<HandleSig> {
        Some(match v {
            V::Global(g) => HandleSig::Global(g),
            V::Func(f) => HandleSig::Func(f),
            V::Const(c) => match self.int_k(v) {
                Some((bits, k)) => HandleSig::Int(bits, k),
                None => HandleSig::Const(c),
            },
            V::Inst(op) => {
                if rem_depth == 0 || !self.hoistable_index(op) {
                    return Some(HandleSig::Inst(op));
                }
                if let Some(cached) = &memo[op as usize] {
                    return Some(cached.clone());
                }
                let sig = self.inst_handle_sig(op, rem_depth - 1, memo)?;
                memo[op as usize] = Some(sig.clone());
                sig
            }
        })
    }

    /// [`HOIST`]: the [`HandleSig`] of instruction `i` itself.
    fn inst_handle_sig(
        &self,
        i: u32,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let mut sa = self.handle_sig(*a, rem_depth, memo)?;
                let mut sb = self.handle_sig(*b, rem_depth, memo)?;
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                if commutes && sb < sa {
                    std::mem::swap(&mut sa, &mut sb);
                }
                HandleSig::Bin(*op as u8, inst.ty, Box::new(sa), Box::new(sb))
            }
            Op::Cast(op, a) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Cast(*op as u8, inst.ty, Box::new(sa))
            }
            Op::Extract(a, n) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Extract(Box::new(sa), *n)
            }
            Op::Call(f, args) => {
                let mut sargs = Vec::with_capacity(args.len());
                for &a in args {
                    sargs.push(self.handle_sig(a, rem_depth, memo)?);
                }
                HandleSig::Call(*f, sargs)
            }
            _ => return None,
        })
    }

    /// [`HOIST`]: the greatest dominator-tree depth of the blocks that make
    /// the values `v` is made from, looking through at most `rem_depth`
    /// instructions [`Self::hoistable_index`] takes (`None`: one is made in
    /// a block not reached).
    fn min_handle_depth(
        &self,
        v: V,
        rem_depth: u8,
        def_block: &[usize],
        depth: &[usize],
        memo: &mut [Option<Option<usize>>],
    ) -> Option<usize> {
        let V::Inst(op) = v else {
            return Some(0);
        };
        let b = def_block[op as usize];
        if b == usize::MAX {
            return None;
        }
        if rem_depth == 0 || !self.hoistable_index(op) {
            return Some(depth[b]);
        }
        if let Some(cached) = memo[op as usize] {
            return cached;
        }
        let mut need = Some(0usize);
        for_each_operand(&self.insts[op as usize].op, |child| {
            let Some(cur) = need else { return };
            need = self
                .min_handle_depth(child, rem_depth - 1, def_block, depth, memo)
                .map(|d| cur.max(d));
        });
        memo[op as usize] = Some(need);
        need
    }

    /// [`HOIST`]: moves a `dx.op.createHandleFromHeap` of a uniform index,
    /// its `dx.op.annotateHandle` and the instructions its index is made
    /// from (those [`Self::hoistable_index`] takes) up the dominator tree:
    /// out of the natural loops whose blocks make none of the values it is
    /// made from, and, where several blocks make the same handle, to their
    /// nearest common dominator. Returns whether anything moved.
    fn hoist_handles(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let Some(heap) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
        else {
            return false;
        };
        let heap = heap as u32;
        let annotate = self.funcs.iter().position(|f| f.name == "dx.op.annotateHandle");
        // A heap handle whose index is uniform (`nonUniformIndex` false).
        let uniform = |m: &Self, i: u32| {
            matches!(&m.insts[i as usize].op, Op::Call(f, args)
                if *f == heap && args.len() >= 4 && m.int_k(args[3]).is_some_and(|(_, k)| k == 0))
        };
        if !self
            .blocks
            .iter()
            .any(|b| b.body.iter().any(|&i| uniform(self, i)))
        {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut depth = vec![0usize; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            for &c in &tree.children[b] {
                depth[c] = depth[b] + 1;
                stack.push(c);
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        // Natural loops: per header, the blocks of its back edges' loops.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut lstack = vec![b];
                while let Some(x) = lstack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        lstack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut handles: Vec<(u32, usize, HandleSig)> = Vec::new();
        let mut groups: FxHashMap<HandleSig, Vec<usize>> = FxHashMap::default();
        let mut sig_memo: Vec<Option<HandleSig>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for pos in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                if uniform(self, i)
                    && let Some(sig) = self.inst_handle_sig(i, 16, &mut sig_memo)
                {
                    groups.entry(sig.clone()).or_default().push(b);
                    handles.push((i, b, sig));
                }
            }
        }
        if handles.is_empty() {
            return false;
        }

        let mut depth_memo: Vec<Option<Option<usize>>> = vec![None; self.insts.len()];
        let handle_min_depth = |h: u32, memo: &mut [Option<Option<usize>>]| -> Option<usize> {
            let mut need = Some(0usize);
            for_each_operand(&self.insts[h as usize].op, |child| {
                let Some(cur) = need else { return };
                need = self
                    .min_handle_depth(child, 16, &def_block, &depth, memo)
                    .map(|d| cur.max(d));
            });
            need
        };

        // Per instruction: the block it is to move to, the shallowest so far.
        let mut goals: Vec<Option<usize>> = vec![None; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let tighten = |goals: &mut [Option<usize>], inst: u32, cand: usize| -> bool {
            match goals[inst as usize] {
                Some(old) if depth[cand] >= depth[old] => false,
                _ => {
                    goals[inst as usize] = Some(cand);
                    true
                }
            }
        };

        for (h, b, sig) in handles {
            let Some(min_d) = handle_min_depth(h, &mut depth_memo) else {
                continue;
            };
            let mut goal: Option<usize> = None;
            // The same handle made in other blocks: their common dominator,
            // where every value it is made from is already made.
            if let Some(group) = groups.get(&sig)
                && group.iter().any(|&other| other != b)
            {
                let lca = group.iter().fold(b, |lca, &other| common(lca, other));
                if min_d <= depth[lca] && depth[lca] < depth[b] {
                    goal = Some(lca);
                }
            }
            // Out of every loop whose blocks make none of its values.
            for (header, in_loop) in &loops {
                if !in_loop[b] || *header == 0 {
                    continue;
                }
                let exit_dom = tree.idom[*header];
                if exit_dom != usize::MAX
                    && min_d <= depth[exit_dom]
                    && depth[exit_dom] < depth[b]
                    && goal.is_none_or(|g| depth[exit_dom] < depth[g])
                {
                    goal = Some(exit_dom);
                }
            }
            if let Some(g) = goal
                && tighten(&mut goals, h, g)
            {
                work.push(h);
            }
        }
        if work.is_empty() {
            return false;
        }
        // A moved handle's annotation goes with it.
        if let Some(annotate) = annotate {
            for &b in &tree.order {
                for &i in &self.blocks[b].body {
                    if let Op::Call(f, args) = &self.insts[i as usize].op
                        && *f as usize == annotate
                        && let Some(&V::Inst(h)) = args.get(1)
                        && let Some(g) = goals[h as usize]
                    {
                        tighten(&mut goals, i, g);
                    }
                }
            }
        }
        // And the instructions its index is made from.
        while let Some(i) = work.pop() {
            let Some(g) = goals[i as usize] else { continue };
            for_each_operand(&self.insts[i as usize].op, |v| {
                let V::Inst(op) = v else { return };
                if def_block[op as usize] == usize::MAX || !self.hoistable_index(op) {
                    return;
                }
                if tighten(&mut goals, op, g) {
                    work.push(op);
                }
            });
        }
        // Dominators first, each block's body in order: an operand moves to
        // its block before the instruction that reads it. An instruction
        // goes no higher than the deepest block an operand of it is made in.
        let mut moved = false;
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let Some(mut target) = goals[i as usize] else {
                    kept.push(i);
                    continue;
                };
                let mut ok = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let V::Inst(op) = v else { return };
                    match def_block[op as usize] {
                        usize::MAX => ok = false,
                        ob if depth[ob] > depth[target] => target = ob,
                        _ => {}
                    }
                });
                if !ok
                    || target == b
                    || depth[target] >= depth[b]
                    || !dominates(&tree.idom, target, b)
                {
                    kept.push(i);
                    continue;
                }
                self.blocks[target].body.push(i);
                def_block[i as usize] = target;
                moved = true;
            }
            self.blocks[b].body = kept;
        }
        moved
    }
    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Traces a pointer operand through `Op::Gep` chains (bounded depth) to
    /// identify its underlying global address space.
    fn ptr_root(&self, mut ptr: V) -> PtrRoot {
        for _ in 0..16 {
            match ptr {
                V::Inst(g) => match &self.insts[g as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return PtrRoot::Unknown,
                },
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    if global.init.is_some() {
                        return PtrRoot::ConstGlobal;
                    }
                    if global.space == 3 {
                        return PtrRoot::SharedGlobal;
                    }
                    return PtrRoot::Unknown;
                }
                _ => return PtrRoot::Unknown,
            }
        }
        PtrRoot::Unknown
    }

    /// Constant `mode` argument of a `dx.op.barrier(80, mode)` call.
    fn barrier_mode(&self, f: u32, args: &[V]) -> Option<u64> {
        if self.funcs[f as usize].name != "dx.op.barrier" {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)).map(|k| k.1) != Some(80) {
            return None;
        }
        args.get(1).and_then(|&m| self.int_k(m)).map(|k| k.1)
    }

    /// Whether a `dx.op.*` read call is proven to target a read-only SRV (never a UAV).
    fn is_readonly_srv_read(
        &self,
        i: u32,
        f: u32,
        args: &[V],
        every_buf_ro: bool,
        ff: &FixedFuncs,
    ) -> bool {
        if self.fixed_read(i, every_buf_ro, ff) {
            return true;
        }
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let is_srv_op = name.starts_with("sample")
            || name.starts_with("textureGather")
            || name.starts_with("textureLoad")
            || name.starts_with("bufferLoad")
            || name.starts_with("rawBufferLoad");
        if !is_srv_op {
            return false;
        }
        // Check handle annotation: bit 0x1000 marks a UAV; absent means SRV.
        let Some(&V::Inst(ann)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = aargs.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        match fields.first().map(|&idx| &self.consts[idx as usize].1) {
            Some(Const::Int(kind)) => (*kind & 0x1000) == 0,
            _ => false,
        }
    }

    /// Whether a `dx.op.*` call is a non-aliasing stage output sink store
    /// (never a UAV buffer/texture store, which could race with earlier loads if
    /// an execution barrier carrying ThreadGroupSync bit 0 were removed before it).
    fn is_stage_output_sink_store(&self, f: u32) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        name.starts_with("storeOutput")
            || name.starts_with("storeVertexOutput")
            || name.starts_with("storePrimitiveOutput")
            || name == "emitIndices"
    }


    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`FIXED`] and [`BARRIERS`]: one walk over the
    /// dominator tree (`tree`, made here when the caller has none). Returns whether anything
    /// changed.
    fn merge(&mut self, passes: u32, effects: &[Effect], tree: &mut Option<Tree>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = &*tree.get_or_insert_with(|| self.dominator_tree());
        let fixed_ctx =
            (passes & (FIXED | BARRIERS) != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        // (the keys of `joins` taken back for the next block's: it is only looked up in)
        let mut key: Vec<(usize, V)> = Vec::new();
        let mut spare_keys: Vec<Vec<(usize, V)>> = Vec::new();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                spare_keys.extend(joins.drain().map(|(k, _)| k));
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    key.clear();
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            let next = spare_keys.pop().unwrap_or_default();
                            joins.insert(std::mem::replace(&mut key, next), V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => passes & FIXED != 0
                        && fixed_ctx
                            .as_ref()
                            .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                            barriers.reset();
                        }
                        Op::Load(ptr) => {
                            let root = self.ptr_root(*ptr);
                            barriers.on_load(root);
                        }
                        Op::Call(f, args) => {
                            let f = *f;
                            if self.funcs[f as usize].name == "dx.op.barrier" {
                                if let Some(mode) = self.barrier_mode(f, args) {
                                    // 1. Adjacent covered barrier: drop B2 if prev covers all its bits.
                                    if let Some(prev) = barriers.adj
                                        && (mode & prev) == mode
                                    {
                                        changed = true;
                                        continue;
                                    }
                                    // 2. RAR TGSM-only middle barrier bounded on the right by a covering group+TGSM barrier.
                                    if let RarState::AfterMid {
                                        anchor_mode,
                                        mid_mode,
                                        mid_pos,
                                        saw_lds_load: true,
                                    } = barriers.rar
                                        && (mode & 9) == 9
                                        && BarrierState::is_group_tgsm_only(mid_mode)
                                        && (mid_mode & anchor_mode) == mid_mode
                                        && (mid_mode & mode) == mid_mode
                                    {
                                        kept[mid_pos] = u32::MAX;
                                        dropped_kept = true;
                                        changed = true;
                                    }
                                    let pos = kept.len();
                                    barriers.adj = Some(mode);
                                    barriers.dead_tail =
                                        BarrierState::is_group_tgsm_only(mode).then_some(pos);
                                    barriers.rar = if (mode & 9) == 9 {
                                        match barriers.rar {
                                            RarState::AfterAnchor {
                                                anchor_mode,
                                                saw_lds_load: true,
                                            } if BarrierState::is_group_tgsm_only(mode)
                                                && (mode & anchor_mode) == mode =>
                                            {
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode: mode,
                                                    mid_pos: pos,
                                                    saw_lds_load: false,
                                                }
                                            }
                                            _ => RarState::AfterAnchor {
                                                anchor_mode: mode,
                                                saw_lds_load: false,
                                            },
                                        }
                                    } else {
                                        RarState::None
                                    };
                                } else {
                                    barriers.reset();
                                }
                            } else {
                                match class {
                                    Effect::Pure => {}
                                    Effect::Reads => {
                                        if fixed_ctx.as_ref().is_some_and(|(every, ff)| {
                                            self.is_readonly_srv_read(i, f, args, *every, ff)
                                        }) {
                                            barriers.on_readonly_srv_read();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    Effect::Lanes => barriers.on_lanes(),
                                    Effect::Writes => {
                                        if self.is_stage_output_sink_store(f) {
                                            barriers.on_non_lds_sink_store();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                if let RarState::AfterMid {
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                    ..
                } = barriers.rar
                    && BarrierState::is_group_tgsm_only(mid_mode)
                {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                } else if let RarState::TailBeforeRet { mid_pos } = barriers.rar {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
                if let Some(pos) = barriers.dead_tail
                    && kept[pos] != u32::MAX
                {
                    kept[pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
            }
            if dropped_kept {
                kept.retain(|&x| x != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::optimise`]).
    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// Retypes `i32` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast f32 <-> i32` (or constant float bit patterns / peer candidates)
    /// directly to `f32`, eliminating loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => is_cand[src as usize] || is_bitcast_f32_to_i32(m, v).is_some(),
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => {
                                    let b32 = bits as u32;
                                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                                }
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let low16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_low_precision |= low16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let vt = self.type_of(v);
                    u.int64 |= wide(vt);
                    u.native_low_precision |= low16(vt);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    /// [`LICM`]: whether `p` points into a constant table, through any chain
    /// of GEPs.
    fn in_constant_table(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => return self.globals[g as usize].init.is_some(),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// [`LICM`]: whether `p` points at a scalar of type `ty` in a constant
    /// table through GEPs of constant indices, each inside the array or
    /// structure it indexes: a read of it cannot fault wherever it runs.
    fn in_bounds_constant(&self, mut p: V, ty: Ty) -> bool {
        // The GEPs from the pointer back to the table: (source element
        // type, result type, indices).
        let mut hops: Vec<(Ty, Ty, &[V])> = Vec::new();
        let mut table = None;
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    table = Some(g);
                    break;
                }
                V::Inst(i) => {
                    let Op::Gep(source, base, idx) = &self.insts[i as usize].op else {
                        return false;
                    };
                    hops.push((*source, self.insts[i as usize].ty, idx));
                    p = *base;
                }
                _ => return false,
            }
        }
        let Some(g) = table else { return false };
        let global = &self.globals[g as usize];
        if global.init.is_none() {
            return false;
        }
        let mut cur = global.ty;
        // Where the pointer is within the array it points into, if it
        // points into one, and that array's length.
        let mut at: Option<(i128, u32)> = None;
        for (source, result, idx) in hops.into_iter().rev() {
            if source != cur || idx.is_empty() {
                return false;
            }
            let mut k = Vec::with_capacity(idx.len());
            for &ix in idx {
                match self.int_k(ix) {
                    Some((bits, x)) if bits != 0 => k.push(i128::from(signed(bits, x))),
                    _ => return false,
                }
            }
            // The first index steps over whole elements of the array the
            // pointer is in (none at the table itself).
            if k[0] != 0 {
                let Some((pos, len)) = &mut at else { return false };
                *pos += k[0];
                if *pos < 0 || *pos >= i128::from(*len) {
                    return false;
                }
            }
            for &s in &k[1..] {
                match &self.types[cur.0 as usize] {
                    TypeDef::Array(len, elem) if (0..i128::from(*len)).contains(&s) => {
                        at = Some((s, *len));
                        cur = *elem;
                    }
                    TypeDef::Struct(_, fields) if (0..fields.len() as i128).contains(&s) => {
                        at = None;
                        cur = fields[s as usize];
                    }
                    _ => return false,
                }
            }
            if !matches!(self.types[result.0 as usize], TypeDef::Ptr(to, space)
                if to == cur && space == global.space)
            {
                return false;
            }
        }
        cur == ty
            && matches!(
                self.types[cur.0 as usize],
                TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
            )
    }

    /// [`LICM`]: whether `h` is a handle of a view the program cannot write
    /// through (a shader resource or constant buffer view), and not one of
    /// the title's memory ([`SLOT_MEMORY`]).
    fn read_only_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let field = |c: V, n: usize| match c {
            V::Const(c) => match &self.consts[c as usize].1 {
                Const::Aggregate(fields) => {
                    fields.get(n).and_then(|&x| self.int_k(V::Const(x))).map(|(_, x)| x)
                }
                _ => None,
            },
            _ => None,
        };
        match self.funcs[*f as usize].name.as_str() {
            // Resource properties: the kind in bits 0-7 (1-13: textures,
            // buffers, constant buffers), bits 12-14 a view written through.
            "dx.op.annotateHandle" => {
                let (Some(&inner), Some(&props)) = (args.get(1), args.get(2)) else {
                    return false;
                };
                if !field(props, 0).is_some_and(|k| k & 0x7000 == 0 && (1..=13).contains(&(k & 0xff)))
                {
                    return false;
                }
                match inner {
                    V::Inst(i) if matches!(&self.insts[i as usize].op, Op::Call(g, _)
                        if self.funcs[*g as usize].name == "dx.op.createHandleFromBinding") =>
                    {
                        self.read_only_handle(inner)
                    }
                    _ => true,
                }
            }
            // The binding: (first, last, space, class), class 0 an SRV and 2
            // a CBV.
            "dx.op.createHandleFromBinding" => {
                let Some(&bind) = args.get(1) else { return false };
                let memory = u64::from(SLOT_MEMORY);
                matches!(field(bind, 3), Some(0 | 2))
                    && !(field(bind, 2) == Some(u64::from(ROOT_CBV_SPACE))
                        && field(bind, 0).is_some_and(|first| first <= memory)
                        && field(bind, 1).is_some_and(|last| memory <= last))
            }
            _ => false,
        }
    }

    /// [`LICM`]: whether instruction `i` of a loop may move out of it, its
    /// operands computed before the loop. `every`: every entry into the loop
    /// runs it; `writes`: the loop writes memory or ends a lane's run.
    fn can_hoist(&self, effects: &[Effect], i: u32, every: bool, writes: bool) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            // Division faults (or is undefined) by 0, and a signed one of
            // the least value by -1, which a branch may have excluded.
            Op::Bin(Bin::UDiv | Bin::URem, _, d) => self.int_k(*d).is_some_and(|(_, k)| k != 0),
            Op::Bin(Bin::SDiv, _, d) => {
                self.int_k(*d).is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1)
            }
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount) => {
                every
                    || self
                        .int_k(*amount)
                        .zip(self.int_bits(inst.ty))
                        .is_some_and(|((_, k), bits)| k < u64::from(bits))
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.in_constant_table(*p) && (every || self.in_bounds_constant(*p, inst.ty))
            }
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match effects[*f as usize] {
                    Effect::Pure => {
                        every
                            || matches!(
                                name.split('.').next().unwrap_or(name),
                                "unary"
                                    | "unaryBits"
                                    | "binary"
                                    | "tertiary"
                                    | "quaternary"
                                    | "isSpecialFloat"
                                    | "legacyF16ToF32"
                                    | "legacyF32ToF16"
                                    | "bitcastI16toF16"
                                    | "bitcastF16toI16"
                                    | "makeDouble"
                                    | "splitDouble"
                                    | "dot2AddHalf"
                                    | "dot2"
                                    | "dot3"
                                    | "dot4"
                            )
                            || (name.starts_with("cbufferLoadLegacy")
                                && args
                                    .get(2)
                                    .and_then(|&row| self.int_k(row))
                                    .is_some_and(|(_, row)| row < CBUFFER_ROWS))
                    }
                    // Memory only the loop could change.
                    Effect::Reads => {
                        every
                            && !writes
                            && (name.starts_with("cbufferLoad")
                                || ((name.starts_with("rawBufferLoad")
                                    || name.starts_with("bufferLoad")
                                    || name.starts_with("textureLoad"))
                                    && args.get(1).is_some_and(|&h| self.read_only_handle(h))))
                    }
                    Effect::Lanes | Effect::Writes => false,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    /// The natural loops, innermost (smallest) first; none headed by the
    /// entry, which no block can run before.
    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let n = self.blocks.len();
        let mut latches = vec![Vec::new(); n];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if s != 0 && dominates(&tree.idom, s, b) {
                    latches[s].push(b);
                }
            }
        }
        let mut loops = Vec::new();
        for (header, latches) in latches.into_iter().enumerate() {
            if latches.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; n];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop { header, in_loop, size });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    /// [`LICM`]: a block of its own on the edge from `entry` (a conditional
    /// branch) into loop `cur`'s header, with the tree and the loops brought
    /// up to date.
    fn split_preheader(
        &mut self,
        entry: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        let Some(Term::CondBr(c, t, f)) = self.blocks[entry].term else {
            unreachable!("a preheader is split off a conditional branch only");
        };
        let t = if t == header { ph } else { t };
        let f = if f == header { ph } else { f };
        self.blocks[entry].term = Some(Term::CondBr(c, t, f));
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry]);
        for p in &mut tree.preds[header] {
            if *p == entry {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        // In the loops around both ends of the edge.
        for (k, l) in loops.iter_mut().enumerate() {
            let outer = k != cur && l.in_loop[entry] && l.in_loop[header];
            l.in_loop.push(outer);
            l.size += usize::from(outer);
        }
        ph
    }

    /// [`LICM`]: moves the instructions of each natural loop (innermost
    /// first) whose operands are computed before the loop to a block run
    /// once just before its header. `cheap`: per header, the cheap
    /// instructions moved so far ([`LICM_CHEAP`]). `None` when the module
    /// has no loop; else whether anything moved.
    fn licm(&mut self, effects: &[Effect], cheap: &mut FxHashMap<usize, usize>) -> Option<bool> {
        if self.blocks.is_empty() {
            return None;
        }
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return None;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let ends_run = |m: &Self, i: u32| {
            matches!(m.insts[i as usize].op, Op::Call(f, _)
                if effects[f as usize] == Effect::Writes && may_end_lane(&m.funcs[f as usize]))
        };
        let mut moved = false;
        for cur in 0..loops.len() {
            let header = loops[cur].header;
            let mut outside = tree.preds[header].iter().copied().filter(|&p| !loops[cur].in_loop[p]);
            let (Some(entry), None) = (outside.next(), outside.next()) else {
                continue;
            };
            let mut preheader = match self.blocks[entry].term {
                Some(Term::Br(_)) => Some(entry),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };
            // The blocks every entry into the loop runs: the header and the
            // blocks of one way in it falls through to, up to a call that
            // may end the lane's run.
            let mut every = vec![false; self.blocks.len()];
            let mut b = header;
            while !every[b] {
                every[b] = true;
                if self.blocks[b].body.iter().any(|&i| ends_run(self, i)) {
                    break;
                }
                match self.blocks[b].term {
                    Some(Term::Br(next)) if loops[cur].in_loop[next] && tree.preds[next] == [b] => {
                        b = next;
                    }
                    _ => break,
                }
            }
            let blocks: Vec<usize> =
                tree.order.iter().copied().filter(|&b| loops[cur].in_loop[b]).collect();
            let writes = blocks.iter().any(|&b| {
                self.blocks[b].body.iter().any(|&i| match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                })
            });
            let cheap = cheap.entry(header).or_insert(0);
            loop {
                let mut round = false;
                for &b in &blocks {
                    let mut runs = every[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if ends_run(self, i) {
                            runs = false;
                        }
                        let costly = matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        // The operands' blocks come before the loop and
                        // above the block the instruction moves to.
                        let above = preheader.unwrap_or(entry);
                        let mut invariant = true;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(op) = v {
                                let d = def_block[op as usize];
                                if d == usize::MAX
                                    || loops[cur].in_loop[d]
                                    || !dominates(&tree.idom, d, above)
                                {
                                    invariant = false;
                                }
                            }
                        });
                        if !(invariant
                            && (costly || *cheap < LICM_CHEAP)
                            && self.can_hoist(effects, i, runs, writes))
                        {
                            kept.push(i);
                            continue;
                        }
                        if !costly {
                            *cheap += 1;
                        }
                        let ph = match preheader {
                            Some(ph) => ph,
                            None => {
                                let ph =
                                    self.split_preheader(entry, header, &mut tree, &mut loops, cur);
                                preheader = Some(ph);
                                ph
                            }
                        };
                        self.blocks[ph].body.push(i);
                        def_block[i as usize] = ph;
                        round = true;
                        moved = true;
                    }
                    self.blocks[b].body = kept;
                }
                if !round {
                    break;
                }
            }
        }
        Some(moved)
    }


    /// [`COALESCE`]: merges contiguous provably non-wrapping intra-block scalar
    /// `rawBufferLoad.f32` and `rawBufferLoad.i32` calls (`mask = 1`, `align = 4`)
    /// on the same `(func, handle, base, shift)` into wide `mask = 3/7/15` loads.
    fn coalesce_raw_loads(&mut self) -> bool {
        #[derive(Clone, Copy)]
        struct RawLoadInfo {
            inst: u32,
            pos: usize,
            func: u32,
            handle: V,
            raw_addr: V,
            shift: Option<V>,
            base: Option<V>,
            offset: u32,
            clamped: bool,
        }

        let effects = self.effects();
        let n_insts = self.insts.len();
        let mut bad_use = vec![false; n_insts];
        let mut extract0_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();

        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        bad_use[s as usize] = true;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), 0) = self.insts[j as usize].op {
                    extract0_users.entry(src).or_default().push(j);
                } else {
                    for_each_operand(&self.insts[j as usize].op, |v| {
                        if let V::Inst(s) = v {
                            bad_use[s as usize] = true;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                bad_use[s as usize] = true;
            }
        }

        let parse_load = |m: &Self, inst_idx: u32, pos: usize| -> Option<RawLoadInfo> {
            let Op::Call(f, ref args) = m.insts[inst_idx as usize].op else {
                return None;
            };
            if args.len() != 6
                || !matches!(
                    m.funcs[f as usize].name.as_str(),
                    "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
                )
                || m.int_k(args[0]) != Some((32, 139))
                || m.int_k(args[4]) != Some((8, 1))
                || m.int_k(args[5]) != Some((32, 4))
            {
                return None;
            }
            let V::Const(uc) = args[3] else { return None };
            if !matches!(m.consts[uc as usize].1, Const::Undef) {
                return None;
            }
            let handle = args[1];
            let raw_addr = args[2];
            let mut cur = raw_addr;

            let mut clamped = false;
            if let V::Inst(u) = cur
                && let Op::Call(uf, ref uargs) = m.insts[u as usize].op
                && uargs.len() == 3
                && m.funcs[uf as usize].name == "dx.op.binary.i32"
                && m.int_k(uargs[0]) == Some((32, 40))
            {
                if m.int_k(uargs[2]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[1];
                    clamped = true;
                } else if m.int_k(uargs[1]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[2];
                    clamped = true;
                }
            }

            let mut shift: Option<V> = None;
            if let V::Inst(sel_i) = cur
                && let Op::Select(cond, t_v, f_v) = m.insts[sel_i as usize].op
                && let V::Inst(add_i) = f_v
                && let Op::Bin(Bin::Add, a1, a2) = m.insts[add_i as usize].op
                && let V::Inst(cmp_i) = cond
                && let Op::Cmp(p, c1, c2) = m.insts[cmp_i as usize].op
            {
                let cand = if a1 == t_v {
                    Some(a2)
                } else if a2 == t_v {
                    Some(a1)
                } else {
                    None
                };
                if let Some(sh) = cand
                    && ((p == pred::IULT && c1 == f_v && c2 == sh)
                        || (p == pred::IUGT && c1 == sh && c2 == f_v))
                {
                    cur = t_v;
                    shift = Some(sh);
                }
            }

            let mut base_v = cur;
            let mut offset: u32 = 0;
            for _ in 0..4 {
                if let Some((32, k)) = m.int_k(base_v) {
                    let Some(total) = offset.checked_add(k as u32) else {
                        return None;
                    };
                    return Some(RawLoadInfo {
                        inst: inst_idx,
                        pos,
                        func: f,
                        handle,
                        raw_addr,
                        shift,
                        base: None,
                        offset: total,
                        clamped,
                    });
                }
                if let V::Inst(bi) = base_v
                    && let Op::Bin(Bin::Add, x, y) = m.insts[bi as usize].op
                {
                    if let Some((32, k)) = m.int_k(y)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        base_v = x;
                        continue;
                    } else if let Some((32, k)) = m.int_k(x)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        base_v = y;
                        continue;
                    }
                }
                break;
            }
            Some(RawLoadInfo {
                inst: inst_idx,
                pos,
                func: f,
                handle,
                raw_addr,
                shift,
                base: Some(base_v),
                offset,
                clamped,
            })
        };

        let mut any_changed = false;
        let mask_vals = [self.i8(1), self.i8(3), self.i8(7), self.i8(15)];

        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let body = self.blocks[b].body.clone();
            let mut pos_in_block: FxHashMap<u32, usize> = FxHashMap::default();
            for (pos, &inst_id) in body.iter().enumerate() {
                pos_in_block.insert(inst_id, pos);
            }

            let mut deleted: HashSet<u32> = HashSet::new();
            let mut placed_before: FxHashMap<u32, usize> = FxHashMap::default();
            let mut block_changed = false;

            let mut seg_start = 0usize;
            while seg_start < body.len() {
                let mut seg_end = seg_start;
                while seg_end < body.len()
                    && self.class(&effects, body[seg_end]) != Effect::Writes
                {
                    seg_end += 1;
                }

                let mut groups: FxHashMap<(u32, V, Option<V>, Option<V>), Vec<RawLoadInfo>> =
                    FxHashMap::default();
                for pos in seg_start..seg_end {
                    let inst_id = body[pos];
                    if bad_use[inst_id as usize] || !extract0_users.contains_key(&inst_id) {
                        continue;
                    }
                    if let Some(info) = parse_load(self, inst_id, pos) {
                        groups
                            .entry((info.func, info.handle, info.base, info.shift))
                            .or_default()
                            .push(info);
                    }
                }

                for ((_, _, base, shift), mut loads) in groups {
                    if loads.len() < 2 {
                        continue;
                    }
                    loads.sort_by_key(|l| (l.offset, l.pos));

                    let base_max: u64 = base.map_or(0, |bv| u64::from(self.max_u32_bound(bv, 4)));
                    let shift_max: u64 = shift.map_or(0, |sv| u64::from(self.max_u32_bound(sv, 4)));

                    let mut entries: Vec<(u32, RawLoadInfo, Vec<u32>)> = Vec::new();
                    for l in loads {
                        if let Some(last) = entries.last_mut()
                            && last.0 == l.offset
                            && last.1.clamped == l.clamped
                        {
                            last.2.push(l.inst);
                        } else {
                            entries.push((l.offset, l, Vec::new()));
                        }
                    }

                    let mut idx = 0usize;
                    while idx < entries.len() {
                        let start_off = entries[idx].0;
                        let mut end = idx + 1;
                        let mut any_clamped = entries[idx].1.clamped;
                        while end < entries.len() && (end - idx) < 4 {
                            let step = 4 * (end - idx) as u32;
                            let Some(expected) = start_off.checked_add(step) else {
                                break;
                            };
                            if entries[end].0 != expected {
                                break;
                            }
                            let clamped_here = any_clamped || entries[end].1.clamped;
                            let limit: u64 = if clamped_here {
                                0x7fff_ffc0
                            } else {
                                u64::from(u32::MAX)
                            };
                            if base_max + u64::from(expected) + shift_max > limit {
                                break;
                            }
                            any_clamped = clamped_here;
                            end += 1;
                        }
                        let run_len = end - idx;
                        if run_len < 2 {
                            idx += 1;
                            continue;
                        }

                        let mut min_pos = usize::MAX;
                        for e in &entries[idx..end] {
                            min_pos = min_pos.min(e.1.pos);
                            for &dup in &e.2 {
                                if let Some(&dp) = pos_in_block.get(&dup) {
                                    min_pos = min_pos.min(dp);
                                }
                            }
                        }

                        let lead = entries[idx].1;
                        let mut deps: Vec<u32> = Vec::new();
                        let mut can_hoist = true;
                        if lead.pos > min_pos {
                            let mut seen_dep: HashSet<u32> = HashSet::new();
                            let mut work = vec![lead.handle, lead.raw_addr];
                            while let Some(v) = work.pop() {
                                let V::Inst(op) = v else { continue };
                                let Some(&op_pos) = pos_in_block.get(&op) else {
                                    continue;
                                };
                                if op_pos < min_pos || !seen_dep.insert(op) {
                                    continue;
                                }
                                if self.class(&effects, op) != Effect::Pure
                                    || matches!(self.insts[op as usize].op, Op::Phi(_))
                                {
                                    can_hoist = false;
                                    break;
                                }
                                deps.push(op);
                                for_each_operand(&self.insts[op as usize].op, |child| {
                                    work.push(child);
                                });
                            }
                        }

                        if !can_hoist {
                            idx += 1;
                            continue;
                        }

                        if let Op::Call(_, ref mut args) = self.insts[lead.inst as usize].op {
                            args[4] = mask_vals[run_len - 1];
                        }
                        if lead.pos > min_pos {
                            for d in deps {
                                placed_before
                                    .entry(d)
                                    .and_modify(|m| *m = (*m).min(min_pos))
                                    .or_insert(min_pos);
                            }
                            placed_before
                                .entry(lead.inst)
                                .and_modify(|m| *m = (*m).min(min_pos))
                                .or_insert(min_pos);
                        }

                        for (ch, e) in entries[idx..end].iter().enumerate() {
                            if ch > 0 {
                                if let Some(users) = extract0_users.get(&e.1.inst) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(e.1.inst);
                            }
                            for &dup in &e.2 {
                                if let Some(users) = extract0_users.get(&dup) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(dup);
                            }
                        }

                        block_changed = true;
                        any_changed = true;
                        idx = end;
                    }
                }

                seg_start = seg_end + 1;
            }

            if block_changed {
                let mut buckets: FxHashMap<usize, Vec<(usize, u32)>> = FxHashMap::default();
                for (&inst_id, &target_pos) in &placed_before {
                    if !deleted.contains(&inst_id)
                        && let Some(&orig_pos) = pos_in_block.get(&inst_id)
                    {
                        buckets
                            .entry(target_pos)
                            .or_default()
                            .push((orig_pos, inst_id));
                    }
                }
                for list in buckets.values_mut() {
                    list.sort_by_key(|&(orig, _)| orig);
                }

                let mut new_body = Vec::with_capacity(body.len());
                for (pos, &inst_id) in body.iter().enumerate() {
                    if let Some(moved) = buckets.get(&pos) {
                        for &(_, mid) in moved {
                            new_body.push(mid);
                        }
                    }
                    if !deleted.contains(&inst_id) && !placed_before.contains_key(&inst_id) {
                        new_body.push(inst_id);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }

        any_changed
    }

    /// [`COALESCE`]: merges 2..=4 contiguous intra-block scalar
    /// `rawBufferStore.{i32,f32}` calls (`mask = 1`, `align = 4`) on the same
    /// `(func, handle, base, shift)` into a single wide `mask = 3/7/15` store
    /// placed at the run's last store position whenever no other non-pure
    /// instruction (load, other store, atomic, barrier, wave op, discard)
    /// intervenes between the run's first and last store.
    fn coalesce_raw_stores(&mut self) -> bool {
        #[derive(Clone, Copy)]
        struct RawStoreInfo {
            inst: u32,
            pos: usize,
            func: u32,
            handle: V,
            raw_addr: V,
            val: V,
            shift: Option<V>,
            base: Option<V>,
            offset: u32,
            clamped: bool,
        }

        let effects = self.effects();

        let parse_store = |m: &Self, inst_idx: u32, pos: usize| -> Option<RawStoreInfo> {
            let Op::Call(f, ref args) = m.insts[inst_idx as usize].op else {
                return None;
            };
            if args.len() != 10
                || !matches!(
                    m.funcs[f as usize].name.as_str(),
                    "dx.op.rawBufferStore.f32" | "dx.op.rawBufferStore.i32"
                )
                || m.int_k(args[0]) != Some((32, 140))
                || m.int_k(args[8]) != Some((8, 1))
                || m.int_k(args[9]) != Some((32, 4))
            {
                return None;
            }
            let V::Const(uc) = args[3] else { return None };
            if !matches!(m.consts[uc as usize].1, Const::Undef) {
                return None;
            }
            let handle = args[1];
            let raw_addr = args[2];
            let val = args[4];
            let mut cur = raw_addr;

            let mut clamped = false;
            if let V::Inst(u) = cur
                && let Op::Call(uf, ref uargs) = m.insts[u as usize].op
                && uargs.len() == 3
                && m.funcs[uf as usize].name == "dx.op.binary.i32"
                && m.int_k(uargs[0]) == Some((32, 40))
            {
                if m.int_k(uargs[2]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[1];
                    clamped = true;
                } else if m.int_k(uargs[1]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[2];
                    clamped = true;
                }
            }

            let mut shift: Option<V> = None;
            if let V::Inst(sel_i) = cur
                && let Op::Select(cond, t_v, f_v) = m.insts[sel_i as usize].op
                && let V::Inst(add_i) = f_v
                && let Op::Bin(Bin::Add, a1, a2) = m.insts[add_i as usize].op
                && let V::Inst(cmp_i) = cond
                && let Op::Cmp(p, c1, c2) = m.insts[cmp_i as usize].op
            {
                let cand = if a1 == t_v {
                    Some(a2)
                } else if a2 == t_v {
                    Some(a1)
                } else {
                    None
                };
                if let Some(sh) = cand
                    && ((p == pred::IULT && c1 == f_v && c2 == sh)
                        || (p == pred::IUGT && c1 == sh && c2 == f_v))
                {
                    cur = t_v;
                    shift = Some(sh);
                }
            }

            let mut base_v = cur;
            let mut offset: u32 = 0;
            for _ in 0..4 {
                if let Some((32, k)) = m.int_k(base_v) {
                    let Some(total) = offset.checked_add(k as u32) else {
                        return None;
                    };
                    return Some(RawStoreInfo {
                        inst: inst_idx,
                        pos,
                        func: f,
                        handle,
                        raw_addr,
                        val,
                        shift,
                        base: None,
                        offset: total,
                        clamped,
                    });
                }
                if let V::Inst(bi) = base_v
                    && let Op::Bin(Bin::Add, x, y) = m.insts[bi as usize].op
                {
                    if let Some((32, k)) = m.int_k(y)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        base_v = x;
                        continue;
                    } else if let Some((32, k)) = m.int_k(x)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        base_v = y;
                        continue;
                    }
                }
                break;
            }
            Some(RawStoreInfo {
                inst: inst_idx,
                pos,
                func: f,
                handle,
                raw_addr,
                val,
                shift,
                base: Some(base_v),
                offset,
                clamped,
            })
        };

        let mut any_changed = false;
        let mask_vals = [self.i8(1), self.i8(3), self.i8(7), self.i8(15)];

        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let body = self.blocks[b].body.clone();
            let mut non_pure_prefix = Vec::with_capacity(body.len() + 1);
            non_pure_prefix.push(0usize);
            for &inst_id in &body {
                let np = usize::from(self.class(&effects, inst_id) != Effect::Pure);
                non_pure_prefix.push(non_pure_prefix.last().copied().unwrap_or(0) + np);
            }

            let mut deleted: HashSet<u32> = HashSet::new();
            let mut block_changed = false;

            let mut seg_start = 0usize;
            while seg_start < body.len() {
                let mut seg_end = seg_start;
                let mut parsed: Vec<RawStoreInfo> = Vec::new();
                while seg_end < body.len() {
                    let inst_id = body[seg_end];
                    if self.class(&effects, inst_id) == Effect::Pure {
                        seg_end += 1;
                        continue;
                    }
                    if let Some(info) = parse_store(self, inst_id, seg_end) {
                        parsed.push(info);
                        seg_end += 1;
                        continue;
                    }
                    break;
                }

                if parsed.len() >= 2 {
                    let mut groups: FxHashMap<(u32, V, Option<V>, Option<V>), Vec<RawStoreInfo>> =
                        FxHashMap::default();
                    for info in parsed {
                        groups
                            .entry((info.func, info.handle, info.base, info.shift))
                            .or_default()
                            .push(info);
                    }

                    for ((_, _, base, shift), mut stores) in groups {
                        if stores.len() < 2 {
                            continue;
                        }
                        let mut off_counts: FxHashMap<u32, usize> = FxHashMap::default();
                        for s in &stores {
                            *off_counts.entry(s.offset).or_insert(0) += 1;
                        }
                        stores.retain(|s| off_counts[&s.offset] == 1);
                        if stores.len() < 2 {
                            continue;
                        }
                        stores.sort_by_key(|s| (s.offset, s.pos));

                        let base_max: u64 =
                            base.map_or(0, |bv| u64::from(self.max_u32_bound(bv, 4)));
                        let shift_max: u64 =
                            shift.map_or(0, |sv| u64::from(self.max_u32_bound(sv, 4)));

                        let mut idx = 0usize;
                        while idx < stores.len() {
                            let start_off = stores[idx].offset;
                            let mut end = idx + 1;
                            let mut any_clamped = stores[idx].clamped;
                            while end < stores.len() && (end - idx) < 4 {
                                let step = 4 * (end - idx) as u32;
                                let Some(expected) = start_off.checked_add(step) else {
                                    break;
                                };
                                if stores[end].offset != expected {
                                    break;
                                }
                                let clamped_here = any_clamped || stores[end].clamped;
                                let limit: u64 = if clamped_here {
                                    0x7fff_ffc0
                                } else {
                                    u64::from(u32::MAX)
                                };
                                if base_max + u64::from(expected) + shift_max > limit {
                                    break;
                                }
                                any_clamped = clamped_here;
                                end += 1;
                            }

                            // Shrink run if another non-pure instruction (e.g. another store to a
                            // potentially aliasing handle/base) intervenes between min_pos..=max_pos.
                            while end - idx >= 2 {
                                let run = &stores[idx..end];
                                let min_pos = run.iter().map(|s| s.pos).min().unwrap();
                                let max_pos = run.iter().map(|s| s.pos).max().unwrap();
                                let np_in_span =
                                    non_pure_prefix[max_pos + 1] - non_pure_prefix[min_pos];
                                if np_in_span == run.len() {
                                    break;
                                }
                                end -= 1;
                            }

                            let run_len = end - idx;
                            if run_len < 2 {
                                idx += 1;
                                continue;
                            }

                            let run = &stores[idx..end];
                            let lead = run[0];
                            let max_pos = run.iter().map(|s| s.pos).max().unwrap();
                            let target_inst = body[max_pos];
                            let val_ty = self.type_of(lead.val);
                            let undef_val = self.undef(val_ty);

                            if let Op::Call(_, ref mut args) = self.insts[target_inst as usize].op {
                                args[1] = lead.handle;
                                args[2] = lead.raw_addr;
                                args[4] = run[0].val;
                                args[5] = run[1].val;
                                args[6] = if run_len >= 3 { run[2].val } else { undef_val };
                                args[7] = if run_len >= 4 { run[3].val } else { undef_val };
                                args[8] = mask_vals[run_len - 1];
                            }

                            for s in run {
                                if s.inst != target_inst {
                                    deleted.insert(s.inst);
                                }
                            }

                            block_changed = true;
                            any_changed = true;
                            idx = end;
                        }
                    }
                }

                seg_start = seg_end + 1;
            }

            if block_changed {
                self.blocks[b].body.retain(|id| !deleted.contains(id));
            }
        }

        any_changed
    }

    fn float_bits_k(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        let (_, Const::Float(bits)) = &self.consts[i as usize] else {
            return None;
        };
        Some(*bits)
    }


    /// [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
    /// (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
    /// analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
    /// impossible or unobservable at every use (accounting for host FTZ).
    fn simplify_legacy_mul(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        #[derive(Clone, Copy)]
        struct FBound {
            lo: f32,
            hi: f32,
            no_nan: bool,
            /// Guaranteed not to hold `-0.0` (including after host FTZ).
            no_neg_zero: bool,
        }
        impl FBound {
            const UNKNOWN: Self = Self {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                no_nan: false,
                no_neg_zero: false,
            };
            fn ftz_widen(mut self) -> Self {
                if self.lo > 0.0 && self.lo < f32::MIN_POSITIVE {
                    self.lo = 0.0;
                }
                if self.hi < 0.0 && self.hi > -f32::MIN_POSITIVE {
                    self.hi = 0.0;
                    self.no_neg_zero = false;
                }
                self
            }
            fn exact_bits(bits: u32) -> Self {
                let x = f32::from_bits(bits);
                if x.is_nan() {
                    Self {
                        lo: f32::NEG_INFINITY,
                        hi: f32::INFINITY,
                        no_nan: false,
                        no_neg_zero: true,
                    }
                } else {
                    // Under host FTZ, negative subnormals can flush to `-0.0`
                    // and positive subnormals can flush to `+0.0`.
                    let no_neg_zero =
                        bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
                    Self {
                        lo: x,
                        hi: x,
                        no_nan: true,
                        no_neg_zero,
                    }
                    .ftz_widen()
                }
            }
            fn is_finite(self) -> bool {
                self.no_nan && self.lo.is_finite() && self.hi.is_finite()
            }
            fn is_nonzero(self) -> bool {
                // Require normal magnitude (`>= f32::MIN_POSITIVE`) so host FTZ
                // cannot flush the value to zero.
                self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
            }
            fn can_be_pos_zero(self) -> bool {
                // Treat any subnormal (`|x| < f32::MIN_POSITIVE`) as possibly zero under FTZ.
                !self.no_nan || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE)
            }
            fn can_be_neg_zero(self) -> bool {
                !self.no_neg_zero
                    && (!self.no_nan
                        || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE))
            }
            fn can_be_neg(self) -> bool {
                !self.no_nan || self.lo < 0.0 || self.can_be_neg_zero()
            }
            fn can_be_pos(self) -> bool {
                !self.no_nan || self.hi > 0.0 || self.can_be_pos_zero()
            }
            fn join(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                    no_nan: self.no_nan && other.no_nan,
                    no_neg_zero: self.no_neg_zero && other.no_neg_zero,
                }
            }
        }

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut bounds = vec![FBound::UNKNOWN; n_insts];
        let mut computed = vec![false; n_insts];

        let is_float_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let get_bound = |m: &Self, bounds: &[FBound], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => bounds[i as usize],
                _ => FBound::UNKNOWN,
            }
        };

        let mul_bound = |a: FBound, b: FBound| -> FBound {
            let (a, b) = (a.ftz_widen(), b.ftz_widen());
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let corners = [
                f64::from(a.lo) * f64::from(b.lo),
                f64::from(a.lo) * f64::from(b.hi),
                f64::from(a.hi) * f64::from(b.lo),
                f64::from(a.hi) * f64::from(b.hi),
            ];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
            if lo.is_finite() && hi.is_finite() {
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (!a.can_be_neg() && !b.can_be_neg())
                    || (a.hi < 0.0 && b.hi < 0.0);
                FBound { lo, hi, no_nan: true, no_neg_zero }.ftz_widen()
            } else {
                // Product of finite floats may overflow to ±Inf, never NaN.
                FBound {
                    lo: f32::NEG_INFINITY,
                    hi: f32::INFINITY,
                    no_nan: true,
                    no_neg_zero: false,
                }
            }
        };

        let add_bound = |a: FBound, b: FBound| -> FBound {
            let (a, b) = (a.ftz_widen(), b.ftz_widen());
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let lo = (f64::from(a.lo) + f64::from(b.lo)) as f32;
            let hi = (f64::from(a.hi) + f64::from(b.hi)) as f32;
            if lo.is_finite() && hi.is_finite() {
                // Under FTZ, a negative subnormal sum flushes to `-0.0`, so
                // `a.no_neg_zero || b.no_neg_zero` only prevents `-0.0` when
                // the result cannot be a negative subnormal (`lo >= 0.0`) or
                // is guaranteed normal nonzero.
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (lo >= 0.0 && (a.no_neg_zero || b.no_neg_zero));
                FBound { lo, hi, no_nan: true, no_neg_zero }.ftz_widen()
            } else {
                // Sum of finite floats may overflow to ±Inf, never NaN.
                FBound {
                    lo: f32::NEG_INFINITY,
                    hi: f32::INFINITY,
                    no_nan: true,
                    no_neg_zero: false,
                }
            }
        };

        let is_max_min_zero_fixup = |m: &Self, cond: V, t: V, f: V| -> Option<(bool, V, V)> {
            let V::Inst(fi) = f else { return None };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return None;
            };
            if fargs.len() != 3 || m.funcs[ff as usize].name != "dx.op.binary.f32" {
                return None;
            }
            let is_max = match m.int_k(fargs[0]) {
                Some((_, 35)) => true,
                Some((_, 36)) => false,
                _ => return None,
            };
            let matches_arg = |iv: V, fv: V| -> bool {
                if let (Some((32, ibits)), Some(fbits)) = (m.int_k(iv), m.float_bits_k(fv)) {
                    return ibits as u32 == fbits;
                }
                let V::Inst(bi) = iv else { return false };
                matches!(m.insts[bi as usize].op, Op::Cast(Cast::Bitcast, src) if src == fv)
            };
            let want_sign_op = if is_max { Bin::And } else { Bin::Or };
            let t_ok = match t {
                V::Inst(ti) => {
                    if let Op::Cast(Cast::Bitcast, V::Inst(si)) = m.insts[ti as usize].op
                        && let Op::Bin(op, sa, sb) = m.insts[si as usize].op
                        && op == want_sign_op
                    {
                        (matches_arg(sa, fargs[1]) && matches_arg(sb, fargs[2]))
                            || (matches_arg(sa, fargs[2]) && matches_arg(sb, fargs[1]))
                    } else {
                        false
                    }
                }
                _ => {
                    let bits = m.float_bits_k(t);
                    if is_max {
                        bits == Some(0)
                    } else {
                        bits == Some(0)
                            || (bits == Some(0x8000_0000)
                                && (m.float_bits_k(fargs[1]) == Some(0x8000_0000)
                                    || m.float_bits_k(fargs[2]) == Some(0x8000_0000)))
                    }
                }
            };
            if !t_ok {
                return None;
            }
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let masked = if m.int_k(rhs) == Some((32, 0)) {
                lhs
            } else if m.int_k(lhs) == Some((32, 0)) {
                rhs
            } else {
                return None;
            };
            let V::Inst(mi) = masked else { return None };
            let Op::Bin(Bin::And, m1, m2) = m.insts[mi as usize].op else {
                return None;
            };
            let inner = if m.int_k(m2) == Some((32, 0x7FFF_FFFF)) {
                m1
            } else if m.int_k(m1) == Some((32, 0x7FFF_FFFF)) {
                m2
            } else {
                return None;
            };
            let matched = if let V::Inst(oi) = inner
                && let Op::Bin(Bin::Or, ia, ib) = m.insts[oi as usize].op
            {
                (matches_arg(ia, fargs[1]) && matches_arg(ib, fargs[2]))
                    || (matches_arg(ia, fargs[2]) && matches_arg(ib, fargs[1]))
            } else {
                (matches_arg(inner, fargs[1]) && m.float_bits_k(fargs[2]) == Some(0))
                    || (matches_arg(inner, fargs[2]) && m.float_bits_k(fargs[1]) == Some(0))
            };
            if matched {
                Some((is_max, fargs[1], fargs[2]))
            } else {
                None
            }
        };

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                let ty = self.insts[p as usize].ty;
                if is_float_ty(self, ty)
                    && let Op::Phi(ref inc) = self.insts[p as usize].op
                    && !inc.is_empty()
                {
                    let mut acc: Option<FBound> = None;
                    let mut all_ready = true;
                    for &(v, _) in inc {
                        if let V::Inst(vi) = v
                            && !computed[vi as usize]
                        {
                            all_ready = false;
                            break;
                        }
                        let vb = get_bound(self, &bounds, v);
                        acc = Some(match acc {
                            Some(cur) => cur.join(vb),
                            None => vb,
                        });
                    }
                    if all_ready && let Some(ab) = acc {
                        bounds[p as usize] = ab;
                    }
                }
                computed[p as usize] = true;
            }
            for &i in &self.blocks[b].body {
                let ty = self.insts[i as usize].ty;
                if is_float_ty(self, ty) {
                    let bnd = match &self.insts[i as usize].op {
                        Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if bits <= 64 => {
                                let hi = if bits == 64 {
                                    u64::MAX as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                FBound { lo: 0.0, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if (1..=64).contains(&bits) => {
                                let (lo, hi) = if bits == 64 {
                                    (i64::MIN as f32, i64::MAX as f32)
                                } else {
                                    (-(1i64 << (bits - 1)) as f32, ((1i64 << (bits - 1)) - 1) as f32)
                                };
                                FBound { lo, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Bin(Bin::Add, a, b) => {
                            add_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::Sub, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            let neg_b = FBound {
                                lo: -bb.hi,
                                hi: -bb.lo,
                                no_nan: bb.no_nan,
                                no_neg_zero: bb.is_nonzero(),
                            };
                            if self.float_bits_k(*a) == Some(0x8000_0000) {
                                neg_b
                            } else {
                                add_bound(ba, neg_b)
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            mul_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::SDiv, a, b) => {
                            let ba = get_bound(self, &bounds, *a).ftz_widen();
                            let bb = get_bound(self, &bounds, *b).ftz_widen();
                            if ba.is_finite() && bb.is_finite() && bb.is_nonzero() {
                                let corners = [
                                    f64::from(ba.lo) / f64::from(bb.lo),
                                    f64::from(ba.lo) / f64::from(bb.hi),
                                    f64::from(ba.hi) / f64::from(bb.lo),
                                    f64::from(ba.hi) / f64::from(bb.hi),
                                ];
                                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
                                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
                                if lo.is_finite() && hi.is_finite() {
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || hi <= -f32::MIN_POSITIVE
                                        || (!ba.can_be_neg() && bb.lo > 0.0);
                                    FBound { lo, hi, no_nan: true, no_neg_zero }.ftz_widen()
                                } else {
                                    FBound::UNKNOWN
                                }
                            } else {
                                FBound::UNKNOWN
                            }
                        }
                        Op::Select(cond, t, f) => {
                            if let Some((is_max, a, b)) = is_max_min_zero_fixup(self, *cond, *t, *f) {
                                let mut rb = get_bound(self, &bounds, *f);
                                let ba = get_bound(self, &bounds, a);
                                let bb = get_bound(self, &bounds, b);
                                rb.no_neg_zero = if is_max {
                                    rb.lo >= f32::MIN_POSITIVE
                                        || (ba.no_neg_zero && bb.no_neg_zero)
                                        || (ba.no_neg_zero && ba.lo >= 0.0)
                                        || (bb.no_neg_zero && bb.lo >= 0.0)
                                } else {
                                    rb.hi <= -f32::MIN_POSITIVE || (ba.no_neg_zero && bb.no_neg_zero)
                                };
                                rb
                            } else {
                                get_bound(self, &bounds, *t).join(get_bound(self, &bounds, *f))
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let op = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, op) {
                                ("dx.op.unary.f32", Some(7)) => {
                                    FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                }
                                ("dx.op.unary.f32", Some(6)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if !a.no_nan {
                                        FBound {
                                            lo: f32::NEG_INFINITY,
                                            hi: f32::INFINITY,
                                            no_nan: false,
                                            no_neg_zero: true,
                                        }
                                    } else if a.lo >= 0.0 {
                                        FBound { no_neg_zero: true, ..a }
                                    } else if a.hi <= 0.0 {
                                        FBound { lo: -a.hi, hi: -a.lo, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound {
                                            lo: 0.0,
                                            hi: (-a.lo).max(a.hi),
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    }
                                }
                                ("dx.op.unary.f32", Some(12 | 13)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: -1.0, hi: 1.0, no_nan: true, no_neg_zero: false }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(21)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.hi <= 126.0 {
                                        let (lo, hi) = (a.lo.exp2(), a.hi.exp2());
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound {
                                                lo: 0.0,
                                                hi: f32::INFINITY,
                                                no_nan: true,
                                                no_neg_zero: true,
                                            }
                                        }
                                    } else if a.no_nan {
                                        FBound {
                                            lo: 0.0,
                                            hi: f32::INFINITY,
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(22)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(23)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = (a.lo.log2(), a.hi.log2());
                                        FBound {
                                            lo,
                                            hi,
                                            no_nan: true,
                                            no_neg_zero: lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(24)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]).ftz_widen();
                                    if a.no_nan && a.lo >= 0.0 {
                                        FBound {
                                            lo: a.lo.sqrt(),
                                            hi: a.hi.sqrt(),
                                            no_nan: true,
                                            no_neg_zero: a.no_neg_zero,
                                        }
                                        .ftz_widen()
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(25)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = (1.0 / a.hi.sqrt(), 1.0 / a.lo.sqrt());
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound {
                                                lo: 0.0,
                                                hi: f32::INFINITY,
                                                no_nan: true,
                                                no_neg_zero: true,
                                            }
                                        }
                                    } else if a.no_nan && a.lo >= 0.0 && a.no_neg_zero {
                                        FBound {
                                            lo: 0.0,
                                            hi: f32::INFINITY,
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(code @ 26..=29)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.no_nan {
                                        let (lo, hi) = (a.lo.floor(), a.hi.ceil());
                                        let no_neg_zero = lo >= f32::MIN_POSITIVE
                                            || hi <= -f32::MIN_POSITIVE
                                            || (a.no_neg_zero && (code == 27 || a.lo >= 0.0));
                                        FBound { lo, hi, no_nan: true, no_neg_zero }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let lo = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.lo.max(b.lo),
                                        (true, false) => a.lo,
                                        (false, true) => b.lo,
                                        (false, false) => f32::NEG_INFINITY,
                                    };
                                    let hi = a.hi.max(b.hi);
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let hi = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.hi.min(b.hi),
                                        (true, false) => a.hi,
                                        (false, true) => b.hi,
                                        (false, false) => f32::INFINITY,
                                    };
                                    let lo = a.lo.min(b.lo);
                                    let no_neg_zero = hi <= -f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let c = get_bound(self, &bounds, args[3]);
                                    add_bound(mul_bound(a, b), c)
                                }
                                _ => FBound::UNKNOWN,
                            }
                        }
                        _ => FBound::UNKNOWN,
                    };
                    bounds[i as usize] = bnd;
                }
                computed[i as usize] = true;
            }
        }

        let mut has_use = vec![false; n_insts];
        let mut all_nan_zero_sink = vec![true; n_insts];
        let mut all_neg_zero_insensitive = vec![true; n_insts];
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        all_nan_zero_sink[s as usize] = false;
                        all_neg_zero_insensitive[s as usize] = false;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                let op = &self.insts[j as usize].op;
                let check_use = |target: u32| -> (bool, bool) {
                    match op {
                        Op::Cmp(p, _, _) if *p <= pred::TRUE => (false, true),
                        Op::Bin(Bin::Add, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let other = if *x == V::Inst(target) {
                                Some(*y)
                            } else if *y == V::Inst(target) {
                                Some(*x)
                            } else {
                                None
                            };
                            let nz = other.is_some_and(|o| {
                                o != V::Inst(target) && get_bound(self, &bounds, o).no_neg_zero
                            });
                            (false, nz)
                        }
                        Op::Bin(Bin::Sub, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let nz = if *x == V::Inst(target) && *y != V::Inst(target) {
                                get_bound(self, &bounds, *y).is_nonzero()
                            } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                get_bound(self, &bounds, *x).no_neg_zero
                            } else {
                                false
                            };
                            (false, nz)
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, code) {
                                ("dx.op.unary.f32", Some(7)) if args.len() == 2 => {
                                    let m = args[1] == V::Inst(target);
                                    (m, m)
                                }
                                ("dx.op.unary.f32", Some(6 | 12 | 21)) if args.len() == 2 => {
                                    (false, args[1] == V::Inst(target))
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let other = if args[1] == V::Inst(target) {
                                        Some(args[2])
                                    } else if args[2] == V::Inst(target) {
                                        Some(args[1])
                                    } else {
                                        None
                                    };
                                    let pos = other.is_some_and(|o| {
                                        self.float_k(o)
                                            .is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE)
                                    });
                                    (pos, pos)
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let nz = args[3] == V::Inst(target)
                                        && args[1] != V::Inst(target)
                                        && args[2] != V::Inst(target)
                                        && mul_bound(
                                            get_bound(self, &bounds, args[1]),
                                            get_bound(self, &bounds, args[2]),
                                        )
                                        .no_neg_zero;
                                    (false, nz)
                                }
                                _ => (false, false),
                            }
                        }
                        _ => (false, false),
                    }
                };
                for_each_operand(op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        let (nan_sink, nz_insens) = check_use(s);
                        if !nan_sink {
                            all_nan_zero_sink[s as usize] = false;
                        }
                        if !nz_insens {
                            all_neg_zero_insensitive[s as usize] = false;
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                has_use[s as usize] = true;
                all_nan_zero_sink[s as usize] = false;
                all_neg_zero_insensitive[s as usize] = false;
            }
        }

        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.float_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };

        let abs_f32_bits_src = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ai) = v else { return None };
            let Op::Bin(Bin::And, x, y) = m.insts[ai as usize].op else {
                return None;
            };
            let masked = if m.int_k(y) == Some((32, 0x7FFF_FFFF)) {
                x
            } else if m.int_k(x) == Some((32, 0x7FFF_FFFF)) {
                y
            } else {
                return None;
            };
            let V::Inst(bi) = masked else { return None };
            let Op::Cast(Cast::Bitcast, f) = m.insts[bi as usize].op else {
                return None;
            };
            is_float_ty(m, m.type_of(f)).then_some(f)
        };

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;
        let mut bool_yes: Option<V> = None;
        let mut bool_no: Option<V> = None;

        for &b in &tree.order {
            for pos in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                // Fold provably non-NaN unordered/ordered compares and bit-level
                // `(|bits(f)| > 0x7F80_0000)` NaN guards (eliminating the 9-10
                // instruction NaN-payload fixups emitted around hardware f32->f16
                // conversions whenever the source float is provably non-NaN).
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op {
                    let fold_bool: Option<bool> = match p {
                        pred::UNO | pred::ORD if is_float_ty(self, self.type_of(x)) => {
                            let bx = get_bound(self, &bounds, x);
                            let by = get_bound(self, &bounds, y);
                            (bx.no_nan && by.no_nan).then_some(p == pred::ORD)
                        }
                        pred::IUGT if self.int_k(y) == Some((32, 0x7F80_0000)) => {
                            abs_f32_bits_src(self, x)
                                .filter(|&f| get_bound(self, &bounds, f).no_nan)
                                .map(|_| false)
                        }
                        pred::IULT if self.int_k(x) == Some((32, 0x7F80_0000)) => {
                            abs_f32_bits_src(self, y)
                                .filter(|&f| get_bound(self, &bounds, f).no_nan)
                                .map(|_| false)
                        }
                        pred::IULE if self.int_k(y) == Some((32, 0x7F80_0000)) => {
                            abs_f32_bits_src(self, x)
                                .filter(|&f| get_bound(self, &bounds, f).no_nan)
                                .map(|_| true)
                        }
                        pred::IUGE if self.int_k(x) == Some((32, 0x7F80_0000)) => {
                            abs_f32_bits_src(self, y)
                                .filter(|&f| get_bound(self, &bounds, f).no_nan)
                                .map(|_| true)
                        }
                        _ => None,
                    };
                    if let Some(val) = fold_bool {
                        let c = if val {
                            *bool_yes.get_or_insert_with(|| self.bool(true))
                        } else {
                            *bool_no.get_or_insert_with(|| self.bool(false))
                        };
                        repl[i as usize] = Some(c);
                        changed = true;
                    }
                    continue;
                }
                let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                    continue;
                };
                if !is_float_ty(self, self.insts[i as usize].ty)
                    || self.float_bits_k(t_v) != Some(0)
                {
                    continue;
                }
                let V::Inst(mi) = f_v else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };

                enum GuardKind {
                    Both(V, V),
                    SingleA,
                    SingleB,
                }
                let guard = if let Some(x) = oeq_zero_of(self, cond) {
                    if x == a {
                        Some(GuardKind::SingleA)
                    } else if x == b_op {
                        Some(GuardKind::SingleB)
                    } else {
                        None
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(x1), Some(x2)) = (oeq_zero_of(self, c1), oeq_zero_of(self, c2))
                {
                    if x1 == a && x2 == b_op {
                        Some(GuardKind::Both(c1, c2))
                    } else if x1 == b_op && x2 == a {
                        Some(GuardKind::Both(c2, c1))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let Some(guard) = guard else { continue };

                let ba = get_bound(self, &bounds, a);
                let bb = get_bound(self, &bounds, b_op);

                let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                let a_zero_neg_zero = !nz_ok
                    && ((ba.can_be_pos_zero() && bb.can_be_neg())
                        || (ba.can_be_neg_zero() && bb.can_be_pos()));
                let b_zero_neg_zero = !nz_ok
                    && ((bb.can_be_pos_zero() && ba.can_be_neg())
                        || (bb.can_be_neg_zero() && ba.can_be_pos()));

                let a_zero_danger = !ba.is_nonzero() && (!bb.is_finite() || a_zero_neg_zero);
                let b_zero_danger = !bb.is_nonzero() && (!ba.is_finite() || b_zero_neg_zero);
                let sink_safe = has_use[i as usize] && all_nan_zero_sink[i as usize];

                let fully_safe = sink_safe
                    || (!a_zero_danger && !b_zero_danger)
                    || matches!(guard, GuardKind::SingleA) && !a_zero_danger
                    || matches!(guard, GuardKind::SingleB) && !b_zero_danger;

                if fully_safe {
                    repl[i as usize] = Some(f_v);
                    changed = true;
                } else if let GuardKind::Both(cmp_a, cmp_b) = guard {
                    if !a_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                        changed = true;
                    } else if !b_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                        changed = true;
                    }
                }
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &self.blocks[b].body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&i| repl[i as usize].is_none());
            }
        }

        changed
    }

    #[cfg(test)]
    pub(crate) fn barrier_modes(&self) -> Vec<u64> {
        let mut modes = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && let Some(mode) = self.barrier_mode(*f, args)
                {
                    modes.push(mode);
                }
            }
        }
        modes
    }

    #[cfg(test)]
    pub(crate) fn block_barrier_modes(&self, block: usize) -> Vec<u64> {
        let mut modes = Vec::new();
        for &i in &self.blocks[block].body {
            if let Op::Call(f, args) = &self.insts[i as usize].op
                && let Some(mode) = self.barrier_mode(*f, args)
            {
                modes.push(mode);
            }
        }
        modes
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    /// The dominator tree `optimise` keeps across `merge` rounds (until `prune` makes a branch
    /// go one way) writes the module a tree made anew for every round writes.
    #[test]
    fn a_tree_kept_across_rounds_writes_what_a_fresh_tree_writes() {
        for seed in 0..60u64 {
            let mut kept = build_random_module(seed);
            kept.optimise(ALL);
            let mut fresh = build_random_module(seed);
            let mut effects = fresh.effects();
            let mut dead_clean = false;
            let mut masked_select_clean = false;
            let mut masked_select_scratch = ElideSelectScratch::default();
            let mut licm_loops = true;
            let mut licm_cheap = FxHashMap::<usize, usize>::default();
            for _ in 0..4 {
                let mut changed = fresh.hoist_handles();
                changed |= fresh.merge(ALL, &effects, &mut None);
                changed |= fresh.retype_float_phis();
                changed |= fresh.split_i64_pair_eq();
                let pruned = fresh.prune();
                if pruned {
                    licm_loops = true;
                }
                changed |= pruned;
                if changed {
                    dead_clean = false;
                    masked_select_clean = false;
                }
                let reached = if !dead_clean {
                    dead_clean = true;
                    Some(fresh.drop_dead_insts(&effects))
                } else {
                    None
                };
                if !masked_select_clean {
                    if fresh.elide_masked_selects_with_scratch(
                        &mut masked_select_scratch,
                        reached.as_deref(),
                    ) {
                        changed = true;
                        dead_clean = false;
                        masked_select_clean = false;
                    } else {
                        masked_select_clean = true;
                    }
                }
                let simplified = fresh.simplify_cfg(reached);
                if simplified {
                    dead_clean = false;
                    masked_select_clean = false;
                }
                changed |= simplified;
                if licm_loops {
                    match fresh.licm(&effects, &mut licm_cheap) {
                        Some(moved) => {
                            if moved {
                                changed = true;
                                masked_select_clean = false;
                            }
                        }
                        None => licm_loops = false,
                    }
                }
                if !changed {
                    break;
                }
            }
            if fresh.coalesce_raw_loads() {
                dead_clean = false;
                effects = fresh.effects();
                fresh.merge(ALL, &effects, &mut None);
            }
            if fresh.simplify_legacy_mul() {
                dead_clean = false;
                fresh.merge(ALL, &effects, &mut None);
            }
            if !dead_clean {
                fresh.drop_dead_insts(&effects);
            }
            fresh.drop_unused_functions();
            fresh.drop_unused_tables();
            kept.single_latches();
            fresh.single_latches();
            assert_eq!(kept.write(), fresh.write(), "seed {seed}");
        }
    }

    #[test]
    fn native_f16_pack_unpack_and_usage() {
        let mut m = Module::default();
        let i8t = m.int(8);
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let void = m.void();
        let ptr_i8 = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_load_ty = m.func_ty(r_ty, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, h_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let undef_h = m.undef(h_ty);
        let undef32 = m.undef(i32t);
        let c0 = m.i32(0);
        let c16 = m.i32(16);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let h_one = m.f16(0x3C00);
        let h_two = m.f16(0x4000);
        let k_i16 = m.int_const(i16t, 0x3C00);
        let loaded = m.call(b, f_load, vec![op_load, undef_h, c0, undef32, mask15, four]);
        let raw0 = m.extract(b, loaded, 0);
        let raw1 = m.extract(b, loaded, 1);

        // Pack two 16-bit half values into a 32-bit dword and unpack both halves back.
        let lo16 = m.cast(b, Cast::Trunc, raw0, i16t);
        let hi16 = m.cast(b, Cast::Trunc, raw1, i16t);
        let lo_h = m.cast(b, Cast::Bitcast, lo16, f16t);
        let hi_h = m.cast(b, Cast::Bitcast, hi16, f16t);
        let lo_h_add = m.bin(b, Bin::Add, lo_h, h_one); // + 1.0h
        let hi_h_add = m.bin(b, Bin::Add, hi_h, h_two); // + 2.0h
        let lo_bits = m.cast(b, Cast::Bitcast, lo_h_add, i16t);
        let hi_bits = m.cast(b, Cast::Bitcast, hi_h_add, i16t);
        let lo_z = m.cast(b, Cast::ZExt, lo_bits, i32t);
        let hi_z = m.cast(b, Cast::ZExt, hi_bits, i32t);
        let hi_sh = m.bin(b, Bin::Shl, hi_z, c16);
        let packed = m.bin(b, Bin::Or, lo_z, hi_sh);

        // Unpacking the low and high halves should collapse directly to lo_bits / hi_bits.
        let unpacked_lo = m.cast(b, Cast::Trunc, packed, i16t);
        let unpacked_hi_32 = m.bin(b, Bin::LShr, packed, c16);
        let unpacked_hi = m.cast(b, Cast::Trunc, unpacked_hi_32, i16t);

        let out_lo = m.cast(b, Cast::ZExt, unpacked_lo, i32t);
        let out_hi = m.cast(b, Cast::ZExt, unpacked_hi, i32t);
        // Also fold constant bitcast i16 <-> half.
        let k_half = m.cast(b, Cast::Bitcast, k_i16, f16t);
        let k_back = m.cast(b, Cast::Bitcast, k_half, i16t);
        let k_out = m.cast(b, Cast::ZExt, k_back, i32t);
        m.call(b, f_store, vec![op_store, undef_h, c0, undef32, out_lo, out_hi, k_out, c0, mask15, four]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        let u = m.usage();
        assert!(u.native_low_precision);

        // The intermediate Shl/Or/LShr pack-unpack round-trip must be completely eliminated.
        let ops: Vec<&Op> = m.blocks[b].body.iter().map(|&idx| &m.insts[idx as usize].op).collect();
        assert!(!ops.iter().any(|op| matches!(op, Op::Bin(Bin::Shl | Bin::Or | Bin::LShr, _, _))), "pack/unpack not eliminated: {ops:?}");
        // Constant i16 -> half -> i16 must fold to constant 0x3C00.
        let store_args = ops.iter().find_map(|op| match op {
            Op::Call(f, args) if f_store == V::Func(*f) => Some(args),
            _ => None,
        }).expect("store present");
        assert_eq!(m.int_k(store_args[6]), Some((32, 0x3C00)));
    }

    #[test]
    fn elide_masked_selects_and_strict_purity_guards() {
        use crate::emit::shader::Shader;

        // Build a shader with predicate `c` (and optional sub-condition `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(passes)`.
        let run_case = |passes: u32, case: u8| -> usize {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks must not elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.optimise(passes);
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives.
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Negative 2: Boolean `and(c, fcmp(s1, y))` is NOT a poison barrier in LLVM IR
                // (`and(false, poison) == poison`), so `s1 = select(c, ...)` must be preserved.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes -> keep `s1`.
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> keep `s1`.
                5 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> keep `s1`.
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)` -> keep `s1`.
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 hazard) -> keep `s1`.
                8 => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
                // Negative 9: Non-constant shift amount (shift >= width poison hazard) -> keep `s1`.
                9 => {
                    let s1 = s.m.select(b, c, xi, k1);
                    let sh = s.m.bin(b, Bin::Shl, yi, s1);
                    let sf = s.m.cast(b, Cast::Bitcast, sh, f32t);
                    s.m.select(b, c, sf, old2)
                }
                // Negative 10: Float-to-int cast `FpToSi` (out-of-range poison hazard) -> keep `s1`.
                10 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ci = s.m.cast(b, Cast::FpToSi, s1, i32t);
                    let cf = s.m.cast(b, Cast::Bitcast, ci, f32t);
                    s.m.select(b, c, cf, old2)
                }
                // Negative 11: Stronger inner predicate `c2 = c & p` under weaker
                // outer `select(c, inner, old2)`. When `c=true, p=false`, `out`
                // observes `inner`'s false arm `old1`, so `inner` must NOT be
                // replaced with `x`.
                _ => {
                    let inner = s.m.select(b, c2, x, old1);
                    s.m.select(b, c, inner, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(passes);
            s.m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        let p = FOLD | MASKED_SELECT | DEAD;
        assert_eq!(run_case(p, 0), 1, "3-step chain must drop 2 inner masked selects");
        assert_eq!(run_case(p, 1), 1, "conjunction sub-condition c2 = c & p must drop inner select");
        assert_eq!(run_case(p, 2), 2, "boolean and(c, cmp(s1)) is not a poison barrier and must preserve inner select");
        assert_eq!(run_case(p, 3), 2, "DerivCoarseX (quad cross-lane) must preserve inner select");
        assert_eq!(run_case(p, 4), 2, "Phi across blocks must preserve inner select");
        assert_eq!(run_case(p, 5), 2, "WaveReadLaneFirst must preserve inner select");
        assert_eq!(run_case(p, 6), 2, "rawBufferLoad address must preserve inner select");
        assert_eq!(run_case(p, 7), 2, "false-arm escape must preserve inner select");
        assert_eq!(run_case(p, 8), 2, "integer UDiv must preserve inner select");
        assert_eq!(run_case(p, 9), 2, "dynamic shift must preserve inner select");
        assert_eq!(run_case(p, 10), 2, "FpToSi must preserve inner select");
        assert_eq!(
            run_case(p, 11),
            2,
            "stronger inner select(c & p, x, old1) under weaker outer select(c, inner, old2) must be preserved"
        );
        assert_eq!(run_case(FOLD | DEAD, 0), 3, "optimise without MASKED_SELECT must leave masked selects untouched");
        assert_eq!(run_case(DEAD, 0), 3, "optimise without MASKED_SELECT/FOLD must leave masked selects untouched");
    }

    #[test]
    fn masked_select_gate_disables_pass_on_wave64_hosts() {
        use crate::emit::TEST_W32_BARRIER_OPT;
        use crate::emit::lower::TEST_HOST_WAVE;
        use crate::emit::shader::effective_module_passes;

        let prev_wave = TEST_HOST_WAVE.replace(Some(64));
        let prev_w32 = TEST_W32_BARRIER_OPT.replace(Some(true));
        let wave64_passes = effective_module_passes(MODULE);
        assert_eq!(
            wave64_passes & (MASKED_SELECT | BARRIERS),
            0,
            "Wave64 host must mask out MASKED_SELECT and BARRIERS"
        );
        assert_eq!(wave64_passes, MODULE & !(MASKED_SELECT | BARRIERS));

        TEST_HOST_WAVE.set(Some(32));
        TEST_W32_BARRIER_OPT.set(Some(true));
        let wave32_on = effective_module_passes(MODULE);
        assert_eq!(
            wave32_on & (MASKED_SELECT | BARRIERS),
            MASKED_SELECT | BARRIERS,
            "Wave32 host with w32_barrier_opt must keep both MASKED_SELECT and BARRIERS enabled"
        );
        TEST_W32_BARRIER_OPT.set(Some(false));
        let wave32_off = effective_module_passes(MODULE);
        assert_eq!(wave32_off & BARRIERS, 0, "w32_barrier_opt=false must mask out BARRIERS");
        assert_ne!(wave32_off & MASKED_SELECT, 0, "w32_barrier_opt=false must keep MASKED_SELECT");

        TEST_W32_BARRIER_OPT.set(prev_w32);
        TEST_HOST_WAVE.set(prev_wave);
    }

    #[test]
    fn elide_masked_selects_linear_work_on_long_chains() {
        use crate::emit::shader::Shader;

        // 1) Interleaved 2N select chain (`c0..c(N-1), c0..c(N-1)`), where each
        //    select consumes the previous select on its true arm and only the
        //    final result escapes. Without a per-block walk budget, each of the
        //    N predicates walks >= N nodes back to its earlier select -> O(N^2).
        let run_interleaved = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(b, pred::NE, xi, ki));
            }
            let mut first_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                first_half.push(cur);
            }
            let mut second_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                second_half.push(cur);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            // Snapshot original operands of all selects so we verify that once
            // budget is exhausted at some predicate `k`, `first_half[k]` and
            // every subsequent predicate keep their original operands intact.
            let select_args = |m: &Module, id: usize| -> (V, V, V) {
                match m.insts[id].op {
                    Op::Select(c, t, f) => (c, t, f),
                    _ => unreachable!(),
                }
            };
            let first_ids: Vec<usize> = first_half
                .iter()
                .map(|&v| match v {
                    V::Inst(id) => id as usize,
                    _ => unreachable!(),
                })
                .collect();
            let orig_first: Vec<(V, V, V)> = first_ids
                .iter()
                .map(|&id| select_args(&s.m, id))
                .collect();
            let tail_snapshot: Vec<(usize, (V, V, V))> = second_half[n - 8..]
                .iter()
                .map(|&v| {
                    let V::Inst(id) = v else { unreachable!() };
                    (id as usize, select_args(&s.m, id as usize))
                })
                .collect();

            let stats = s.m.elide_masked_selects_inner();
            // Every predicate past the exhausted point must keep its select
            // unreplaced (so the next select in `first_half` still references
            // its original `t` operand) and the tail selects must stay intact.
            let mut saw_unreplaced = false;
            for idx in 0..n - 1 {
                let next_id = first_ids[idx + 1];
                let expected_t = first_half[idx];
                let next_still_uses_cur = select_args(&s.m, next_id).1 == expected_t;
                if next_still_uses_cur {
                    saw_unreplaced = true;
                } else {
                    assert!(
                        !saw_unreplaced,
                        "predicate {idx} after budget exhaustion must not be rewritten"
                    );
                }
            }
            assert!(saw_unreplaced, "exhausted chain must leave a suffix of selects unreplaced");
            for idx in (n - 8)..n {
                assert_eq!(
                    select_args(&s.m, first_ids[idx]), orig_first[idx],
                    "budget-exhausted first-half select {idx} must keep original operands"
                );
            }
            for &(id, orig_args) in &tail_snapshot {
                assert_eq!(
                    select_args(&s.m, id), orig_args,
                    "budget-exhausted second-half select must keep original operands"
                );
            }
            s.m.optimise(DEAD);
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Full pipeline must remain bounded and emit bitcode with valid magic.
            s.m.optimise(ALL);
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_i128, rem_i128, _) = run_interleaved(128);
        let (st_i256, rem_i256, _) = run_interleaved(256);
        let (st_i512, rem_i512, bc_i512) = run_interleaved(512);
        assert_eq!(st_i128.budget_exhausted_blocks, 1, "N=128 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i256.budget_exhausted_blocks, 1, "N=256 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i512.budget_exhausted_blocks, 1, "N=512 interleaved chain must hit per-block walk budget");
        // Doubling N must scale walk_steps linearly (~2x), never quadratically (~4x).
        assert!(
            st_i256.walk_steps * 10 <= st_i128.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_i128.walk_steps,
            st_i256.walk_steps,
        );
        assert!(
            st_i512.walk_steps * 10 <= st_i256.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_i256.walk_steps,
            st_i512.walk_steps,
        );
        // When the walk budget is exhausted, remaining selects must stay intact.
        assert!(rem_i128 > 128 && rem_i256 > 256 && rem_i512 > 512);
        assert!(bc_i512.starts_with(b"BC\xC0\xDE"));

        // 2) Monotonically strengthening predicate chain (`c[i+1] = c[i] & p[i]`),
        //    where every select except the final sink is replaced in one round.
        //    Path-compressed resolution must take exactly 1 step per replacement
        //    (O(N), not O(N^2)) and collapse the entire chain to 1 sink select.
        let run_strengthening = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let init = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut cond = s.m.cmp(b, pred::NE, xi, k0);
            let mut cur = s.m.select(b, cond, init, fallback);
            for i in 1..n {
                let ki = s.m.i32(i as u32);
                let p = s.m.cmp(b, pred::NE, xi, ki);
                cond = s.m.bin(b, Bin::And, cond, p);
                cur = s.m.select(b, cond, cur, fallback);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            let stats = s.m.elide_masked_selects_inner();
            s.m.optimise(DEAD);
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Final surviving select must read `init` directly on its true arm.
            let sink = s
                .m
                .blocks
                .iter()
                .rev()
                .flat_map(|blk| blk.body.iter().rev())
                .find_map(|&id| match s.m.insts[id as usize].op {
                    Op::Select(_, t, _) => Some(t),
                    _ => None,
                })
                .expect("final sink select must remain");
            assert_eq!(sink, init, "flattened replacement chain must point directly to initial value");
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_s128, rem_s128, _) = run_strengthening(128);
        let (st_s256, rem_s256, _) = run_strengthening(256);
        let (st_s512, rem_s512, bc_s512) = run_strengthening(512);
        assert_eq!(rem_s128, 1);
        assert_eq!(rem_s256, 1);
        assert_eq!(rem_s512, 1);
        assert_eq!(st_s128.budget_exhausted_blocks, 0);
        assert_eq!(st_s256.budget_exhausted_blocks, 0);
        assert_eq!(st_s512.budget_exhausted_blocks, 0);
        // Each replacement entry is traversed at most once during path compression.
        assert_eq!(st_s128.resolve_steps, 127);
        assert_eq!(st_s256.resolve_steps, 255);
        assert_eq!(st_s512.resolve_steps, 511);
        assert!(
            st_s256.walk_steps * 10 <= st_s128.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_s128.walk_steps,
            st_s256.walk_steps,
        );
        assert!(
            st_s512.walk_steps * 10 <= st_s256.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_s256.walk_steps,
            st_s512.walk_steps,
        );
        assert!(bc_s512.starts_with(b"BC\xC0\xDE"));

        // 3) Multi-block chain with N entry-defined predicates and 1 select per
        //    block across N reachable blocks. With flat instruction-indexed
        //    per-block grouping (zero hashing), no hash-bucket collision path
        //    exists and no walks are even triggered.
        let run_multi_block = |n: usize| -> ElideSelectStats {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(entry, r, 0);
            let fallback = s.m.extract(entry, r, 1);
            let xf = s.m.extract(entry, r, 2);
            let xi = s.m.cast(entry, Cast::Bitcast, xf, i32t);
            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(entry, pred::NE, xi, ki));
            }
            let mut prev_blk = entry;
            for &c in &conds {
                let blk = s.m.new_block();
                s.m.terminate(prev_blk, Term::Br(blk));
                cur = s.m.select(blk, c, cur, fallback);
                prev_blk = blk;
            }
            let _ = s.op(
                prev_blk,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(prev_blk, Term::Ret);
            s.m.elide_masked_selects_inner()
        };
        let st_mb512 = run_multi_block(512);
        assert!(!st_mb512.changed);
        assert_eq!(st_mb512.walk_steps, 0);
        assert_eq!(st_mb512.resolve_steps, 0);
        assert_eq!(st_mb512.budget_exhausted_blocks, 0);
    }

    #[test]
    fn elide_masked_selects_unlocked_by_dce() {
        use crate::emit::shader::Shader;
        for passes in [ALL, MASKED_SELECT | DEAD] {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let xf = s.m.extract(b, r, 0);
            let yf = s.m.extract(b, r, 1);
            let zf = s.m.extract(b, r, 2);
            let x = s.m.cast(b, Cast::Bitcast, xf, i32t);
            let y = s.m.cast(b, Cast::Bitcast, yf, i32t);
            let z = s.m.cast(b, Cast::Bitcast, zf, i32t);
            let c = s.m.cmp(b, pred::NE, x, k0);
            // `dead = xor(s, z)` initially blocks eliding `s`; DCE drops `dead`
            // first so `elide_masked_selects` elides `s` in the same round.
            let sel = s.m.select(b, c, x, y);
            let _dead = s.m.bin(b, Bin::Xor, sel, z);
            let add = s.m.bin(b, Bin::Add, sel, z);
            let out_i = s.m.select(b, c, add, y);
            let out_f = s.m.cast(b, Cast::Bitcast, out_i, f32t);
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out_f, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            s.m.optimise(passes);
            let selects = s.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            assert_eq!(
                selects, 1,
                "DCE-unlocked inner select must be elided under passes={passes:#x}"
            );
        }

        // Two-round DCE cascade across independent predicates `c` and `d`:
        // round 1 elides `t = select(d, x, s)` (whose false arm still read `s`),
        // round 2 DCE drops dead `t`, unlocking `s = select(c, x, y)`.
        for passes in [ALL, MASKED_SELECT | DEAD] {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m3 = s.m.i8(3);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let xf = s.m.extract(b, r, 0);
            let yf = s.m.extract(b, r, 1);
            let zf = s.m.extract(b, r, 2);
            let x = s.m.cast(b, Cast::Bitcast, xf, i32t);
            let y = s.m.cast(b, Cast::Bitcast, yf, i32t);
            let z = s.m.cast(b, Cast::Bitcast, zf, i32t);
            let c = s.m.cmp(b, pred::NE, x, k0);
            let d = s.m.cmp(b, pred::NE, y, k0);
            let sel_s = s.m.select(b, c, x, y);
            let sel_t = s.m.select(b, d, x, sel_s);
            let add = s.m.bin(b, Bin::Add, sel_s, z);
            let xor = s.m.bin(b, Bin::Xor, sel_t, z);
            let out1_i = s.m.select(b, c, add, y);
            let out2_i = s.m.select(b, d, xor, y);
            let out1 = s.m.cast(b, Cast::Bitcast, out1_i, f32t);
            let out2 = s.m.cast(b, Cast::Bitcast, out2_i, f32t);
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out1, out2, fu, fu, m3, k4],
            );
            s.m.terminate(b, Term::Ret);

            s.m.optimise(passes);
            let selects = s.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            assert_eq!(
                selects, 2,
                "two-round DCE cascade must elide both inner selects under passes={passes:#x}"
            );
        }
    }

    mod test_alloc {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        struct CountingAlloc;

        thread_local! {
            static TRACKING: Cell<bool> = const { Cell::new(false) };
            static NET_BYTES: Cell<isize> = const { Cell::new(0) };
            static PEAK_NET_BYTES: Cell<isize> = const { Cell::new(0) };
            static GROSS_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
            static TOTAL_ALLOCS: Cell<usize> = const { Cell::new(0) };
        }

        #[global_allocator]
        static ALLOC: CountingAlloc = CountingAlloc;

        #[inline]
        fn record_alloc(size: usize) {
            let _ = TRACKING.try_with(|t| {
                if t.get() {
                    TOTAL_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                    GROSS_ALLOC_BYTES.with(|g| g.set(g.get().saturating_add(size)));
                    NET_BYTES.with(|net| {
                        let next = net.get().saturating_add(size as isize);
                        net.set(next);
                        PEAK_NET_BYTES.with(|peak| {
                            if next > peak.get() {
                                peak.set(next);
                            }
                        });
                    });
                }
            });
        }

        unsafe impl GlobalAlloc for CountingAlloc {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                let ptr = unsafe { System.alloc(layout) };
                if !ptr.is_null() {
                    record_alloc(layout.size());
                }
                ptr
            }

            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                let ptr = unsafe { System.alloc_zeroed(layout) };
                if !ptr.is_null() {
                    record_alloc(layout.size());
                }
                ptr
            }

            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                let out = unsafe { System.realloc(ptr, layout, new_size) };
                if !out.is_null() {
                    let _ = TRACKING.try_with(|t| {
                        if t.get() {
                            TOTAL_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                            let old_size = layout.size();
                            if out == ptr {
                                // In-place resize: no simultaneous old+new buffer overlap.
                                GROSS_ALLOC_BYTES.with(|g| {
                                    g.set(g.get().saturating_add(new_size.saturating_sub(old_size)))
                                });
                                NET_BYTES.with(|net| {
                                    let next = net
                                        .get()
                                        .saturating_add(new_size as isize - old_size as isize);
                                    net.set(next);
                                    PEAK_NET_BYTES.with(|peak| {
                                        if next > peak.get() {
                                            peak.set(next);
                                        }
                                    });
                                });
                            } else {
                                // Moved reallocation: old and new buffers overlapped live.
                                GROSS_ALLOC_BYTES
                                    .with(|g| g.set(g.get().saturating_add(new_size)));
                                NET_BYTES.with(|net| {
                                    let transient = net.get().saturating_add(new_size as isize);
                                    let next = net
                                        .get()
                                        .saturating_add(new_size as isize - old_size as isize);
                                    net.set(next);
                                    PEAK_NET_BYTES.with(|peak| {
                                        let hi = transient.max(next);
                                        if hi > peak.get() {
                                            peak.set(hi);
                                        }
                                    });
                                });
                            }
                        }
                    });
                }
                out
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                let _ = TRACKING.try_with(|t| {
                    if t.get() {
                        NET_BYTES.with(|net| {
                            net.set(net.get().saturating_sub(layout.size() as isize));
                        });
                    }
                });
                unsafe { System.dealloc(ptr, layout) };
            }
        }

        pub(super) struct AllocReport {
            pub peak_live_bytes: usize,
            pub gross_alloc_bytes: usize,
            pub total_allocs: usize,
        }

        pub(super) fn measure<R>(f: impl FnOnce() -> R) -> (R, AllocReport) {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    TRACKING.with(|t| t.set(false));
                }
            }
            NET_BYTES.with(|n| n.set(0));
            PEAK_NET_BYTES.with(|p| p.set(0));
            GROSS_ALLOC_BYTES.with(|g| g.set(0));
            TOTAL_ALLOCS.with(|c| c.set(0));
            TRACKING.with(|t| t.set(true));
            let _reset = Reset;
            let out = f();
            TRACKING.with(|t| t.set(false));
            let report = AllocReport {
                peak_live_bytes: PEAK_NET_BYTES.with(|p| p.get().max(0) as usize),
                gross_alloc_bytes: GROSS_ALLOC_BYTES.with(|g| g.get()),
                total_allocs: TOTAL_ALLOCS.with(|c| c.get()),
            };
            (out, report)
        }
    }

    #[test]
    fn elide_masked_selects_large_module_peak_allocation() {
        use crate::emit::shader::Shader;

        // Build a synthetic large module with `filler_blocks * insts_per_block`
        // non-select ALU instructions and one small 2-select candidate pattern.
        // True thread-local heap allocation measured through `GlobalAlloc` around
        // `Module::optimise(MASKED_SELECT)` (and incremental delta on `ALL`) must
        // stay bounded to the tiny candidate span rather than scaling with
        // `self.insts.len()`.
        let build_large = |filler_blocks: usize, insts_per_block: usize| -> Shader {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                s.entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let seed_f = s.m.extract(s.entry, r, 0);
            let mut acc = s.m.cast(s.entry, Cast::Bitcast, seed_f, i32t);
            let fallback = s.m.extract(s.entry, r, 1);
            let c = s.m.cmp(s.entry, pred::NE, acc, k0);

            let mut cur_blk = s.entry;
            for blk_idx in 0..filler_blocks {
                if blk_idx > 0 {
                    let next = s.m.new_block();
                    s.m.terminate(cur_blk, Term::Br(next));
                    cur_blk = next;
                }
                for _ in 0..insts_per_block {
                    acc = s.m.bin(cur_blk, Bin::Add, acc, k1);
                }
            }

            let cand = if filler_blocks > 1 {
                let b = s.m.new_block();
                s.m.terminate(cur_blk, Term::Br(b));
                b
            } else {
                cur_blk
            };
            let val_f = s.m.cast(cand, Cast::Bitcast, acc, f32t);
            let one_f = s.m.f32(1.0f32.to_bits());
            let inner = s.m.select(cand, c, val_f, fallback);
            let stepped = s.m.bin(cand, Bin::Add, inner, one_f);
            let outer = s.m.select(cand, c, stepped, fallback);
            let _ = s.op(
                cand,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, outer, fu, fu, fu, m1, k4],
            );
            s.m.terminate(cand, Term::Ret);
            s
        };

        // 1) Multi-block large module through `Module::optimise(MASKED_SELECT)`:
        //    4x larger module (16k vs 64k instructions) with one small candidate
        //    block must record identical, tiny peak & gross heap allocation.
        let mut s16 = build_large(8, 2_048);
        let mut s64 = build_large(8, 8_192);
        assert!(s16.m.insts.len() >= 16_384);
        assert!(s64.m.insts.len() >= 65_536);

        let ((), rep16) = test_alloc::measure(|| s16.m.optimise(MASKED_SELECT));
        let ((), rep64) = test_alloc::measure(|| s64.m.optimise(MASKED_SELECT));
        assert_eq!(
            rep16.peak_live_bytes, rep64.peak_live_bytes,
            "optimise(MASKED_SELECT) peak live heap must not scale with unrelated module size: 16k={} B vs 64k={} B",
            rep16.peak_live_bytes, rep64.peak_live_bytes,
        );
        assert_eq!(
            rep16.gross_alloc_bytes, rep64.gross_alloc_bytes,
            "optimise(MASKED_SELECT) gross allocs must not scale with unrelated module size: 16k={} B vs 64k={} B",
            rep16.gross_alloc_bytes, rep64.gross_alloc_bytes,
        );
        assert!(
            rep64.peak_live_bytes <= 4 * 1024 && rep64.gross_alloc_bytes <= 8 * 1024,
            "optimise(MASKED_SELECT) heap usage for 64k-inst module too large: peak={} B gross={} B",
            rep64.peak_live_bytes, rep64.gross_alloc_bytes,
        );
        s64.m.optimise(DEAD);
        let remaining_s64 = s64
            .m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&id| matches!(s64.m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(remaining_s64, 1, "inner masked select must be eliminated");

        // 2) Combined production `Module::optimise(ALL)` vs `ALL & !MASKED_SELECT`
        //    on identical 64k-inst modules: adding `MASKED_SELECT` (including
        //    retained scratch overlapping `merge` on later rounds) adds <= 8 KiB
        //    to peak live heap rather than O(N) megabytes. (`gross_alloc_bytes`
        //    naturally includes the extra DCE/fixpoint pass triggered because
        //    `MASKED_SELECT` succeeds and marks the inner select dead.)
        let mut s_all_off = build_large(8, 8_192);
        let mut s_all_on = build_large(8, 8_192);
        let ((), rep_all_off) = test_alloc::measure(|| s_all_off.m.optimise(ALL & !MASKED_SELECT));
        let ((), rep_all_on) = test_alloc::measure(|| s_all_on.m.optimise(ALL));
        let delta_peak = rep_all_on
            .peak_live_bytes
            .saturating_sub(rep_all_off.peak_live_bytes);
        assert!(
            delta_peak <= 8 * 1024,
            "combined ALL peak live heap overhead from MASKED_SELECT too large: peak {}->{} (+{} B)",
            rep_all_off.peak_live_bytes,
            rep_all_on.peak_live_bytes,
            delta_peak,
        );

        // 3) Single giant block (32k non-select instructions + small tail select
        //    cluster): span scoping `[first_sel..=last_sel]` keeps real peak &
        //    gross heap allocation O(1), and reusing the arena on round 2 makes
        //    zero heap allocations.
        let mut s_single = build_large(1, 32_768);
        assert!(s_single.m.insts.len() >= 32_768);
        let mut scratch = ElideSelectScratch::default();
        let (st_r1, rep_r1) = test_alloc::measure(|| {
            s_single
                .m
                .elide_masked_selects_with_scratch_stats(&mut scratch, None)
        });
        assert!(st_r1.changed);
        assert!(
            rep_r1.peak_live_bytes <= 4 * 1024 && rep_r1.gross_alloc_bytes <= 8 * 1024,
            "single-block 32k-inst heap usage too large: peak={} B gross={} B",
            rep_r1.peak_live_bytes, rep_r1.gross_alloc_bytes,
        );
        let (st_r2, rep_r2) = test_alloc::measure(|| {
            s_single
                .m
                .elide_masked_selects_with_scratch_stats(&mut scratch, None)
        });
        assert!(!st_r2.changed);
        assert_eq!(
            rep_r2.total_allocs, 0,
            "reused scratch arena must perform zero heap allocations on fixpoint round 2 (got {} allocs / peak={} B / gross={} B)",
            rep_r2.total_allocs, rep_r2.peak_live_bytes, rep_r2.gross_alloc_bytes,
        );
        assert_eq!(rep_r2.peak_live_bytes, 0);
        assert_eq!(rep_r2.gross_alloc_bytes, 0);

        // 4) Shallowest-first descendant cap regression: 63 lower-ID depth-2
        //    descendants of `c` must NOT crowd out a higher-ID direct depth-1
        //    child `c_direct = c & p_direct` that guards the sole use of `inner`.
        let mut s_cap = Shader::new(true);
        let i32t = s_cap.t.i32;
        let f32t = s_cap.t.f32;
        let b = s_cap.entry;
        let k0 = s_cap.m.i32(0);
        let k4 = s_cap.m.i32(4);
        let m1 = s_cap.m.i8(1);
        let m15 = s_cap.m.i8(15);
        let iu = s_cap.m.undef(i32t);
        let fu = s_cap.m.undef(f32t);
        let h_in = s_cap.root_srv_handle(0);
        let u = s_cap.root_uav_handle(0);
        let r = s_cap.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s_cap.t.res_ret,
            139,
            &[h_in, k0, iu, m15, k4],
        );
        let val = s_cap.m.extract(b, r, 0);
        let fallback = s_cap.m.extract(b, r, 1);
        let xf = s_cap.m.extract(b, r, 2);
        let xi = s_cap.m.cast(b, Cast::Bitcast, xf, i32t);
        let c = s_cap.m.cmp(b, pred::NE, xi, k0);
        // Intermediate `i1 and` not itself used as a select condition.
        let k999 = s_cap.m.i32(999);
        let p_mid = s_cap.m.cmp(b, pred::NE, xi, k999);
        let mid = s_cap.m.bin(b, Bin::And, c, p_mid);
        // Create 63 lower-ID depth-2 select predicates (`mid & p_i`) with decoy selects.
        let mut sink_acc = fallback;
        for i in 1..=63u32 {
            let ki = s_cap.m.i32(i);
            let pi = s_cap.m.cmp(b, pred::NE, xi, ki);
            let d2 = s_cap.m.bin(b, Bin::And, mid, pi);
            sink_acc = s_cap.m.select(b, d2, sink_acc, fallback);
        }
        // Now create a higher-ID direct depth-1 child `c_direct = c & p_direct`
        // that guards the sole consumer of `inner = select(c, val, fallback)`.
        let k1000 = s_cap.m.i32(1000);
        let p_dir = s_cap.m.cmp(b, pred::NE, xi, k1000);
        let c_direct = s_cap.m.bin(b, Bin::And, c, p_dir);
        let inner = s_cap.m.select(b, c, val, fallback);
        let outer = s_cap.m.select(b, c_direct, inner, sink_acc);
        let _ = s_cap.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s_cap.t.void,
            140,
            &[u, k0, iu, outer, fu, fu, fu, m1, k4],
        );
        s_cap.m.terminate(b, Term::Ret);
        let st_cap = s_cap.m.elide_masked_selects_inner();
        assert!(st_cap.changed, "depth-1 child must not be evicted by 63 depth-2 descendants");
        let V::Inst(outer_id) = outer else { unreachable!() };
        assert!(
            matches!(s_cap.m.insts[outer_id as usize].op, Op::Select(_, t, _) if t == val),
            "outer select must read `val` directly after inner select elision",
        );
    }


    #[test]
    fn split_i64_pair_eq_and_non_pair_guards() {
        let run = |passes: u32, case: u8| -> (usize, usize, bool) {
            let mut m = Module::default();
            let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let src = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let sh32 = m.k(i64t, 64, 32);
            let lo1 = m.call(b, src, vec![k0]);
            let hi1 = m.call(b, src, vec![k1]);
            let lo2 = m.call(b, src, vec![k2]);
            let hi2 = m.call(b, src, vec![k3]);

            let pack = |m: &mut Module, lo: V, hi: V, op: Bin, flip: bool| -> V {
                let zhi = m.cast(b, Cast::ZExt, hi, i64t);
                let shi = m.bin(b, Bin::Shl, zhi, sh32);
                let zlo = m.cast(b, Cast::ZExt, lo, i64t);
                if flip {
                    m.bin(b, op, shi, zlo)
                } else {
                    m.bin(b, op, zlo, shi)
                }
            };

            let cmp = match case {
                // Positive 0: waterfall `icmp eq i64 (or (zext lo1) (shl (zext hi1) 32)), (or ...)`
                0 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, true);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Positive 1: `icmp ne i64 (add ...)`, 64-bit constant
                1 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Add, false);
                    let k64 = m.k(i64t, 64, 0x1234_5678_9abc_def0u64);
                    m.cmp(b, pred::NE, p1, k64)
                }
                // Positive 2: `icmp eq i64 (zext lo1), (zext lo2)` (matching high=0 -> 1 i32 cmp)
                2 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, z1, z2)
                }
                // Positive 3: `icmp ne i64 (shl (zext hi1) 32), (shl (zext hi2) 32)` (matching low=0 -> 1 i32 cmp)
                3 => {
                    let z1 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let s1 = m.bin(b, Bin::Shl, z1, sh32);
                    let z2 = m.cast(b, Cast::ZExt, hi2, i64t);
                    let s2 = m.bin(b, Bin::Shl, z2, sh32);
                    m.cmp(b, pred::NE, s1, s2)
                }
                // Positive 4: half-constant packs `(shl (zext hi1) 32) | k_lo` vs `(zext lo2) + k_hi`
                4 => {
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh32);
                    let klo = m.k(i64t, 64, 0x0000_0000_0000_0042u64);
                    let p1 = m.bin(b, Bin::Or, shi, klo);
                    let zlo = m.cast(b, Cast::ZExt, lo2, i64t);
                    let khi = m.k(i64t, 64, 0xabcd_0000_0000_0000u64);
                    let p2 = m.bin(b, Bin::Add, zlo, khi);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Negative 5: relational `icmp ult i64` -> MUST keep i64
                5 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::IULT, p1, p2)
                }
                // Negative 6: true 64-bit `mul i64` -> MUST keep i64
                6 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let prod = m.bin(b, Bin::Mul, z1, z2);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, prod, p2)
                }
                // Negative 7: overlapping-bit `add (zext lo1), k_with_low_bits` can carry into bit 32 -> MUST keep i64
                7 => {
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let k_overlap = m.k(i64t, 64, 0x0000_0001_0000_0001u64);
                    let sum = m.bin(b, Bin::Add, zlo, k_overlap);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, sum, p2)
                }
                // Negative 8: sign-extended `sext i32 -> i64` (high 32 bits depend on sign bit) -> MUST keep i64
                8 => {
                    let s1 = m.cast(b, Cast::SExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, s1, z2)
                }
                // Negative 9: non-32 shift `(shl (zext hi1) 31)` -> MUST keep i64
                _ => {
                    let sh31 = m.k(i64t, 64, 31);
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh31);
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let p1 = m.bin(b, Bin::Or, zlo, shi);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, p1, p2)
                }
            };
            let out = m.select(b, cmp, k1, k0);
            m.call(b, sink, vec![out]);
            m.terminate(b, Term::Ret);
            m.optimise(passes);

            let i64_insts = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    let inst = &m.insts[id as usize];
                    m.int_bits(inst.ty) == Some(64)
                        || matches!(inst.op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(64))
                })
                .count();
            let i32_cmps = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(32))
                })
                .count();
            (i64_insts, i32_cmps, m.usage().int64)
        };

        assert_eq!(run(FOLD | DEAD, 0), (0, 2, false), "packed i64 eq must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 1), (0, 2, false), "packed i64 ne const must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 2), (0, 1, false), "zext-only i64 eq must collapse to 1 i32 cmp + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 3), (0, 1, false), "shl32-only i64 ne must collapse to 1 i32 cmp + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 4), (0, 2, false), "half-constant packed eq must split into 2 i32 cmps + 0 i64 ops");
        assert!(run(FOLD | DEAD, 5).0 > 0, "relational icmp ult i64 must stay i64");
        assert!(run(FOLD | DEAD, 6).0 > 0, "true i64 mul comparison must stay i64");
        assert!(run(FOLD | DEAD, 7).0 > 0, "carry-capable add must stay i64");
        assert!(run(FOLD | DEAD, 8).0 > 0, "sext i32 -> i64 must stay i64");
        assert!(run(FOLD | DEAD, 9).0 > 0, "non-32 shift must stay i64");
        assert!(run(DEAD, 0).0 > 0, "optimise without FOLD must leave i64 eq untouched");
    }


    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn written(m: &Module) -> usize {
        m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
    }

    /// `entry -> (then | other) -> join`, on a comparison of two buffer
    /// reads (`x`, `y`) made in `entry`.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    /// `b -> head (counted to 8, its own latch) -> exit`; the loop's header
    /// and its counter.
    fn counted(m: &mut Module, b: usize) -> (usize, V) {
        let i32t = m.int(32);
        let (zero, one, eight) = (m.i32(0), m.i32(1), m.i32(8));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, count)
    }

    /// [`HOIST`]: the `dx.op` functions and constants a heap handle is
    /// made with.
    struct Heap {
        cb: V,
        clamp: V,
        heap: V,
        ann: V,
        op_cb: V,
        op_umin: V,
        op_heap: V,
        op_ann: V,
        props: V,
        no: V,
        yes: V,
    }

    fn heap_fns(m: &mut Module) -> Heap {
        let (i32t, i1t) = (m.int(32), m.int(1));
        let f3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f3);
        let fh = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        m.ptr(fh);
        Heap {
            cb: m.function("dx.op.cbufferLoadLegacy.i32", f3, Some(Attr::ReadOnly), false),
            clamp: m.function("dx.op.binary.i32", f3, Some(Attr::ReadNone), false),
            heap: m.function("dx.op.createHandleFromHeap", fh, Some(Attr::ReadNone), false),
            ann: m.function("dx.op.annotateHandle", f3, Some(Attr::ReadNone), false),
            op_cb: m.i32(59),
            op_umin: m.i32(40),
            op_heap: m.i32(218),
            op_ann: m.i32(216),
            props: m.i32(1),
            no: m.bool(false),
            yes: m.bool(true),
        }
    }

    /// A uniform heap handle in `b` indexed by `cbuffer[row] + 4` clamped to
    /// 63, annotated and stored: the row read, the sum, the clamp, the
    /// handle and its annotation.
    fn heap_handle(m: &mut Module, h: &Heap, b: usize, row: V, writes: V) -> [V; 5] {
        let (slot, off, limit) = (m.i32(0), m.i32(4), m.i32(63));
        let r = m.call(b, h.cb, vec![h.op_cb, slot, row]);
        let sum = m.bin(b, Bin::Add, r, off);
        let idx = m.call(b, h.clamp, vec![h.op_umin, sum, limit]);
        let handle = m.call(b, h.heap, vec![h.op_heap, idx, h.no, h.no]);
        let ann = m.call(b, h.ann, vec![h.op_ann, handle, h.props]);
        m.call(b, writes, vec![ann, off]);
        [r, sum, idx, handle, ann]
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(x, b), (y, z)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, HOIST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        assert_eq!(k2.m.simplify(bc_id, &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    #[test]
    fn hoist_lifts_sibling_handles_to_their_dominator_and_keeps_the_rest() {
        let Diamond {
            k: Kit {
                mut m,
                b: entry,
                writes,
                ..
            },
            x,
            y,
            then,
            other,
        } = diamond();
        let h = heap_fns(&mut m);
        let (row0, row1, row2, off) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4));
        let slot = m.i32(0);

        // The same uniform handle in both branches: one, in `entry`.
        let [r1, sum1, idx1, h1, a1] = heap_handle(&mut m, &h, then, row0, writes);
        let [r2, sum2, idx2, h2, a2] = heap_handle(&mut m, &h, other, row0, writes);
        // Handles of different rows: one of each, so each stays.
        let [r_one, .., h_one, _] = heap_handle(&mut m, &h, then, row1, writes);
        let [r_two, .., h_two, _] = heap_handle(&mut m, &h, other, row2, writes);
        // A non-uniform handle of the same index stays.
        let h_nu = m.call(then, h.heap, vec![h.op_heap, idx1, h.no, h.yes]);
        m.call(then, writes, vec![h_nu, off]);
        // A constant buffer row at a dynamic index, and a division (it
        // can trap on a divisor the branch excluded), stay in both.
        let mut stays = Vec::new();
        for b in [then, other] {
            let dyn_row = m.call(b, h.cb, vec![h.op_cb, slot, x]);
            let h_dyn = m.call(b, h.heap, vec![h.op_heap, dyn_row, h.no, h.no]);
            m.call(b, writes, vec![h_dyn, off]);
            let q = m.bin(b, Bin::UDiv, x, y);
            let h_div = m.call(b, h.heap, vec![h.op_heap, q, h.no, h.no]);
            m.call(b, writes, vec![h_div, off]);
            stays.extend([(dyn_row, b), (h_dyn, b), (q, b), (h_div, b)]);
        }

        let before = written(&m);
        m.optimise(HOIST | REUSE | DEAD);
        let shared = stores(&m, then)[0][0];
        assert_eq!(shared, stores(&m, other)[0][0], "both branches store one handle");
        assert!(shared == a1 || shared == a2);
        for v in [r1, sum1, idx1, h1, a1, r2, sum2, idx2, h2, a2] {
            assert!(home(&m, v).is_none_or(|b| b == entry), "{v:?} must leave the branch");
        }
        assert_eq!(home(&m, shared), Some(entry));
        assert_eq!(home(&m, r_one), Some(then));
        assert_eq!(home(&m, h_one), Some(then));
        assert_eq!(home(&m, r_two), Some(other));
        assert_eq!(home(&m, h_two), Some(other));
        assert_eq!(home(&m, h_nu), Some(then));
        for (v, b) in stays {
            assert_eq!(home(&m, v), Some(b), "{v:?} must stay in its branch");
        }
        // The second copy of the row read, sum, clamp, handle, annotation.
        assert_eq!(written(&m), before - 5);
        m.write();
    }

    #[test]
    fn hoist_lifts_loop_invariant_handles_and_keeps_varying_ones() {
        let mut k = kit();
        let (head, count) = counted(&mut k.m, k.b);
        let h = heap_fns(&mut k.m);
        let (row, off) = (k.m.i32(4), k.m.i32(4));
        // Made from a constant buffer row alone: out of the loop.
        let chain = heap_handle(&mut k.m, &h, head, row, k.writes);
        // Indexed by the loop's counter: stays.
        let h_count = k.m.call(head, h.heap, vec![h.op_heap, count, h.no, h.no]);
        k.m.call(head, k.writes, vec![h_count, off]);
        // Indexed by a buffer read after a store in the loop: stays (the
        // read is not moved over the store, nor out of the loop).
        k.m.call(head, k.writes, vec![off, off]);
        let read = k.m.call(head, k.reads, vec![off, off]);
        let h_read = k.m.call(head, h.heap, vec![h.op_heap, read, h.no, h.no]);
        k.m.call(head, k.writes, vec![h_read, off]);
        // A shift by an amount not known to be below the width: stays.
        let shifted = k.m.bin(head, Bin::Shl, chain[1], count);
        let h_shift = k.m.call(head, h.heap, vec![h.op_heap, shifted, h.no, h.no]);
        k.m.call(head, k.writes, vec![h_shift, off]);

        k.m.optimise(HOIST);
        for v in chain {
            assert_eq!(home(&k.m, v), Some(k.b), "{v:?} must leave the loop");
        }
        for v in [h_count, read, h_read, shifted, h_shift] {
            assert_eq!(home(&k.m, v), Some(head), "{v:?} must stay in the loop");
        }
        k.m.write();
    }

    #[test]
    fn hoist_keeps_handles_whose_index_a_branch_makes() {
        let Diamond {
            k: Kit {
                mut m, reads, writes, ..
            },
            x,
            y,
            then,
            other,
        } = diamond();
        let h = heap_fns(&mut m);
        let (row, off) = (m.i32(3), m.i32(4));
        // One copy below one branch: no loop to leave, no copy to share.
        let single = heap_handle(&mut m, &h, then, row, writes);
        let mut stays = Vec::new();
        for b in [then, other] {
            // A buffer read after a store in each branch: alike, but two
            // values, each made below its branch.
            m.call(b, writes, vec![off, off]);
            let read = m.call(b, reads, vec![off, off]);
            let h_read = m.call(b, h.heap, vec![h.op_heap, read, h.no, h.no]);
            m.call(b, writes, vec![h_read, off]);
            // A select (a guarded register write) in each branch.
            let c = m.cmp(b, pred::IULT, x, y);
            let sel = m.select(b, c, x, y);
            let h_sel = m.call(b, h.heap, vec![h.op_heap, sel, h.no, h.no]);
            m.call(b, writes, vec![h_sel, off]);
            stays.extend([(read, b), (h_read, b), (sel, b), (h_sel, b)]);
        }

        m.optimise(HOIST | REUSE | DEAD);
        for v in single {
            assert_eq!(home(&m, v), Some(then), "{v:?} must stay in its branch");
        }
        for (v, b) in stays {
            assert_eq!(home(&m, v), Some(b), "{v:?} must stay in its branch");
        }
        m.write();
    }

    #[test]
    fn hoist_is_bit_128_and_127_runs_every_other_pass() {
        assert_eq!(HOIST, 128);
        assert_eq!((DEAD | FOLD | REUSE | FACTS | LOADS | FIRST | FIXED) & HOIST, 0);
        assert_eq!(MODULE & HOIST, HOIST);
        assert_eq!(ALL, 8191);
        assert_eq!(crate::emit::parse_shader_opt(None), ALL);
        assert_eq!(crate::emit::parse_shader_opt(Some("0x1f7f")), ALL & !HOIST);
        assert_eq!(crate::emit::parse_shader_opt(Some("0x80")), HOIST);

        // The module `Shader::finish` optimises, by `LARP_SHADER_OPT`.
        let build = || {
            let mut k = kit();
            let (head, _) = counted(&mut k.m, k.b);
            let h = heap_fns(&mut k.m);
            let row = k.m.i32(4);
            let chain = heap_handle(&mut k.m, &h, head, row, k.writes);
            (k, head, chain)
        };
        let (mut k, head, chain) = build();
        k.m.optimise(crate::emit::parse_shader_opt(Some("127")) & MODULE);
        for v in chain {
            assert_eq!(home(&k.m, v), Some(head), "{v:?} must stay with 127");
        }
        let without = k.m.write();

        let (mut k, _, chain) = build();
        k.m.optimise(crate::emit::parse_shader_opt(None) & MODULE);
        for v in chain {
            assert_eq!(home(&k.m, v), Some(k.b), "{v:?} must leave the loop by default");
        }
        assert_ne!(k.m.write(), without);
    }


    #[test]
    fn half_conversion_only_needs_the_low_bits_of_its_input() {
        let mut m = Module::default();
        let word = m.int(32);
        let float = m.float();
        let void = m.void();
        let signature = m.func_ty(float, vec![word, word]);
        let convert = m.function("dx.op.legacyF16ToF32", signature, Some(Attr::ReadNone), false);
        let signature = m.func_ty(void, vec![float]);
        let keep_result = m.function("test.keepFloat", signature, None, false);
        let signature = m.func_ty(void, vec![word]);
        let keep_word = m.function("test.keepWord", signature, None, false);
        let block = m.new_block();
        let input = m.undef(word);
        let opcode = m.i32(131);
        let mut masks = Vec::new();
        for (bits, reversed, redundant, shared) in [
            (0xffff, false, true, false),
            (0x8000ffff, true, true, false),
            (0xfffe, false, false, false),
            (0xffff, false, true, true),
        ] {
            let mask = m.i32(bits);
            let (a, b) = if reversed { (mask, input) } else { (input, mask) };
            let masked = m.bin(block, Bin::And, a, b);
            let V::Inst(call) = m.call(block, convert, vec![opcode, masked]) else { unreachable!() };
            let mut changed = false;
            m.simplify(call, &mut changed);
            let Op::Call(_, args) = &m.insts[call as usize].op else { unreachable!() };
            assert_eq!(changed, redundant);
            assert_eq!(args[1], if redundant { input } else { masked });
            let V::Inst(i) = masked else { unreachable!() };
            m.call(block, keep_result, vec![V::Inst(call)]);
            if shared {
                m.call(block, keep_word, vec![masked]);
            }
            masks.push((i, !redundant || shared));
        }
        m.terminate(block, Term::Ret);
        let fx = m.effects();
        m.drop_dead_insts(&fx);
        for (i, kept) in masks {
            assert_eq!(m.blocks[block].body.contains(&i), kept);
        }
    }

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected an instruction, got {v:?}"),
        }
    }

    fn in_block(m: &Module, b: usize, v: V) -> bool {
        m.blocks[b].body.contains(&inst_id(v))
    }

    /// `entry: CondBr(n > 0, head, exit)`, `head` a one-block loop holding
    /// invariant values that may and may not leave it.
    struct GuardedLoop {
        k: Kit,
        head: usize,
        hoist: Vec<V>,
        stay: Vec<V>,
    }

    fn guarded_loop() -> GuardedLoop {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, k59) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(7), k.m.i32(59));
        let km1 = k.m.i32(u32::MAX);
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        // May be 0.
        let d = k.m.call(k.b, inp, vec![k1, k1]);
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let mul = k.m.bin(head, Bin::Mul, a, k3);
        let add = k.m.bin(head, Bin::Add, mul, k7);
        let div_by_3 = k.m.bin(head, Bin::UDiv, add, k3);
        let sdiv_by_3 = k.m.bin(head, Bin::SDiv, add, k3);
        let row = k.m.call(head, cb, vec![k59, k0, k1]);
        let div_by_d = k.m.bin(head, Bin::UDiv, a, d);
        let div_by_0 = k.m.bin(head, Bin::UDiv, a, k0);
        let rem_by_d = k.m.bin(head, Bin::URem, a, d);
        let rem_by_0 = k.m.bin(head, Bin::URem, a, k0);
        let sdiv_by_d = k.m.bin(head, Bin::SDiv, a, d);
        let sdiv_by_0 = k.m.bin(head, Bin::SDiv, a, k0);
        let sdiv_by_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let read = k.m.call(head, k.reads, vec![k0, k1]);
        let lane = k.m.call(head, wave, vec![a, k1]);
        let mut sum = acc;
        for v in [
            div_by_3, sdiv_by_3, row, div_by_d, div_by_0, rem_by_d, rem_by_0, sdiv_by_d,
            sdiv_by_0, sdiv_by_m1, read, lane,
        ] {
            sum = k.m.bin(head, Bin::Add, sum, v);
        }
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (sum, head)]);

        let out = k.m.phi(exit, i32t);
        k.m.set_phi(out, vec![(k0, k.b), (sum, head)]);
        // The loop's only write is after it.
        k.m.call(exit, k.writes, vec![k0, out]);
        k.m.terminate(exit, Term::Ret);
        GuardedLoop {
            k,
            head,
            hoist: vec![mul, add, div_by_3, sdiv_by_3, row],
            // `read`: a buffer read through no view known to be read-only.
            stay: vec![
                div_by_d, div_by_0, rem_by_d, rem_by_0, sdiv_by_d, sdiv_by_0, sdiv_by_m1, read,
                lane,
            ],
        }
    }

    #[test]
    fn licm_hoists_invariants_to_a_split_preheader_and_keeps_faulting_ops() {
        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let entry = k.b;
        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("the entry keeps its conditional branch");
        };
        assert_ne!(ph, head, "a conditional entry gets a preheader of its own");
        assert!(matches!(k.m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in hoist {
            assert!(in_block(&k.m, ph, v), "{v:?} leaves the loop");
            assert!(!in_block(&k.m, head, v));
        }
        for v in stay {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop");
        }
        for &p in &k.m.blocks[head].phis {
            let Op::Phi(inc) = &k.m.insts[p as usize].op else { unreachable!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        k.m.write();
    }

    #[test]
    fn licm_bit_off_leaves_loops_as_main_does() {
        assert_eq!(LICM, 256);
        assert_eq!(MODULE & LICM, LICM);
        assert_eq!(ALL & LICM, LICM);
        assert_eq!(crate::emit::parse_shader_opt(Some("127")) & LICM, 0);
        assert_eq!(crate::emit::parse_shader_opt(Some("256")), LICM);
        assert_eq!(crate::emit::parse_shader_opt(Some("383")), 383);
        assert_ne!(crate::emit::parse_shader_opt(None) & LICM, 0);

        // A/B `127` vs `383` on a hoistable loop: bit off adds no preheader and
        // leaves invariants inside the loop; bit on hoists them.
        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let blocks = k.m.blocks.len();
        k.m.optimise(127);
        assert_eq!(k.m.blocks.len(), blocks);
        for v in hoist.into_iter().chain(stay) {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop under 127");
        }
        let bytes_off = k.m.write();

        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let entry = k.b;
        k.m.optimise(383);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("the entry keeps its conditional branch");
        };
        assert_ne!(ph, head);
        for v in hoist {
            assert!(in_block(&k.m, ph, v), "{v:?} leaves the loop under 383");
            assert!(!in_block(&k.m, head, v));
        }
        for v in stay {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop under 383");
        }
        let bytes_on = k.m.write();
        assert_ne!(bytes_off, bytes_on);

        // Without a loop (including a 2-hop constant-table load) the bit changes nothing.
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1, k3) = (k.m.i32(0), k.m.i32(1), k.m.i32(3));
            let row_ty = k.m.array(2, i32t);
            let mat_ty = k.m.array(2, row_ty);
            let r0 = k.m.aggregate(row_ty, &[k0, k1]);
            let r1 = k.m.aggregate(row_ty, &[k1, k3]);
            let mat_init = k.m.aggregate(mat_ty, &[r0, r1]);
            let mat = k.m.constant_global("mat", mat_init);
            let x = k.m.call(k.b, k.reads, vec![k0, k1]);
            let row_p = k.m.element(k.b, mat, x);
            let elem_p = k.m.element(k.b, row_p, k1);
            let ld1 = k.m.load(k.b, elem_p);
            let c = k.m.cmp(k.b, pred::IULT, x, k3);
            let (t, f, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(c, t, f));
            let a = k.m.bin(t, Bin::Mul, x, k3);
            let b = k.m.bin(f, Bin::Add, x, k1);
            k.m.terminate(t, Term::Br(join));
            k.m.terminate(f, Term::Br(join));
            let p = k.m.phi(join, i32t);
            k.m.set_phi(p, vec![(a, t), (b, f)]);
            let y = k.m.call(join, k.reads, vec![k0, k1]);
            let ld2 = k.m.load(join, elem_p);
            let s0 = k.m.bin(join, Bin::Add, p, y);
            let s1 = k.m.bin(join, Bin::Add, s0, ld1);
            let s2 = k.m.bin(join, Bin::Add, s1, ld2);
            k.m.call(join, k.writes, vec![k0, s2]);
            k.m.terminate(join, Term::Ret);
            k.m
        };
        let (mut on, mut off) = (build(), build());
        on.optimise(383);
        off.optimise(127);
        assert_eq!(on.write(), off.write());
    }

    #[test]
    fn licm_speculates_only_bounded_constant_rows_and_tables_out_of_branches() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2, k3, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3), k.m.i32(4));
        let (k59, k4095, k4096) = (k.m.i32(59), k.m.i32(4095), k.m.i32(4096));
        let arr = k.m.array(4, i32t);
        let init = k.m.aggregate(arr, &[k0, k1, k2, k3]);
        let tbl = k.m.constant_global("tbl", init);
        let handle = k.m.call(k.b, k.reads, vec![k2, k0]);
        let cond = k.m.call(k.b, k.reads, vec![k1, k0]);
        let dynamic = k.m.call(k.b, k.reads, vec![k3, k0]);
        let p_in = k.m.element(k.b, tbl, k2);
        let p_out = k.m.element(k.b, tbl, k4);
        let p_dyn = k.m.element(k.b, tbl, dynamic);
        let (head, guarded, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let has = k.m.cmp(head, pred::NE, cond, k0);
        k.m.terminate(head, Term::CondBr(has, guarded, latch));
        let row_3 = k.m.call(guarded, cb, vec![k59, handle, k3]);
        let row_last = k.m.call(guarded, cb, vec![k59, handle, k4095]);
        let row_past = k.m.call(guarded, cb, vec![k59, handle, k4096]);
        let row_dyn = k.m.call(guarded, cb, vec![k59, handle, dynamic]);
        let row_idx = k.m.call(guarded, cb, vec![k59, handle, idx]);
        let ld_in = k.m.load(guarded, p_in);
        let ld_out = k.m.load(guarded, p_out);
        let ld_dyn = k.m.load(guarded, p_dyn);
        let mut sum = idx;
        for v in [row_3, row_last, row_past, row_dyn, row_idx, ld_in, ld_out, ld_dyn] {
            sum = k.m.bin(guarded, Bin::Add, sum, v);
        }
        k.m.call(guarded, k.writes, vec![idx, sum]);
        k.m.terminate(guarded, Term::Br(latch));
        let next = k.m.bin(latch, Bin::Add, idx, k1);
        let more = k.m.cmp(latch, pred::IULT, next, k4);
        k.m.terminate(latch, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        for v in [row_3, row_last, ld_in] {
            assert!(in_block(&k.m, k.b, v), "{v:?} leaves the branch and the loop");
        }
        for v in [row_past, row_dyn, row_idx, ld_out, ld_dyn] {
            assert!(in_block(&k.m, guarded, v), "{v:?} stays behind the branch");
        }
        k.m.write();
    }

    #[test]
    fn licm_stops_at_a_discard() {
        let mut k = kit();
        let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
        let dty = k.m.func_ty(void, vec![i32t, i1t]);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(dty);
        let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let arr = k.m.array(4, i32t);
        let init = k.m.undef(arr);
        let tbl = k.m.constant_global("tbl", init);
        let (k0, k1, k4, k59, k82) = (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59), k.m.i32(82));
        let dynamic = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bad = k.m.cmp(k.b, pred::IUGE, dynamic, k4);
        let p_dyn = k.m.element(k.b, tbl, dynamic);
        let (head, body, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iter = k.m.phi(head, i32t);
        let before = k.m.call(head, cb, vec![k59, k0, dynamic]);
        k.m.call(head, discard, vec![k82, bad]);
        let after = k.m.call(head, cb, vec![k59, k0, dynamic]);
        let ld_after = k.m.load(head, p_dyn);
        k.m.terminate(head, Term::Br(body));
        let in_body = k.m.call(body, cb, vec![k59, k0, dynamic]);
        let mut sum = iter;
        for v in [before, after, ld_after, in_body] {
            sum = k.m.bin(body, Bin::Add, sum, v);
        }
        k.m.call(body, k.writes, vec![iter, sum]);
        let next = k.m.bin(body, Bin::Add, iter, k1);
        let more = k.m.cmp(body, pred::IULT, next, k4);
        k.m.terminate(body, Term::CondBr(more, head, exit));
        k.m.set_phi(iter, vec![(k0, k.b), (next, body)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        // Every entry into the loop reads the row before the discard.
        assert!(in_block(&k.m, k.b, before));
        assert!(in_block(&k.m, head, after));
        assert!(in_block(&k.m, head, ld_after));
        assert!(in_block(&k.m, body, in_body));
        k.m.write();
    }

    #[test]
    fn licm_hoists_reads_only_of_read_only_views_out_of_loops_that_write_nothing() {
        #[derive(Clone, Copy)]
        enum View {
            Srv,
            Uav,
            SlotMemory,
        }
        #[derive(Clone, Copy)]
        enum SideEffect {
            None,
            StoreCall,
            Barrier,
            LdsStore,
            LdsAtomic,
        }
        let build = |view: View, side: SideEffect| {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let mk_ty = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let ann_ty = k.m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let bar_ty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bar_ty);
            let mk = k.m.function("dx.op.createHandleFromBinding", mk_ty, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let barrier = k.m.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k4, k80, k216, k217) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(80),
                k.m.i32(216),
                k.m.i32(217),
            );
            let no = k.m.bool(false);
            let bind = match view {
                View::SlotMemory => {
                    let slot = k.m.i32(u32::from(SLOT_MEMORY));
                    let space = k.m.i32(ROOT_CBV_SPACE);
                    k.m.aggregate(bind_ty, &[slot, slot, space, k0])
                }
                View::Srv | View::Uav => k.m.aggregate(bind_ty, &[k0, k0, k0, k0]),
            };
            // A raw buffer SRV, or the same as a UAV.
            let kind = k.m.i32(match view {
                View::Uav => 0x100b,
                View::Srv | View::SlotMemory => 11,
            });
            let props = k.m.aggregate(props_ty, &[kind, k0]);
            let h = k.m.call(k.b, mk, vec![k217, bind, k0, no]);
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let read = k.m.call(head, k.reads, vec![k1, ah]);
            let p = k.m.element(head, lds, k0);
            let shared = k.m.load(head, p);
            match side {
                SideEffect::None => {}
                SideEffect::StoreCall => {
                    k.m.call(head, k.writes, vec![k0, read]);
                }
                SideEffect::Barrier => {
                    k.m.call(head, barrier, vec![k80, k1]);
                }
                SideEffect::LdsStore => {
                    k.m.store(head, p, read);
                }
                SideEffect::LdsAtomic => {
                    k.m.atomic(head, super::super::Rmw::Add, p, k1);
                }
            }
            let next = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, head)]);
            let s = k.m.bin(exit, Bin::Add, read, shared);
            k.m.call(exit, k.writes, vec![k0, s]);
            k.m.terminate(exit, Term::Ret);
            let entry = k.b;
            k.m.optimise(LICM);
            (k.m, entry, head, read, shared)
        };
        let (m, entry, head, read, shared) = build(View::Srv, SideEffect::None);
        assert!(in_block(&m, entry, read));
        // Group-shared memory other threads write stays.
        assert!(in_block(&m, head, shared));
        m.write();
        for (view, side) in [
            (View::Uav, SideEffect::None),
            (View::SlotMemory, SideEffect::None),
            (View::Srv, SideEffect::StoreCall),
            (View::Srv, SideEffect::Barrier),
            (View::Srv, SideEffect::LdsStore),
            (View::Srv, SideEffect::LdsAtomic),
        ] {
            let (m, _, head, read, _) = build(view, side);
            assert!(in_block(&m, head, read));
            m.write();
        }
    }

    #[test]
    fn licm_hoists_through_nested_loops_and_their_split_preheaders() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k3, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4));
        let a = k.m.call(k.b, k.reads, vec![k0, k1]);
        let (outer, inner, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(outer));
        let i = k.m.phi(outer, i32t);
        // The inner loop is entered conditionally.
        let odd = k.m.bin(outer, Bin::And, i, k1);
        let enter = k.m.cmp(outer, pred::NE, odd, k0);
        k.m.terminate(outer, Term::CondBr(enter, inner, latch));
        let j = k.m.phi(inner, i32t);
        let inv = k.m.bin(inner, Bin::Mul, a, k3);
        let by_i = k.m.bin(inner, Bin::Mul, i, k3);
        let s0 = k.m.bin(inner, Bin::Add, j, inv);
        let s1 = k.m.bin(inner, Bin::Add, s0, by_i);
        k.m.call(inner, k.writes, vec![j, s1]);
        let next_j = k.m.bin(inner, Bin::Add, j, k1);
        let more_j = k.m.cmp(inner, pred::IULT, next_j, k4);
        k.m.terminate(inner, Term::CondBr(more_j, inner, latch));
        k.m.set_phi(j, vec![(k0, outer), (next_j, inner)]);
        let next_i = k.m.bin(latch, Bin::Add, i, k1);
        let more_i = k.m.cmp(latch, pred::IULT, next_i, k4);
        k.m.terminate(latch, Term::CondBr(more_i, outer, exit));
        k.m.set_phi(i, vec![(k0, k.b), (next_i, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[outer].term else {
            panic!("the outer header keeps its conditional branch");
        };
        assert_ne!(ph, inner);
        // Invariant in both loops: before the outer one.
        assert!(in_block(&k.m, k.b, inv));
        // Invariant in the inner loop only: in its preheader, inside the outer.
        assert!(in_block(&k.m, ph, by_i));
        k.m.write();
    }

    struct RawHarness {
        m: Module,
        b: usize,
        i32t: Ty,
        handle: V,
        raw_load_fn: V,
        bin_i32_fn: V,
        sink_fn: V,
        write_fn: V,
        undef_i32: V,
    }

    fn mk_raw_harness() -> RawHarness {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);

        let mk_h_ty = m.func_ty(handle_ty, vec![]);
        let mk_h_fn = m.function("mk_handle", mk_h_ty, Some(Attr::ReadNone), false);
        let handle = m.call(b, mk_h_fn, vec![]);

        let raw_load_ty = m.func_ty(res_ret_ty, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let raw_load_fn =
            m.function("dx.op.rawBufferLoad.f32", raw_load_ty, Some(Attr::ReadOnly), false);

        let bin_i32_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_i32_fn = m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);

        let sink_ty = m.func_ty(void, vec![f32t]);
        let sink_fn = m.function("sink", sink_ty, None, false);

        let write_ty = m.func_ty(void, vec![]);
        let write_fn = m.function("barrier_or_store", write_ty, None, false);

        let undef_i32 = m.undef(i32t);

        RawHarness {
            m,
            b,
            i32t,
            handle,
            raw_load_fn,
            bin_i32_fn,
            sink_fn,
            write_fn,
            undef_i32,
        }
    }

    impl RawHarness {
        fn raw_load(&mut self, addr: V) -> (V, V) {
            let op = self.m.i32(139);
            let mask = self.m.i8(1);
            let align = self.m.i32(4);
            let call = self.m.call(
                self.b,
                self.raw_load_fn,
                vec![op, self.handle, addr, self.undef_i32, mask, align],
            );
            let val = self.m.extract(self.b, call, 0);
            (call, val)
        }

        fn umin(&mut self, a: V, b: V) -> V {
            let op = self.m.i32(40);
            self.m.call(self.b, self.bin_i32_fn, vec![op, a, b])
        }

        fn sink(&mut self, v: V) {
            self.m.call(self.b, self.sink_fn, vec![v]);
        }

        fn unknown_i32(&mut self, name: &str) -> V {
            let ft = self.m.func_ty(self.i32t, vec![]);
            let f = self.m.function(name, ft, Some(Attr::ReadOnly), false);
            self.m.call(self.b, f, vec![])
        }

        fn count_raw_loads(&self) -> Vec<u8> {
            self.m.blocks[self.b]
                .body
                .iter()
                .filter_map(|&i| {
                    let Op::Call(f, ref args) = self.m.insts[i as usize].op else {
                        return None;
                    };
                    (self.m.funcs[f as usize].name == "dx.op.rawBufferLoad.f32")
                        .then(|| self.m.int_k(args[4]).unwrap().1 as u8)
                })
                .collect()
        }
    }

    #[test]
    fn coalesce_merges_out_of_order_bounded_loads_into_load4() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let clamp = h.m.i32(0x7FFF_FFC0);
        let mut vals = Vec::new();
        for off in [8u32, 0, 12, 4] {
            let k = h.m.i32(off);
            let addr = h.m.bin(h.b, Bin::Add, base, k);
            let clamped = h.umin(addr, clamp);
            let (_, v) = h.raw_load(clamped);
            vals.push(v);
        }
        for v in vals {
            h.sink(v);
        }

        assert_eq!(h.count_raw_loads(), vec![1, 1, 1, 1]);
        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![15]);
    }

    #[test]
    fn coalesce_skips_unbounded_dynamic_base_that_can_wrap() {
        let mut h = mk_raw_harness();
        let base = h.unknown_i32("base");
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn coalesce_skips_shifted_run_when_later_offset_can_overflow() {
        let mut h = mk_raw_harness();
        let shift = h.m.i32(0xFFFF_FFFE);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let off_v = h.m.i32(off);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn coalesce_merges_bounded_shifted_run() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let raw_shift = h.unknown_i32("shift");
        let m16 = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, m16);
        let shift = h.m.bin(h.b, Bin::And, raw_shift, m16);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let k = h.m.i32(off);
            let off_v = h.m.bin(h.b, Bin::Add, base, k);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![3]);
    }

    #[test]
    fn coalesce_does_not_cross_write_barrier() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let (_, v0) = h.raw_load(a0);
        h.m.call(h.b, h.write_fn, vec![]);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn umin_folds_when_upper_bound_proves_clamp_redundant() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let mask = h.m.i32(0xFFFF);
        let masked = h.m.bin(h.b, Bin::And, x, mask);
        let sh = h.m.i32(4);
        let shifted = h.m.bin(h.b, Bin::Shl, masked, sh);
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(shifted, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 0);
    }

    #[test]
    fn umin_preserved_when_value_can_exceed_bound() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(x, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 1);
    }

    fn mk_fm_module() -> (Module, usize, Ty, Ty) {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        (m, b, f32t, i32t)
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let mul = m.bin(b, Bin::Mul, a, bb);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, bb, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        m.select(b, z, zero, mul)
    }

    fn emit_unary_f32(m: &mut Module, b: usize, f32t: Ty, i32t: Ty, code: u32, x: V) -> V {
        let ft = m.func_ty(f32t, vec![i32t, f32t]);
        let fid = m.function("dx.op.unary.f32", ft, Some(Attr::ReadNone), false);
        let op = m.i32(code);
        m.call(b, fid, vec![op, x])
    }

    fn emit_sink(m: &mut Module, b: usize, f32t: Ty, v: V) {
        let void = m.void();
        let ft = m.func_ty(void, vec![f32t]);
        let fid = m.function("sink", ft, None, false);
        m.call(b, fid, vec![v]);
    }

    fn emit_unknown_f32(m: &mut Module, b: usize, f32t: Ty, name: &str) -> V {
        let ft = m.func_ty(f32t, vec![]);
        let fid = m.function(name, ft, Some(Attr::ReadOnly), false);
        m.call(b, fid, vec![])
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    #[test]
    fn finite_mul_drops_guard_for_nonneg_finite_operands() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let bb = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1);
        let res = emit_legacy_mul(&mut m, b, a, bb);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_observable() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let res = emit_legacy_mul(&mut m, b, a, neg2);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_when_neg_zero_unobservable_in_fadd() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg2);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_narrows_one_sided_guard_for_finite_times_unknown() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut m, b, a, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
        let or_count = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        assert_eq!(or_count, 0);
    }

    #[test]
    fn finite_mul_preserves_guard_for_unknown_times_unknown() {
        let (mut m, b, f32t, _i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_feeding_saturate_sink() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, prod);
        emit_sink(&mut m, b, f32t, sat);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_tracks_max_min_zero_fixup_bounds() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let emit_max_min = |m: &mut Module, is_max: bool, a: V, bb: V| -> V {
            let op = m.i32(if is_max { 35 } else { 36 });
            let r = m.call(b, bin_fn, vec![op, a, bb]);
            let ia = m.cast(b, Cast::Bitcast, a, i32t);
            let ib = m.cast(b, Cast::Bitcast, bb, i32t);
            let either = m.bin(b, Bin::Or, ia, ib);
            let mag = m.i32(0x7FFF_FFFF);
            let either = m.bin(b, Bin::And, either, mag);
            let iz = m.i32(0);
            let zeros = m.cmp(b, pred::EQ, either, iz);
            let sign = m.bin(b, if is_max { Bin::And } else { Bin::Or }, ia, ib);
            let signed = m.cast(b, Cast::Bitcast, sign, f32t);
            m.select(b, zeros, signed, r)
        };
        let zero = m.f32(0);
        let one = m.f32(1.0f32.to_bits());
        let clamped_lo = emit_max_min(&mut m, true, u0, zero);
        let clamped = emit_max_min(&mut m, false, clamped_lo, one);
        let two = m.f32(2.0f32.to_bits());
        let res = emit_legacy_mul(&mut m, b, clamped, two);
        emit_sink(&mut m, b, f32t, res);

        assert_eq!(count_selects(&m), 3);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_max_min_neg_const_can_return_neg_zero() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let x = emit_unknown_f32(&mut m, b, f32t, "x");
        let y = emit_unknown_f32(&mut m, b, f32t, "y");
        let u = emit_unknown_f32(&mut m, b, f32t, "u");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let neg1 = m.f32((-1.0f32).to_bits());
        let op = m.i32(35);
        let r = m.call(b, bin_fn, vec![op, u, neg1]);
        let ia = m.cast(b, Cast::Bitcast, u, i32t);
        let ib = m.cast(b, Cast::Bitcast, neg1, i32t);
        let either = m.bin(b, Bin::Or, ia, ib);
        let mag = m.i32(0x7FFF_FFFF);
        let either = m.bin(b, Bin::And, either, mag);
        let iz = m.i32(0);
        let zeros = m.cmp(b, pred::EQ, either, iz);
        let sign = m.bin(b, Bin::And, ia, ib);
        let signed = m.cast(b, Cast::Bitcast, sign, f32t);
        let max_neg1 = m.select(b, zeros, signed, r);

        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
        let sy = emit_unary_f32(&mut m, b, f32t, i32t, 7, y);
        let sin_y = emit_unary_f32(&mut m, b, f32t, i32t, 13, sy);
        let t = emit_legacy_mul(&mut m, b, sx, sin_y);
        let sum = m.bin(b, Bin::Add, t, max_neg1);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_rounding_can_create_neg_zero() {
        for code in [26u32, 28, 29] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let x = emit_unknown_f32(&mut m, b, f32t, "x");
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
            let neg2 = m.f32((-2.0f32).to_bits());
            let t = emit_legacy_mul(&mut m, b, sx, neg2);

            let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let fr = emit_unary_f32(&mut m, b, f32t, i32t, 22, su);
            let half = m.f32(0.5f32.to_bits());
            let centered = m.bin(b, Bin::Sub, fr, half);
            let rounded = emit_unary_f32(&mut m, b, f32t, i32t, code, centered);
            let sum = m.bin(b, Bin::Add, t, rounded);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_nonzero_bound_is_subnormal() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, sat, c140);
        let subnorm = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in);
        let prod = emit_legacy_mul(&mut m, b, subnorm, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_subnormal_exp_times_negative() {
        // `x in [-140, 0]` -> `a = exp2(x) in [7.2e-43, 1.0]`: `a.lo` is a
        // positive subnormal that an FTZ host flushes to `+0.0`. Multiplying by
        // `-1.5` produces `-0.0` under plain `fmul` vs `+0.0` under legacy_mul.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let scaled = m.bin(b, Bin::Mul, sat, c140); // [0, 140]
        let x = m.bin(b, Bin::Sub, scaled, c140); // [-140, 0]
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 21, x); // [exp2(-140), 1.0]
        let neg = m.f32((-1.5f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(
            count_selects(&m),
            1,
            "subnormal lower bound can FTZ to +0.0 so multiplying by negative must keep guard"
        );
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_negative_subnormal_product_in_fadd() {
        // Negative subnormal product in `[-3e-41, -3.6e-43]` flushes to `-0.0`
        // under FTZ, so `fadd` with it must NOT claim `no_neg_zero`.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let t = emit_legacy_mul(&mut m, b, sx, neg2);

        let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, su, c140); // [-140, -139]
        let pos_sub = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in); // positive subnormal
        let neg_half = m.f32((-0.5f32).to_bits());
        let neg_sub = m.bin(b, Bin::Mul, pos_sub, neg_half); // negative subnormal -> FTZ -0.0
        let sum = m.bin(b, Bin::Add, t, neg_sub);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_preserves_guard_for_zero_times_inf_and_nan() {
        for bits in [0x7F80_0000u32, 0xFF80_0000, 0x7FC0_0000] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let non_finite = m.f32(bits);
            let prod = emit_legacy_mul(&mut m, b, a, non_finite);
            let one = m.f32(1.0f32.to_bits());
            let sum = m.bin(b, Bin::Add, prod, one);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_consumed_by_sign_sensitive_ops() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let bits = m.cast(b, Cast::Bitcast, prod, i32t);
            let void = m.void();
            let st = m.func_ty(void, vec![i32t]);
            let sf = m.function("sink_i32", st, None, false);
            m.call(b, sf, vec![bits]);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let one = m.f32(1.0f32.to_bits());
            let inv = m.bin(b, Bin::SDiv, one, prod);
            emit_sink(&mut m, b, f32t, inv);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let rsq = emit_unary_f32(&mut m, b, f32t, i32t, 25, prod);
            emit_sink(&mut m, b, f32t, rsq);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_tracks_and_preserves_guards_across_phi_merges() {
        let build_diamond = |both_finite: bool| -> Module {
            let mut m = Module::default();
            let f32t = m.float();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let merge = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let c = m.call(entry, cond_fn, vec![]);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, entry, f32t, "u1");
            m.blocks[entry].term = Some(Term::CondBr(c, left, right));

            let vl = emit_unary_f32(&mut m, left, f32t, i32t, 7, u0);
            m.blocks[left].term = Some(Term::Br(merge));

            let vr = if both_finite {
                emit_unary_f32(&mut m, right, f32t, i32t, 7, u1)
            } else {
                u1
            };
            m.blocks[right].term = Some(Term::Br(merge));

            let phi = m.phi(merge, f32t);
            m.set_phi(phi, vec![(vl, left), (vr, right)]);
            let two = m.f32(2.0f32.to_bits());
            let prod = emit_legacy_mul(&mut m, merge, phi, two);
            let sat_u0 = emit_unary_f32(&mut m, merge, f32t, i32t, 7, u0);
            let prod2 = emit_legacy_mul(&mut m, merge, prod, sat_u0);
            emit_sink(&mut m, merge, f32t, prod2);
            m.blocks[merge].term = Some(Term::Ret);
            m
        };

        let mut m_safe = build_diamond(true);
        m_safe.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m_safe), 0);

        let mut m_unsafe = build_diamond(false);
        m_unsafe.optimise(DEAD | FOLD | FINITE_MUL);
        assert!(count_selects(&m_unsafe) >= 1);

        let mut ml = Module::default();
        let f32t = ml.float();
        let i32t = ml.int(32);
        let i1t = ml.int(1);
        let void = ml.void();
        let main_ty = ml.func_ty(void, vec![]);
        ml.function("main", main_ty, None, true);
        let entry = ml.new_block();
        let header = ml.new_block();
        let exit = ml.new_block();
        let u0 = emit_unknown_f32(&mut ml, entry, f32t, "u0");
        let init = emit_unary_f32(&mut ml, entry, f32t, i32t, 7, u0);
        ml.blocks[entry].term = Some(Term::Br(header));
        let loop_phi = ml.phi(header, f32t);
        let u1 = emit_unknown_f32(&mut ml, header, f32t, "u1");
        let next = ml.bin(header, Bin::Add, loop_phi, u1);
        ml.set_phi(loop_phi, vec![(init, entry), (next, header)]);
        let cond_ty = ml.func_ty(i1t, vec![]);
        let cond_fn = ml.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let c = ml.call(header, cond_fn, vec![]);
        ml.blocks[header].term = Some(Term::CondBr(c, header, exit));
        let sat_u0 = emit_unary_f32(&mut ml, exit, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut ml, exit, loop_phi, sat_u0);
        emit_sink(&mut ml, exit, f32t, prod);
        ml.blocks[exit].term = Some(Term::Ret);

        ml.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&ml), 1);
    }

    #[test]
    fn finite_mul_is_conservative_on_bitcast_and_unsupported_opcodes() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let it = m.func_ty(i32t, vec![]);
            let ifn = m.function("raw_u32", it, Some(Attr::ReadOnly), false);
            let raw = m.call(b, ifn, vec![]);
            let f = m.cast(b, Cast::Bitcast, raw, f32t);
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, f);
            let prod = emit_legacy_mul(&mut m, b, sat, f);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let ft = m.func_ty(f32t, vec![i32t, f32t]);
            let unk_fn = m.function("dx.op.unknown.f32", ft, Some(Attr::ReadNone), false);
            let op = m.i32(999);
            let unk = m.call(b, unk_fn, vec![op, sat]);
            let prod = emit_legacy_mul(&mut m, b, sat, unk);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn coalesce_merges_i32_loads_and_never_cross_merges_with_f32() {
        let mut m = Module::default();
        let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
        let ptr_i8 = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let r_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let r_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ld_i32_ty = m.func_ty(r_i32, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(ld_i32_ty);
        let ld_i32 = m.function("dx.op.rawBufferLoad.i32", ld_i32_ty, Some(Attr::ReadOnly), false);
        let ld_f32_ty = m.func_ty(r_f32, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(ld_f32_ty);
        let ld_f32 = m.function("dx.op.rawBufferLoad.f32", ld_f32_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (op139, m1, k4, undef_h, undef_i) = (m.i32(139), m.i8(1), m.i32(4), m.undef(h_ty), m.undef(i32t));
        // 4 contiguous scalar rawBufferLoad.i32 at offsets 0, 4, 8, 12 -> must merge into 1 mask=15 load.
        let mut acc = m.i32(0);
        for off in [0u32, 4, 8, 12] {
            let o = m.i32(off);
            let r = m.call(b, ld_i32, vec![op139, undef_h, o, undef_i, m1, k4]);
            let v = m.extract(b, r, 0);
            acc = m.bin(b, Bin::Add, acc, v);
        }
        // Adjacent rawBufferLoad.i32 (offset 32) and rawBufferLoad.f32 (offset 36) -> must NEVER merge.
        let (o32, o36) = (m.i32(32), m.i32(36));
        let ri = m.call(b, ld_i32, vec![op139, undef_h, o32, undef_i, m1, k4]);
        let vi = m.extract(b, ri, 0);
        let rf = m.call(b, ld_f32, vec![op139, undef_h, o36, undef_i, m1, k4]);
        let vf = m.extract(b, rf, 0);
        let vfi = m.cast(b, Cast::Bitcast, vf, i32t);
        acc = m.bin(b, Bin::Add, acc, vi);
        acc = m.bin(b, Bin::Add, acc, vfi);
        m.call(b, sink, vec![acc]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | COALESCE);
        let mut i32_masks = Vec::new();
        let mut f32_masks = Vec::new();
        for &id in &m.blocks[b].body {
            if let Op::Call(f, args) = &m.insts[id as usize].op {
                match m.funcs[*f as usize].name.as_str() {
                    "dx.op.rawBufferLoad.i32" => i32_masks.push(m.int_k(args[4]).unwrap().1 as u8),
                    "dx.op.rawBufferLoad.f32" => f32_masks.push(m.int_k(args[4]).unwrap().1 as u8),
                    _ => {}
                }
            }
        }
        assert_eq!(i32_masks, vec![15, 1], "4 contiguous i32 loads must coalesce; 32+36 mixed must not");
        assert_eq!(f32_masks, vec![1], "mixed f32 load at offset 36 must remain scalar");
    }

    #[test]
    fn trunc_and_mask_collapse_write_half_chains() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i16t = m.int(16);
        let f16t = m.half();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src_f = m.function("test.src.i32", src_ty, Some(Attr::ReadOnly), false);
        let h_ty = m.func_ty(f16t, vec![]);
        m.ptr(h_ty);
        let h_f = m.function("test.src.f16", h_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![f16t]);
        m.ptr(sink_ty);
        let sink_f = m.function("dx.op.storeOutput.f16", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let old = m.call(b, src_f, vec![]);
        let h = m.call(b, h_f, vec![]);
        // write_half low-half sequence: (old & 0xFFFF_0000) | (zext(bitcast(h to i16)) & 0xFFFF)
        let bits = m.cast(b, Cast::Bitcast, h, i16t);
        let z = m.cast(b, Cast::ZExt, bits, i32t);
        let low_m = m.i32(0xFFFF);
        let high_m = m.i32(0xFFFF_0000);
        let lo = m.bin(b, Bin::And, z, low_m);
        let kept = m.bin(b, Bin::And, old, high_m);
        let packed = m.bin(b, Bin::Or, kept, lo);
        // half_f16_src low-half read: bitcast(trunc(packed & 0xFFFF to i16) to half)
        let masked = m.bin(b, Bin::And, packed, low_m);
        let tr = m.cast(b, Cast::Trunc, masked, i16t);
        let out = m.cast(b, Cast::Bitcast, tr, f16t);
        m.call(b, sink_f, vec![out]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD);
        let binops = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(..)))
            .count();
        let casts = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(..)))
            .count();
        assert_eq!((binops, casts), (0, 0), "write_half -> half_f16_src must collapse to direct half SSA");
    }

    #[test]
    fn coalesce_merges_contiguous_raw_stores_and_respects_intervening_store() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ptr_i8 = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let st_ty = m.func_ty(void, vec![i32t, h_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(st_ty);
        let st_i32 = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let h_fn_ty = m.func_ty(h_ty, vec![i32t]);
        m.ptr(h_fn_ty);
        let h_fn = m.function("dx.op.createHandleFromHeap", h_fn_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let (op140, m1, k4, undef_i) = (m.i32(140), m.i8(1), m.i32(4), m.undef(i32t));
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let h0 = m.call(b, h_fn, vec![k0]);
        let h1 = m.call(b, h_fn, vec![k1]);

        // 4 contiguous scalar stores to h0 at offsets 0, 4, 8, 12 -> must merge into 1 mask=15 store.
        for (idx, off) in [0u32, 4, 8, 12].into_iter().enumerate() {
            let o = m.i32(off);
            let v = m.i32(10 + idx as u32);
            m.call(b, st_i32, vec![op140, h0, o, undef_i, v, undef_i, undef_i, undef_i, m1, k4]);
        }
        // Intervening store to h1 between h0+32 and h0+36 -> must NOT coalesce across h1.
        let (o32, o36, v_a, v_b, v_x) = (m.i32(32), m.i32(36), m.i32(100), m.i32(101), m.i32(999));
        m.call(b, st_i32, vec![op140, h0, o32, undef_i, v_a, undef_i, undef_i, undef_i, m1, k4]);
        m.call(b, st_i32, vec![op140, h1, o32, undef_i, v_x, undef_i, undef_i, undef_i, m1, k4]);
        m.call(b, st_i32, vec![op140, h0, o36, undef_i, v_b, undef_i, undef_i, undef_i, m1, k4]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | COALESCE);
        let masks: Vec<u8> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| {
                if let Op::Call(f, ref args) = m.insts[id as usize].op
                    && m.funcs[f as usize].name == "dx.op.rawBufferStore.i32"
                {
                    Some(m.int_k(args[8]).unwrap().1 as u8)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(masks, vec![15, 1, 1, 1], "4 contiguous stores merge; intervening alias store blocks merge");
    }

    #[test]
    fn fold_and_bound_for_ubfe_and_ibfe() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let tert_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        m.ptr(tert_ty);
        let tert = m.function("dx.op.tertiary.i32", tert_ty, Some(Attr::ReadNone), false);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("test.dyn.i32", src_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let dyn_v = m.call(b, src, vec![]);
        let (op_i, op_u) = (m.i32(51), m.i32(52));
        let (w0, w4, w8, w16, o4, o24, k15) = (m.i32(0), m.i32(4), m.i32(8), m.i32(16), m.i32(4), m.i32(24), m.i32(15));
        let neg_hi = m.i32(0x8000_0000);
        let sample = m.i32(0x0000_0080);
        // 1. width == 0 folds to 0 even on dynamic value.
        let r0 = m.call(b, tert, vec![op_u, w0, o4, dyn_v]);
        // 2. Ibfe(width=8, off=0, 0x80) == -128 (0xFFFF_FF80).
        let r1 = m.call(b, tert, vec![op_i, w8, w0, sample]);
        // 3. Ibfe(width=16, off=24, 0x8000_0000) (off+w > 32) == 0xFFFF_FF80.
        let r2 = m.call(b, tert, vec![op_i, w16, o24, neg_hi]);
        // 4. Ubfe(width=4, off=4, dyn) has upper bound 15 in both u32_upper_bound and max_u32_bound,
        //    is hoistable for HOIST, and `& 15` folds away.
        let u4 = m.call(b, tert, vec![op_u, w4, o4, dyn_v]);
        let r3 = m.bin(b, Bin::And, u4, k15);
        let V::Inst(u4_id) = u4 else { panic!("expected inst") };
        assert_eq!(m.max_u32_bound(u4, 4), 15);
        assert!(m.hoistable_index(u4_id));
        let V::Inst(sink_id) = m.call(b, sink, vec![r0, r1, r2, r3]) else {
            panic!("expected sink inst");
        };
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD);
        let Op::Call(_, args) = &m.insts[sink_id as usize].op else { panic!("expected sink call") };
        assert_eq!(m.int_k(args[0]), Some((32, 0)));
        assert_eq!(m.int_k(args[1]), Some((32, 0xFFFF_FF80)));
        assert_eq!(m.int_k(args[2]), Some((32, 0xFFFF_FF80)));
        assert_eq!(args[3], u4, "Ubfe(width=4) & 15 must fold away via u32_upper_bound");
    }

    #[test]
    fn finite_mul_folds_non_nan_checks_and_preserves_unknown_nan_checks() {
        let run_nan_pack = |known_non_nan: bool, use_uno: bool| -> usize {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let src = if known_non_nan {
                // Saturate(u) is guaranteed in [0, 1] and non-NaN.
                emit_unary_f32(&mut m, b, f32t, i32t, 7, u)
            } else {
                u
            };
            let hw_ty = m.func_ty(i32t, vec![i32t, f32t]);
            m.ptr(hw_ty);
            let hw_fn = m.function("dx.op.legacyF32ToF16", hw_ty, Some(Attr::ReadNone), false);
            let op130 = m.i32(130);
            let hw = m.call(b, hw_fn, vec![op130, src]);
            let bits = m.cast(b, Cast::Bitcast, src, i32t);
            let abs_mask = m.i32(0x7FFF_FFFF);
            let abs_bits = m.bin(b, Bin::And, bits, abs_mask);
            let is_nan = if use_uno {
                m.cmp(b, pred::UNO, src, src)
            } else {
                let inf = m.i32(0x7F80_0000);
                m.cmp(b, pred::IUGT, abs_bits, inf)
            };
            let quiet = m.i32(0x7E00);
            let nan_val = m.bin(b, Bin::Or, abs_bits, quiet);
            let packed = m.select(b, is_nan, nan_val, hw);
            let packed_f = m.cast(b, Cast::Bitcast, packed, f32t);
            emit_sink(&mut m, b, f32t, packed_f);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            count_selects(&m)
        };

        assert_eq!(run_nan_pack(true, true), 0, "provably non-NaN fcmp uno select must fold away");
        assert_eq!(run_nan_pack(true, false), 0, "provably non-NaN bit-level IUGT NaN select must fold away");
        assert_eq!(run_nan_pack(false, true), 1, "unknown float fcmp uno select must be preserved");
        assert_eq!(run_nan_pack(false, false), 1, "unknown float bit-level IUGT NaN select must be preserved");
    }
}

#[cfg(test)]
mod fold_tests {
    use super::*;
    use crate::emit::lower;

    /// `main` with one block, a read of an input (`bufferLoad` of the
    /// input's number) and a store.
    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    impl Kit {
        /// Input `n`.
        fn input(&mut self, n: u32) -> V {
            let n = self.m.i32(n);
            self.m.call(self.b, self.reads, vec![n, n])
        }

        fn store(&mut self, v: V) {
            let ty = self.m.type_of(v);
            let v = match self.m.int_bits(ty) {
                Some(32) => v,
                Some(_) => {
                    let i32t = self.m.int(32);
                    self.m.cast(self.b, Cast::ZExt, v, i32t)
                }
                None => panic!("an integer"),
            };
            let z = self.m.i32(0);
            self.m.call(self.b, self.writes, vec![z, v]);
        }

        /// `dx.op.<name>` of `opcode` and `args`.
        fn op(&mut self, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            let mut params = vec![i32t];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self
                .m
                .function(&format!("dx.op.{name}"), fty, Some(Attr::ReadNone), false);
            let mut call = vec![self.m.i32(opcode)];
            call.extend_from_slice(args);
            self.m.call(self.b, f, call)
        }
    }

    /// Runs `m` on `inputs`: the values it stores, in order.
    fn run(m: &Module, inputs: &[u32]) -> Vec<u64> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut stored = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(_) => m.int_k(v).expect("an integer constant").1,
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..1000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty).unwrap_or(0);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let shift = || {
                            assert!(y < u64::from(bits), "a shift by the width or more");
                            y
                        };
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x / y,
                            Bin::URem => x % y,
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::Shl => x << shift(),
                            Bin::LShr => x >> shift(),
                            Bin::AShr => (signed(bits, x) >> shift()) as u64,
                            Bin::SDiv => panic!("no signed division here"),
                        };
                        r & mask(bits)
                    }
                    Op::Cmp(p, x, y) => {
                        let w = m.int_bits(m.type_of(*x)).expect("integers");
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let (sx, sy) = (signed(w, x), signed(w, y));
                        u64::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::SGT => sx > sy,
                            pred::SGE => sx >= sy,
                            pred::SLT => sx < sy,
                            _ => sx <= sy,
                        })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from = m.int_bits(m.type_of(*x)).expect("integers");
                        let x = eval(&vals, *x);
                        match op {
                            Cast::SExt => signed(from, x) as u64 & mask(bits),
                            _ => x & mask(bits),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let x = |n: usize| a[n] as u32;
                        u64::from(match (m.funcs[*f as usize].name.as_str(), x(0)) {
                            ("dx.op.bufferLoad.i32", n) => inputs[n as usize],
                            ("dx.op.bufferStore.i32", _) => {
                                stored.push(a[1]);
                                0
                            }
                            ("dx.op.unaryBits.i32", 31) => x(1).count_ones(),
                            ("dx.op.unaryBits.i32", 32) if x(1) == 0 => u32::MAX,
                            ("dx.op.unaryBits.i32", 32) => x(1).trailing_zeros(),
                            ("dx.op.unary.i32", 30) => x(1).reverse_bits(),
                            ("dx.op.binary.i32", 37) => (x(1) as i32).max(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 38) => (x(1) as i32).min(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 39) => x(1).max(x(2)),
                            ("dx.op.binary.i32", 40) => x(1).min(x(2)),
                            (name, code) => panic!("a call the tests do not make: {name} {code}"),
                        })
                    }
                    op => panic!("an instruction the tests do not make: {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => return stored,
                Term::Br(t) => t,
                Term::CondBr(c, t, _) if eval(&vals, c) != 0 => t,
                Term::CondBr(_, _, f) => f,
            };
        }
        panic!("still running")
    }

    /// Inputs for four reads: the edges of 32-bit arithmetic against each
    /// other, and some others.
    fn inputs() -> Vec<[u32; 4]> {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            7,
            31,
            32,
            33,
            63,
            64,
            255,
            4096,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_fffe,
            0xffff_ffff,
        ];
        let mut all = Vec::new();
        for a in EDGES {
            for b in EDGES {
                all.push([a, b, a ^ b.rotate_left(7), b.wrapping_sub(a)]);
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..256 {
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng as u32
            };
            all.push([next(), next() >> (next() & 31), next(), next() & 63]);
        }
        all
    }

    /// Makes a program with `build` twice and cleans one up with
    /// `passes`: both store the same for every input. The clean one, with
    /// what `build` returned.
    fn same<T>(passes: u32, build: impl Fn(&mut Kit) -> T) -> (Module, T) {
        let mut plain = kit();
        build(&mut plain);
        plain.m.terminate(plain.b, Term::Ret);
        let mut k = kit();
        let made = build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(passes);
        for inputs in inputs() {
            assert_eq!(
                run(&plain.m, &inputs),
                run(&k.m, &inputs),
                "inputs {inputs:#x?}"
            );
        }
        k.m.write();
        (k.m, made)
    }

    /// The instructions of the blocks reached.
    fn ops(m: &Module) -> Vec<&Op> {
        let reached = m.reached();
        let blocks = m.blocks.iter().enumerate().filter(|(b, _)| reached[*b]);
        blocks
            .flat_map(|(_, blk)| blk.phis.iter().chain(&blk.body))
            .map(|&i| &m.insts[i as usize].op)
            .collect()
    }

    /// The values stored, in order (as the program's operands).
    fn stored(m: &Module) -> Vec<V> {
        ops(m)
            .into_iter()
            .filter_map(|op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => Some(args[1]),
                _ => None,
            })
            .collect()
    }

    fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
        ops(m).into_iter().filter(|op| f(op)).count()
    }

    fn calls(m: &Module, name: &str) -> usize {
        count(
            m,
            |op| matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name == name),
        )
    }

    #[test]
    fn constants_added_in_a_row_are_one_sum() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (big, five, seven, three, minus3) = (
                k.m.i32(17336),
                k.m.i32(5),
                k.m.i32(7),
                k.m.i32(3),
                k.m.i32(-3i32 as u32),
            );
            let a = k.m.bin(k.b, Bin::Add, x, big);
            let a = k.m.bin(k.b, Bin::Sub, a, big);
            k.store(a);
            let b = k.m.bin(k.b, Bin::Sub, x, five);
            let b = k.m.bin(k.b, Bin::Add, seven, b);
            k.store(b);
            let c = k.m.bin(k.b, Bin::Add, three, x);
            let c = k.m.bin(k.b, Bin::Add, c, minus3);
            k.store(c);
            // `k - x` is not `x + k`.
            let d = k.m.bin(k.b, Bin::Sub, five, x);
            let d = k.m.bin(k.b, Bin::Add, d, seven);
            k.store(d);
            x
        });
        let s = stored(&m);
        assert_eq!((s[0], s[2]), (x, x));
        let two = m.consts.iter().position(|c| c.1 == Const::Int(2));
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::Add, a, V::Const(k))
            if a == x && Some(k as usize) == two)
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::Add, ..)));
    }

    #[test]
    fn a_value_less_itself_is_zero() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let a = k.m.bin(k.b, Bin::Sub, x, x);
            let b = k.m.bin(k.b, Bin::Xor, x, x);
            k.store(a);
            k.store(b);
            let y = k.input(1);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let yes = k.m.bool(true);
            let nc = k.m.bin(k.b, Bin::Xor, c, yes);
            let both = k.m.bin(k.b, Bin::And, c, nc);
            let either = k.m.bin(k.b, Bin::Or, nc, c);
            k.store(both);
            k.store(either);
        });
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(..) | Op::Cmp(..))), 0);
    }

    #[test]
    fn unsigned_division_by_a_power_of_two_shifts() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            for (op, d) in [
                (Bin::UDiv, 8),
                (Bin::UDiv, 0x8000_0000),
                (Bin::UDiv, 6),
                (Bin::URem, 32),
                (Bin::URem, 1),
                (Bin::URem, 0x8000_0000),
                (Bin::URem, 12),
            ] {
                let d = k.m.i32(d);
                let r = k.m.bin(k.b, op, x, d);
                k.store(r);
            }
        });
        let div = |op: &&Op, n: Bin| matches!(op, Op::Bin(b, ..) if *b == n);
        let ops = ops(&m);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::UDiv)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::URem)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::LShr)).count(), 2);
    }

    #[test]
    fn shifts_there_and_back_that_drop_nothing() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let (k8, k12, k16, ff, ffff, wider) = (
                k.m.i32(8),
                k.m.i32(12),
                k.m.i32(16),
                k.m.i32(0xff),
                k.m.i32(0xffff),
                k.m.i32(0x1ffff),
            );
            // ((x << 16) >> 16) & 0xffff: x & 0xffff.
            let up = k.m.bin(k.b, Bin::Shl, x, k16);
            let back = k.m.bin(k.b, Bin::LShr, up, k16);
            let a = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(a);
            // A mask with a bit the shifts clear stays.
            let b = k.m.bin(k.b, Bin::And, wider, back);
            k.store(b);
            // ((x & 0xff) << 8) >> 12: (x & 0xff) >> 4.
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let up = k.m.bin(k.b, Bin::Shl, low, k8);
            let c = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(c);
            let up = k.m.bin(k.b, Bin::Shl, low, k12);
            let d = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(d);
            // x unbounded: (x << 8) >> 12 stays.
            let up = k.m.bin(k.b, Bin::Shl, x, k8);
            let e = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::And, ..)))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[4].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::Shl, ..)))
        );
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::Shl, ..))), 2);
    }

    #[test]
    fn masks_and_compares_of_bounded_values() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (k15, k16, k17, k28, ff, fff, one) = (
                k.m.i32(15),
                k.m.i32(16),
                k.m.i32(17),
                k.m.i32(28),
                k.m.i32(0xff),
                k.m.i32(0xfff),
                k.m.i32(1),
            );
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let a = k.m.bin(k.b, Bin::And, fff, low);
            k.store(a);
            let top = k.m.bin(k.b, Bin::LShr, x, k28);
            let b = k.m.bin(k.b, Bin::And, top, k15);
            k.store(b);
            let bit = k.m.cmp(k.b, pred::IULT, x, y);
            let wide = k.m.cast(k.b, Cast::ZExt, bit, i32t);
            let c = k.m.bin(k.b, Bin::And, wide, one);
            k.store(c);
            // A sum of two bounded values, a select of them, UMin.
            let sum = k.m.bin(k.b, Bin::Add, top, wide);
            for p in [
                pred::IULT,
                pred::IULE,
                pred::NE,
                pred::IUGE,
                pred::IUGT,
                pred::EQ,
                pred::SLT,
            ] {
                let c = k.m.cmp(k.b, p, sum, k17);
                k.store(c);
            }
            let sel = k.m.select(k.b, bit, top, low);
            let k256 = k.m.i32(256);
            let d = k.m.cmp(k.b, pred::IULT, sel, k256);
            k.store(d);
            let min = k.op("binary.i32", i32t, 40, &[y, k15]);
            let e = k.m.cmp(k.b, pred::IULT, min, k16);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(
            m.insts[s[0].inst()].op,
            Op::Bin(Bin::And, _, V::Const(_))
        ));
        assert!(matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::LShr, ..)));
        assert!(matches!(m.insts[s[2].inst()].op, Op::Cast(Cast::ZExt, _)));
        // Seven compares with 17: all but the signed one are constants.
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 2);
    }

    #[test]
    fn the_low_bits_of_a_sum_with_an_aligned_term() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (minus32, k31, k32, k5, k64) = (
                k.m.i32(-32i32 as u32),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(5),
                k.m.i32(64),
            );
            let aligned = k.m.bin(k.b, Bin::And, x, minus32);
            let lane = k.m.bin(k.b, Bin::And, y, k31);
            let sum = k.m.bin(k.b, Bin::Add, aligned, lane);
            let a = k.m.bin(k.b, Bin::URem, sum, k32);
            k.store(a);
            let up = k.m.bin(k.b, Bin::Shl, x, k5);
            let sum = k.m.bin(k.b, Bin::Add, y, up);
            let b = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(b);
            let times = k.m.bin(k.b, Bin::Mul, k64, x);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let c = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(c);
            // Aligned to 16 only: stays.
            let k16 = k.m.i32(16);
            let times = k.m.bin(k.b, Bin::Mul, x, k16);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let d = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(d);
            lane
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        for v in &s[..3] {
            let Op::Bin(Bin::And, a, _) = m.insts[v.inst()].op else {
                panic!("a mask")
            };
            assert!(matches!(m.insts[a.inst()].op, Op::Call(..)), "of the read");
        }
        assert!(
            matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, V::Inst(a), _)
            if matches!(m.insts[a as usize].op, Op::Bin(Bin::Add, ..)))
        );
    }

    #[test]
    fn compares_with_zero_of_counts_minima_and_selects() {
        let (m, (x, c)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, k4096, ones, five, two, one) = (
                k.m.i32(0),
                k.m.i32(4096),
                k.m.i32(u32::MAX),
                k.m.i32(5),
                k.m.i32(2),
                k.m.i32(1),
            );
            let min = k.op("binary.i32", i32t, 40, &[k4096, x]);
            let a = k.m.cmp(k.b, pred::NE, min, z);
            k.store(a);
            // UMin with zero is zero: not x's test.
            let min0 = k.op("binary.i32", i32t, 40, &[x, z]);
            let a0 = k.m.cmp(k.b, pred::EQ, z, min0);
            k.store(a0);
            let n = k.op("unaryBits.i32", i32t, 31, &[x]);
            let b = k.m.cmp(k.b, pred::EQ, n, z);
            k.store(b);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let sel = k.m.select(k.b, c, ones, z);
            for (p, kv) in [
                (pred::EQ, ones),
                (pred::NE, ones),
                (pred::EQ, z),
                (pred::NE, z),
                (pred::EQ, five),
                (pred::NE, five),
            ] {
                let t = k.m.cmp(k.b, p, sel, kv);
                k.store(t);
            }
            let sel = k.m.select(k.b, c, one, two);
            let t = k.m.cmp(k.b, pred::EQ, two, sel);
            k.store(t);
            (x, c)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Cmp(pred::NE, a, _) if a == x));
        assert!(matches!(m.insts[wide(s[2]).inst()].op, Op::Cmp(pred::EQ, a, _) if a == x));
        let not_c = |v: V| matches!(m.insts[v.inst()].op, Op::Bin(Bin::Xor, a, _) if a == c);
        assert_eq!(wide(s[3]), c);
        assert!(not_c(wide(s[4])));
        assert!(not_c(wide(s[5])));
        assert_eq!(wide(s[6]), c);
        assert_eq!(
            (m.int_k(s[7]), m.int_k(s[8])),
            (Some((32, 0)), Some((32, 1)))
        );
        assert!(not_c(wide(s[9])));
        assert_eq!(count(&m, |op| matches!(op, Op::Select(..))), 0);
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 0);
    }

    #[test]
    fn selects_of_bits_and_on_opposites() {
        let (m, (c, d)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (yes, no) = (k.m.bool(true), k.m.bool(false));
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let d = k.m.cmp(k.b, pred::SLT, x, y);
            let a = k.m.select(k.b, c, no, yes);
            k.store(a);
            let b = k.m.select(k.b, c, yes, d);
            k.store(b);
            let e = k.m.select(k.b, c, d, no);
            k.store(e);
            let not_c = k.m.bin(k.b, Bin::Xor, yes, c);
            let f = k.m.select(k.b, not_c, x, y);
            k.store(f);
            (c, d)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Bin(Bin::Xor, a, _) if a == c));
        assert!(
            matches!(m.insts[wide(s[1]).inst()].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c, d))
        );
        assert!(
            matches!(m.insts[wide(s[2]).inst()].op, Op::Bin(Bin::And, a, b) if (a, b) == (c, d))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Select(a, ..) if a == c));
    }

    #[test]
    fn integer_intrinsics_of_constants() {
        let (m, _) = same(ALL, |k| {
            let i32t = k.m.int(32);
            let (z, one, minus1, f0) = (k.m.i32(0), k.m.i32(1), k.m.i32(u32::MAX), k.m.i32(0xf0));
            for (name, code, args) in [
                ("unaryBits.i32", 31, vec![f0]),
                ("unaryBits.i32", 31, vec![minus1]),
                ("unaryBits.i32", 32, vec![z]),
                ("unaryBits.i32", 32, vec![f0]),
                ("unary.i32", 30, vec![one]),
                ("binary.i32", 37, vec![minus1, one]),
                ("binary.i32", 38, vec![minus1, one]),
                ("binary.i32", 39, vec![minus1, one]),
                ("binary.i32", 40, vec![minus1, one]),
            ] {
                let r = k.op(name, i32t, code, &args);
                k.store(r);
            }
        });
        let s: Vec<_> = stored(&m)
            .into_iter()
            .map(|v| m.int_k(v).expect("a constant").1)
            .collect();
        assert_eq!(
            s,
            [
                4,
                32,
                0xffff_ffff,
                4,
                0x8000_0000,
                1,
                0xffff_ffff,
                0xffff_ffff,
                1
            ]
        );
    }

    #[test]
    fn counts_of_masks_and_of_split_selects() {
        let (m, (x, sh)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, one, k31, k32, ones) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(u32::MAX),
            );
            // `v_mbcnt` of all lanes: the bits below `x`, all from 32 on.
            let sh = k.m.bin(k.b, Bin::And, x, k31);
            let bit = k.m.bin(k.b, Bin::Shl, one, sh);
            let below = k.m.bin(k.b, Bin::Sub, bit, one);
            let a = k.op("unaryBits.i32", i32t, 31, &[below]);
            k.store(a);
            let full = k.m.cmp(k.b, pred::IUGE, x, k32);
            let mask = k.m.select(k.b, full, ones, below);
            let b = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b);
            let low = k.m.cmp(k.b, pred::IULT, x, k32);
            let mask = k.m.select(k.b, low, below, ones);
            let b2 = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b2);
            // The count of the high half: what x passes 32 by.
            let less = k.m.bin(k.b, Bin::Sub, x, k32);
            let over = k.m.select(k.b, low, z, less);
            let c = k.m.bin(k.b, Bin::Add, b, over);
            k.store(c);
            let min = k.op("binary.i32", i32t, 40, &[x, k32]);
            let c2 = k.m.bin(k.b, Bin::Add, over, min);
            k.store(c2);
            // Counts of the two sides of a select.
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let s0 = k.m.select(k.b, c, z, y);
            let s1 = k.m.select(k.b, c, y, z);
            let (n0, n1) = (
                k.op("unaryBits.i32", i32t, 31, &[s0]),
                k.op("unaryBits.i32", i32t, 31, &[s1]),
            );
            let d = k.m.bin(k.b, Bin::Add, n0, n1);
            k.store(d);
            (x, sh)
        });
        let s = stored(&m);
        assert_eq!(s[0], sh);
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Select(_, k, v) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Select(_, v, k) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert_eq!((s[3], s[4]), (x, x));
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 1);
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_and_the_ballot() {
        for (lanes, known) in [(Some(32), 4), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_HOST_WAVE.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let four = k.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            let k32 = k.m.i32(32);
            let low = k.m.cmp(k.b, pred::IULT, lane, k32);
            k.store(low);
            let yes = k.m.bool(true);
            let ballot = k.op("waveActiveBallot", four, 116, &[yes]);
            for n in 0..4 {
                let w = k.m.extract(k.b, ballot, n);
                k.store(w);
            }
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            lower::TEST_HOST_WAVE.set(before);
            let s = stored(&k.m);
            let constants = s.iter().filter(|&&v| k.m.int_k(v).is_some()).count();
            assert_eq!(constants, known, "{lanes:?} lanes");
            k.m.write();
        }
    }

    /// `build`'s program cleaned up with every pass (not run: what it
    /// does is not defined for every input).
    fn cleaned(build: impl Fn(&mut Kit)) -> Module {
        let mut k = kit();
        build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(ALL);
        k.m.write();
        k.m
    }

    #[test]
    fn division_by_zero_is_left_as_it_is() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (z, eight) = (k.m.i32(0), k.m.i32(8));
            for op in [Bin::UDiv, Bin::URem] {
                for a in [x, eight] {
                    let r = k.m.bin(k.b, op, a, z);
                    k.store(r);
                }
            }
        });
        let div = |n: Bin| count(&m, |op| matches!(op, Op::Bin(b, ..) if *b == n));
        assert_eq!((div(Bin::UDiv), div(Bin::URem)), (2, 2));
        assert_eq!(div(Bin::LShr) + div(Bin::And), 0);
    }

    #[test]
    fn shifts_by_the_width_or_more_are_left_as_they_are() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (one, k32, k33, ffff) = (k.m.i32(1), k.m.i32(32), k.m.i32(33), k.m.i32(0xffff));
            // Of constants: not folded.
            let a = k.m.bin(k.b, Bin::Shl, one, k32);
            k.store(a);
            let b = k.m.bin(k.b, Bin::LShr, ffff, k33);
            k.store(b);
            // No bound from a shift by 32: the mask and the compare stay.
            let top = k.m.bin(k.b, Bin::LShr, x, k32);
            let c = k.m.bin(k.b, Bin::And, top, one);
            k.store(c);
            let d = k.m.cmp(k.b, pred::IULT, top, one);
            k.store(d);
            // Not a shift pair that drops nothing.
            let up = k.m.bin(k.b, Bin::Shl, x, k32);
            let back = k.m.bin(k.b, Bin::LShr, up, k32);
            let e = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(e);
        });
        let by_32_or_more = |n: Bin| {
            count(&m, |op| matches!(op, Op::Bin(b, _, s) if *b == n
                && m.int_k(*s).is_some_and(|(_, s)| s >= 32)))
        };
        assert_eq!((by_32_or_more(Bin::Shl), by_32_or_more(Bin::LShr)), (2, 3));
        assert!(stored(&m).iter().all(|&v| m.int_k(v).is_none()));
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::And, ..))), 2);
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 1);
    }

    #[test]
    fn masks_of_no_bits_and_of_every_bit() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (z, all, ff) = (k.m.i32(0), k.m.i32(u32::MAX), k.m.i32(0xff));
            let low = k.m.bin(k.b, Bin::And, x, ff);
            for v in [x, low] {
                for (op, mask) in [(Bin::And, z), (Bin::And, all), (Bin::Or, z), (Bin::Or, all)] {
                    let r = k.m.bin(k.b, op, v, mask);
                    k.store(r);
                    let r = k.m.bin(k.b, op, mask, v);
                    k.store(r);
                }
            }
            x
        });
        let s = stored(&m);
        for (n, &v) in s.iter().enumerate() {
            let k = match n % 8 {
                0 | 1 => Some(0),
                6 | 7 => Some(u64::from(u32::MAX)),
                _ => None,
            };
            assert_eq!(m.int_k(v).map(|k| k.1), k, "store {n}");
        }
        // Of every bit, and with no bits, the value itself.
        assert!(s[2..6].iter().all(|&v| v == x));
        assert!(s[10..14].iter().all(|&v| v == s[10]));
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_at_31() {
        // On a host of 32 lanes, compares of the lane with 32 are constants;
        // with 31, the lane's own top value, they are not.
        for (lanes, known) in [(Some(32), 3), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_HOST_WAVE.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            for (p, n) in [
                (pred::IULT, 32),
                (pred::IUGE, 32),
                (pred::EQ, 32),
                (pred::IULT, 31),
                (pred::IUGE, 31),
                (pred::EQ, 31),
                (pred::IULE, 31),
            ] {
                let n = k.m.i32(n);
                let c = k.m.cmp(k.b, p, lane, n);
                k.store(c);
            }
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            lower::TEST_HOST_WAVE.set(before);
            let s = stored(&k.m);
            let constants: Vec<_> = s.iter().map(|&v| k.m.int_k(v).map(|k| k.1)).collect();
            let expect: &[Option<u64>] = if known > 0 {
                &[Some(1), Some(0), Some(0), None, None, None, None]
            } else {
                &[None; 7]
            };
            assert_eq!(constants, expect, "{lanes:?} lanes");
            k.m.write();
        }
    }

    impl V {
        fn inst(self) -> usize {
            match self {
                V::Inst(i) => i as usize,
                _ => panic!("an instruction: {self:?}"),
            }
        }
    }
}

#[cfg(test)]
mod barrier_opt_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_barrier(s: &mut Shader, b: usize, mode: u32) {
        let m = s.m.i32(mode);
        let void = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m]);
    }

    #[test]
    fn adj_covered_barrier_dropped_and_stronger_kept() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let a = s.m.i32(3);
        let c = s.m.i32(5);
        emit_barrier(&mut s, b, 11); // group + UAV + TGSM
        let _sum = s.m.bin(b, Bin::Add, a, c);
        emit_barrier(&mut s, b, 9); // covered by 11 across pure ALU -> drop
        emit_barrier(&mut s, b, 15); // adds device bit 4 (not covered by 11) -> keep
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![11, 15]);
    }

    #[test]
    fn rar_lds_middle_barrier_dropped_and_intervening_store_kept() {
        // Positive: B(9) -> LDS load -> B(9) -> LDS load -> B(9) -> store -> Ret
        // Middle B(9) is RAR and dropped; trailing B(9) is followed by LDS store so kept.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let p0 = s.m.element(b, lds, zero);
        let p1 = s.m.element(b, lds, one);
        s.m.store(b, p0, one);
        emit_barrier(&mut s, b, 9);
        let x = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // RAR middle -> drop
        let y = s.m.load(b, p1);
        let sum = s.m.bin(b, Bin::Add, x, y);
        emit_barrier(&mut s, b, 9); // WAR before store -> keep
        s.m.store(b, p0, sum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9, 9]);

        // Negative: B(9) -> LDS load -> LDS store -> B(9) -> LDS load -> Ret
        // Store between reads makes second B(9) a live RAW sync -> both must stay.
        let mut neg = Shader::new(false);
        neg.lds_dwords = 4;
        let b = neg.entry;
        let lds = neg.lds();
        let zero = neg.m.i32(0);
        let one = neg.m.i32(1);
        let p0 = neg.m.element(b, lds, zero);
        let p1 = neg.m.element(b, lds, one);
        emit_barrier(&mut neg, b, 9);
        let x = neg.m.load(b, p0);
        neg.m.store(b, p1, x);
        emit_barrier(&mut neg, b, 9); // live RAW -> must keep
        let _y = neg.m.load(b, p1);
        neg.m.terminate(b, Term::Ret);
        neg.m.optimise(BARRIERS);
        assert_eq!(neg.m.barrier_modes(), vec![9, 9]);
    }

    #[test]
    fn dead_trailing_tgsm_barrier_dropped_while_uav_and_fence_only_kept() {
        // Positive: trailing B(9) before Ret with no subsequent UAV store or LDS read/write is dropped.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let p0 = s.m.element(b, lds, zero);
        s.m.store(b, p0, zero);
        emit_barrier(&mut s, b, 9); // live before load
        let v = s.m.load(b, p0);
        let uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, v, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, b, 9); // dead tail after store before Ret -> drop
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9]);

        // Negative 0: B(9) BEFORE a trailing rawBufferStore.i32 carries ThreadGroupSync bit 0
        // and must stay to avoid removing execution sync separating earlier loads from the store.
        let mut before_uav = Shader::new(false);
        before_uav.lds_dwords = 4;
        let b = before_uav.entry;
        let lds = before_uav.lds();
        let zero = before_uav.m.i32(0);
        let p0 = before_uav.m.element(b, lds, zero);
        before_uav.m.store(b, p0, zero);
        emit_barrier(&mut before_uav, b, 9);
        let v = before_uav.m.load(b, p0);
        emit_barrier(&mut before_uav, b, 9); // execution barrier before UAV store -> must keep
        let uav = before_uav.root_uav_handle(0);
        let undef = before_uav.m.undef(before_uav.t.i32);
        let mask = before_uav.m.i8(1);
        let align = before_uav.m.i32(4);
        let void = before_uav.t.void;
        before_uav.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, v, undef, undef, undef, mask, align]);
        before_uav.m.terminate(b, Term::Ret);
        before_uav.m.optimise(BARRIERS);
        assert_eq!(before_uav.m.barrier_modes(), vec![9, 9]);

        // Negative 1: trailing B(11) has UAV fence bit 2 -> must stay.
        let mut uav_b = Shader::new(false);
        let b = uav_b.entry;
        emit_barrier(&mut uav_b, b, 11);
        uav_b.m.terminate(b, Term::Ret);
        uav_b.m.optimise(BARRIERS);
        assert_eq!(uav_b.m.barrier_modes(), vec![11]);

        // Negative 2: trailing B(8) is fence-only (no group sync bit 0) -> must stay.
        let mut fence_only = Shader::new(false);
        let b = fence_only.entry;
        emit_barrier(&mut fence_only, b, 8);
        fence_only.m.terminate(b, Term::Ret);
        fence_only.m.optimise(BARRIERS);
        assert_eq!(fence_only.m.barrier_modes(), vec![8]);
    }

    #[test]
    fn mixed_barrier_modes_across_loop_backedge_preserve_fences() {
        // Multi-block loop with a back-edge (entry -> header -> latch -> header, header -> exit)
        // exercising mixed barrier mode bits:
        //   1 = group sync, 2 = UAV group fence, 4 = device/global fence, 8 = TGSM fence.
        // Under full ALL | BARRIERS:
        // - header's leading B(11) must not be absorbed by entry's B(15) across the loop header.
        // - header's middle B(11) between LDS loads has UAV bit 2, so it must not be dropped as RAR.
        // - header's intra-block TGSM-only B(9) bounded by B(11)..B(13) is the only barrier dropped there.
        // - latch's device fence-only B(4), B(11), and TailBeforeRet B(9) before the back-edge
        //   must all stay (back-edge != Term::Ret).
        // - exit's UAV B(11) and device B(13) before Term::Ret must stay while trailing B(9) drops.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let entry = s.entry;
        let header = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();

        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        let i32t = s.t.i32;

        let p0 = s.m.element(entry, lds, zero);
        let p1 = s.m.element(entry, lds, one);
        let uav = s.root_uav_handle(0);
        let limit = s.op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[zero]);
        s.m.store(entry, p0, zero);
        emit_barrier(&mut s, entry, 15);
        s.m.terminate(entry, Term::Br(header));

        let iter = s.m.phi(header, i32t);
        emit_barrier(&mut s, header, 11);
        let x = s.m.load(header, p0);
        emit_barrier(&mut s, header, 11);
        let y = s.m.load(header, p1);
        emit_barrier(&mut s, header, 9);
        let z = s.m.load(header, p0);
        emit_barrier(&mut s, header, 13);
        let cond = s.m.cmp(header, pred::IULT, iter, limit);
        s.m.terminate(header, Term::CondBr(cond, latch, exit));

        let xy = s.m.bin(latch, Bin::Add, x, y);
        let sum = s.m.bin(latch, Bin::Add, xy, z);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, sum, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, latch, 4);
        s.m.store(latch, p0, sum);
        emit_barrier(&mut s, latch, 11);
        let a = s.m.load(latch, p0);
        emit_barrier(&mut s, latch, 9);
        let b_val = s.m.load(latch, p1);
        let out2 = s.m.bin(latch, Bin::Add, a, b_val);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, undef, out2, undef, undef, undef, mask, align]);
        let next = s.m.bin(latch, Bin::Add, iter, one);
        s.m.terminate(latch, Term::Br(header));
        s.m.set_phi(iter, vec![(zero, entry), (next, latch)]);

        let out = s.m.bin(exit, Bin::Add, x, y);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, out, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, exit, 11);
        emit_barrier(&mut s, exit, 13);
        emit_barrier(&mut s, exit, 9);
        s.m.terminate(exit, Term::Ret);

        s.m.optimise(ALL | BARRIERS);
        assert_eq!(s.m.block_barrier_modes(entry), vec![15]);
        assert_eq!(s.m.block_barrier_modes(header), vec![11, 11, 13]);
        assert_eq!(s.m.block_barrier_modes(latch), vec![4, 11, 9]);
        assert_eq!(s.m.block_barrier_modes(exit), vec![11, 13]);

        // Direct back-edge dead-tail negative check: trailing B(9) before a back-edge CondBr
        // must stay (it synchronizes LDS writes for the next loop iteration), and post-loop
        // device fence B(13) before Term::Ret must stay.
        let mut tail_loop = Shader::new(false);
        tail_loop.lds_dwords = 4;
        let t_entry = tail_loop.entry;
        let t_loop = tail_loop.m.new_block();
        let t_exit = tail_loop.m.new_block();
        let t_lds = tail_loop.lds();
        let t_zero = tail_loop.m.i32(0);
        let t_one = tail_loop.m.i32(1);
        let t_undef = tail_loop.m.undef(tail_loop.t.i32);
        let t_mask = tail_loop.m.i8(1);
        let t_align = tail_loop.m.i32(4);
        let t_void = tail_loop.t.void;
        let t_i32 = tail_loop.t.i32;
        let t_p0 = tail_loop.m.element(t_entry, t_lds, t_zero);
        let t_uav = tail_loop.root_uav_handle(0);
        let t_limit = tail_loop.op(t_entry, "threadIdInGroup.i32", Attr::ReadNone, t_i32, 95, &[t_zero]);
        tail_loop.m.store(t_entry, t_p0, t_zero);
        tail_loop.m.terminate(t_entry, Term::Br(t_loop));

        let t_iter = tail_loop.m.phi(t_loop, t_i32);
        let t_v = tail_loop.m.load(t_loop, t_p0);
        let t_next = tail_loop.m.bin(t_loop, Bin::Add, t_iter, t_one);
        let t_sum = tail_loop.m.bin(t_loop, Bin::Add, t_v, t_next);
        tail_loop.m.store(t_loop, t_p0, t_sum);
        emit_barrier(&mut tail_loop, t_loop, 9);
        let t_cond = tail_loop.m.cmp(t_loop, pred::IULT, t_next, t_limit);
        tail_loop.m.terminate(t_loop, Term::CondBr(t_cond, t_loop, t_exit));
        tail_loop.m.set_phi(t_iter, vec![(t_zero, t_entry), (t_next, t_loop)]);

        let t_final = tail_loop.m.load(t_exit, t_p0);
        tail_loop.op(t_exit, "rawBufferStore.i32", Attr::NoUnwind, t_void, 140, &[t_uav, t_zero, t_undef, t_final, t_undef, t_undef, t_undef, t_mask, t_align]);
        emit_barrier(&mut tail_loop, t_exit, 13);
        tail_loop.m.terminate(t_exit, Term::Ret);

        tail_loop.m.optimise(ALL | BARRIERS);
        assert_eq!(tail_loop.m.block_barrier_modes(t_loop), vec![9]);
        assert_eq!(tail_loop.m.block_barrier_modes(t_exit), vec![13]);
    }
}
