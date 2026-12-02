//! Explicit-state breadth-first model checker (port of checker.ts).
use crate::ast::{E, K, N};
use crate::eval::*;
use crate::intern::*;
use crate::model::*;
use crate::value::*;
use std::cmp::Ordering;
use std::cell::Cell;
use std::rc::Rc;

#[derive(Clone)]
pub struct TraceStep {
    pub state: StateRef,
    pub action: Option<usize>,
    pub id: i64,
}
#[derive(Clone, Copy)]
pub struct Outdegree {
    pub min: u32,
    pub avg: u32,
    pub p95: u32,
    pub max: u32,
}
pub struct CheckResult {
    pub status: &'static str,
    pub name: Option<String>,
    pub message: Option<String>,
    pub trace: Option<Vec<TraceStep>>,
    /// liveness: index (0-based) of the state the lasso returns to; -1 = stuttering
    pub loop_to: Option<i64>,
    pub loop_action: Option<usize>,
    pub live_branches: usize,
    /// liveness: the counterexample is the trace followed by stuttering, and was found during the search
    /// when its last state was expanded (a safety-shaped temporal property; liveness.rs, `Onfly`). TLC
    /// reports it without a stuttering line and exits with status 12.
    pub finite: bool,
    /// deadlock: the temporal counterexample that the deadlocked state completes as well; TLC prints both
    pub also: Option<Box<CheckResult>>,
    /// TLC-style list of nested expression positions for evaluation errors
    pub call_stack: Option<String>,
    /// TLC message code for `message`, when it is not a generic error
    pub code: Option<u32>,
    pub generated: u64,
    pub distinct: u64,
    pub queue: u64,
    pub depth: u32,
    pub init_generated: u64,
    pub init_distinct: u64,
    pub print_summary: bool,
    pub outdegree: Option<Outdegree>,
}

/// Progress notifications (the CLI prints TLC's progress messages from these).
pub trait Events {
    fn init_done(&mut self, _init_generated: u64, _init_distinct: u64) {}
    fn progress(&mut self, _depth: u32, _generated: u64, _distinct: u64, _queue: u64) {}
    /// phase: "branches" | "start" | "end"
    fn liveness(&mut self, _phase: &str, _branches: usize, _depth: u32, _generated: u64, _distinct: u64) {}
    /// A remark about the run itself (the parallel search going back to one worker).
    fn note(&mut self, _text: &str) {}
}
pub struct NoEvents;
impl Events for NoEvents {}

/// When temporal properties are checked (TLC's `-lncheck`; see "Periodic liveness checking" in liveness.rs).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LnCheck {
    /// TLC's default: on the partial state graph during the search, the first time when `first`
    /// states have been expanded, and on the complete graph at the end.
    Periodic { first: usize },
    /// `-lncheck final` (and `seqfinal`): only on the complete graph.
    Final,
    /// `-lncheck off`: never. TLC then reports success whatever the temporal properties say.
    Off,
}
/// The number of expanded states at which the first periodic liveness check runs.
pub const LNCHECK_FIRST: usize = 1 << 16;
impl Default for LnCheck {
    fn default() -> LnCheck {
        LnCheck::Periodic { first: LNCHECK_FIRST }
    }
}

pub struct CheckOptions {
    pub check_deadlock: bool,
    pub record_graph: bool,
    pub lncheck: LnCheck,
    /// parallel breadth-first search (`-workers N`, N > 1); None = one worker
    pub par: Option<ParConfig>,
    /// Where the states are kept; None = in memory. With a store the search runs on one worker, on
    /// values and without the step cache (see `Checker::ext`).
    pub store: Option<Box<dyn crate::store::StateStore>>,
}

/// How to run the search on several threads. Every worker thread builds its own copy of the model
/// (`factory`), because the evaluator, the syntax tree and all values are single-threaded.
#[derive(Clone)]
pub struct ParConfig {
    pub workers: usize,
    pub factory: std::sync::Arc<dyn Fn() -> R<Model> + Send + Sync>,
    /// a level is searched in parallel when it has at least this many states
    pub min_frontier: usize,
    /// ... and, unless `eager`, the search has been running for a moment (starting the workers costs
    /// about as much as checking a small model)
    pub eager: bool,
    /// states per unit of work handed to a worker; 0 = chosen per level
    pub chunk: usize,
}

/// Open-addressing hash set of 64-bit fingerprints mapping to state ids.
///
/// One thread writes it while others may read it (the parallel search merges a level while the workers
/// still look fingerprints up): a slot's id is stored before its key, which is stored with release
/// ordering and read with acquire ordering, so a reader that finds a key finds its id. Growing needs
/// `&mut`, so no reader is left; `put_shared` refuses to insert when it would have to grow.
///
/// A large set is cut in `SEGMENTS` segments of consecutive slots, by the top bits of the fingerprint
/// (`segment`, the same whatever the size of the set), and a fingerprint is looked for in its segment
/// only (probing wraps around inside it): threads that insert fingerprints of disjoint sets of segments
/// do not meet (`put_owned`, the parallel search's merge).
pub struct FpSet {
    keys: Box<[AtomicU64]>, // 0 = empty
    /// The id of each fingerprint's state. An id of 0 is what an untouched slot holds and is never
    /// written, so a search that needs no ids (`Checker::lean` gives 0 for every state) leaves the
    /// pages of this array untouched: they take no memory.
    ids: Box<[AtomicU32]>,
    size: AtomicUsize,
    mask: usize,
    /// slots per segment - 1, and per segment (a set of one segment: `mask` and 0)
    seg_mask: usize,
    seg_len: usize,
}
/// The segments of a set of at least `SEGMENTED` slots (a smaller one has one segment: a segment of
/// 1024 slots or more, at most half full, is far from full however its share of the fingerprints
/// falls).
pub const SEGMENTS: usize = 64;
const SEGMENTED: usize = SEGMENTS << 10;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering as AtOrd};
// (zeroed memory from the allocator, as `vec![0; n]` gets it: the pages are touched only when used)
pub(crate) fn zeroed_u64(n: usize) -> Box<[AtomicU64]> {
    let b = vec![0u64; n].into_boxed_slice();
    // SAFETY: AtomicU64 has the same size and bit validity as u64, and the same alignment (asserted below)
    unsafe { Box::from_raw(Box::into_raw(b) as *mut [AtomicU64]) }
}
fn zeroed_u32(n: usize) -> Box<[AtomicU32]> {
    let b = vec![0u32; n].into_boxed_slice();
    // SAFETY: AtomicU32 has the same size and bit validity as u32, and the same alignment (asserted below)
    unsafe { Box::from_raw(Box::into_raw(b) as *mut [AtomicU32]) }
}
// (an atomic can be more aligned than its integer, as AtomicU64 is on 32-bit x86; not on any target here)
const _: () = assert!(std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>());
const _: () = assert!(std::mem::align_of::<AtomicU32>() == std::mem::align_of::<u32>());
impl FpSet {
    pub fn new() -> FpSet {
        FpSet::with_capacity(1 << 16)
    }
    /// `cap` must be a power of two.
    pub fn with_capacity(cap: usize) -> FpSet {
        let (seg_mask, seg_len) = Self::segs_for(cap);
        FpSet { keys: zeroed_u64(cap), ids: zeroed_u32(cap), size: AtomicUsize::new(0), mask: cap - 1, seg_mask, seg_len }
    }
    fn segs_for(cap: usize) -> (usize, usize) {
        if cap >= SEGMENTED { (cap / SEGMENTS - 1, cap / SEGMENTS) } else { (cap - 1, 0) }
    }
    /// Whether the set is cut in segments (see `segment`).
    pub fn segmented(&self) -> bool {
        self.seg_len > 0
    }
    /// The slot where the search for a key starts.
    #[inline(always)]
    fn home(&self, key: u64) -> usize {
        (Self::segment_of(key) * self.seg_len) | (key as usize & self.seg_mask)
    }
    #[inline(always)]
    fn segment_of(key: u64) -> usize {
        (key >> (64 - SEGMENTS.trailing_zeros())) as usize
    }
    /// The slot after `i` in its segment.
    #[inline(always)]
    fn next(&self, i: usize) -> usize {
        (i & !self.seg_mask) | ((i + 1) & self.seg_mask)
    }
    /// The segment of `fp` (below `SEGMENTS`) when the set is `segmented`.
    #[inline]
    pub fn segment(fp: u64) -> usize {
        Self::segment_of(Self::key(fp))
    }
    /// `put` by one of several threads that insert at once, each into segments no other touches, while
    /// nobody reads; Err(()) when the set would have to grow first (see `room`).
    #[inline]
    pub fn put_owned(&self, fp: u64, id: u32) -> Result<Option<u32>, ()> {
        if self.size.load(AtOrd::Relaxed) * 2 >= self.keys.len() {
            return Err(());
        }
        Ok(self.insert(fp, id))
    }
    pub fn len(&self) -> usize {
        self.size.load(AtOrd::Relaxed)
    }
    #[inline]
    fn key(fp: u64) -> u64 {
        if fp == 0 { 0x9E37_79B9_7F4A_7C15 } else { fp }
    }
    /// The id stored for `fp`, without inserting.
    #[inline]
    pub fn get(&self, fp: u64) -> Option<u32> {
        let fp = Self::key(fp);
        let mut i = self.home(fp);
        loop {
            let k = self.keys[i].load(AtOrd::Acquire);
            if k == 0 {
                return None;
            }
            if k == fp {
                return Some(self.ids[i].load(AtOrd::Relaxed));
            }
            i = self.next(i);
        }
    }
    /// Returns the existing id, or None after inserting `id`.
    #[inline]
    pub fn put(&mut self, fp: u64, id: u32) -> Option<u32> {
        if *self.size.get_mut() * 2 >= self.keys.len() {
            self.grow();
        }
        let fp = Self::key(fp);
        let mut i = self.home(fp);
        loop {
            let k = *self.keys[i].get_mut();
            if k == 0 {
                if id != 0 {
                    *self.ids[i].get_mut() = id;
                }
                *self.keys[i].get_mut() = fp;
                *self.size.get_mut() += 1;
                return None;
            }
            if k == fp {
                return Some(*self.ids[i].get_mut());
            }
            i = self.next(i);
        }
    }
    /// `put` while other threads may be reading; Err(()) when the set would have to grow first.
    #[inline]
    pub fn put_shared(&self, fp: u64, id: u32) -> Result<Option<u32>, ()> {
        if self.size.load(AtOrd::Relaxed) * 2 >= self.keys.len() {
            return match self.get(fp) {
                Some(x) => Ok(Some(x)),
                None => Err(()),
            };
        }
        Ok(self.insert(fp, id))
    }
    /// Inserts `fp` (with id 0) unless it is there; whether it was not. For threads that insert at once,
    /// each into segments no other touches, while nobody reads, into a set with room for all they insert
    /// (`room`); the size is theirs to update (`add_len`).
    #[inline]
    pub fn insert_owned(&self, fp: u64) -> bool {
        let fp = Self::key(fp);
        let mut i = self.home(fp);
        loop {
            let k = self.keys[i].load(AtOrd::Relaxed);
            if k == 0 {
                self.keys[i].store(fp, AtOrd::Relaxed);
                return true;
            }
            if k == fp {
                return false;
            }
            i = self.next(i);
        }
    }
    /// Counts `n` fingerprints that `insert_owned` inserted.
    pub fn add_len(&self, n: usize) {
        self.size.fetch_add(n, AtOrd::Relaxed);
    }
    /// (only one thread inserts at a time into a segment)
    #[inline]
    fn insert(&self, fp: u64, id: u32) -> Option<u32> {
        let fp = Self::key(fp);
        let mut i = self.home(fp);
        loop {
            let k = self.keys[i].load(AtOrd::Relaxed);
            if k == 0 {
                if id != 0 {
                    self.ids[i].store(id, AtOrd::Relaxed);
                }
                self.keys[i].store(fp, AtOrd::Release);
                self.size.fetch_add(1, AtOrd::Relaxed);
                return None;
            }
            if k == fp {
                return Some(self.ids[i].load(AtOrd::Relaxed));
            }
            i = self.next(i);
        }
    }
    /// Whether `fp` is in the set. (`&mut`: nobody else reads it, so the loads need no ordering.)
    #[inline]
    pub fn contains(&mut self, fp: u64) -> bool {
        let fp = Self::key(fp);
        let mut i = self.home(fp);
        loop {
            let k = *self.keys[i].get_mut();
            if k == 0 {
                return false;
            }
            if k == fp {
                return true;
            }
            i = self.next(i);
        }
    }
    /// Whether `fp` is in the set, while one thread may be inserting: a key being inserted may not be
    /// seen yet (no id is read, so no ordering is needed).
    #[inline]
    pub fn has(&self, fp: u64) -> bool {
        let fp = Self::key(fp);
        let mut i = self.home(fp);
        loop {
            let k = self.keys[i].load(AtOrd::Relaxed);
            if k == 0 {
                return false;
            }
            if k == fp {
                return true;
            }
            i = self.next(i);
        }
    }
    /// Starts loading the slot where `fp` would be (a lookup of it soon after then waits less).
    #[inline]
    pub fn prefetch(&self, fp: u64) {
        let i = self.home(Self::key(fp));
        let p = self.keys[i].as_ptr() as *const u8;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: a prefetch only hints the cache; the address is inside the table
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above
        unsafe {
            std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = p;
    }
    /// Whether `more` insertions fit without growing.
    pub fn room(&self, more: usize) -> bool {
        (self.len() + more) * 2 < self.keys.len()
    }
    pub fn capacity(&self) -> usize {
        self.keys.len()
    }
    /// A set of `cap` slots (a power of two, at least this one's, which is segmented) to be filled with
    /// this set's fingerprints by `refill_segment`, for every segment; it counts them already.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn empty_like(&self, cap: usize) -> FpSet {
        debug_assert!(self.segmented() && cap >= self.capacity() && cap.is_power_of_two());
        let mut s = FpSet::with_capacity(cap);
        *s.size.get_mut() = self.len();
        s
    }
    /// Puts the fingerprints of segment `seg` of `old` into this set (larger, segmented: they go to the
    /// same segment). Threads that fill different segments at once do not meet.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn refill_segment(&self, old: &FpSet, seg: usize) {
        for j in seg * old.seg_len..(seg + 1) * old.seg_len {
            let k = old.keys[j].load(AtOrd::Relaxed);
            if k == 0 {
                continue;
            }
            let mut i = self.home(k);
            while self.keys[i].load(AtOrd::Relaxed) != 0 {
                i = self.next(i);
            }
            let id = old.ids[j].load(AtOrd::Relaxed);
            if id != 0 {
                self.ids[i].store(id, AtOrd::Relaxed);
            }
            self.keys[i].store(k, AtOrd::Relaxed);
        }
    }
    pub(crate) fn grow(&mut self) {
        let cap = self.keys.len() * 2;
        let ok = std::mem::replace(&mut self.keys, zeroed_u64(cap));
        let oi = std::mem::replace(&mut self.ids, zeroed_u32(cap));
        self.mask = cap - 1;
        (self.seg_mask, self.seg_len) = Self::segs_for(cap);
        for (j, k) in ok.iter().enumerate() {
            let k = k.load(AtOrd::Relaxed);
            if k == 0 {
                continue;
            }
            let mut i = self.home(k);
            while *self.keys[i].get_mut() != 0 {
                i = self.next(i);
            }
            *self.keys[i].get_mut() = k;
            let id = oi[j].load(AtOrd::Relaxed);
            if id != 0 {
                *self.ids[i].get_mut() = id;
            }
        }
    }
}

// ---- state fingerprints ----
// A state's fingerprint is `fp_finish` of the sum (mod 2^64) of one term per variable; a term mixes the
// variable's index with the word of its value (`value_word`: content-based, cached inside composite values).
// Being a sum, the fingerprint of a successor is its parent's with the terms of the changed variables
// replaced, so unchanged variables cost one pointer comparison each.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
#[inline]
pub(crate) fn var_term(i: usize, word: u64) -> u64 {
    mix64(word ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}
#[inline]
pub(crate) fn fp_finish(sum: u64) -> u64 {
    mix64(sum ^ 0x243F_6A88_85A3_08D3)
}
fn fp_sum(vals: &[Value]) -> R<u64> {
    let mut sum = 0u64;
    for (i, v) in vals.iter().enumerate() {
        sum = sum.wrapping_add(var_term(i, value_word(v)?));
    }
    Ok(sum)
}
/// The two values are certainly equal: the same scalar or the same shared composite.
#[inline]
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Model(x), Value::Model(y)) => x == y,
        (Value::Tuple(x), Value::Tuple(y)) => Rc::ptr_eq(x, y),
        (Value::Record(x), Value::Record(y)) => Rc::ptr_eq(x, y),
        (Value::Fcn(x), Value::Fcn(y)) => Rc::ptr_eq(x, y),
        (Value::Set(x), Value::Set(y)) => Rc::ptr_eq(x, y),
        _ => false,
    }
}

/// The state with every value replaced by the canonical equal value, where there is one (`hashcons`).
fn canon_state(s: &StateRef, nv: usize) -> StateRef {
    StateData::new(s.snapshot(nv).into_iter().map(crate::hashcons::canon_or_keep).collect())
}

/// The fingerprint terms of the variables of a state whose successors are being fingerprinted.
#[derive(Default)]
pub(crate) struct ParentTerms {
    term: Vec<u64>,
    /// the words the terms were made from
    word: Vec<u64>,
    sum: u64,
}
impl ParentTerms {
    /// What a successor's fingerprint is computed from at a step-cache hit (`compile::cached_rows`).
    pub(crate) fn fp_ctx<'a>(&'a self, seen: &'a FpSet) -> crate::compile::FpCtx<'a> {
        crate::compile::FpCtx { seen, ids: crate::hashcons::Local::get(), words: &self.word, terms: &self.term, sum: self.sum, verify: crate::compile::verify_deltas() }
    }
}

/// Where `successors_with` puts the successors it finds.
trait Sink {
    fn emit(&mut self, vals: &[Value], action: u32);
    fn mark(&self) -> usize;
    /// Forgets the successors emitted since `mark`.
    fn truncate(&mut self, mark: usize);
}
struct StateSink<'a> {
    out: &'a mut Vec<StateRef>,
    act: &'a mut Vec<u32>,
}
impl Sink for StateSink<'_> {
    fn emit(&mut self, vals: &[Value], action: u32) {
        self.out.push(StateData::new(vals.to_vec()));
        self.act.push(action);
    }
    fn mark(&self) -> usize {
        self.act.len()
    }
    fn truncate(&mut self, mark: usize) {
        self.out.truncate(mark);
        self.act.truncate(mark);
    }
}
struct RowSink<'a> {
    out: &'a mut Vec<Value>,
    act: &'a mut Vec<u32>,
    n: usize,
}
impl Sink for RowSink<'_> {
    fn emit(&mut self, vals: &[Value], action: u32) {
        self.out.extend_from_slice(vals);
        self.act.push(action);
    }
    fn mark(&self) -> usize {
        self.act.len()
    }
    fn truncate(&mut self, mark: usize) {
        self.out.truncate(mark * self.n);
        self.act.truncate(mark);
    }
}

/// Successors as rows of ids (see `stepcache::Rows`); a step-cache hit adds to the same rows directly.
struct IdSink<'a> {
    rows: &'a std::cell::RefCell<crate::stepcache::Rows>,
    /// where the rows were at the last mark
    at: Cell<Option<crate::stepcache::RowsMark>>,
}
impl Sink for IdSink<'_> {
    fn emit(&mut self, vals: &[Value], _action: u32) {
        // (the action is `cur_act`, set by `successors_with`)
        self.rows.borrow_mut().push_values(vals);
    }
    fn mark(&self) -> usize {
        let r = self.rows.borrow();
        self.at.set(Some(r.mark()));
        r.len()
    }
    fn truncate(&mut self, _mark: usize) {
        let m = self.at.get().expect("a mark before truncating");
        self.rows.borrow_mut().truncate(m);
    }
}

/// The states of a search whose successors are rows of ids: the row of each state, in state order.
/// A variable whose value cannot be interned is `NOT_INTERNED + i`, `i` an index into `opaque`.
#[derive(Default)]
pub(crate) struct IdStore {
    nv: usize,
    /// the rows of the states from `base` on
    ids: Vec<crate::hashcons::Id>,
    /// the states before `base` have been released, and so have those before `gone` (their rows are
    /// still in `ids` until enough of them make moving the rest worth it)
    base: usize,
    gone: usize,
    opaque: Vec<Value>,
}
impl IdStore {
    fn row(&self, i: usize) -> &[crate::hashcons::Id] {
        &self.ids[(i - self.base) * self.nv..(i - self.base + 1) * self.nv]
    }
    /// The rows of the states before `upto` are not needed again.
    fn release(&mut self, upto: usize) {
        self.gone = upto;
        let (dead, held) = (upto - self.base, self.ids.len() / self.nv.max(1));
        if dead >= 1 << 12 && dead * 2 >= held {
            self.ids.drain(..dead * self.nv);
            self.base = upto;
        }
    }
    /// Appends a successor row of `rows`, interning the values it holds as values (those that cannot be
    /// interned stay values, in `opaque`).
    fn push_row(&mut self, row: &[crate::hashcons::Id], rows: &crate::stepcache::Rows) {
        use crate::hashcons::NOT_INTERNED;
        for &x in row {
            if x >= NOT_INTERNED {
                let v = rows.value(x);
                match crate::hashcons::id(&v) {
                    Some(y) => self.ids.push(y),
                    None => {
                        self.opaque.push(v);
                        self.ids.push(NOT_INTERNED + (self.opaque.len() - 1) as u32);
                    }
                }
            } else {
                self.ids.push(x);
            }
        }
    }
    fn push_values(&mut self, vals: &[Value]) {
        use crate::hashcons::NOT_INTERNED;
        for v in &vals[..self.nv] {
            match crate::hashcons::id(v) {
                Some(x) => self.ids.push(x),
                None => {
                    self.opaque.push(v.clone());
                    self.ids.push(NOT_INTERNED + (self.opaque.len() - 1) as u32);
                }
            }
        }
    }
    /// The fingerprint terms of the state whose row is `row` (as `Checker::parent_terms` gets them from
    /// its values).
    fn parent_terms(&self, row: &[crate::hashcons::Id], nv: usize, pt: &mut ParentTerms) -> R<()> {
        use crate::hashcons::NOT_INTERNED;
        pt.term.resize(nv, 0);
        pt.word.resize(nv, 0);
        pt.sum = 0;
        let ids = crate::hashcons::Local::get();
        for (k, &x) in row[..nv].iter().enumerate() {
            let w = if x >= NOT_INTERNED { value_word(&self.opaque[(x - NOT_INTERNED) as usize])? } else { ids.word(x) };
            pt.word[k] = w;
            pt.term[k] = var_term(k, w);
            pt.sum = pt.sum.wrapping_add(pt.term[k]);
        }
        Ok(())
    }
    fn values(&self, row: &[crate::hashcons::Id]) -> Vec<Value> {
        use crate::hashcons::NOT_INTERNED;
        crate::hashcons::with_ids(|ids| row.iter().map(|&x| if x >= NOT_INTERNED { self.opaque[(x - NOT_INTERNED) as usize].clone() } else { ids.value(x) }).collect())
    }
    fn state(&self, i: usize) -> StateRef {
        StateData::new(self.values(self.row(i)))
    }
}

/// Applies a model-value permutation; None when the value is unchanged.
/// `m` is a dense table indexed by string id (identity where the entry equals the index or is missing).
pub fn permute(v: &Value, m: &[u32]) -> R<Option<Value>> {
    fn all(vs: &[Value], m: &[u32]) -> R<Option<Vec<Value>>> {
        let mut out: Option<Vec<Value>> = None;
        for (i, x) in vs.iter().enumerate() {
            if let Some(y) = permute(x, m)? {
                let o = out.get_or_insert_with(|| vs.to_vec());
                o[i] = y;
            }
        }
        Ok(out)
    }
    Ok(match v {
        Value::Model(x) => match m.get(x.0 as usize) {
            Some(y) if *y != x.0 => Some(Value::Model(StrId(*y))),
            _ => None,
        },
        Value::Tuple(t) => all(t, m)?.map(|e| Value::Tuple(TupleV::rc(e))),
        Value::Record(r) => all(&r.vals, m)?.map(|vals| Value::Record(Rc::new(RecordV::new(r.names.clone(), vals)))),
        Value::Fcn(f) => {
            let d = all(&f.dom, m)?;
            let vs = all(&f.vals, m)?;
            match (d, vs) {
                (None, None) => None,
                (None, Some(vals)) => Some(Value::Fcn(Rc::new(FcnV::new(f.dom.clone(), vals)))),
                (Some(d), vs) => {
                    let vals = vs.unwrap_or_else(|| f.vals.clone());
                    Some(make_fcn_from_pairs(d.into_iter().zip(vals).collect())?)
                }
            }
        }
        Value::Set(s) => match &s.k {
            SetK::Interval(..) => None,
            _ => match all(s.elems()?, m)? {
                None => None,
                Some(e) => Some(mk_set(e)?),
            },
        },
        _ => None,
    })
}

pub struct Checker<'a> {
    pub model: &'a Model,
    pub ev: &'static Evaluator,
    pub opts: CheckOptions,
    pub states: Vec<StateRef>,
    pub parent: Vec<u32>,
    /// The id of the first state of each level (level 1: the initial states). States are numbered level
    /// by level, so this gives every state's level (`level_of`) without a number per state.
    pub(crate) level_first: Vec<u32>,
    pub act: Vec<i32>,
    /// recorded graph: successor ids / actions per state (if record_graph)
    pub succ: Vec<Vec<u32>>,
    pub succ_act: Vec<Vec<u32>>,
    /// actual successor states per edge (only with VIEW/SYMMETRY + liveness)
    pub succ_state: Option<Vec<Vec<StateRef>>>,
    pub inits: Vec<u32>,
    pub(crate) fps: FpSet,
    pub generated: u64,
    pub init_generated: u64,
    pub init_distinct: u64,
    pub head: usize,
    pub depth: u32,
    nvars: usize,
    /// the symmetry permutations as dense tables indexed by string id
    perms: Vec<Vec<u32>>,
    /// memo of `permute` for compound values: (value hash, permutation index) -> (value, its image)
    perm_memo: std::cell::RefCell<std::collections::HashMap<(u64, u32), (Value, Option<Value>)>>,
    pub(crate) outdeg: Vec<u64>,
    pub(crate) cur_level: u32,
    /// Also the placeholder in `states` for a state that the parallel search holds in serialized form
    /// only (see `state_at`).
    pub(crate) empty: StateRef,
    /// Index of the first state of the next level while the search may still go parallel; usize::MAX otherwise.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) level_end: usize,
    pub(crate) last_progress: f64,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) t_start: f64,
    /// Periodic liveness checking: the temporal formulas with what earlier checks computed, and the
    /// number of expanded states (`head`) at which the next check runs; usize::MAX = never, which is
    /// all a model without temporal properties pays (one comparison per expanded state).
    pub(crate) live: Option<Box<crate::liveness::PreparedLiveness>>,
    pub(crate) live_next: usize,
    /// Safety-shaped temporal properties, checked as each state is expanded (liveness.rs, `Onfly`); None
    /// when the model has none, which is all other models pay (one test per expanded state).
    pub(crate) onfly: Option<Box<crate::liveness::Onfly>>,
    /// what a periodic check found while the parallel search was merging a level
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) live_hit: Option<CheckResult>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) par: Option<Box<crate::par::Par>>,
    /// Successors are kept as rows of a reusable buffer and a state is allocated only when its fingerprint
    /// is new. Possible when nothing but the fingerprint set looks at a generated state: no CONSTRAINT,
    /// ACTION_CONSTRAINT, VIEW, SYMMETRY, action property or recorded graph. Otherwise every successor is
    /// allocated before it is looked up.
    flat: bool,
    /// the compiled actions and invariants (see compile.rs); None with EVERYSTATE_EVAL=tree
    plans: Option<crate::compile::Plans>,
    /// Flat and one worker: states are kept as rows of value ids (`IdStore`), successors are found as
    /// rows of ids, and a state is rebuilt as values only to be expanded or checked. `states` then holds
    /// the placeholder `empty` for every state.
    idmode: bool,
    pub(crate) store: IdStore,
    /// The state store, when the states are not kept in memory (`CheckOptions::store`). `states` then
    /// holds the placeholder `empty` for every state, as in `idmode`: a new state goes to the store as
    /// bytes, and is read back to be expanded (`Stored::next`) or looked at (`state_at`). Nothing may
    /// keep every state alive then, so the search runs on values, values are not interned, and the
    /// step cache, whose keys are ids of interned values, is off.
    pub(crate) ext: Option<Box<crate::store::Stored>>,
    /// A state is not kept once it has been expanded (`search` decides). A safety check reads such a
    /// state again only to print a counterexample, and `rebuild_trace` gets it back by taking the steps
    /// of the trace again. `state_at` gives the placeholder `empty` for a state that was released.
    pub(crate) lean: bool,
    /// The search on ids: one per action property, None for one that is evaluated on every step.
    step_memo: std::cell::RefCell<Vec<Option<crate::stepmemo::StepMemo>>>,
    /// `lean`: the fingerprint of every state, by which `rebuild_trace` knows a state again. (The
    /// fingerprint set then holds no ids: see `FpSet`.)
    pub(crate) fp_of: Vec<u64>,
}

pub const NO_PARENT: u32 = u32::MAX;

/// The state store could not take a state: the search stops with what the provider said.
#[cold]
fn store_failed(e: String) -> R<()> {
    Err(Box::new(Fail::Check { status: "error", message: format!("The state store failed: {}", e) }))
}

impl<'a> Checker<'a> {
    pub fn new(model: &'a Model, mut opts: CheckOptions) -> Checker<'a> {
        let ev = model.ev;
        let ext = opts.store.take().map(|p| Box::new(crate::store::Stored::new(p, model.vars.len())));
        let opts_record = opts.record_graph;
        crate::hashcons::reset();
        ev.stats.active.set(true);
        ev.stats.check_deadlock.set(opts.check_deadlock);
        {
            // TLCGet("spec"): the structure of TLC's record, without coverage statistics (built on demand)
            type Item = (String, Loc, String);
            let root = model.root_name.clone();
            let preds = |ps: &[Pred]| -> Vec<Item> { ps.iter().map(|p| (p.name.clone(), p.e.loc, p.e.module_str().unwrap_or_else(|| root.clone()))).collect() };
            let cats: Vec<Vec<Item>> = vec![
                preds(&model.inits),
                model.actions.iter().map(|a| (a.name.clone(), a.loc, a.module.clone())).collect(),
                preds(&model.invariants),
                preds(&model.implied_inits),
                preds(&model.implied_actions),
                preds(&model.live_props),
                preds(&model.fairness),
                preds(&model.constraints),
                preds(&model.action_constraints),
                model.vars.iter().map(|v| (v.name.to_string(), [0; 4], v.module.to_string())).collect(),
            ];
            *ev.spec_info.borrow_mut() = Some(Box::new(move || {
                use crate::stdlib::js_names;
                let mut sets = vec![];
                for c in &cats {
                    let mut items = vec![];
                    for (nm, loc, module) in c {
                        let inner = make_record(
                            &js_names(&["beginLine", "beginColumn", "endLine", "endColumn", "module"]),
                            vec![Value::Int(loc[0] as i64), Value::Int(loc[1] as i64), Value::Int(loc[2] as i64), Value::Int(loc[3] as i64), Value::Str(str_id(module))],
                        );
                        items.push(make_record(&js_names(&["name", "location"]), vec![Value::Str(str_id(nm)), inner]));
                    }
                    sets.push(mk_set(items)?);
                }
                Ok(make_record(&js_names(&["inits", "actions", "invariants", "impliedinits", "impliedactions", "impliedtemporals", "temporals", "constraints", "actionconstraints", "variables"]), sets))
            }));
        }
        Checker {
            model,
            ev,
            opts,
            states: vec![],
            parent: vec![],
            level_first: vec![],
            act: vec![],
            succ: vec![],
            succ_act: vec![],
            succ_state: None,
            inits: vec![],
            fps: FpSet::new(),
            generated: 0,
            init_generated: 0,
            init_distinct: 0,
            head: 0,
            depth: 0,
            nvars: model.vars.len(),
            perm_memo: Default::default(),
            perms: model.symmetry.as_ref().map_or(vec![], |sym| {
                sym.iter()
                    .map(|p| {
                        let n = p.keys().map(|k| k.0 as usize + 1).max().unwrap_or(0);
                        let mut t: Vec<u32> = (0..n as u32).collect();
                        for (a, b) in p {
                            t[a.0 as usize] = b.0;
                        }
                        t
                    })
                    .collect()
            }),
            outdeg: vec![],
            cur_level: 0,
            empty: StateData::blank(0),
            plans: if crate::compile::enabled() { Some(crate::compile::compile(model, ext.is_none())) } else { None },
            flat: !opts_record && model.constraints.is_empty() && model.action_constraints.is_empty() && model.view.is_none() && model.symmetry.is_none(),
            idmode: false,
            store: IdStore { nv: model.vars.len(), ..Default::default() },
            ext,
            lean: false,
            step_memo: Default::default(),
            fp_of: vec![],
            level_end: usize::MAX,
            last_progress: 0.0,
            t_start: 0.0,
            live: None,
            live_next: usize::MAX,
            onfly: None,
            live_hit: None,
            #[cfg(not(target_arch = "wasm32"))]
            par: None,
        }
    }

    /// State `i`. The states found by the parallel search are kept serialized and rebuilt on demand.
    pub fn state_at(&self, i: usize) -> StateRef {
        if self.idmode {
            return if i < self.store.gone { self.empty.clone() } else { self.store.state(i) };
        }
        if let Some(st) = &self.ext {
            return st.get(i).unwrap_or_else(|e| crate::store::fatal(&e));
        }
        let s = &self.states[i];
        #[cfg(not(target_arch = "wasm32"))]
        if Rc::ptr_eq(s, &self.empty) {
            if let Some(t) = self.par.as_ref().and_then(|p| p.load(i, self.nvars)) {
                return t;
            }
        }
        s.clone()
    }

    pub(crate) fn sync_stats(&self) {
        let st = &self.ev.stats;
        st.level.set(self.cur_level as i64);
        st.distinct.set(self.states.len() as i64);
        st.generated.set(self.generated as i64);
        st.queue.set(self.states.len() as i64 - self.head as i64);
        st.diameter.set(self.depth as i64);
    }
    pub(crate) fn set_level(&mut self, l: u32) {
        self.cur_level = l;
        self.ev.stats.level.set(l as i64);
    }

    /// `permute` with a memo: the same variable values (a set of messages, say) recur in many states, and
    /// permuting and re-sorting them once per permutation is what symmetry reduction costs.
    fn permute_memo(&self, v: &Value, p: &[u32], pi: u32) -> R<Option<Value>> {
        if !matches!(v, Value::Tuple(_) | Value::Record(_) | Value::Fcn(_) | Value::Set(_)) {
            return permute(v, p);
        }
        let mut h = Hasher::new();
        h.value(v)?;
        let key = (h.finish(), pi);
        if let Some((orig, img)) = self.perm_memo.borrow().get(&key) {
            // the hash only finds the entry; equality decides
            if matches!(val_eq(orig, v), Ok(true)) {
                return Ok(img.clone());
            }
        }
        let img = permute(v, p)?;
        let mut memo = self.perm_memo.borrow_mut();
        // bounded: the images are extra copies of state values
        if memo.len() >= 1 << 17 {
            memo.clear();
        }
        memo.insert(key, (v.clone(), img.clone()));
        Ok(img)
    }

    /// The values that identify a state: the VIEW value, or all variables, of the symmetry-canonical state.
    pub fn fingerprint_input(&self, s: &StateRef) -> R<Vec<Value>> {
        let m = self.model;
        let mut canon: Option<Vec<Value>> = None;
        if m.symmetry.is_some() {
            let base = s.snapshot(self.nvars);
            // Variables are compared cheapest first (by shallow size, which no permutation changes, so the
            // order is the same for every state of an orbit): most permutations are decided on a small
            // function and the big sets are never permuted. With a VIEW the declared order is kept.
            let mut order: Vec<usize> = (0..base.len()).collect();
            if m.view.is_none() {
                let weight = |v: &Value| -> usize {
                    match v {
                        Value::Tuple(t) => t.len(),
                        Value::Record(r) => r.vals.len(),
                        Value::Fcn(f) => f.dom.len(),
                        Value::Set(s) => match &s.k {
                            SetK::Enum(e) => e.len(),
                            _ => usize::MAX,
                        },
                        _ => 0,
                    }
                };
                order.sort_by_key(|&i| weight(&base[i]));
            }
            let mut u: Vec<Value> = Vec::new();
            for (pi, p) in self.perms.iter().enumerate() {
                // Lexicographic comparison with the best candidate so far, variable by variable: most
                // permutations lose early and the rest of the state is never permuted.
                u.clear();
                u.extend(base.iter().cloned());
                let mut wins = false;
                let mut lost = false;
                for &i in &order {
                    if let Some(x) = self.permute_memo(&base[i], p, pi as u32)? {
                        u[i] = x;
                    }
                    if !wins {
                        match compare(&u[i], &canon.as_ref().unwrap_or(&base)[i])? {
                            Ordering::Greater => {
                                lost = true;
                                break;
                            }
                            Ordering::Less => wins = true,
                            Ordering::Equal => {}
                        }
                    }
                }
                if wins && !lost {
                    canon = Some(std::mem::take(&mut u));
                }
            }
        }
        if let Some(view) = &m.view {
            let t = match canon {
                Some(c) => StateData::new(c),
                None => s.clone(),
            };
            self.ev.set_state(&t, None);
            self.ev.init_mode.set(false);
            return Ok(vec![self.ev.eval(view.e, &view.ctx)?]);
        }
        Ok(match canon {
            Some(c) => c,
            None => s.snapshot(self.nvars),
        })
    }

    pub fn fingerprint(&self, s: &StateRef) -> R<u64> {
        let sum = if self.model.symmetry.is_none() && self.model.view.is_none() { s.with(|vals| fp_sum(&vals[..self.nvars]))? } else { fp_sum(&self.fingerprint_input(s)?)? };
        Ok(fp_finish(sum))
    }

    /// Successors can be kept as rows and looked up before a state is built for them (see `flat`).
    /// (With action properties every step is still looked at, also one to a known state:
    /// `step_holds_ids` on rows of ids, `step_holds` on rows of values.)
    pub(crate) fn is_flat(&self) -> bool {
        self.flat
    }
    /// EVERYSTATE_EVAL_STATS: what the compiled evaluator and the step cache of this checker did.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn eval_report(&self) -> Option<String> {
        self.plans.as_ref().filter(|_| std::env::var_os("EVERYSTATE_EVAL_STATS").is_some()).map(|p| {
            let mut out = p.report();
            for (p, m) in self.model.implied_actions.iter().zip(self.step_memo.borrow().iter()) {
                out += &format!("action property {}: {}\n", p.name, m.as_ref().map_or("evaluated on every step".into(), |m| m.report()));
            }
            out
        })
    }
    /// Temporal properties are checked during the search: a periodic liveness check is due at some
    /// state, or safety-shaped properties are checked as each state is expanded. The parallel search
    /// then merges a level one state at a time, in state order, with the checks between them.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn checks_during_search(&self) -> bool {
        self.live_next != usize::MAX || self.onfly.is_some()
    }
    /// See `Plans::verdicts` and `Plans::adopt`.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn verdicts(&self) -> Vec<crate::compile::Verdict> {
        self.plans.as_ref().map(|p| p.verdicts()).unwrap_or_default()
    }
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn adopt(&self, vs: &[crate::compile::Verdict]) {
        if let Some(p) = &self.plans {
            p.adopt(vs);
        }
    }
    /// The step cache is on: successors can be found as rows of ids (`successors_ids`).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn caching(&self) -> bool {
        self.plans.as_ref().is_some_and(|p| p.caching())
    }
    /// The terms of `s`, for `row_fingerprint`. (The state was fingerprinted when it was found: the words
    /// of its values are cached.)
    pub(crate) fn parent_terms(&self, s: &StateRef, pt: &mut ParentTerms) -> R<()> {
        let nv = self.nvars;
        pt.term.resize(nv, 0);
        pt.word.resize(nv, 0);
        pt.sum = 0;
        s.with(|pv| {
            for k in 0..nv {
                pt.word[k] = value_word(&pv[k])?;
                pt.term[k] = var_term(k, pt.word[k]);
                pt.sum = pt.sum.wrapping_add(pt.term[k]);
            }
            Ok(())
        })
    }
    /// `parent_terms` of the state whose variables have the ids `cur` (all interned).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn id_terms(&self, cur: &[crate::hashcons::Id], pt: &mut ParentTerms) -> R<()> {
        let nv = self.nvars;
        pt.term.resize(nv, 0);
        pt.word.resize(nv, 0);
        pt.sum = 0;
        let ids = crate::hashcons::Local::get();
        for k in 0..nv {
            debug_assert!(cur[k] < crate::hashcons::NOT_INTERNED);
            pt.word[k] = ids.word(cur[k]);
            pt.term[k] = var_term(k, pt.word[k]);
            pt.sum = pt.sum.wrapping_add(pt.term[k]);
        }
        Ok(())
    }
    /// The row of a successor that `successors_ids` noted as a recipe (see `compile::cached_rows`), into
    /// `row`; false when its changes do not apply after all.
    pub(crate) fn build_recipe(&self, r: &crate::stepcache::Recipe, cur: &[crate::hashcons::Id], row: &mut Vec<crate::hashcons::Id>) -> bool {
        self.plans.as_ref().is_some_and(|p| p.build_recipe(self.ev, r, cur, self.nvars, row))
    }
    /// The fingerprint of a successor of `s` given as a row of variables (no VIEW, no SYMMETRY): the
    /// fingerprint of `s` with the terms of the changed variables replaced. Equal to `fingerprint` of the
    /// state with these variables.
    #[inline]
    pub(crate) fn row_fingerprint(&self, s: &StateRef, pt: &ParentTerms, row: &[Value]) -> R<u64> {
        s.with(|pv| {
            let mut sum = pt.sum;
            for k in 0..self.nvars {
                if !same_value(&row[k], &pv[k]) {
                    sum = sum.wrapping_sub(pt.term[k]).wrapping_add(var_term(k, value_word(&row[k])?));
                }
            }
            Ok(fp_finish(sum))
        })
    }

    /// The fingerprints of the successor rows of `s` (whose ids are `cur`), as `row_fingerprint` computes
    /// them from values: a changed variable is one whose id differs. None where a value has no word (the
    /// error is reported when the successor is fingerprinted from its values).
    pub(crate) fn id_fingerprints(&self, s: &StateRef, cur: &[crate::hashcons::Id], pt: &ParentTerms, rows: &crate::stepcache::Rows, out: &mut Vec<Option<u64>>) {
        use crate::hashcons::NOT_INTERNED;
        let nv = self.nvars;
        out.clear();
        crate::hashcons::with_ids(|ids| {
            s.with(|pv| {
                for ri in 0..rows.len() {
                    if rows.meta.found[ri].fp != 0 {
                        out.push(Some(rows.meta.found[ri].fp));
                        continue;
                    }
                    let row = rows.row(ri, nv).expect("a successor without a fingerprint has a row");
                    let mut sum = pt.sum;
                    let mut ok = true;
                    for k in 0..nv {
                        let x = row[k];
                        if x == cur[k] && x < NOT_INTERNED {
                            continue;
                        }
                        let w = if x < NOT_INTERNED {
                            ids.word(x)
                        } else {
                            let v = &rows.opaque[(x - NOT_INTERNED) as usize];
                            if same_value(v, &pv[k]) {
                                continue;
                            }
                            match value_word(v) {
                                Ok(w) => w,
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        };
                        sum = sum.wrapping_sub(pt.term[k]).wrapping_add(var_term(k, w));
                    }
                    out.push(if ok { Some(fp_finish(sum)) } else { None });
                }
            })
        });
    }

    pub fn result(&self, status: &'static str) -> CheckResult {
        CheckResult {
            status,
            name: None,
            message: None,
            trace: None,
            loop_to: None,
            loop_action: None,
            live_branches: 0,
            finite: false,
            also: None,
            call_stack: None,
            code: None,
            generated: self.generated,
            distinct: self.states.len() as u64,
            queue: (self.states.len() - self.head.min(self.states.len())) as u64,
            depth: self.depth,
            init_generated: self.init_generated,
            init_distinct: self.init_distinct,
            print_summary: true,
            outdegree: self.outdegree(),
        }
    }
    pub fn error(&self, message: String, trace: Option<Vec<TraceStep>>) -> CheckResult {
        let mut r = self.result("error");
        r.message = Some(message);
        r.trace = trace;
        r
    }

    fn outdegree(&self) -> Option<Outdegree> {
        // (`outdeg[d]`: how many states have `d` new successors; the figures are those of the sorted list)
        let n: u64 = self.outdeg.iter().sum();
        if n == 0 {
            return None;
        }
        let sum: u64 = self.outdeg.iter().enumerate().map(|(d, c)| d as u64 * c).sum();
        let avg = (sum as f64 / n as f64 + 0.5).floor() as u32;
        let p = ((n as f64 * 0.95).ceil() as u64).saturating_sub(1).min(n - 1);
        let (mut seen, mut p95) = (0u64, 0u32);
        for (d, c) in self.outdeg.iter().enumerate() {
            seen += c;
            if seen > p {
                p95 = d as u32;
                break;
            }
        }
        let min = self.outdeg.iter().position(|c| *c > 0).unwrap_or(0) as u32;
        Some(Outdegree { min, avg, p95, max: self.outdeg.len() as u32 - 1 })
    }
    /// A state has been expanded and has `d` new successors.
    #[inline]
    pub(crate) fn note_outdeg(&mut self, d: u32) {
        if self.outdeg.len() <= d as usize {
            self.outdeg.resize(d as usize + 1, 0);
        }
        self.outdeg[d as usize] += 1;
    }
    /// The state just appended is of level `lvl` (only the first state of a level is noted) and has
    /// fingerprint `fp`.
    #[inline]
    pub(crate) fn note_state(&mut self, lvl: u32, fp: u64) {
        debug_assert!(lvl as usize <= self.level_first.len() + 1);
        if lvl as usize > self.level_first.len() {
            self.level_first.push(self.states.len() as u32 - 1);
        }
        if self.lean {
            self.fp_of.push(fp);
        }
    }
    /// The id the fingerprint set is given for the state about to be appended: none when nothing
    /// will ask the set for it.
    #[inline]
    pub(crate) fn set_id(&self) -> u32 {
        if self.lean { 0 } else { self.states.len() as u32 }
    }
    /// The level of state `i` (1: an initial state).
    pub fn level_of(&self, i: usize) -> u32 {
        self.level_first.partition_point(|&f| f as usize <= i) as u32
    }

    pub fn trace_to(&self, id: usize) -> Vec<TraceStep> {
        let mut out = vec![];
        let mut i = id as u32;
        loop {
            let a = self.act[i as usize];
            out.push(TraceStep { state: self.state_at(i as usize), action: if a >= 0 { Some(a as usize) } else { None }, id: i as i64 });
            i = self.parent[i as usize];
            if i == NO_PARENT {
                break;
            }
        }
        out.reverse();
        out
    }
    fn trace_plus(&self, sid: usize, t: &StateRef, a: usize, id: i64) -> Vec<TraceStep> {
        let mut tr = self.trace_to(sid);
        tr.push(TraceStep { state: t.clone(), action: Some(a), id });
        tr
    }

    pub fn eval_pred(&self, p: &Pred, s: &StateRef, t: Option<&StateRef>) -> R<bool> {
        self.eval_pred_at(p.e, &p.ctx, s, t)
    }
    pub fn eval_pred_at(&self, e: N, ctx: &C, s: &StateRef, t: Option<&StateRef>) -> R<bool> {
        let ev = self.ev;
        ev.set_state(s, t);
        ev.init_mode.set(false);
        ev.prime_depth.set(0);
        ev.call_depth.set(0);
        ev.n_assigned.set(0);
        if t.is_some() {
            // a predicate on a step between two complete states
            return ev.with_pair(|| ev.eval_bool(e, ctx));
        }
        ev.eval_bool(e, ctx)
    }

    /// Re-run a failing evaluation while recording the chain of nested expressions being evaluated.
    pub fn nested_expressions(&self, p: &Pred, s: &StateRef, t: Option<&StateRef>) -> String {
        let ev = self.ev;
        ev.trace_stack.borrow_mut().clear();
        ev.set_tracing(true);
        let _ = self.eval_pred(p, s, t);
        ev.set_tracing(false);
        let stack = std::mem::take(&mut *ev.trace_stack.borrow_mut());
        let mut lines: Vec<String> = vec![];
        let mut last: Option<N> = None;
        for n in stack {
            if std::ptr::eq(n, p.e) || last.map_or(false, |l| std::ptr::eq(l, n)) || n.loc[0] == 0 || matches!(n.e, E::Num(_) | E::Str(..)) {
                continue;
            }
            last = Some(n);
            lines.push(format!(
                "{}. Line {}, column {} to line {}, column {} in {}",
                lines.len(),
                n.loc[0],
                n.loc[1],
                n.loc[2],
                n.loc[3],
                n.module_str().unwrap_or_else(|| self.model.root_name.clone())
            ));
        }
        if lines.is_empty() { "    The error call stack is empty.\n".to_string() } else { lines.join("\n") + "\n" }
    }

    pub fn check_assumptions(&self) -> Option<CheckResult> {
        let ev = self.ev;
        for a in &self.model.root.assumes {
            if a.axiom {
                continue; // TLC does not evaluate AXIOMs
            }
            ev.set_state(&self.empty, None);
            ev.init_mode.set(false);
            let at = loc_str(&a.e.loc, &a.module.to_string());
            if std::env::var_os("EVERYSTATE_DEBUG_ASSUMES").is_some() {
                // debugging aid: report every failing assumption instead of stopping at the first
                if std::env::var("EVERYSTATE_DEBUG_ASSUMES").map_or(false, |v| v == "2") {
                    eprintln!("CHECK {}", at);
                }
                match ev.eval(a.e, &None) {
                    Ok(Value::Bool(true)) => {}
                    Ok(v) => eprintln!("ASSUME {}: {}", at, if matches!(v, Value::Bool(false)) { "FALSE" } else { "not boolean" }),
                    Err(e) => eprintln!("ASSUME {}: {}", at, self.describe_err(&e, false).replace('\n', " | ")),
                }
                continue;
            }
            match ev.eval(a.e, &None) {
                Err(e) => {
                    let mut r = match *e {
                        Fail::Tla(t) => self.error(format!("Evaluating assumption {} failed.\n{}", at, t.msg), None),
                        _ => self.error(format!("Evaluating assumption {} failed.", at), None),
                    };
                    r.code = Some(2105);
                    r.print_summary = false;
                    return Some(r);
                }
                Ok(Value::Bool(true)) => {}
                Ok(Value::Bool(false)) => {
                    let mut r = self.result("assumption");
                    r.message = Some(format!("Assumption {} is false.", at));
                    r.print_summary = false;
                    return Some(r);
                }
                Ok(_) => {
                    let mut r = self.error(format!("The assumption {} was not a boolean.", at), None);
                    r.print_summary = false;
                    return Some(r);
                }
            }
        }
        None
    }

    pub fn describe_err(&self, e: &Fail, with_loc: bool) -> String {
        match e {
            Fail::Tla(t) => {
                if t.kind == "stack" {
                    return "Stack overflow while evaluating the specification (recursion too deep). Re-run with a larger stack.".into();
                }
                let mut m = t.msg.clone();
                if with_loc {
                    if let Some(l) = t.loc {
                        if l[0] > 0 {
                            m += &format!("\n(evaluating the expression at line {}, col {} to line {}, col {} of module {})", l[0], l[1], l[2], l[3], t.module.as_deref().unwrap_or("?"));
                        }
                    }
                }
                m
            }
            Fail::Found => "internal error: unexpected control flow".into(),
            Fail::Check { message, .. } => message.clone(),
        }
    }

    pub fn missing(&self, s: &StateData) -> Vec<String> {
        let mut v: Vec<String> = self.model.vars.iter().enumerate().filter(|(j, _)| s.is_undef(*j)).map(|(_, d)| d.name.to_string()).collect();
        v.sort();
        v
    }

    /// Calls `each` with every state satisfying the initial predicate, in enumeration order (duplicates
    /// included), as soon as it is found. `each` may evaluate other predicates on other states; an error
    /// from it ends the enumeration.
    fn each_init(ev: &Evaluator, model: &Model, nvars: usize, each: &mut dyn FnMut(StateRef) -> R<()>) -> R<()> {
        let buf = StateData::blank(nvars);
        ev.set_state(&buf, None);
        ev.init_mode.set(true);
        ev.prime_depth.set(0);
        ev.n_assigned.set(0);
        fn go(ev: &Evaluator, model: &Model, nvars: usize, i: usize, buf: &StateRef, each: &mut dyn FnMut(StateRef) -> R<()>) -> R<()> {
            let preds = &model.inits;
            if i == preds.len() {
                if (0..nvars).any(|k| buf.is_undef(k)) {
                    let mut missing: Vec<String> = model.vars.iter().enumerate().filter(|(j, _)| buf.is_undef(*j)).map(|(_, d)| d.name.to_string()).collect();
                    missing.sort();
                    let many = missing.len() > 1;
                    return Err(Box::new(Fail::Check {
                        status: "init-error",
                        message: format!(
                            "current state is not a legal state\nWhile working on the initial state:\nThe variable{} {} {} not assigned a value by the initial predicate.",
                            if many { "s" } else { "" },
                            missing.join(", "),
                            if many { "are" } else { "is" }
                        ),
                    }));
                }
                let (assigned, depth) = (ev.n_assigned.get(), ev.call_depth.get());
                let r = each(StateData::new(buf.snapshot(nvars)));
                // the enumeration goes on in the state it was building
                ev.set_state(buf, None);
                ev.init_mode.set(true);
                ev.prime_depth.set(0);
                ev.n_assigned.set(assigned);
                ev.call_depth.set(depth);
                return r;
            }
            ev.enumerate(preds[i].e, &preds[i].ctx, &mut || go(ev, model, nvars, i + 1, buf, each))
        }
        let r = go(ev, model, nvars, 0, &buf, each);
        ev.init_mode.set(false);
        r
    }

    /// All states satisfying the initial predicate, in enumeration order (duplicates included).
    pub fn enumerate_init(&self) -> R<Vec<StateRef>> {
        let mut found: Vec<StateRef> = vec![];
        Self::each_init(self.ev, self.model, self.nvars, &mut |s| {
            found.push(s);
            Ok(())
        })?;
        Ok(found)
    }

    /// As `enumerate_init`, with a failure already turned into a result; no initial predicate gives no states.
    pub fn init_states(&self) -> Result<Vec<StateRef>, CheckResult> {
        if self.model.inits.is_empty() {
            return Ok(vec![]);
        }
        self.enumerate_init().map_err(|e| match *e {
            Fail::Check { status, message } => {
                let mut r = self.result(status);
                r.message = Some(message);
                r
            }
            ref other => self.error(self.describe_err(other, true), None),
        })
    }

    // Enumerate initial states.
    fn compute_init(&mut self, #[allow(unused_variables)] events: &mut dyn Events) -> Option<CheckResult> {
        let m = self.model;
        if m.inits.is_empty() {
            return None;
        }
        // One worker checks every initial state as it is found, as TLC does: a violation is reported
        // before a later state is computed (or cannot be), and the candidates are never all in memory.
        // Several workers share them out, so they are collected first, unless finding or checking a state
        // may have an effect: then the order of the two matters.
        #[cfg(not(target_arch = "wasm32"))]
        let collect = self.par.is_some() && !m.inits.iter().chain(&m.constraints).chain(&m.invariants).chain(&m.implied_inits).chain(&m.view).any(|p| crate::compile::may_have_effect(p.e));
        #[cfg(target_arch = "wasm32")]
        let collect = false;
        let mut found: Vec<StateRef> = vec![];
        let mut stop: Option<CheckResult> = None;
        let r = Self::each_init(self.ev, m, self.nvars, &mut |s| {
            if collect {
                found.push(s);
                return Ok(());
            }
            self.set_level(1);
            stop = self.init_state(s);
            self.set_level(0);
            if stop.is_some() {
                return Err(Box::new(Fail::Found));
            }
            Ok(())
        });
        if stop.is_some() {
            return stop;
        }
        self.set_level(1);
        if let Err(e) = r {
            // (the states collected before the failure are checked first, as one worker has done by now)
            for s in found {
                if let Some(r) = self.init_state(s) {
                    return Some(r);
                }
            }
            return Some(match *e {
                Fail::Check { status, message } => {
                    let mut r = self.result(status);
                    r.message = Some(message);
                    r
                }
                ref other => self.error(self.describe_err(other, true), None),
            });
        }
        // the workers may take the initial states up to one the sequential code has to look at
        #[cfg(not(target_arch = "wasm32"))]
        let found = {
            let done = crate::par::init(self, &found, events);
            self.sync_stats();
            found.into_iter().skip(done)
        };
        for s in found {
            if let Some(r) = self.init_state(s) {
                return Some(r);
            }
        }
        None
    }

    /// Counts, stores and checks one initial state; a result when the run ends with it.
    fn init_state(&mut self, s: StateRef) -> Option<CheckResult> {
        let m = self.model;
        // (with a state store no value is interned: the table of interned values only grows)
        let s = if self.ext.is_some() { s } else { canon_state(&s, self.nvars) };
        self.generated += 1;
        self.init_generated += 1;
        let mut unseen = true;
        let mut id: i64 = -1;
        let step: R<()> = (|| {
            let mut in_model = true;
            for c in &m.constraints {
                if !self.eval_pred(c, &s, None)? {
                    in_model = false;
                    break;
                }
            }
            if in_model {
                let fp = self.fingerprint(&s)?;
                let nid = self.states.len();
                id = nid as i64;
                unseen = self.fps.put(fp, self.set_id()).is_none();
                if unseen {
                    if self.idmode {
                        s.with(|v| self.store.push_values(v));
                        self.states.push(self.empty.clone());
                    } else if let Some(st) = &mut self.ext {
                        st.push(&s, NO_PARENT, -1).or_else(store_failed)?;
                        self.states.push(self.empty.clone());
                    } else {
                        self.states.push(s.clone());
                    }
                    self.parent.push(NO_PARENT);
                    self.note_state(1, fp);
                    self.act.push(-1);
                    self.inits.push(nid as u32);
                    if self.opts.record_graph {
                        self.succ.push(vec![]);
                        self.succ_act.push(vec![]);
                        if let Some(ss) = &mut self.succ_state {
                            ss.push(vec![]);
                        }
                    }
                    self.depth = self.depth.max(1);
                    self.init_distinct += 1;
                }
            }
            Ok(())
        })();
        self.sync_stats();
        let one = |id: i64| Some(vec![TraceStep { state: s.clone(), action: None, id }]);
        if let Err(e) = step {
            return Some(self.error(self.describe_err(&e, true), one(-1)));
        }
        if unseen {
            for inv in &m.invariants {
                match self.eval_pred(inv, &s, None) {
                    Err(e) => {
                        let mut r = self.error(format!("Evaluating invariant {} failed.\n{}", inv.name, self.describe_err(&e, true)), one(-1));
                        r.code = Some(2111);
                        return Some(r);
                    }
                    Ok(false) => {
                        let mut r = self.result("invariant-init");
                        r.name = Some(inv.name.clone());
                        r.trace = one(id);
                        r.print_summary = false;
                        return Some(r);
                    }
                    Ok(true) => {}
                }
            }
            for p in &m.implied_inits {
                match self.eval_pred(p, &s, None) {
                    Err(e) => {
                        return Some(self.error(format!("Evaluating property {} failed.\n{}", p.name, self.describe_err(&e, true)), one(-1)));
                    }
                    Ok(false) => {
                        let mut r = self.result("implied-init");
                        r.name = Some(p.name.clone());
                        r.trace = one(id);
                        r.print_summary = false;
                        return Some(r);
                    }
                    Ok(true) => {}
                }
            }
        }
        None
    }

    // Successors of one state, as (state, action index) pairs in action order.
    pub fn successors(&self, s: &StateRef, out: &mut Vec<StateRef>, out_act: &mut Vec<u32>) -> R<()> {
        self.successors_with(s, None, None, None, None, &mut StateSink { out, act: out_act })
    }
    /// As `successors`, without allocating a state per successor: the variables of each successor are
    /// appended to `out` (`nvars` values per successor).
    pub(crate) fn successors_flat(&self, s: &StateRef, out: &mut Vec<Value>, out_act: &mut Vec<u32>) -> R<()> {
        self.successors_with(s, None, None, None, None, &mut RowSink { out, act: out_act, n: self.nvars })
    }
    /// As `successors`, as rows of ids in `rows` (cleared first). `cur` are the ids of `s` as the store
    /// has them; a value that is not interned is renumbered into `rows` (so that a row copied from `cur`
    /// means what it says). `fill`, when given, puts the state's values into `s` (which does not have them
    /// yet): it is called only when something has to be evaluated on values. With `fpx`, a successor found
    /// from a step-cache entry is fingerprinted at once and, when it is a known state, only counted
    /// (`Rows::dups`).
    pub(crate) fn successors_ids(&self, s: &StateRef, fill: Option<&dyn Fn()>, cur: &mut [crate::hashcons::Id], rows: &std::cell::RefCell<crate::stepcache::Rows>, fpx: Option<&crate::compile::FpCtx>) -> R<()> {
        use crate::hashcons::NOT_INTERNED;
        {
            let mut r = rows.borrow_mut();
            r.clear();
            for (k, x) in cur.iter_mut().enumerate() {
                if *x >= NOT_INTERNED {
                    if let Some(f) = fill {
                        f();
                    }
                    r.opaque.push(s.get(k));
                    *x = NOT_INTERNED + (r.opaque.len() - 1) as u32;
                }
            }
        }
        self.successors_with(s, fill, Some(cur), Some(rows), fpx, &mut IdSink { rows, at: Cell::new(None) })
    }
    /// `cur`: the ids of the variables of `s` when known; `rows`: where the sink collects rows of ids, if
    /// it does (a step-cache hit then adds to it directly).
    fn successors_with(&self, s: &StateRef, fill: Option<&dyn Fn()>, cur: Option<&[crate::hashcons::Id]>, rows: Option<&std::cell::RefCell<crate::stepcache::Rows>>, fpx: Option<&crate::compile::FpCtx>, sink: &mut dyn Sink) -> R<()> {
        if let Some(plans) = &self.plans {
            plans.tick();
        }
        let ev = self.ev;
        let m = self.model;
        let n = self.nvars;
        let actions = &m.actions;
        let mut nxt = StateData::blank(n);
        let mut own_ids = vec![];
        // the state's values, when it does not have them yet
        let filled = Cell::new(fill.is_none());
        let have_values = || {
            if !filled.get() {
                filled.set(true);
                (fill.unwrap())();
            }
        };
        if cur.is_none() {
            have_values();
        }
        let cur: &[crate::hashcons::Id] = match cur {
            Some(c) => c,
            None if self.plans.as_ref().is_some_and(|p| p.caching_now()) => {
                s.with(|v| crate::stepcache::ids_of(&v[..n], &mut own_ids));
                &own_ids
            }
            None => &[],
        };
        for (ai, a) in actions.iter().enumerate() {
            if let Some(r) = rows {
                r.borrow_mut().meta.cur_act = ai as u32;
            }
            // The buffer is all-unassigned again after an enumeration; reuse it unless a lazy value kept a
            // reference to it (ours plus the evaluator's make two).
            if Rc::strong_count(&nxt) > 2 {
                nxt = StateData::blank(n);
            }
            ev.init_mode.set(false);
            ev.prime_depth.set(0);
            ev.call_depth.set(0);
            ev.n_assigned.set(0);
            let mut compiled = true;
            if let (Some(plans), Some(r)) = (&self.plans, rows) {
                if plans.has_skel(ai) && !cur.is_empty() {
                    // the action runs on ids; the state's values are made when something needs them
                    let mark = sink.mark();
                    let set = Cell::new(false);
                    let vals = || {
                        if !set.get() {
                            set.set(true);
                            have_values();
                            ev.set_state(s, Some(&nxt));
                        }
                    };
                    let attempt = plans.run_skel(ev, ai, s, cur, &nxt, n, r, fpx, &vals, &mut || {
                        if !nxt.all_defined(n) {
                            // (the tree-walker, run again below, words the error)
                            return Err(Box::new(Fail::Check { status: "incomplete", message: String::new() }));
                        }
                        nxt.with(|v| sink.emit(&v[..n], ai as u32));
                        Ok(())
                    });
                    match attempt {
                        Some(Ok(())) => continue,
                        Some(Err(_)) => {
                            // as for a failed compiled attempt below: the tree-walker evaluates the action
                            sink.truncate(mark);
                            nxt = StateData::blank(n);
                            ev.init_mode.set(false);
                            ev.prime_depth.set(0);
                            ev.call_depth.set(0);
                            ev.n_assigned.set(0);
                            compiled = false;
                        }
                        None => {}
                    }
                }
            }
            have_values();
            ev.set_state(s, Some(&nxt));
            if let (Some(plans), true) = (&self.plans, compiled) {
                let mark = sink.mark();
                let attempt = plans.run_action(ev, ai, s, cur, &nxt, n, rows, fpx, &mut || {
                    if !nxt.all_defined(n) {
                        // (the tree-walker, run again below, words the error)
                        return Err(Box::new(Fail::Check { status: "incomplete", message: String::new() }));
                    }
                    nxt.with(|v| sink.emit(&v[..n], ai as u32));
                    Ok(())
                });
                match attempt {
                    Some(Ok(())) => continue,
                    Some(Err(_)) => {
                        // The compiled attempt failed: forget what it produced and let the tree-walker
                        // evaluate the action from the start (it decides whether, and how, this is an error).
                        sink.truncate(mark);
                        nxt = StateData::blank(n);
                        ev.set_state(s, Some(&nxt));
                        ev.init_mode.set(false);
                        ev.prime_depth.set(0);
                        ev.call_depth.set(0);
                        ev.n_assigned.set(0);
                    }
                    None => {}
                }
            }
            let nxt = &nxt;
            let mut found = || {
                if !nxt.all_defined(n) {
                    let missing = self.missing(nxt);
                    let which = if actions.len() == 1 { "the next-state action".to_string() } else { format!("action {} of the next-state relation", a.name) };
                    return Err(Box::new(Fail::Check {
                        status: "incomplete",
                        message: format!(
                            "Successor state is not completely specified by {}. The following variable{} not defined: {}.",
                            which,
                            if missing.len() > 1 { "s are" } else { " is" },
                            missing.join(", ")
                        ),
                    }));
                }
                nxt.with(|v| sink.emit(&v[..n], ai as u32));
                Ok(())
            };
            ev.enumerate(a.e, &a.ctx, &mut found)?;
        }
        Ok(())
    }

    /// The action properties on the step from `s` (state `sid`) to `t` by action `ai`: None when they
    /// hold, else the result that ends the search. `new`: `t` is a new state, not yet in the queue count.
    fn step_holds(&self, s: &StateRef, t: &StateRef, sid: usize, ai: usize, id: i64, new: bool) -> Option<CheckResult> {
        self.model.implied_actions.iter().find_map(|p| self.step_holds_one(p, s, t, sid, ai, id, new))
    }
    fn step_holds_one(&self, p: &Pred, s: &StateRef, t: &StateRef, sid: usize, ai: usize, id: i64, new: bool) -> Option<CheckResult> {
        match self.eval_pred(p, s, Some(t)) {
            Err(e) => Some(self.error(format!("Evaluating action property {} failed.\n{}", p.name, self.describe_err(&e, true)), Some(self.trace_plus(sid, t, ai, id)))),
            Ok(false) => {
                let mut r = self.result("action-property");
                r.name = Some(p.name.clone());
                r.trace = Some(self.trace_plus(sid, t, ai, id));
                if new {
                    r.queue = r.queue.saturating_sub(1);
                }
                Some(r)
            }
            Ok(true) => None,
        }
    }
    /// The search on ids: gives the state being expanded (`sid`) its values, unless it has them (`full`).
    fn fill_state(&self, s: &StateRef, full: &Cell<bool>, sid: usize) {
        if !full.replace(true) {
            let row = self.store.row(sid);
            s.refill(|v| v.extend(self.store.values(row)));
        }
    }
    /// `step_holds` in a search on ids, which has the two states of a step as rows of ids (`ids`: of
    /// `s`, of the successor, and what the latter's ids mean). A property is evaluated only on a step
    /// that `StepMemo` does not know. Only then are the values of `s` made (`fill`) and those of the
    /// successor: `t`, or `buf` when no state was built for it. `fail`: evaluates a property that was
    /// not found to hold, and gives what ends the search if it does not.
    pub(crate) fn step_holds_ids<T>(&self, s: &StateRef, fill: &dyn Fn(), t: Option<&StateRef>, buf: &mut StateRef, ids: (&[crate::hashcons::Id], &[crate::hashcons::Id], &crate::stepcache::Rows), fail: impl Fn(&Pred, &StateRef) -> Option<T>) -> Option<T> {
        let (cur, row, rows) = ids;
        let props = &self.model.implied_actions;
        let mut memo = self.step_memo.borrow_mut();
        if memo.len() != props.len() {
            *memo = props.iter().map(|p| crate::stepmemo::StepMemo::of(self.ev, p, self.nvars, props.len())).collect();
        }
        let mut made = false;
        for (p, memo) in props.iter().zip(memo.iter_mut()) {
            // (with debug assertions a known step is evaluated all the same, and must hold)
            let known = memo.as_mut().is_some_and(|m| m.known(cur, row));
            if known && !cfg!(debug_assertions) {
                continue;
            }
            fill();
            if t.is_none() && !made {
                // (the buffer is used again unless something kept it: ours and the evaluator's make two)
                if Rc::strong_count(buf) > 2 {
                    *buf = StateData::blank(self.nvars);
                }
                buf.refill(|v| v.extend(row.iter().map(|&x| rows.value(x))));
                made = true;
            }
            let t = t.unwrap_or(buf);
            if known {
                assert!(matches!(self.eval_pred(p, s, Some(t)), Ok(true)), "action property {}: a step known to satisfy it does not", p.name);
                continue;
            }
            // (`[A]_v`, in its two parts: a step that satisfies it is noted with what `A` gave)
            if let (Some(m), E::Op(K::BoxAct, a)) = (memo.as_mut(), &p.e.e) {
                let ev = self.ev;
                ev.set_state(s, Some(t));
                ev.init_mode.set(false);
                ev.prime_depth.set(0);
                ev.call_depth.set(0);
                ev.n_assigned.set(0);
                if let Ok((a, true)) = ev.with_pair(|| ev.box_act(a, &p.ctx)) {
                    m.note(a, cur, row);
                    continue;
                }
            }
            // (also a step found not to satisfy a property with a memo: evaluated again, for the report)
            if let Some(r) = fail(p, t) {
                return Some(r);
            }
        }
        None
    }
    /// An invariant in a state: compiled code when there is some and it succeeds, else the tree-walker.
    pub(crate) fn eval_invariant(&self, i: usize, s: &StateRef) -> R<bool> {
        if let Some(plans) = &self.plans {
            let ev = self.ev;
            ev.set_state(s, None);
            ev.init_mode.set(false);
            ev.prime_depth.set(0);
            ev.call_depth.set(0);
            ev.n_assigned.set(0);
            if let Some(b) = plans.run_invariant(ev, i, s, self.nvars) {
                return Ok(b);
            }
        }
        self.eval_pred(&self.model.invariants[i], s, None)
    }

    /// Puts back the states of `trace` that were released (`lean`), in order: an initial state is the
    /// first one the initial predicate gives with the state's fingerprint, and a later state the first
    /// successor of the state before it, by the step's action, with the state's fingerprint. That is
    /// the state the search stored, because it stored the first state it met with that fingerprint.
    fn rebuild_trace(&self, trace: &mut [TraceStep]) -> R<()> {
        let m = self.model;
        for j in 0..trace.len() {
            if !Rc::ptr_eq(&trace[j].state, &self.empty) {
                continue;
            }
            let id = trace[j].id as u32;
            // the search's own test of a state it is about to store
            let is = |from: Option<&StateRef>, t: &StateRef| -> R<bool> {
                for c in &m.constraints {
                    if !self.eval_pred(c, t, None)? {
                        return Ok(false);
                    }
                }
                if let Some(from) = from {
                    for c in &m.action_constraints {
                        if !self.eval_pred(c, from, Some(t))? {
                            return Ok(false);
                        }
                    }
                }
                Ok(self.fingerprint(t)? == self.fp_of[id as usize])
            };
            let mut found: Option<StateRef> = None;
            if j == 0 {
                let r = Self::each_init(self.ev, m, self.nvars, &mut |s| {
                    if is(None, &s)? {
                        found = Some(s);
                        return Err(Box::new(Fail::Found));
                    }
                    Ok(())
                });
                if found.is_none() {
                    r?;
                }
            } else {
                let (from, act) = (trace[j - 1].state.clone(), trace[j].action);
                let (mut succs, mut acts) = (vec![], vec![]);
                self.successors(&from, &mut succs, &mut acts)?;
                for (t, a) in succs.iter().zip(&acts) {
                    if Some(*a as usize) == act && is(Some(&from), t)? {
                        found = Some(t.clone());
                        break;
                    }
                }
            }
            match found {
                Some(s) => trace[j].state = s,
                None => return Err(Box::new(Fail::Check { status: "error", message: format!("state {} of the trace was not found again", j + 1) })),
            }
        }
        Ok(())
    }

    pub fn run(&mut self, events: &mut dyn Events) -> CheckResult {
        let mut r = self.search(events);
        #[cfg(not(target_arch = "wasm32"))]
        crate::par::finish(self);
        if self.lean {
            if let Some(Err(e)) = r.trace.as_mut().map(|t| self.rebuild_trace(t)) {
                r = self.error(format!("The counterexample could not be rebuilt.\n{}", self.describe_err(&e, false)), None);
            }
        }
        if let Some(report) = self.eval_report() {
            eprint!("{}", report);
        }
        r
    }

    fn search(&mut self, events: &mut dyn Events) -> CheckResult {
        let m = self.model;
        self.t_start = self.ev.host.borrow().now_ms();
        if let Some(r) = self.check_assumptions() {
            return r;
        }
        // (a state store is read and written by one thread, in state order)
        #[cfg(not(target_arch = "wasm32"))]
        if self.ext.is_none() {
            crate::par::prepare(self);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let parallel = self.par.is_some();
        #[cfg(target_arch = "wasm32")]
        let parallel = false;
        self.idmode = self.is_flat() && !parallel && self.ext.is_none();
        let props = !m.implied_actions.is_empty();
        // (the steps of a trace are taken again only when that can have no effect, and the states are
        // all kept when something reads them later: the recorded graph of temporal properties and -dump)
        self.lean = !self.opts.record_graph
            && self.succ_state.is_none()
            && self.ext.is_none()
            && m.inits.iter().chain(&m.constraints).chain(&m.action_constraints).chain(&m.view).all(|p| crate::compile::same_again(p.e))
            && m.actions.iter().all(|a| crate::compile::same_again(a.e));
        if let Some(r) = self.compute_init(events) {
            return r;
        }
        events.init_done(self.init_generated, self.init_distinct);
        let mut succs: Vec<StateRef> = vec![];
        let mut succ_act: Vec<u32> = vec![];
        let flat = self.flat;
        let nv = self.nvars;
        // flat mode: the variables of all successors of the current state, and the fingerprint terms of
        // the current state's variables
        let mut rows: Vec<Value> = vec![];
        let mut pterms = ParentTerms::default();
        // id mode: the ids of the state being expanded, its successors as rows of ids, their fingerprints
        let idmode = self.idmode;
        let mut cur_ids: Vec<crate::hashcons::Id> = vec![];
        let idrows = std::cell::RefCell::new(crate::stepcache::Rows::default());
        // the row of a successor noted as a recipe (`compile::cached_rows`), when it is a new state
        let mut recipe_row: Vec<crate::hashcons::Id> = vec![];
        let mut idbuf = StateData::blank(nv);
        // id mode: the state being expanded has its values
        let s_full = Cell::new(false);
        // with action properties: the successor of a step to a state seen before
        let mut stepbuf = StateData::blank(nv);
        let mut row_fps: Vec<Option<u64>> = vec![];
        let record = self.opts.record_graph;
        let ev = self.ev;
        self.last_progress = ev.host.borrow().now_ms();
        if m.inits.is_empty() {
            return self.result("ok");
        }
        if m.actions.is_empty() {
            let mut r = self.error("No next state actions defined to generate successor states from.".into(), None);
            r.code = Some(2115);
            r.print_summary = false;
            return r;
        }
        while self.head < self.states.len() && !ev.stats.stop_requested.get() {
            let sid = self.head;
            if sid == self.live_next {
                // a periodic liveness check is due before state `sid` is expanded (par.rs: the same
                // test in the merge, so that the check sees the same graph with any number of workers)
                self.sync_stats();
                // the check reads the expanded states, which the parallel search may hold as bytes only
                #[cfg(not(target_arch = "wasm32"))]
                crate::par::materialize_upto(self, sid);
                if let Some(r) = crate::liveness::periodic(self, events) {
                    return r;
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if sid == self.level_end {
                // a level starts here: it is searched by the workers when that pays
                self.level_end = self.states.len();
                if crate::par::level(self, events) {
                    if let Some(r) = self.live_hit.take() {
                        return r;
                    }
                    continue;
                }
            }
            self.head += 1;
            let s = if idmode {
                cur_ids.clear();
                cur_ids.extend_from_slice(self.store.row(sid));
                // the values of the state are made only if something needs them (`fill`), in a buffer that
                // is reused unless something kept it (ours plus the evaluator's make two)
                if Rc::strong_count(&idbuf) > 2 {
                    idbuf = StateData::blank(nv);
                }
                s_full.set(false);
                idbuf.clone()
            } else if let Some(st) = &mut self.ext {
                match st.next(sid) {
                    Ok(s) => s,
                    Err(e) => {
                        self.head -= 1;
                        return self.error(format!("The state store failed: {}", e), None);
                    }
                }
            } else {
                self.states[sid].clone()
            };
            let lvl = self.level_of(sid);
            self.cur_level = lvl;
            self.sync_stats();
            succs.clear();
            succ_act.clear();
            rows.clear();
            let generated = if idmode {
                let r = match self.store.parent_terms(&cur_ids, nv, &mut pterms) {
                    Ok(()) => {
                        let fill = || self.fill_state(&s, &s_full, sid);
                        // (a graph is recorded with every successor's id, and an action property looks at
                        // every step: no successor is dropped)
                        let fpx = pterms.fp_ctx(&self.fps);
                        self.successors_ids(&s, Some(&fill), &mut cur_ids, &idrows, if record || props { None } else { Some(&fpx) })
                    }
                    Err(e) => Err(e),
                };
                succ_act.extend(idrows.borrow().meta.found.iter().map(|f| f.act));
                r
            } else if flat {
                self.successors_flat(&s, &mut rows, &mut succ_act)
            } else {
                self.successors(&s, &mut succs, &mut succ_act)
            };
            if let Err(e) = generated {
                return match *e {
                    Fail::Check { status, message } => {
                        let mut r = self.result(status);
                        r.message = Some(message);
                        r.trace = Some(self.trace_to(sid));
                        r.queue = (self.states.len() - self.head) as u64;
                        r
                    }
                    ref other => self.error(self.describe_err(other, true), Some(self.trace_to(sid))),
                };
            }
            let extra = ev.extra_generated.replace(0);
            self.generated += extra;
            let mut fresh = 0u32;
            if idmode && !succ_act.is_empty() {
                // (`pterms` are the parent's, from its ids: see above)
                self.id_fingerprints(&s, &cur_ids, &pterms, &idrows.borrow(), &mut row_fps);
            } else if flat && !succ_act.is_empty() {
                if let Err(e) = self.parent_terms(&s, &mut pterms) {
                    return self.error(self.describe_err(&e, true), Some(self.trace_to(sid)));
                }
            }
            if idmode && !succ_act.is_empty() {
                // (the lookups of the seen set below miss the cache: start them all now; those of the
                // successors noted as recipes were started when they were found)
                let r = idrows.borrow();
                for (fp, f) in row_fps.iter().zip(r.meta.found.iter()) {
                    if let Some(fp) = fp.filter(|_| f.src < crate::stepcache::RECIPE) {
                        self.fps.prefetch(fp);
                    }
                }
            }
            let mut next = 0;
            while next < succ_act.len() {
                let i = next;
                next += 1;
                let ai = succ_act[i] as usize;
                let mut known_fp: Option<u64> = None;
                let t = if idmode {
                    let seen = row_fps[i].is_some_and(|fp| self.fps.contains(fp));
                    if seen && !props {
                        self.generated += 1;
                        continue;
                    }
                    // a new state (or one to be told so from its values): its row, built now if it is a
                    // recipe
                    let built = {
                        let r = idrows.borrow();
                        match r.meta.recipe_of(i) {
                            None => true,
                            Some(rc) => self.build_recipe(rc, &cur_ids, &mut recipe_row),
                        }
                    };
                    if !built {
                        // (its changes did not apply after all: the successors of the state are found
                        // again, each with its row, in the same order, and this one is taken again)
                        let fill = || self.fill_state(&s, &s_full, sid);
                        if let Err(e) = self.successors_ids(&s, Some(&fill), &mut cur_ids, &idrows, None) {
                            return self.error(self.describe_err(&e, true), Some(self.trace_to(sid)));
                        }
                        assert_eq!(idrows.borrow().len(), succ_act.len(), "the successors of a state, found again");
                        self.id_fingerprints(&s, &cur_ids, &pterms, &idrows.borrow(), &mut row_fps);
                        next = i;
                        continue;
                    }
                    self.generated += 1;
                    let r = idrows.borrow();
                    let row: &[crate::hashcons::Id] = r.row(i, nv).unwrap_or(&recipe_row);
                    if seen {
                        // (only an action property looks at this step)
                        ev.stats.generated.set(self.generated as i64);
                        self.set_level(lvl);
                        let res = self.step_holds_ids(&s, &|| self.fill_state(&s, &s_full, sid), None, &mut stepbuf, (&cur_ids, row, &r), |p, t| self.step_holds_one(p, &s, t, sid, ai, -1, false));
                        if let Some(res) = res {
                            return res;
                        }
                        continue;
                    }
                    match row_fps[i] {
                        Some(fp) if m.invariants.is_empty() => {
                            // a new state that nothing looks at: no values are built for it
                            self.fps.put(fp, self.set_id());
                            self.store.push_row(row, &r);
                            self.states.push(self.empty.clone());
                            self.parent.push(sid as u32);
                            self.note_state(lvl + 1, fp);
                            self.act.push(ai as i32);
                            if lvl + 1 > self.depth {
                                self.depth = lvl + 1;
                                ev.stats.diameter.set(self.depth as i64);
                            }
                            fresh += 1;
                            ev.stats.distinct.set(self.states.len() as i64);
                            ev.stats.queue.set(self.states.len() as i64 - self.head as i64);
                            if props {
                                ev.stats.generated.set(self.generated as i64);
                                self.set_level(lvl);
                                let id = self.states.len() as i64 - 1;
                                let res = self.step_holds_ids(&s, &|| self.fill_state(&s, &s_full, sid), None, &mut stepbuf, (&cur_ids, row, &r), |p, t| self.step_holds_one(p, &s, t, sid, ai, id, true));
                                if let Some(res) = res {
                                    return res;
                                }
                            }
                            continue;
                        }
                        Some(fp) => known_fp = Some(fp),
                        None => {}
                    }
                    StateData::new(row.iter().map(|&x| r.value(x)).collect())
                } else if flat {
                    self.generated += 1;
                    let row = &rows[i * nv..(i + 1) * nv];
                    match self.row_fingerprint(&s, &pterms, row) {
                        // seen before: only an action property looks at this successor, in a state that
                        // is used again for the next one (unless something has kept it)
                        Ok(fp) if self.fps.contains(fp) => {
                            if !m.implied_actions.is_empty() {
                                if Rc::strong_count(&stepbuf) > 2 {
                                    stepbuf = StateData::blank(nv);
                                }
                                stepbuf.refill_from(row);
                                ev.stats.generated.set(self.generated as i64);
                                self.set_level(lvl);
                                if let Some(r) = self.step_holds(&s, &stepbuf, sid, ai, -1, false) {
                                    return r;
                                }
                            }
                            continue;
                        }
                        Ok(fp) => known_fp = Some(fp),
                        Err(_) => {} // reported below, as when every successor is a state
                    }
                    StateData::new(row.to_vec())
                } else {
                    self.generated += 1;
                    succs[i].clone()
                };
                ev.stats.generated.set(self.generated as i64);
                let mut in_model = true;
                let mut unseen = true;
                let mut id: i64 = -1;
                let step: R<()> = (|| {
                    self.set_level(lvl + 1);
                    for c in &m.constraints {
                        if !self.eval_pred(c, &t, None)? {
                            in_model = false;
                            break;
                        }
                    }
                    self.set_level(lvl);
                    if in_model {
                        for c in &m.action_constraints {
                            if !self.eval_pred(c, &s, Some(&t))? {
                                in_model = false;
                                break;
                            }
                        }
                    }
                    self.set_level(lvl + 1);
                    if in_model {
                        let fp = match known_fp {
                            Some(fp) => fp,
                            None => self.fingerprint(&t)?,
                        };
                        let nid = self.states.len();
                        match self.fps.put(fp, self.set_id()) {
                            None => {
                                id = nid as i64;
                                if idmode {
                                    let r = idrows.borrow();
                                    let row = r.row(i, nv).unwrap_or(&recipe_row);
                                    self.store.push_row(row, &r);
                                    self.states.push(self.empty.clone());
                                } else if let Some(st) = &mut self.ext {
                                    st.push(&t, sid as u32, ai as i32).or_else(store_failed)?;
                                    self.states.push(self.empty.clone());
                                } else if self.plans.as_ref().is_some_and(|p| p.caching_now()) {
                                    // a new state keeps canonical values (`hashcons`): shared with every
                                    // other state that has them, and found by id in the step cache
                                    self.states.push(canon_state(&t, nv));
                                } else {
                                    // (nothing would look its values up by id: interning them costs ~5%
                                    // of the search; the step cache interns a state it meets later)
                                    self.states.push(t.clone());
                                }
                                self.parent.push(sid as u32);
                                self.note_state(lvl + 1, fp);
                                self.act.push(ai as i32);
                                if record {
                                    self.succ.push(vec![]);
                                    self.succ_act.push(vec![]);
                                    if let Some(ss) = &mut self.succ_state {
                                        ss.push(vec![]);
                                    }
                                }
                                if lvl + 1 > self.depth {
                                    self.depth = lvl + 1;
                                    ev.stats.diameter.set(self.depth as i64);
                                }
                                fresh += 1;
                                ev.stats.distinct.set(self.states.len() as i64);
                                ev.stats.queue.set(self.states.len() as i64 - self.head as i64);
                            }
                            Some(ex) => {
                                unseen = false;
                                id = ex as i64;
                            }
                        }
                        if record {
                            self.succ[sid].push(id as u32);
                            self.succ_act[sid].push(ai as u32);
                            if let Some(ss) = &mut self.succ_state {
                                ss[sid].push(t.clone());
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = step {
                    // (after a failure of the state store the states of a trace cannot be read back)
                    let trace = if self.ext.as_ref().is_some_and(|st| st.failed().is_some()) { None } else { Some(self.trace_plus(sid, &t, ai, -1)) };
                    return self.error(self.describe_err(&e, true), trace);
                }
                if unseen {
                    for (ii, inv) in m.invariants.iter().enumerate() {
                        match self.eval_invariant(ii, &t) {
                            Err(e) => {
                                let mut r = self.error(format!("Evaluating invariant {} failed.\n{}", inv.name, self.describe_err(&e, false)), Some(self.trace_plus(sid, &t, ai, id)));
                                r.code = Some(2111);
                                if !in_model {
                                    r.call_stack = Some(self.nested_expressions(inv, &t, None));
                                }
                                if in_model {
                                    r.queue = r.queue.saturating_sub(1); // the new state has not been enqueued yet
                                }
                                return r;
                            }
                            Ok(false) => {
                                let mut r = self.result("invariant");
                                r.name = Some(inv.name.clone());
                                r.trace = Some(self.trace_plus(sid, &t, ai, id));
                                if in_model {
                                    r.queue = r.queue.saturating_sub(1);
                                }
                                return r;
                            }
                            Ok(true) => {}
                        }
                    }
                }
                self.set_level(lvl);
                let res = if idmode && props {
                    let r = idrows.borrow();
                    let row = r.row(i, nv).unwrap_or(&recipe_row);
                    self.step_holds_ids(&s, &|| self.fill_state(&s, &s_full, sid), Some(&t), &mut stepbuf, (&cur_ids, row, &r), |p, t| self.step_holds_one(p, &s, t, sid, ai, id, in_model && unseen))
                } else {
                    self.step_holds(&s, &t, sid, ai, id, in_model && unseen)
                };
                if let Some(r) = res {
                    return r;
                }
            }
            self.note_outdeg(fresh);
            let dead = succ_act.is_empty() && self.opts.check_deadlock;
            // state `sid` is expanded: does it complete a counterexample to a safety-shaped temporal
            // property? (par.rs: the same call in the merge.) TLC reports a deadlock first and then this.
            let mut also = None;
            if self.onfly.is_some() {
                self.sync_stats();
                match crate::liveness::expanded(self, sid, &mut |ck, i| ck.state_at(i)) {
                    Some(r) if !dead => return r,
                    Some(r) if r.status == "liveness" => also = Some(Box::new(r)),
                    _ => {}
                }
            }
            if dead {
                let mut r = self.result("deadlock");
                r.trace = Some(self.trace_to(sid));
                r.also = also;
                return r;
            }
            if self.lean {
                if idmode {
                    self.store.release(sid + 1);
                } else {
                    self.states[sid] = self.empty.clone();
                }
            }
            if sid & 1023 == 0 {
                let now = ev.host.borrow().now_ms();
                if now - self.last_progress > progress_interval() {
                    self.last_progress = now;
                    events.progress(self.depth, self.generated, self.states.len() as u64, (self.states.len() - self.head) as u64);
                }
            }
        }
        self.sync_stats();
        self.result("ok")
    }
}

/// Milliseconds between two progress reports: TLC's minute, or EVERYSTATE_PROGRESS_MS (for tests).
pub(crate) fn progress_interval() -> f64 {
    static MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("EVERYSTATE_PROGRESS_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(60000.0))
}
