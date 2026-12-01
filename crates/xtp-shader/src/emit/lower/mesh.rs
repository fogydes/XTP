//! Mesh programs: the output counts, the initial primitive for each lane,
//! the thread index in the group, and what a console wave64
//! program needs on a host without 64-lane waves. Backlog G2 (merged ES +
//! GS as one mesh shader) and L4.
//!
//! # Wave64 programs on 32-lane hosts
//!
//! D3D12 gives a mesh shader no wave size to ask for, so a console wave64
//! program may run in host waves of 32 (NVIDIA) or fewer (WARP). Its lanes
//! are numbered from the flat thread id whatever the host's waves are
//! (console lane = id % 64, console wave = id / 64: `lane_index`, the
//! merged wave info), and mesh code reads no other lanes but within quads.
//! What still depends on whole console waves:
//!
//! * `v_readfirstlane_b32`: a value proven the same in every lane of the
//!   console wave ([`super::uniform`]) is each lane's own (`valu.rs`); the
//!   others need the console wave's first lane, which the host wave may not
//!   hold: they go through group-shared memory between group barriers
//!   (`mesh_first_lane`), where every lane of the group runs the block;
//! * group barriers: on the console a wave reaches `s_barrier` whatever
//!   its EXEC, here each lane only on its own path, and a host wave that
//!   never gets there hangs the GPU; each barrier the lowering keeps must
//!   be in a block every lane of the group runs as often as the others;
//! * LDS a group of one console wave shares: the console compiler leaves
//!   out the barriers between its lanes, which two host waves need;
//! * LDS order within a console wave of a larger group: one wave's `ds_*`
//!   instructions run in order on the console, so a lane may read another
//!   lane's write (or write after its read) with no `s_barrier` between,
//!   where two host waves race. A program with an LDS read after a write,
//!   or a write after a read, on a path of the console's flow with no
//!   group barrier the lowering keeps between them, is refused
//!   (`mesh_lds_unordered`). None of BTP 6's mesh programs has one: each
//!   of the five with LDS writes it all, crosses one barrier, then reads
//!   (`docs/analysis/mesh-wave64.md`). Two writes are not ordered against
//!   each other: two lanes writing one dword with no barrier between race
//!   in the HLSL program already.
//!
//! The output counts need nothing: they are the declared maxima, set once
//! in the entry block for the whole group (`mesh_prologue`).

use std::collections::{HashMap, HashSet};

use super::mask::reads_mask_as_data;
use super::uniform::{Level, Uniformity};
use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Cast, Rmw, V, pred};
use crate::emit::wave::{Op, Shape};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Reg, Value};
use crate::native::StageIo;
use crate::structure::Bool;

/// Proven value-waterfall loops in a mesh shader: each loop selects one value
/// at a time (`v_readfirstlane_b32` or integer `WaveActiveMin`/`WaveActiveMax`),
/// compares lanes against it, runs read-only per-lane work (such as `v_movrels`
/// / `v_movreld` VGPR indexing) strictly under the matching lanes, and retries
/// the remaining lanes until empty. Collapsing the pick to each lane's own
/// value and the compare to true executes every lane once with the exact same
/// result, without cross-lane exchanges or group barriers.
#[derive(Default)]
pub(super) struct ValueWaterfall {
    /// Matched `v_cmp_eq` / `v_cmpx_eq` instructions `(block, inst)`.
    pub compares: HashSet<(usize, usize)>,
    /// `v_readfirstlane_b32` output values lowered as their source VGPR.
    pub reads: HashSet<Value>,
    /// Whole-wave `Min`/`Max` output values lowered as their source VGPR.
    pub reductions: HashMap<Value, Value>,
}

/// A wave64 mesh program's first-lane read of a value that may differ
/// between the lanes of its console wave, in a block that lanes of the
/// group reach differently, on a host without 64-lane waves.
pub(super) const MESH_FIRST_LANE: Why = "a first-lane read of a value lanes may hold differently, where lanes of a wave64 mesh group branch differently, on a host without 64-lane waves";

/// A wave64 mesh program whose LDS leaves no room for the slots of its
/// first-lane reads (two dwords per console wave), or would read them.
pub(super) const MESH_NO_ROOM: Why = "LDS that leaves no room for the first-lane reads of a wave64 mesh program, on a host without 64-lane waves";

/// D3D12's limit on a mesh shader's group-shared memory (28 KiB).
pub(super) const MESH_LDS_DWORDS: u32 = 28 * 1024 / 4;

/// A wave64 mesh program's group barrier in a block that lanes of the group
/// reach differently (or a different number of times), on a host without
/// 64-lane waves.
pub(super) const MESH_BARRIER: Why = "a group barrier lanes of a wave64 mesh group reach differently, on a host without 64-lane waves";

/// A wave64 mesh program whose group is one console wave of more lanes than
/// the host's smallest wave, with LDS, on a host without 64-lane waves.
pub(super) const MESH_LDS_IN_ONE_WAVE: Why =
    "LDS shared within one wave64 mesh wave, on a host without 64-lane waves";

/// A wave64 mesh program of several console waves whose LDS accesses only
/// its console waves order (see the module notes), on a host without
/// 64-lane waves.
pub(super) const MESH_LDS_ORDER: Why = "LDS read after a write, or written after a read, with no group barrier between, in a wave64 mesh program on a host without 64-lane waves";

/// An LDS access's kinds ([`lds_kinds`]).
const READS: u8 = 1;
const WRITES: u8 = 2;

/// What `inst` does to the program's LDS: reads it, writes it, or both
/// (atomics, exchanges, GWS and counters); 0 for no access (swizzles and
/// permutes move data between lanes, not through LDS).
fn lds_kinds(inst: &crate::ir::Inst) -> u8 {
    let n = inst.name();
    match inst.fields {
        crate::gfx10::Fields::Buffer { lds: true, .. } => WRITES,
        crate::gfx10::Fields::Ds { .. } => {
            if n.starts_with("ds_swizzle") || n.contains("permute") || n == "ds_nop" {
                0
            } else if n.starts_with("ds_read") {
                READS
            } else if n.starts_with("ds_write") {
                WRITES
            } else {
                READS | WRITES
            }
        }
        _ => 0,
    }
}

impl<'a> Lower<'a> {
    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane starts with
    // a degenerate primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    // shortcut: D3D12 limits a mesh shader's outputs to 32 KiB (vertex
    // scalars × maximum vertices plus primitive scalars × maximum
    // primitives, 4 bytes each), which `dxil.dll` checks and the host's
    // driver does not. 53 of BTP 6's mesh programs (character skin and
    // transform programs, groups of 128 lanes, 128 vertices, 65 to 71
    // scalars a vertex) are declared past it, 33,280 to 36,352 bytes. The
    // maxima are the group's lanes, one vertex each, so they cannot shrink;
    // 25 to 34 of those scalars are 16-bit values, which declared two per
    // dword would fit, the pixel programs that read them unpacking them
    // (both stages' signatures change together). They are translated, not
    // refused: what they draw is right on the drivers that take them.
    // `xtp shader-survey` counts them (its `mesh outputs` line).
    pub(super) fn mesh_prologue(&mut self, mesh: crate::emit::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        self.uniform = Some(Uniformity::of(self.x));
        self.value_waterfall = self.find_value_waterfalls();
        if self.mesh_halves() {
            self.mesh_waves_kept()?;
        }
        let e = self.s.entry;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let slot = self.s.m.local_i32(e);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, slot, zero);
        self.mesh_primitive = Some(slot);
        Ok(())
    }

    /// Mesh: whether this is a console wave64 program on a host whose
    /// waves may hold part of a console wave only (no 64-lane waves).
    pub(super) fn mesh_halves(&self) -> bool {
        self.s.mesh.is_some() && self.x.native.wave64 && !self.x.target.runs(64)
    }

    /// Mesh, on a host without 64-lane waves: refuses what needs whole
    /// console waves besides first-lane reads (see the module notes).
    fn mesh_waves_kept(&self) -> Result<(), Why> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return Ok(());
        };
        // A group no larger than the host's smallest wave is one host wave,
        // whose LDS accesses run in order as the console's do.
        let split = ms.threads > self.x.target.lanes_min;
        if ms.lds_bytes > 0 && split && ms.threads <= 64 {
            return Err(MESH_LDS_IN_ONE_WAVE);
        }
        if split && self.mesh_lds_unordered() {
            return Err(MESH_LDS_ORDER);
        }
        let uniform = self.uniform.as_ref().expect("analysed");
        let p = self.x.p;
        let divergent = (0..p.blocks.len()).find(|&b| {
            !self.no_barrier.contains(&b)
                && p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier")
                && uniform.control(b) != Level::Group
        });
        match divergent {
            Some(_) => Err(MESH_BARRIER),
            None => Ok(()),
        }
    }

    /// Mesh: whether an LDS access may follow one of the other kind (a
    /// read after a write, a write after a read) with no group barrier the
    /// lowering keeps between them. Over the program's own edges: the
    /// console's flow, which runs both sides of a branch its lanes take
    /// apart, one after the other, and follows back edges into the next
    /// iteration. Per block on entry: the kinds of access since the last
    /// kept barrier, on any path there.
    fn mesh_lds_unordered(&self) -> bool {
        let p = self.x.p;
        let kept = |b: usize, i: &crate::ir::Inst| {
            i.name() == "s_barrier" && !self.no_barrier.contains(&b)
        };
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut entry = vec![0u8; p.blocks.len()];
        let mut unordered = false;
        loop {
            let mut changed = false;
            for &b in &order {
                let mut since = entry[b];
                for inst in &p.blocks[b].insts {
                    if kept(b, inst) {
                        since = 0;
                        continue;
                    }
                    let k = lds_kinds(inst);
                    unordered |= k & READS != 0 && since & WRITES != 0
                        || k & WRITES != 0 && since & READS != 0;
                    since |= k;
                }
                for t in p.blocks[b].exit.successors() {
                    if entry[t] | since != entry[t] {
                        entry[t] |= since;
                        changed = true;
                    }
                }
            }
            if !changed {
                return unordered;
            }
        }
    }

    /// Mesh: whether the `v_readfirstlane_b32` writing `w` reads a value
    /// the same in every lane of its console wave ([`super::uniform`]).
    pub(super) fn mesh_first_lane_uniform(&self, w: Option<crate::ir::Value>) -> bool {
        let level = w.and_then(|w| self.uniform.as_ref()?.first_lane(w));
        level.is_some_and(|l| l <= Level::Wave)
    }

    /// Mesh, on a host without 64-lane waves: `x` of the first lane in
    /// EXEC of this lane's console wave (lane 0 when none), through
    /// group-shared memory. `active`: the lane's EXEC bit here, `None`
    /// when every lane that reaches the instruction has it.
    ///
    /// Every lane of the group must get here as often as the others: the
    /// exchange is between group barriers ([`Uniformity::control`]). With
    /// every lane active, the first lane is the console wave's lane 0,
    /// which stores `x` for its wave: one barrier, then all read, then one
    /// more before the slot can change. Otherwise lane 0 empties its wave's
    /// slot, the active lanes take its minimum with their lane, and the
    /// lane found (lane 0 when none) stores `x`: four barriers. The slots
    /// are two dwords per console wave ([`Self::mesh_slots`]).
    pub(super) fn mesh_first_lane(&mut self, x: V, active: Option<V>) -> Result<V, Why> {
        let uniform = self.uniform.as_ref().expect("analysed");
        if uniform.control(self.cur_ir) != Level::Group {
            return Err(MESH_FIRST_LANE);
        }
        let slots = self.mesh_slots()?;
        let c = self.cur;
        let flat = self.mesh_thread();
        let (k6, k63, one, zero) = (
            self.s.m.i32(6),
            self.s.m.i32(63),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let wave = self.s.m.bin(c, Bin::LShr, flat, k6);
        let lane = self.s.m.bin(c, Bin::And, flat, k63);
        let first = self.s.m.bin(c, Bin::Shl, wave, one);
        let value = self.s.m.bin(c, Bin::Add, first, one);
        let first = self.s.m.element(c, slots, first);
        let value = self.s.m.element(c, slots, value);
        let lead = self.s.m.cmp(c, pred::EQ, lane, zero);
        let owner = match active {
            None => lead,
            Some(on) => {
                let none = self.s.m.i32(u32::MAX);
                let at = self.begin_guarded(Some(lead));
                self.s.m.store(self.cur, first, none);
                self.end_guarded(at, &[]);
                self.group_sync();
                let at = self.begin_guarded(Some(on));
                self.s.m.atomic(self.cur, Rmw::UMin, first, lane);
                self.end_guarded(at, &[]);
                self.group_sync();
                let c = self.cur;
                let f = self.s.m.load(c, first);
                let empty = self.s.m.cmp(c, pred::EQ, f, none);
                let f = self.s.m.select(c, empty, zero, f);
                self.s.m.cmp(c, pred::EQ, lane, f)
            }
        };
        let at = self.begin_guarded(Some(owner));
        self.s.m.store(self.cur, value, x);
        self.end_guarded(at, &[]);
        self.group_sync();
        let r = self.s.m.load(self.cur, value);
        // No lane stores the slot again before every lane has read it.
        self.group_sync();
        Ok(r)
    }

    /// Ballot by console thread number, including on hosts with waves
    /// smaller than 32 or a different assignment of threads to waves.
    pub(super) fn mesh_ballot(&mut self, block: usize, at: usize, bit: V) -> Result<(V, V), Why> {
        if self.uniform.as_ref().expect("analysed").control(block) != Level::Group {
            return Err("a numeric mesh mask defined where the group can diverge");
        }
        // A translator-inserted loop limit can return early before this
        // rendezvous, even if the original control flow reconverges here.
        if !self.counters.is_empty() {
            let mut before = vec![block];
            let mut seen = std::collections::HashSet::new();
            while let Some(b) = before.pop() {
                if self.counters.contains_key(&b) {
                    return Err("a numeric mesh mask reachable from a loop");
                }
                if seen.insert(b) {
                    before.extend(&self.x.p.blocks[b].preds);
                }
            }
        }
        let slots = self.mesh_slots()?;
        let flat = self.mesh_thread();
        let (zero, one, five, k31) = (
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(5),
            self.s.m.i32(31),
        );
        let stride = self.s.m.i32(self.wave().trailing_zeros());
        let wave = self.s.m.bin(at, Bin::LShr, flat, stride);
        let base = self.s.m.bin(at, Bin::Shl, wave, one);
        let upper = self.s.m.bin(at, Bin::Add, base, one);
        let lo = self.s.m.element(at, slots, base);
        let hi = self.s.m.element(at, slots, upper);
        self.s.m.atomic(at, Rmw::Xchg, lo, zero);
        self.s.m.atomic(at, Rmw::Xchg, hi, zero);
        self.group_sync_at(at);

        let within = self.s.m.bin(at, Bin::And, flat, k31);
        let flag = self.s.m.bin(at, Bin::Shl, one, within);
        let flag = self.s.m.select(at, bit, flag, zero);
        let half = if self.x.native.wave64 {
            let row = self.s.m.bin(at, Bin::LShr, flat, five);
            self.s.m.bin(at, Bin::And, row, one)
        } else {
            zero
        };
        let word = self.s.m.bin(at, Bin::Add, base, half);
        let dst = self.s.m.element(at, slots, word);
        self.s.m.atomic(at, Rmw::Or, dst, flag);
        self.group_sync_at(at);
        let words = (self.s.m.load(at, lo), self.s.m.load(at, hi));
        self.group_sync_at(at);
        Ok(words)
    }

    /// Mesh: the group-shared slots of first-lane reads, ballots and atomic
    /// wave reductions, two dwords per console wave, made on first use
    /// ([`Lower::xchg`], which only the compute halves' exchange uses
    /// otherwise). Counted in `shared_extra` so `lds_dwords` stays the
    /// program's own LDS size.
    fn mesh_slots(&mut self) -> Result<V, Why> {
        if let Some(g) = self.xchg {
            return Ok(g);
        }
        let StageIo::Ms(ms) = &self.x.native.io else {
            unreachable!("mesh")
        };
        let waves = ms.threads.div_ceil(self.wave());
        let g = self.alloc_mesh_shared("first_lane", 2 * waves)?;
        self.xchg = Some(g);
        Ok(g)
    }

    /// Mesh: the per-thread group-shared scratch array (`threads` dwords) for
    /// float tree reductions and prefix sums.
    fn mesh_red_slots(&mut self) -> Result<V, Why> {
        if let Some(g) = self.mesh_red {
            return Ok(g);
        }
        let StageIo::Ms(ms) = &self.x.native.io else {
            unreachable!("mesh")
        };
        let g = self.alloc_mesh_shared("wave_red", ms.threads)?;
        self.mesh_red = Some(g);
        Ok(g)
    }

    /// Allocates a group-shared `[dwords x i32]` global for a mesh shader,
    /// checking DXIL's 28 KiB limit and accounting for its bytes in
    /// `shared_extra` without changing `lds_dwords` for programs that use LDS.
    fn alloc_mesh_shared(&mut self, name: &str, dwords: u32) -> Result<V, Why> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            unreachable!("mesh")
        };
        let own = ms.lds_bytes.div_ceil(4);
        let has_ds = self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i.fields, Fields::Ds { .. })
                && !i.name().starts_with("ds_swizzle")
                && i.name() != "ds_bpermute_b32"
        });
        let own_emitted = if has_ds { own } else { 0 };
        let used = own_emitted + self.s.shared_extra / 4;
        if used + dwords > MESH_LDS_DWORDS {
            return Err(MESH_NO_ROOM);
        }
        if !has_ds {
            // LDS the program allocates but never accesses has no array.
            self.s.lds_dwords = 0;
        } else if own > 0 {
            self.s.lds();
        }
        let arr = self.s.m.array(dwords, self.s.t.i32);
        let g = self.s.m.global(name, arr, 3);
        self.s.shared_extra += dwords * 4;
        Ok(g)
    }

    /// Mesh: `Shape::CountHi` (high word of the f64 count of set lanes in this
    /// console wave) through group-shared memory when every lane of the group
    /// runs the block.
    pub(super) fn mesh_count_hi(&mut self, mask: Value) -> Result<V, Why> {
        if self
            .uniform
            .as_ref()
            .expect("analysed")
            .control(self.cur_ir)
            != Level::Group
        {
            return Err("a wave reduction in a mesh shader");
        }
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let c = self.cur;
        let on = self.active_mask(mask, m, c)?;
        let slots = self.mesh_slots()?;
        let flat = self.mesh_thread();
        let shift = self.s.m.i32(self.wave().trailing_zeros());
        let lmask = self.s.m.i32(self.wave() - 1);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let wave = self.s.m.bin(c, Bin::LShr, flat, shift);
        let lane = self.s.m.bin(c, Bin::And, flat, lmask);
        let slot_idx = self.s.m.bin(c, Bin::Shl, wave, one);
        let slot = self.s.m.element(c, slots, slot_idx);
        let lead = self.s.m.cmp(c, pred::EQ, lane, zero);
        let at = self.begin_guarded(Some(lead));
        self.s.m.store(self.cur, slot, zero);
        self.end_guarded(at, &[]);
        self.group_sync();
        let at = self.begin_guarded(Some(on));
        self.s.m.atomic(self.cur, Rmw::Add, slot, one);
        self.end_guarded(at, &[]);
        self.group_sync();
        let c = self.cur;
        let count = self.s.m.load(c, slot);
        self.group_sync();
        let c = self.cur;
        let f = self.s.m.cast(c, Cast::UiToFp, count, self.s.t.f32);
        let bits = self.as_int(f);
        let three = self.s.m.i32(3);
        let upper = self.s.m.bin(c, Bin::LShr, bits, three);
        let bias = self.s.m.i32((1023 - 127) << 20);
        let upper = self.s.m.bin(c, Bin::Add, upper, bias);
        let empty = self.s.m.cmp(c, pred::EQ, count, zero);
        Ok(self.s.m.select(c, empty, zero, upper))
    }

    /// Mesh: exact console-wave reduction or prefix sum through group-shared
    /// memory when every lane of the group reaches this block (`Level::Group`),
    /// independent of the host's wave size.
    pub(super) fn mesh_wave_reduction(
        &mut self,
        op: Op,
        src: Value,
        mask: Value,
        ident: u32,
        prefix: Option<bool>,
    ) -> Result<V, Why> {
        if self
            .uniform
            .as_ref()
            .expect("analysed")
            .control(self.cur_ir)
            != Level::Group
        {
            return Err("a wave reduction in a mesh shader");
        }
        if prefix.is_some() && !matches!(op, Op::AddU | Op::AddF) {
            return Err("a wave prefix of an operation other than a sum");
        }
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let c = self.cur;
        let on = self.active_mask(mask, m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        if let Some(inclusive) = prefix {
            let masked = self.s.m.select(c, on, x, id);
            return self.mesh_prefix(op, masked, id, inclusive);
        }
        let rmw = match op {
            Op::AddU => Some(Rmw::Add),
            Op::MinU => Some(Rmw::UMin),
            Op::MaxU => Some(Rmw::UMax),
            Op::MinI => Some(Rmw::Min),
            Op::MaxI => Some(Rmw::Max),
            Op::Or => Some(Rmw::Or),
            Op::And => Some(Rmw::And),
            Op::Xor => Some(Rmw::Xor),
            Op::AddF | Op::MinF | Op::MaxF => None,
        };
        if let Some(rmw) = rmw {
            let slots = self.mesh_slots()?;
            let c = self.cur;
            let flat = self.mesh_thread();
            let shift = self.s.m.i32(self.wave().trailing_zeros());
            let lmask = self.s.m.i32(self.wave() - 1);
            let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
            let wave = self.s.m.bin(c, Bin::LShr, flat, shift);
            let lane = self.s.m.bin(c, Bin::And, flat, lmask);
            let slot_idx = self.s.m.bin(c, Bin::Shl, wave, one);
            let slot = self.s.m.element(c, slots, slot_idx);
            let lead = self.s.m.cmp(c, pred::EQ, lane, zero);
            let at = self.begin_guarded(Some(lead));
            self.s.m.store(self.cur, slot, id);
            self.end_guarded(at, &[]);
            self.group_sync();
            let at = self.begin_guarded(Some(on));
            self.s.m.atomic(self.cur, rmw, slot, x);
            self.end_guarded(at, &[]);
            self.group_sync();
            let r = self.s.m.load(self.cur, slot);
            self.group_sync();
            return Ok(r);
        }
        let masked = self.s.m.select(c, on, x, id);
        self.mesh_active_float(op, masked)
    }

    /// Mesh: parallel tree reduction in group-shared memory for float ops
    /// (`AddF`, `MinF`, `MaxF`), exact for every group size up to 128.
    fn mesh_active_float(&mut self, op: Op, masked: V) -> Result<V, Why> {
        let scratch = self.mesh_red_slots()?;
        let threads = self.s.threads.expect("mesh")[0];
        let wave = self.wave();
        let c = self.cur;
        let flat = self.mesh_thread();
        let lmask = self.s.m.i32(wave - 1);
        let lane = self.s.m.bin(c, Bin::And, flat, lmask);
        let mine = self.s.m.element(c, scratch, flat);
        self.s.m.store(c, mine, masked);
        self.group_sync();
        let limit = self.s.m.i32(threads);
        let mut stride = wave / 2;
        while stride > 0 {
            if stride < threads {
                let c = self.cur;
                let ks = self.s.m.i32(stride);
                let in_half = self.s.m.cmp(c, pred::IULT, lane, ks);
                let partner = self.s.m.bin(c, Bin::Add, flat, ks);
                let in_group = self.s.m.cmp(c, pred::IULT, partner, limit);
                let active = self.s.m.bin(c, Bin::And, in_half, in_group);
                let at = self.begin_guarded(Some(active));
                let cur = self.cur;
                let a = self.s.m.load(cur, mine);
                let partner_ptr = self.s.m.element(cur, scratch, partner);
                let b = self.s.m.load(cur, partner_ptr);
                let (fa, fb) = (self.as_float(a), self.as_float(b));
                let combined = match op {
                    Op::AddF => self.s.m.bin(self.cur, Bin::Add, fa, fb),
                    Op::MinF => self.max_min(false, fa, fb),
                    Op::MaxF => self.max_min(true, fa, fb),
                    _ => unreachable!(),
                };
                let bits = self.as_int(combined);
                self.s.m.store(self.cur, mine, bits);
                self.end_guarded(at, &[]);
                self.group_sync();
            }
            stride /= 2;
        }
        let c = self.cur;
        let wmask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(c, Bin::And, flat, wmask);
        let root = self.s.m.element(c, scratch, base);
        let r = self.s.m.load(c, root);
        self.group_sync();
        Ok(r)
    }

    /// Mesh: Hillis-Steele prefix sum (`AddU` or `AddF`, inclusive or
    /// exclusive) over each console wave in group-shared memory.
    fn mesh_prefix(&mut self, op: Op, masked: V, ident: V, inclusive: bool) -> Result<V, Why> {
        let scratch = self.mesh_red_slots()?;
        let threads = self.s.threads.expect("mesh")[0];
        let wave = self.wave();
        let c = self.cur;
        let flat = self.mesh_thread();
        let lmask = self.s.m.i32(wave - 1);
        let lane = self.s.m.bin(c, Bin::And, flat, lmask);
        let mine = self.s.m.element(c, scratch, flat);
        self.s.m.store(c, mine, masked);
        self.group_sync();
        let mut acc = masked;
        let mut stride = 1u32;
        while stride < wave && stride < threads {
            let c = self.cur;
            let ks = self.s.m.i32(stride);
            let take = self.s.m.cmp(c, pred::IUGE, lane, ks);
            let prev = self.s.m.bin(c, Bin::Sub, flat, ks);
            let safe = self.s.m.select(c, take, prev, flat);
            let ptr = self.s.m.element(c, scratch, safe);
            let other = self.s.m.load(c, ptr);
            let sum = if op == Op::AddF {
                let (fa, fb) = (self.as_float(acc), self.as_float(other));
                let s = self.s.m.bin(c, Bin::Add, fa, fb);
                self.as_int(s)
            } else {
                self.s.m.bin(c, Bin::Add, acc, other)
            };
            acc = self.s.m.select(c, take, sum, acc);
            self.group_sync();
            self.s.m.store(self.cur, mine, acc);
            self.group_sync();
            stride *= 2;
        }
        if inclusive {
            return Ok(acc);
        }
        let c = self.cur;
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let has_prev = self.s.m.cmp(c, pred::IUGT, lane, zero);
        let prev = self.s.m.bin(c, Bin::Sub, flat, one);
        let safe = self.s.m.select(c, has_prev, prev, flat);
        let ptr = self.s.m.element(c, scratch, safe);
        let val = self.s.m.load(c, ptr);
        let r = self.s.m.select(c, has_prev, val, ident);
        self.group_sync();
        Ok(r)
    }

    /// Proves value-waterfall loops in a mesh shader (see [`ValueWaterfall`]).
    fn find_value_waterfalls(&self) -> ValueWaterfall {
        let p = self.x.p;
        let st = self.x.st;
        let mask_joins = super::mask::mask_word_joins(st, p);
        let n = p.blocks.len();
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            rpo[b] = k;
        }
        // Back edges to each header.
        let mut latches: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &order {
            for t in p.blocks[b].exit.successors() {
                if rpo[t] != usize::MAX && rpo[t] <= rpo[b] {
                    latches.entry(t).or_default().push(b);
                }
            }
        }
        if latches.is_empty() {
            return ValueWaterfall::default();
        }
        let mut defs: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut readers: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        let mut live: HashSet<Value> = HashSet::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    defs.insert(w, (b, i));
                }
                for &(_, r) in &inst.reads {
                    readers.entry(r).or_default().push((b, i));
                    live.insert(r);
                }
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for block in &p.blocks {
                for phi in &block.phis {
                    if live.contains(&phi.value) {
                        for &a in &phi.args {
                            changed |= live.insert(a);
                        }
                    }
                }
            }
        }
        // Only phis whose values are live count as uses: dead SSA join phis
        // after a divergent branch do not cause a loop scalar to escape.
        let mut phi_users: HashMap<Value, Vec<usize>> = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        phi_users.entry(a).or_default().push(b);
                    }
                }
            }
        }
        let unwrap_copy = |mut v: Value| -> Value {
            for _ in 0..16 {
                let Some(&(b, i)) = defs.get(&v) else {
                    break;
                };
                if st.guards[b][i].is_some() {
                    break;
                }
                let inst = &p.blocks[b].insts[i];
                let next = match (inst.name(), &inst.fields) {
                    ("s_mov_b32", Fields::Sop { src, .. }) => match src.first() {
                        Some(&Operand::Scalar { code, .. }) if code != crate::gfx10::NULL => {
                            inst.read(Reg::S(code))
                        }
                        _ => None,
                    },
                    ("v_mov_b32", Fields::Valu(f))
                        if f.abs == 0
                            && f.neg == 0
                            && !f.clamp
                            && f.omod == 0
                            && f.sdwa.is_none()
                            && f.dpp.is_none() =>
                    {
                        match f.src.first() {
                            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some(next) = next else { break };
                v = next;
            }
            v
        };
        let mask_of = |inst: &Inst, code: u8| -> Option<Bool> {
            let lo = inst.write(Reg::S(code))?;
            let hi = if p.wave64 {
                Some(inst.write(Reg::S(code + 1))?)
            } else {
                None
            };
            st.mask_bits(lo, hi)
        };
        let exec_of =
            |b: usize, i: usize| -> Option<Bool> { st.execs[b].get(i).copied().flatten() };
        let meet = |b: usize, conds: &[(Bool, bool)]| -> bool {
            st.bools.meet(conds) && {
                let mut all = Vec::with_capacity(conds.len() + 1);
                all.push((st.reach[b], true));
                all.extend_from_slice(conds);
                st.bools.meet(&all)
            }
        };
        let is_mask_or_ctrl = |r: Reg, v: Value| -> bool {
            matches!(r, Reg::Scc)
                || matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || st.masks.contains_key(&v)
                || st.highs.contains_key(&v)
        };

        let mut out = ValueWaterfall::default();
        for (&h, header_latches) in &latches {
            // Single-latch loop whose latch exits on `s_cbranch_execnz` back to `h`.
            let [latch] = header_latches[..] else {
                continue;
            };
            let latch_blk = &p.blocks[latch];
            let Some(last) = latch_blk.insts.last() else {
                continue;
            };
            let Exit::Branch { taken, not_taken } = latch_blk.exit else {
                continue;
            };
            if taken != h || not_taken == h || last.name() != "s_cbranch_execnz" {
                continue;
            }
            // Natural loop body.
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut work = vec![latch];
            while let Some(b) = work.pop() {
                if in_loop[b] || rpo[b] == usize::MAX {
                    continue;
                }
                in_loop[b] = true;
                work.extend(p.blocks[b].preds.iter().copied());
            }
            if in_loop[not_taken] {
                continue;
            }
            // No nested back-edges, no early exits (`s_endpgm`/indirect), no
            // non-header entries, and no exits other than latch -> not_taken.
            let clean_cfg = (0..n).filter(|&b| in_loop[b]).all(|b| {
                !matches!(p.blocks[b].exit, Exit::End | Exit::Indirect)
                    && (b == h
                        || p.blocks[b]
                            .preds
                            .iter()
                            .all(|&q| rpo[q] == usize::MAX || in_loop[q]))
                    && p.blocks[b].exit.successors().into_iter().all(|t| {
                        b == latch && (t == not_taken || t == h) || in_loop[t] && rpo[t] > rpo[b]
                    })
            });
            if !clean_cfg {
                continue;
            }
            // Candidate waterfall picks in `h`: `v_readfirstlane_b32` or integer Min/Max sections.
            // (val, src_vgpr, remaining_exec, def_end_index, section_start_if_reduction)
            let mut cands: Vec<(Value, Value, Bool, usize, Option<usize>)> = Vec::new();
            let h_insts = &p.blocks[h].insts;
            for (i, inst) in h_insts.iter().enumerate() {
                if inst.name() == "v_readfirstlane_b32"
                    && let Fields::Valu(f) = &inst.fields
                    && f.sdwa.is_none()
                    && f.dpp.is_none()
                    && let (Some(&(Reg::S(_), w)), Some(&Operand::Vector { reg, .. })) =
                        (inst.writes.first(), f.src.first())
                    && let Some(src_v) = inst.read(Reg::V(reg))
                    && let Some(rem) = exec_of(h, i)
                {
                    cands.push((w, src_v, rem, i, None));
                }
            }
            if let Some(secs) = self.sections.get(&h) {
                for (&start, sec) in secs {
                    let Some(rem) = exec_of(h, start) else {
                        continue;
                    };
                    for (&w, &sh) in &sec.shapes {
                        if let Shape::Active(
                            Op::MinU | Op::MaxU | Op::MinI | Op::MaxI,
                            src_v,
                            mask_v,
                            _,
                        ) = sh
                            && st.masks.get(&mask_v) == Some(&rem)
                        {
                            cands.push((w, src_v, rem, sec.end, Some(start)));
                        }
                    }
                    for (&w, &sh) in &sec.reads {
                        if let Shape::Active(
                            Op::MinU | Op::MaxU | Op::MinI | Op::MaxI,
                            src_v,
                            mask_v,
                            _,
                        ) = sh
                            && st.masks.get(&mask_v) == Some(&rem)
                            && let Some(&(rb, ri)) = defs.get(&w)
                            && rb == h
                        {
                            cands.push((w, src_v, rem, ri, Some(start)));
                        }
                    }
                }
            }
            if cands.is_empty() {
                continue;
            }
            // Match equality compares in `h` against the candidates.
            let mut cmp_sites: Vec<(usize, Bool, Vec<usize>)> = Vec::new();
            for (i, inst) in h_insts.iter().enumerate() {
                let Fields::Valu(f) = &inst.fields else {
                    continue;
                };
                let Some(ty) = inst
                    .name()
                    .strip_prefix("v_cmp_eq_")
                    .or_else(|| inst.name().strip_prefix("v_cmpx_eq_"))
                else {
                    continue;
                };
                let dwords = match ty {
                    "u32" | "i32" => 1,
                    "u64" | "i64" => 2,
                    _ => continue,
                };
                if f.abs != 0 || f.neg != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                    continue;
                }
                let pair = |first: &Operand, own: &Operand| -> Option<Vec<usize>> {
                    let (&Operand::Scalar { code, .. }, &Operand::Vector { reg, .. }) =
                        (first, own)
                    else {
                        return None;
                    };
                    (0..dwords)
                        .map(|k| {
                            let sv = unwrap_copy(inst.read(Reg::S(code + k))?);
                            let lv = unwrap_copy(inst.read(Reg::V(reg + k))?);
                            cands
                                .iter()
                                .position(|c| c.0 == sv && c.3 < i && unwrap_copy(c.1) == lv)
                        })
                        .collect()
                };
                let (Some(a), Some(c)) = (f.src.first(), f.src.get(1)) else {
                    continue;
                };
                let Some(indices) = pair(a, c).or_else(|| pair(c, a)) else {
                    continue;
                };
                let code = if inst.name().starts_with("v_cmpx_") {
                    EXEC
                } else if let Some(Operand::Scalar { code, .. }) = f.dst {
                    code
                } else {
                    continue;
                };
                let Some(matched) = mask_of(inst, code) else {
                    continue;
                };
                cmp_sites.push((i, matched, indices));
            }
            if cmp_sites.is_empty() {
                continue;
            }
            let remaining = cands[cmp_sites[0].2[0]].2;
            if exec_of(h, 0) != Some(remaining) {
                continue;
            }
            if cmp_sites
                .iter()
                .any(|(_, _, idxs)| idxs.iter().any(|&k| cands[k].2 != remaining))
            {
                continue;
            }
            let Some(retry) = exec_of(latch, latch_blk.insts.len() - 1) else {
                continue;
            };
            let last_cmp = cmp_sites.iter().map(|c| c.0).max().unwrap_or(0);
            // Find `selected`: the narrowed EXEC after the compares that equals
            // `remaining & /\ matched` and whose complement in `remaining` is `retry`.
            let valid_selected = |sel: Bool| -> bool {
                if meet(h, &[(sel, true), (remaining, false)]) {
                    return false;
                }
                let mut req = Vec::with_capacity(cmp_sites.len() + 2);
                req.push((remaining, true));
                for &(_, m, _) in &cmp_sites {
                    if meet(h, &[(sel, true), (m, false)]) {
                        return false;
                    }
                    req.push((m, true));
                }
                req.push((sel, false));
                if meet(h, &req) {
                    return false;
                }
                !meet(latch, &[(retry, true), (remaining, false)])
                    && !meet(latch, &[(retry, true), (sel, true)])
                    && !meet(latch, &[(remaining, true), (sel, false), (retry, false)])
            };
            let mut selected = None;
            for i in last_cmp + 1..h_insts.len() {
                if let Some(e) = exec_of(h, i)
                    && e != remaining
                    && valid_selected(e)
                {
                    selected = Some(e);
                    break;
                }
            }
            if selected.is_none() {
                'search: for b in (0..n).filter(|&b| in_loop[b] && b != h) {
                    for i in 0..p.blocks[b].insts.len() {
                        if let Some(e) = exec_of(b, i)
                            && e != remaining
                            && valid_selected(e)
                        {
                            selected = Some(e);
                            break 'search;
                        }
                    }
                }
            }
            let Some(selected) = selected else {
                continue;
            };

            let matched_cands: HashSet<usize> = cmp_sites
                .iter()
                .flat_map(|(_, _, idxs)| idxs.iter().copied())
                .collect();
            let matched_vals: HashSet<Value> = matched_cands.iter().map(|&k| cands[k].0).collect();
            let matched_cmps: HashSet<(usize, usize)> =
                cmp_sites.iter().map(|&(i, _, _)| (h, i)).collect();
            let matched_secs: HashSet<usize> =
                matched_cands.iter().filter_map(|&k| cands[k].4).collect();
            // Multiple `v_readfirstlane_b32` picks under the same `remaining`
            // all read from the same first active lane, so at least that lane
            // matches all compares. A `Min`/`Max` pick only guarantees a match
            // when it is the sole pick (two independent extrema need not come
            // from the same lane).
            if !matched_secs.is_empty() && matched_cands.len() > 1 {
                continue;
            }
            // No live loop-carried non-mask scalar or SCC phi at the header:
            // its value would differ between passes on the console.
            let bad_header_phi = p.blocks[h].phis.iter().any(|phi| {
                live.contains(&phi.value)
                    && (matches!(phi.reg, Reg::Scc)
                        || matches!(phi.reg, Reg::S(_)) && !is_mask_or_ctrl(phi.reg, phi.value))
                    && phi
                        .args
                        .first()
                        .is_some_and(|&a0| phi.args.iter().any(|&a| a != a0))
            });
            if bad_header_phi {
                continue;
            }
            let in_matched_sec = |b: usize, i: usize| -> bool {
                b == h
                    && self.sections.get(&h).is_some_and(|secs| {
                        matched_secs
                            .iter()
                            .any(|&s| secs.get(&s).is_some_and(|sec| (s..=sec.end).contains(&i)))
                    })
            };

            // Safety verification over every instruction in the loop.
            // Check that matched reduction sections produce no other live output
            // outside the matched sections (ignoring dead header phis of
            // clobbered section temporaries that are only read inside the
            // section itself).
            let mut safe = true;
            if !matched_secs.is_empty() {
                let mut live_outside: HashSet<Value> = HashSet::new();
                for (b, block) in p.blocks.iter().enumerate() {
                    for (i, inst) in block.insts.iter().enumerate() {
                        if in_matched_sec(b, i) {
                            continue;
                        }
                        if b == h
                            && inst.name() == "v_readlane_b32"
                            && inst
                                .writes
                                .first()
                                .is_some_and(|&(_, rw)| matched_vals.contains(&rw))
                        {
                            continue;
                        }
                        for &(_, r) in &inst.reads {
                            live_outside.insert(r);
                        }
                    }
                }
                let mut grow = true;
                while grow {
                    grow = false;
                    for block in &p.blocks {
                        for phi in &block.phis {
                            if live_outside.contains(&phi.value) {
                                for &a in &phi.args {
                                    grow |= live_outside.insert(a);
                                }
                            }
                        }
                    }
                }
                safe = matched_secs.iter().all(|&s| {
                    self.sections
                        .get(&h)
                        .and_then(|secs| secs.get(&s))
                        .is_some_and(|sec| {
                            let no_extra_out = (s + 1..sec.end).all(|si| {
                                p.blocks[h].insts[si].writes.iter().all(|&(_, w)| {
                                    matched_vals.contains(&w) || !live_outside.contains(&w)
                                })
                            });
                            let no_extra_read = sec
                                .reads
                                .keys()
                                .all(|w| matched_vals.contains(w) || !live_outside.contains(w));
                            no_extra_out && no_extra_read
                        })
                });
            }
            let mut loop_scalars: HashSet<Value> = HashSet::new();
            for b in (0..n).filter(|&b| in_loop[b]) {
                if !safe {
                    break;
                }
                let blk = &p.blocks[b];
                if b != h {
                    for phi in &blk.phis {
                        if matches!(phi.reg, Reg::Scc) && live.contains(&phi.value) {
                            safe = false;
                            break;
                        }
                        if matches!(phi.reg, Reg::S(_)) && !is_mask_or_ctrl(phi.reg, phi.value) {
                            loop_scalars.insert(phi.value);
                        }
                    }
                    if !safe {
                        break;
                    }
                }
                for (i, inst) in blk.insts.iter().enumerate() {
                    if in_matched_sec(b, i) {
                        for &(r, w) in &inst.writes {
                            if matched_vals.contains(&w) && !is_mask_or_ctrl(r, w) {
                                loop_scalars.insert(w);
                            }
                        }
                        continue;
                    }
                    let name = inst.name();
                    let uniform_outside_read = name == "v_readfirstlane_b32"
                        && inst
                            .writes
                            .first()
                            .is_some_and(|w| self.mesh_first_lane_uniform(Some(w.1)))
                        && matches!(
                            &inst.fields,
                            Fields::Valu(f) if matches!(
                                f.src.first(),
                                Some(&Operand::Vector { reg, .. })
                                    if inst.read(Reg::V(reg)).is_some_and(|v| {
                                        defs.get(&v).is_none_or(|&(db, _)| !in_loop[db])
                                            && !p.blocks[h].phis.iter().any(|phi| phi.value == v)
                                    })
                            )
                        );
                    let forbidden = matches!(
                        name,
                        "s_barrier" | "s_sendmsg" | "s_sendmsghalt" | "v_writelane_b32"
                    ) || matches!(inst.fields, Fields::Exp { .. })
                        || inst
                            .writes
                            .iter()
                            .any(|&(r, _)| matches!(r, Reg::FloatMode))
                        || name.contains("store")
                        || name.contains("atomic")
                        || matches!(inst.fields, Fields::Buffer { lds: true, .. })
                        || (matches!(inst.fields, Fields::Ds { .. })
                            && !name.starts_with("ds_read")
                            && name != "ds_nop")
                        || name.contains("permlane")
                        || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
                        || (name == "v_readlane_b32"
                            && !inst
                                .writes
                                .first()
                                .is_some_and(|w| matched_vals.contains(&w.1)))
                        || (name == "v_readfirstlane_b32"
                            && !inst.writes.first().is_some_and(|w| {
                                matched_vals.contains(&w.1)
                                    || self.x.res.waterfall.reads.contains(&w.1)
                                    || uniform_outside_read
                            }))
                        || self
                            .sections
                            .get(&b)
                            .is_some_and(|secs| secs.keys().any(|&s| s == i))
                        || reads_mask_as_data(st, &mask_joins, inst);
                    if forbidden {
                        safe = false;
                        break;
                    }
                    // VGPR writes outside `selected` may only run unconditionally
                    // in `h` under `remaining` and compute loop-invariant values
                    // (every non-EXEC read, masks and SCC included, defined strictly
                    // outside the loop).
                    let writes_vgpr = inst.writes.iter().any(|&(r, _)| matches!(r, Reg::V(_)));
                    if writes_vgpr {
                        let under_selected = exec_of(b, i)
                            .is_some_and(|e| !meet(b, &[(e, true), (selected, false)]));
                        if !under_selected {
                            let under_remaining = b == h
                                && exec_of(b, i).is_some_and(|e| {
                                    !meet(b, &[(e, true), (remaining, false)])
                                        && !meet(b, &[(remaining, true), (e, false)])
                                });
                            let inv = under_remaining
                                && inst.reads.iter().all(|&(r, v)| {
                                    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                                        || defs.get(&v).is_none_or(|&(db, _)| !in_loop[db])
                                            && !p.blocks[h].phis.iter().any(|phi| phi.value == v)
                                });
                            if !inv {
                                safe = false;
                                break;
                            }
                        }
                    }
                    for &(r, w) in &inst.writes {
                        if matches!(r, Reg::S(_)) && !is_mask_or_ctrl(r, w) {
                            loop_scalars.insert(w);
                        }
                    }
                }
                if !safe {
                    break;
                }
            }
            if !safe {
                continue;
            }
            // No loop scalar (including matched picks and M0) may escape the loop,
            // feed a header phi, or be consumed by a non-scalar instruction outside
            // `selected` (other than the matched compares).
            for &sv in &loop_scalars {
                if phi_users
                    .get(&sv)
                    .is_some_and(|bs| bs.iter().any(|&pb| !in_loop[pb] || pb == h))
                {
                    safe = false;
                    break;
                }
                for &(rb, ri) in readers.get(&sv).into_iter().flatten() {
                    if !in_loop[rb] {
                        safe = false;
                        break;
                    }
                    if matched_cmps.contains(&(rb, ri)) || in_matched_sec(rb, ri) {
                        continue;
                    }
                    let rinst = &p.blocks[rb].insts[ri];
                    if matches!(rinst.fields, Fields::Sop { .. }) {
                        // A scalar op reading a loop scalar may only write loop scalars
                        // (no mask/EXEC writes), and any SCC it writes must stay inside `selected`.
                        let writes_mask = rinst
                            .writes
                            .iter()
                            .any(|&(r, w)| !matches!(r, Reg::Scc) && is_mask_or_ctrl(r, w));
                        if writes_mask {
                            safe = false;
                            break;
                        }
                        if let Some(scc) = rinst.write(Reg::Scc)
                            && (phi_users.get(&scc).is_some_and(|bs| !bs.is_empty())
                                || readers.get(&scc).into_iter().flatten().any(|&(sb, si)| {
                                    !in_loop[sb]
                                        || exec_of(sb, si).is_none_or(|e| {
                                            meet(sb, &[(e, true), (selected, false)])
                                        })
                                }))
                        {
                            safe = false;
                            break;
                        }
                    } else if exec_of(rb, ri)
                        .is_none_or(|e| meet(rb, &[(e, true), (selected, false)]))
                    {
                        safe = false;
                        break;
                    }
                }
                if !safe {
                    break;
                }
            }
            if !safe {
                continue;
            }
            out.compares.extend(matched_cmps);
            for &k in &matched_cands {
                let (w, src_v, _, _, sec) = cands[k];
                if sec.is_some() {
                    out.reductions.insert(w, src_v);
                } else {
                    out.reads.insert(w);
                }
            }
        }
        out
    }

    /// A group barrier with a group-shared memory fence.
    fn group_sync(&mut self) {
        self.group_sync_at(self.cur);
    }

    fn group_sync_at(&mut self, at: usize) {
        let void = self.s.t.void;
        let mode = self.s.m.i32(1 | 8);
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    pub(super) fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }
}
