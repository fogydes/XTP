//! Lane masks: structurisation's per-lane booleans as DXIL values, and
//! masks read as numbers (ballots, see [`MaskData`]). Backlog M1 (masks
//! the boolean tracker loses, kept as numbers) and M2 (masks holding
//! lanes elsewhere) start here.

use std::collections::{HashMap, HashSet};

use super::{Lower, Val, Why};
use crate::emit::bitcode::{Attr, Bin, V, pred};
use crate::emit::shader::flags;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, Structured};

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs reconstruct a ballot in group-shared memory using
    /// the console's thread numbering, where all threads can participate.
    Mesh,
    /// Other stages with no numeric mask representation.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";

/// What a pixel program stops with where a wave operation reads a mask
/// whose helper lanes' bits [`HelperBits`] does not follow.
pub(super) const HELPER_BITS: Why = "a lane mask whose helper lanes' bits are not followed";

/// What a pixel program's helper lanes hold of a lane mask on the console.
///
/// A helper lane runs a pixel program for a quad's pixel the primitive does
/// not cover. On the console, EXEC on entry holds only covered pixels;
/// `s_wqm` adds the helper lanes of their quads, and the program takes them
/// out again itself (`s_and_b64 exec, exec, s[live]` before its exports and
/// stores). A mask a compare writes holds the lanes of EXEC there; a mask
/// operation's helper bits are those of its operands'.
///
/// The per-lane form ([`crate::structure`]) runs every host lane, helper
/// lanes too, as if EXEC held them from the start: each mask's per-lane bit
/// there is a covered lane's on the console, and a helper lane's where the
/// mask holds the helper lanes ([`Helpers::In`]), not where they are out of
/// it ([`Helpers::Out`]). A pixel program with wave operations declares
/// `WaveOpsIncludeHelperLanes` (SM 6.7, `shader.rs`): its helper lanes are
/// lanes of its ballots, lane reads and reductions as on the console, and a
/// wave operation on a mask whose helper lanes are out of it leaves them out
/// ([`Lower::console_bit`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Helpers {
    /// A helper lane holds its per-lane bit, as a covered lane does.
    In,
    /// No helper lane is set.
    Out,
    /// Something else: helper bits that are neither (a mask with helper
    /// lanes in or with them out, say), or not followed.
    Other,
}

impl Helpers {
    fn join(a: Option<Helpers>, b: Helpers) -> Helpers {
        match a {
            None => b,
            Some(a) if a == b => a,
            Some(_) => Helpers::Other,
        }
    }

    /// The helper bits of the mask operation `f` (as `structure.rs`'s
    /// `combine` names them) of masks with helper bits `a` and `c`: the
    /// operation's per-lane result where each operand's helper bits are its
    /// per-lane bits or clear, if it is one of those.
    fn combine(f: &str, a: Helpers, c: Helpers) -> Option<Helpers> {
        use Helpers::{In, Other, Out};
        let both = |x| a == x && c == x;
        Some(match f {
            "and" if a == Out || c == Out => Out,
            "andn2" if a == Out => Out,
            "andn1" if c == Out => Out,
            "or" | "xor" if both(Out) => Out,
            "and" | "andn2" | "andn1" | "or" | "xor" | "orn2" | "orn1" | "nand" | "nor"
            | "xnor"
                if both(In) =>
            {
                In
            }
            "and" | "andn2" | "andn1" | "or" | "xor" | "orn2" | "orn1" | "nand" | "nor"
            | "xnor" => Other,
            _ => return None,
        })
    }
}

/// The [`Helpers`] of each lane mask of a pixel program, by the value of any
/// of its dwords, and of EXEC where each is written.
#[derive(Debug, Default)]
pub(super) struct HelperBits {
    masks: HashMap<Value, Helpers>,
    /// EXEC's helper bits where each mask is written (entering the block,
    /// for a join).
    exec_at: HashMap<Value, Helpers>,
}

impl HelperBits {
    /// Follows the masks of `p`, a pixel program, from EXEC on entry
    /// ([`Helpers::Out`]) through compares, mask operations and joins.
    pub(super) fn of(p: &Program) -> HelperBits {
        use Helpers::{Other, Out};
        let mut h = HelperBits::default();
        let entry = p.inputs.iter().find(|i| i.0 == Reg::S(EXEC)).map(|i| i.1);
        for &(reg, v) in &p.inputs {
            if reg == Reg::S(EXEC) || reg == Reg::S(EXEC + 1) {
                h.masks.insert(v, Out);
                h.exec_at.insert(v, Out);
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        // EXEC's low dword leaving each block.
        let mut exec_out: Vec<Option<Value>> = vec![None; p.blocks.len()];
        // Kinds only rise (unknown, then In or Out, then Other): joins over
        // loops settle within a few rounds.
        for _ in 0..64 {
            let mut changed = false;
            for (n, &b) in order.iter().enumerate() {
                let block = &p.blocks[b];
                let mut exec = match block.phis.iter().find(|q| q.reg == Reg::S(EXEC)) {
                    Some(phi) => Some(phi.value),
                    None if n == 0 => entry,
                    None => block.preds.iter().find_map(|&q| exec_out[q]),
                };
                for phi in &block.phis {
                    let mut k = None;
                    for a in &phi.args {
                        if let Some(&x) = h.masks.get(a) {
                            k = Some(Helpers::join(k, x));
                        }
                    }
                    if let Some(k) = k {
                        changed |= h.rise(phi.value, k);
                    }
                }
                let entering = h.kind(exec);
                for phi in &block.phis {
                    changed |= h.rise_exec(phi.value, entering);
                }
                for inst in &block.insts {
                    let e = h.kind(inst.read(Reg::S(EXEC)).or(exec));
                    let (dst, new_exec, scc_kind) = h.step(inst, e, p.wave64);
                    let mut set = |code: u8, k: Helpers| {
                        for r in [code, code + 1] {
                            if let Some(v) = inst.write(Reg::S(r)) {
                                changed |= h.rise(v, k);
                                changed |= h.rise_exec(v, e);
                            }
                        }
                    };
                    if let Some((code, k)) = dst {
                        set(code, k);
                    }
                    if inst.write(Reg::S(EXEC)).is_some() {
                        set(EXEC, new_exec.unwrap_or(Other));
                    }
                    if let (Some(scc), Some(k)) = (inst.write(Reg::Scc), scc_kind) {
                        changed |= h.rise(scc, k);
                        changed |= h.rise_exec(scc, e);
                    }
                    if let Some(w) = inst.write(Reg::S(EXEC)) {
                        exec = Some(w);
                    }
                }
                exec_out[b] = exec;
            }
            if !changed {
                return h;
            }
        }
        // Not settled: nothing is followed.
        for k in h.masks.values_mut().chain(h.exec_at.values_mut()) {
            *k = Other;
        }
        h
    }

    /// The helper bits a mask instruction `inst` writes, run with EXEC's
    /// helper bits `e`: its destination's (its SGPR, the bits), the new
    /// EXEC's, and the SCC's (for mask ops and mask compares).
    fn step(
        &self,
        inst: &Inst,
        e: Helpers,
        wave64: bool,
    ) -> (Option<(u8, Helpers)>, Option<Helpers>, Option<Helpers>) {
        use Helpers::{In, Other};
        match &inst.fields {
            Fields::Sop { dst, src, .. } => {
                let operand = |n: usize| match src.get(n) {
                    Some(&Operand::Scalar { code, dwords }) if code != NULL => {
                        let lo = self.kind(inst.read(Reg::S(code)));
                        if dwords == 2 {
                            Helpers::join(Some(lo), self.kind(inst.read(Reg::S(code + 1))))
                        } else {
                            lo
                        }
                    }
                    // All lanes, none, or a quad-periodic constant: helper lanes
                    // hold their per-lane bit, identical to covered lanes.
                    Some(Operand::Const(128 | 193)) => In,
                    Some(Operand::Literal(k))
                        if quad_periodic_nibble(u64::from(*k), false).is_some() =>
                    {
                        In
                    }
                    _ => Other,
                };
                let cmp_width = if wave64 { "_u64" } else { "_u32" };
                if let Some(cmp) = inst
                    .name()
                    .strip_prefix("s_cmp_")
                    .and_then(|n| n.strip_suffix(cmp_width))
                    && matches!(cmp, "eq" | "lg")
                {
                    return (None, None, Helpers::combine("xor", operand(0), operand(1)));
                }
                let dst = match dst {
                    Some(Operand::Scalar { code, .. }) if *code != NULL => Some(*code),
                    _ => None,
                };
                // A 64-bit quad-periodic constant mask built from two 32-bit
                // moves keeps helper bits on each dword.
                if wave64 && inst.name() == "s_mov_b32" {
                    return (dst.map(|d| (d, operand(0))), None, None);
                }
                let width = if wave64 { "_b64" } else { "_b32" };
                let Some(op) = inst
                    .name()
                    .strip_prefix("s_")
                    .and_then(|n| n.strip_suffix(width))
                else {
                    return (None, None, None);
                };
                let saved = op
                    .strip_suffix("_saveexec")
                    .map(|f| (true, f))
                    .or_else(|| op.strip_suffix("_wrexec").map(|f| (false, f)));
                if let Some((saveexec, f)) = saved {
                    let new = Helpers::combine(f, operand(0), e).unwrap_or(Other);
                    let saved = if saveexec { e } else { new };
                    return (dst.map(|d| (d, saved)), Some(new), Some(new));
                }
                let (r, scc) = match op {
                    "mov" => (operand(0), None),
                    "not" if operand(0) == In => (In, Some(In)),
                    "not" => (Other, Some(Other)),
                    // Some lane of the quad: helper lanes join their quad.
                    "wqm" => (In, Some(In)),
                    "cselect" => (Helpers::join(Some(operand(0)), operand(1)), None),
                    _ => match Helpers::combine(op, operand(0), operand(1)) {
                        Some(r) => (r, Some(r)),
                        None => return (None, None, None),
                    },
                };
                (dst.map(|d| (d, r)), Some(r), scc)
            }
            Fields::Valu(v) => {
                // A compare's (or carry's) bits: the lanes of EXEC here.
                let name = inst.name();
                if name.starts_with("v_cmpx") {
                    return (None, Some(e), None);
                }
                let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                let dst = compare.iter().chain(&v.carry).find_map(|op| match *op {
                    Operand::Scalar { code, .. } if code != NULL => Some((code, e)),
                    _ => None,
                });
                (dst, None, None)
            }
            _ => (None, None, None),
        }
    }

    fn kind(&self, v: Option<Value>) -> Helpers {
        v.and_then(|v| self.masks.get(&v).copied())
            .unwrap_or(Helpers::Other)
    }

    /// Raises `v`'s helper bits to `k` (joined); whether they changed.
    fn rise(&mut self, v: Value, k: Helpers) -> bool {
        let old = self.masks.get(&v).copied();
        let new = Helpers::join(old, k);
        self.masks.insert(v, new);
        old != Some(new)
    }

    fn rise_exec(&mut self, v: Value, k: Helpers) -> bool {
        let old = self.exec_at.get(&v).copied();
        let new = Helpers::join(old, k);
        self.exec_at.insert(v, new);
        old != Some(new)
    }

    /// The helper bits of mask `v` (any of its dwords).
    pub(super) fn mask(&self, v: Value) -> Helpers {
        self.kind(Some(v))
    }

    /// EXEC's helper bits where mask `v` is written.
    pub(super) fn exec_at(&self, v: Value) -> Helpers {
        self.exec_at.get(&v).copied().unwrap_or(Helpers::Other)
    }
}

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
pub(super) fn reads_mask_as_data(st: &Structured, through_phi: &HashSet<Value>, i: &Inst) -> bool {
    // Reading the SCC of a mask operation (e.g. `s_cselect`) reads the whole
    // wave's condition as data.
    if matches!(i.fields, Fields::Sop { .. } | Fields::Valu(_))
        && i.read(Reg::Scc).is_some_and(|s| st.sccs.contains_key(&s))
    {
        return true;
    }
    let written_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let is_mask = |v: Value| written_mask(v) || through_phi.contains(&v);
    let has_op = |op: &Operand| match *op {
        Operand::Scalar { code, dwords } if code != NULL => {
            (0..dwords).any(|k| i.read(Reg::S(code + k)).is_some_and(is_mask))
        }
        _ => false,
    };
    match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && written_mask(w)) =>
        {
            false
        }
        Fields::Sop { src, .. } => src.iter().any(has_op),
        Fields::Valu(v) => {
            let ops = if super::uniform::lane_bit_operand(i).is_some() {
                v.src.get(..2).unwrap_or(&v.src)
            } else {
                &v.src
            };
            ops.iter().any(has_op)
        }
        Fields::Buffer { soffset, .. } => has_op(soffset),
        Fields::Ds { .. } | Fields::Flat { .. } => {
            let sources = super::uniform::source_regs(i);
            i.reads
                .iter()
                .any(|&(r, v)| matches!(r, Reg::S(_)) && sources.has(r) && is_mask(v))
        }
        _ => false,
    }
}

/// If constant mask `k` repeats the same 4-bit pattern across every 2x2 pixel
/// quad of the wave, returns that 4-bit quad pattern. In pixel shaders every
/// host wave preserves `lane % 4` within each quad, so a quad-periodic constant
/// mask is exact on any host wave size.
fn quad_periodic_nibble(k: u64, wave64: bool) -> Option<u32> {
    let nibble = (k & 0xF) as u32;
    let repeated = u64::from(nibble) * 0x1111_1111_1111_1111;
    let mask = if wave64 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    ((k & mask) == (repeated & mask)).then_some(nibble)
}

/// Ordinary SSA joins can also carry ballot words as numeric SGPRs.
pub(super) fn mask_word_joins(st: &Structured, p: &Program) -> HashSet<Value> {
    let mut users = HashMap::<Value, Vec<Value>>::new();
    for phi in p.blocks.iter().flat_map(|b| &b.phis) {
        for &arg in &phi.args {
            users.entry(arg).or_default().push(phi.value);
        }
    }
    let mut work: Vec<_> = st.masks.keys().chain(st.highs.keys()).copied().collect();
    let mut joins = HashSet::new();
    while let Some(v) = work.pop() {
        if let Some(phis) = users.remove(&v) {
            work.extend(phis.into_iter().filter(|&phi| joins.insert(phi)));
        }
    }
    joins
}

/// The SSA words of a selector or carry-in that uses the lane's own bit.
pub(super) fn lane_operand(inst: &Inst) -> Option<(Value, Option<Value>)> {
    let Operand::Scalar { code, dwords } = super::uniform::lane_bit_operand(inst)? else {
        return None;
    };
    let lo = inst.read(Reg::S(code))?;
    let hi = if dwords == 2 {
        Some(inst.read(Reg::S(code + 1))?)
    } else {
        None
    };
    Some((lo, hi))
}

impl<'a> Lower<'a> {
    pub(super) fn lane_operand_bits(&self, inst: &Inst) -> Option<Bool> {
        let (lo, hi) = lane_operand(inst)?;
        self.x.st.mask_bits(lo, hi).or_else(|| {
            ((self.console_lanes && (!self.split || self.console_cf))
                || self.mask_data == MaskData::Mesh
                || self.s.pixel)
                .then(|| self.x.st.other_mask_bits(lo, hi))
                .flatten()
        })
    }

    /// Initial EXEC also depends on the size of a partial dispatch.
    pub(super) fn active_mask(&mut self, v: Value, mask: Bool, at: usize) -> Result<V, Why> {
        let bit = self.boolean(mask, at)?;
        Ok(if self.x.st.active.contains(&v) {
            self.with_partial(at, bit)
        } else {
            bit
        })
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    pub(super) fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // Per lane, a mask from a join resolved to a constant is that
        // constant only in the lanes here: a loop's exit mask is "no lane"
        // in every lane still in the loop, and holds the lanes that left.
        let resolved = !self.console_cf && self.x.st.resolved.contains(&lo);
        if m == Bool::FALSE && !resolved {
            // No lane anywhere: 0 whoever holds the mask.
            return Ok(self.s.m.i32(0));
        }
        if self.split && !self.console_cf {
            return Err("a lane mask read whole in a wave64 program split in halves");
        }
        if self.console_cf && self.partial_console_wave() && !self.x.st.active.contains(&lo) {
            return Err("a numeric mask that may set bits beyond a partial console wave");
        }
        let made = self.def_block.get(&lo).copied();
        let mesh_whole = self.mask_data == MaskData::Mesh
            && !resolved
            && self
                .s
                .threads
                .is_some_and(|t| t.iter().product::<u32>().is_multiple_of(self.wave()))
            && self
                .uniform
                .as_ref()
                .is_some_and(|u| u.control(made.unwrap_or(0)) == super::uniform::Level::Group);
        if !self.console_cf && (resolved || !self.x.st.active.contains(&lo) && !mesh_whole) {
            // Lanes of the mask are in other blocks (lanes that left a
            // loop, say), so no ballot here holds them. In compute the
            // console flow has the mask: every lane runs every block there.
            return Err(if self.console_flow_runs() && !self.x.per_lane_only {
                super::CONSOLE_FLOW
            } else {
                "a lane mask holding lanes elsewhere read as data"
            });
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match made {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(b) if b == self.cur_ir => self.cur,
                    Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let bit = self.active_mask(lo, m, at);
                self.balloting.remove(&lo);
                let bit = bit?;
                let xy = if self.console_cf {
                    self.console_ballot(at, bit)
                } else if self.mask_data == MaskData::Mesh {
                    self.mesh_ballot(made.unwrap_or(0), at, bit)?
                } else {
                    self.host_mask_ballot(lo, at, bit)?
                };
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    /// SCC of a lane-mask operation or compare read as data (`s_cselect`,
    /// `s_addc`, joins, or console-flow branches): whether some lane of the
    /// wave has its bit set (negated for `s_cmp_eq`).
    pub(super) fn scc_mask_bit(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&Val::Bit(x)) = self.vals.get(&v) {
            return Ok(x);
        }
        let &(mask, negated) = self.x.st.sccs.get(&v).ok_or(LANE_MASK)?;
        let made = self.def_block.get(&v).copied();
        let at = match made {
            None => self.s.entry,
            Some(b) if b == self.cur_ir => self.cur,
            Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        let active = self.x.st.scc_active.contains(&v);
        let r = if self.console_cf {
            if self.partial_console_wave() && !active {
                return Err("a numeric mask that may set bits beyond a partial console wave");
            }
            let bit = self.boolean(mask, at)?;
            let bit = self.with_partial(at, bit);
            let (lo, hi) = self.console_ballot(at, bit);
            let or = self.s.m.bin(at, Bin::Or, lo, hi);
            let z = self.s.m.i32(0);
            let p = if negated { pred::EQ } else { pred::NE };
            self.s.m.cmp(at, p, or, z)
        } else {
            match self.mask_data {
                MaskData::Console => {
                    if self.split || !active {
                        return Err(if self.console_flow_runs() && !self.x.per_lane_only {
                            super::CONSOLE_FLOW
                        } else {
                            "a lane mask holding lanes elsewhere read as data"
                        });
                    }
                    let bit = self.boolean(mask, at)?;
                    let bit = self.with_partial(at, bit);
                    let any =
                        self.s
                            .op(at, "waveAnyTrue", Attr::NoUnwind, self.s.t.i1, 113, &[bit]);
                    self.s.flags |= flags::WAVE_OPS;
                    if negated {
                        let t = self.s.m.bool(true);
                        self.s.m.bin(at, Bin::Xor, any, t)
                    } else {
                        any
                    }
                }
                MaskData::Host => {
                    if !active {
                        return Err(LANE_MASK);
                    }
                    let bit = self.boolean(mask, at)?;
                    let console = self.console_bit(v, at, bit)?;
                    let any = self.s.op(
                        at,
                        "waveAnyTrue",
                        Attr::NoUnwind,
                        self.s.t.i1,
                        113,
                        &[console],
                    );
                    self.s.flags |= flags::WAVE_OPS;
                    let any = if self.s.pixel {
                        match self.helper_bits.exec_at(v) {
                            Helpers::In => any,
                            Helpers::Out => {
                                let helper = self.is_helper(at);
                                self.s.m.select(at, helper, bit, any)
                            }
                            Helpers::Other => return Err(HELPER_BITS),
                        }
                    } else {
                        any
                    };
                    if negated {
                        let t = self.s.m.bool(true);
                        self.s.m.bin(at, Bin::Xor, any, t)
                    } else {
                        any
                    }
                }
                MaskData::Mesh => {
                    let full_group = self
                        .s
                        .threads
                        .is_some_and(|t| t.iter().product::<u32>().is_multiple_of(self.wave()))
                        && self.uniform.as_ref().is_some_and(|u| {
                            u.control(made.unwrap_or(0)) == super::uniform::Level::Group
                        });
                    if !active && !full_group {
                        return Err(LANE_MASK);
                    }
                    let bit = self.boolean(mask, at)?;
                    let (lo, hi) = self.mesh_ballot(made.unwrap_or(0), at, bit)?;
                    let or = self.s.m.bin(at, Bin::Or, lo, hi);
                    let z = self.s.m.i32(0);
                    let p = if negated { pred::EQ } else { pred::NE };
                    self.s.m.cmp(at, p, or, z)
                }
                MaskData::None => return Err(LANE_MASK),
            }
        };
        self.vals.insert(v, Val::Bit(r));
        Ok(r)
    }

    pub(super) fn partial_console_wave(&self) -> bool {
        self.partial_active.is_some()
            || self.s.threads.is_some_and(|t| {
                !self.s.m.paired_lanes() && !t.iter().product::<u32>().is_multiple_of(self.wave())
            })
    }

    fn host_mask_ballot(&mut self, lo: Value, at: usize, bit: V) -> Result<(V, V), Why> {
        let console = self.console_bit(lo, at, bit)?;
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(
            at,
            "waveActiveBallot",
            Attr::NoUnwind,
            four,
            116,
            &[console],
        );
        self.s.flags |= flags::WAVE_OPS;
        let xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
        self.alone(self.helper_bits.exec_at(lo), at, bit, xy)
    }

    /// Whether this lane is a helper lane (a pixel program's, at `at`).
    pub(super) fn is_helper(&mut self, at: usize) -> V {
        self.s
            .op(at, "isHelperLane.i1", Attr::ReadOnly, self.s.t.i1, 221, &[])
    }

    /// `bit`, this lane's per-lane bit of mask `v` at `at`, as the console's
    /// wave holds it: in a pixel program, clear in a helper lane where the
    /// mask's helper lanes are out of it ([`Helpers`]).
    pub(super) fn console_bit(&mut self, v: Value, at: usize, bit: V) -> Result<V, Why> {
        if !self.s.pixel {
            return Ok(bit);
        }
        match self.helper_bits.mask(v) {
            Helpers::In => Ok(bit),
            Helpers::Out => {
                let helper = self.is_helper(at);
                let t = self.s.m.bool(true);
                let covered = self.s.m.bin(at, Bin::Xor, helper, t);
                Ok(self.s.m.bin(at, Bin::And, bit, covered))
            }
            Helpers::Other => Err(HELPER_BITS),
        }
    }

    /// The words (low, high) of a ballot a lane reads where EXEC's helper
    /// bits are `exec` (the console's ballot `xy`, in which this lane's
    /// per-lane bit is `bit`): in a pixel program where EXEC holds no helper
    /// lane, a helper lane, which the console does not run there, sees only
    /// its own bit. It then runs as a wave of its own: a loop that serves
    /// the lanes of a key it read from the mask (`s_ff1`, `v_readlane`)
    /// serves it in its first pass, where the covered lanes' keys would
    /// never match it.
    pub(super) fn alone(
        &mut self,
        exec: Helpers,
        at: usize,
        bit: V,
        xy: (V, V),
    ) -> Result<(V, V), Why> {
        if !self.s.pixel {
            return Ok(xy);
        }
        match exec {
            Helpers::In => Ok(xy),
            Helpers::Out => {
                let lane = self.s.op(
                    at,
                    "waveGetLaneIndex",
                    Attr::ReadOnly,
                    self.s.t.i32,
                    111,
                    &[],
                );
                let (k31, k5, one, z) = (
                    self.s.m.i32(31),
                    self.s.m.i32(5),
                    self.s.m.i32(1),
                    self.s.m.i32(0),
                );
                let sh = self.s.m.bin(at, Bin::And, lane, k31);
                let own = self.s.m.bin(at, Bin::Shl, one, sh);
                let word = self.s.m.bin(at, Bin::LShr, lane, k5);
                let helper = self.is_helper(at);
                let mine = self.s.m.bin(at, Bin::And, helper, bit);
                let mut out = [xy.0, xy.1];
                for (n, w) in out.iter_mut().enumerate() {
                    let k = self.s.m.i32(n as u32);
                    let here = self.s.m.cmp(at, pred::EQ, word, k);
                    let set = self.s.m.bin(at, Bin::And, mine, here);
                    let own = self.s.m.select(at, set, own, z);
                    *w = self.s.m.select(at, helper, own, *w);
                }
                Ok((out[0], out[1]))
            }
            Helpers::Other => Err(HELPER_BITS),
        }
    }

    pub(super) fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return Ok(v);
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.boolean(l, at)?;
                let h = self.boolean(h, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, b), v);
        Ok(v)
    }

    pub(super) fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v) {
                Ok(Val::Bit(x)) => Ok(x),
                Ok(Val::I32(x)) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Ok(Val::Missing(w)) => Err(w),
                // Mesh programs count no mask: the SCC of a count, "some
                // lane is set", is each lane's own bit, as a mask
                // operation's is in a branch (structurisation's rule).
                Err(w) => match self.count_scc(v) {
                    Some(m) if self.mask_data == MaskData::Mesh => self.boolean(m, at),
                    _ => Err(w),
                },
            },
            Atom::Phi(lo, hi) => {
                let key = (lo, hi);
                if let Some(&v) = self.mask_phis.get(&key) {
                    return Ok(v);
                }
                let &(b, _) = self
                    .phi_at
                    .get(&lo)
                    .or_else(|| self.phi_at.get(&hi))
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(key, v);
                self.pending_masks.push((v, b, key));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // Split in halves, a host lane is not its console lane (the
            // upper half's lanes 0-31 are console lanes 32-63), so the
            // per-lane form has no bit of a mask held as a number to test
            // (a select or carry on one, which the split test does not
            // see): the console flow has.
            Atom::Opaque(..) | Atom::Constant(_) if self.split && !self.console_cf => {
                Err(if self.x.per_lane_only || !self.console_flow_runs() {
                    "a lane mask held as a number in a wave64 program split in halves"
                } else {
                    super::CONSOLE_FLOW
                })
            }
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(lo, hi) if self.console_lanes || self.mask_data == MaskData::Mesh => {
                // The number may itself be known only as this mask's dword
                // (a mask copied dword by dword): no number to test then.
                if !self.opaque_open.insert((lo, hi)) {
                    return Err("an opaque lane mask");
                }
                let words = (|| {
                    let hi = (lo != hi).then(|| self.get(hi)).transpose()?;
                    Ok((self.get(lo)?, hi))
                })();
                self.opaque_open.remove(&(lo, hi));
                let (lo, hi) = words?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes || self.mask_data == MaskData::Mesh => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            // In pixel shaders a quad-periodic constant mask tests only the
            // lane's position in its 2x2 quad (lane % 4), which is identical
            // on every host wave size.
            Atom::Constant(k)
                if self.s.pixel && quad_periodic_nibble(k, self.x.native.wave64).is_some() =>
            {
                let nibble = quad_periodic_nibble(k, self.x.native.wave64).expect("checked");
                Ok(self.quad_bit(at, nibble))
            }
            Atom::Opaque(lo, hi) if self.s.pixel => {
                if !self.opaque_open.insert((lo, hi)) {
                    return Err("an opaque lane mask");
                }
                let words = (|| {
                    let hi = (lo != hi).then(|| self.get(hi)).transpose()?;
                    Ok((self.get(lo)?, hi))
                })();
                self.opaque_open.remove(&(lo, hi));
                let (Val::I32(lo), hi) = words? else {
                    return Err("an opaque lane mask");
                };
                let lo_k = self.s.m.int_value(lo).ok_or("an opaque lane mask")?;
                let hi_k = match hi {
                    Some(Val::I32(h)) => self.s.m.int_value(h).ok_or("an opaque lane mask")?,
                    Some(_) => return Err("an opaque lane mask"),
                    None => 0,
                };
                let full = u64::from(lo_k as u32) | (u64::from(hi_k as u32) << 32);
                let nibble = quad_periodic_nibble(full, self.x.native.wave64)
                    .ok_or("a constant lane mask")?;
                Ok(self.quad_bit(at, nibble))
            }
            Atom::Opaque(..) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// Bit `lane & 3` of a 4-bit quad mask `nibble` (pixel shaders).
    fn quad_bit(&mut self, at: usize, nibble: u32) -> V {
        let lane = self.s.op(
            at,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        );
        self.s.flags |= flags::WAVE_OPS;
        let (k3, one, z, pat) = (
            self.s.m.i32(3),
            self.s.m.i32(1),
            self.s.m.i32(0),
            self.s.m.i32(nibble),
        );
        let q = self.s.m.bin(at, Bin::And, lane, k3);
        let t = self.s.m.bin(at, Bin::LShr, pat, q);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64; host lane = console
    /// lane, so not in a program split in halves: [`Self::atom`] sends
    /// those to the console flow first).
    pub(super) fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        debug_assert!(!self.split || self.console_cf);
        if self.console_cf {
            // The console lane's bit: its half's word, its host lane's bit.
            let (lane, half) = self.console_lane();
            let (k31, one, z) = (self.s.m.i32(31), self.s.m.i32(1), self.s.m.i32(0));
            let word = match hi {
                Some(hi) => {
                    let low = self.s.m.cmp(at, pred::EQ, half, z);
                    self.s.m.select(at, low, lo, hi)
                }
                None => lo,
            };
            let sh = self.s.m.bin(at, Bin::And, lane, k31);
            let t = self.s.m.bin(at, Bin::LShr, word, sh);
            let t = self.s.m.bin(at, Bin::And, t, one);
            return self.s.m.cmp(at, pred::NE, t, z);
        }
        let lane = if self.s.mesh.is_some() {
            self.lane_index()
        } else {
            self.s.flags |= flags::WAVE_OPS;
            self.s.op(
                at,
                "waveGetLaneIndex",
                Attr::ReadOnly,
                self.s.t.i32,
                111,
                &[],
            )
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    pub(super) fn is_mask(&self, v: Option<Value>) -> bool {
        v.is_some_and(|v| self.x.st.masks.contains_key(&v))
    }

    pub(super) fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    pub(super) fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    /// The mask `s_bcnt1_i32_b*` counts where `scc` is that count's SCC
    /// ("the count is not zero": some lane of the mask is set), as lane bits.
    fn count_scc(&self, scc: Value) -> Option<Bool> {
        let p = self.x.p;
        let &b = self.def_block.get(&scc)?;
        let inst = p.blocks[b]
            .insts
            .iter()
            .find(|i| i.write(Reg::Scc) == Some(scc))?;
        let width = if self.x.native.wave64 { "64" } else { "32" };
        if inst.name().strip_prefix("s_bcnt1_i32_b") != Some(width) {
            return None;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        let &Operand::Scalar { code, .. } = src.first()? else {
            return None;
        };
        let lo = inst.read(Reg::S(code))?;
        let hi = if self.x.native.wave64 {
            Some(inst.read(Reg::S(code + 1))?)
        } else {
            None
        };
        self.x.st.mask_bits(lo, hi)
    }

    /// Whether `v_readfirstlane_b32` `inst`, in block `b`, is the first-lane
    /// read of the console compiler's test for a value the whole wave holds:
    ///
    /// ```text
    /// v_readfirstlane_b32 s, v
    /// v_cmp_eq_u32 m, s, v           (the lanes that hold the first lane's)
    /// s_xor_b64 d, m, exec           (those that do not)
    /// [s_bcnt1_i32_b64 n, d]
    /// s_cbranch_scc1 general         (some lane differs: a waterfall loop)
    /// ...                            (else the scalar path, which uses s)
    /// ```
    ///
    /// Each lane may take its own value as the first lane's: its compare
    /// then holds, its bit of `d` is clear, and it takes the scalar path with
    /// its own value, as the console's wave does when every lane holds it;
    /// the general path gives each lane what the scalar path gives it with
    /// its own value (it exists for the waves whose lanes differ). The
    /// branch is the lane's own bit (the SCC of a count in a mesh program,
    /// [`Self::atom`]). No read of `s` but the compare may lie where the
    /// scalar path does not decide it: every other reader is in a block the
    /// scalar path's first block dominates.
    pub(super) fn uniform_test_first_lane(&self, inst: &Inst, b: usize) -> bool {
        let p = self.x.p;
        let block = &p.blocks[b];
        let Fields::Valu(rf) = &inst.fields else {
            return false;
        };
        let (Some(&(Reg::S(_), s)), Some(&Operand::Vector { reg, .. })) =
            (inst.writes.first(), rf.src.first())
        else {
            return false;
        };
        let Some(v) = inst.read(Reg::V(reg)) else {
            return false;
        };
        let Some(at) = block
            .insts
            .iter()
            .position(|i| i.machine.offset == inst.machine.offset)
        else {
            return false;
        };
        let rest = &block.insts[at + 1..];
        let reads = |i: &Inst, x: Value| i.reads.iter().any(|r| r.1 == x);
        // The compare of the value with its first lane's.
        let Some(cmp) = rest.iter().find(|i| {
            matches!(i.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
                && matches!(&i.fields, Fields::Valu(f) if f.sdwa.is_none() && f.dpp.is_none())
                && reads(i, s)
                && reads(i, v)
        }) else {
            return false;
        };
        let same: Vec<Value> = cmp
            .writes
            .iter()
            .filter(|w| matches!(w.0, Reg::S(_)))
            .map(|w| w.1)
            .collect();
        // The lanes that differ: the compare's mask against EXEC.
        let xor = if self.x.native.wave64 {
            "s_xor_b64"
        } else {
            "s_xor_b32"
        };
        let Some(differ) = rest.iter().find(|i| {
            i.name() == xor && i.read(Reg::S(EXEC)).is_some() && same.iter().any(|&m| reads(i, m))
        }) else {
            return false;
        };
        // The block's branch on "some lane differs".
        let Some(last) = block.insts.last() else {
            return false;
        };
        let taken_differ = match last.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return false,
        };
        let crate::ir::Exit::Branch { taken, not_taken } = block.exit else {
            return false;
        };
        let Some(scc) = last.read(Reg::Scc) else {
            return false;
        };
        let counted = rest.iter().any(|i| {
            i.name().starts_with("s_bcnt1_i32_")
                && i.write(Reg::Scc) == Some(scc)
                && differ.writes.iter().any(|w| reads(i, w.1))
        });
        if differ.write(Reg::Scc) != Some(scc) && !counted {
            return false;
        }
        let scalar = if taken_differ { not_taken } else { taken };
        // Every other read of the value where the scalar path decides it.
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (n, &q) in order.iter().enumerate() {
            index[q] = n;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &index);
        let dominated = |mut q: usize| loop {
            if q == scalar {
                break true;
            }
            if idom[q] == q || idom[q] == usize::MAX {
                break false;
            }
            q = idom[q];
        };
        p.blocks.iter().enumerate().all(|(q, blk)| {
            let insts = blk
                .insts
                .iter()
                .all(|i| std::ptr::eq(i, cmp) || !reads(i, s) || dominated(q));
            let phis = blk.phis.iter().all(|phi| {
                phi.args
                    .iter()
                    .zip(&blk.preds)
                    .all(|(&a, &pred)| a != s || dominated(pred))
            });
            insts && phis
        })
    }
}
