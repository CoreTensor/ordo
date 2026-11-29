// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! GPU shader simulator: per-lane SIMD execution with predication.

use crate::enum_tables::{CmpCond, QuadShflMode, SReg};
use crate::isa::ShaderInstruction;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

pub const NUM_LANES: usize = 16;
pub const MAX_REGS: usize = 64;
pub const PRED_REGS: usize = 4;
pub const RECONV_DEPTH: usize = 8;
pub const SHARED_MEM_SIZE: usize = 16384;
pub const MAX_CODE_SIZE: usize = 65536;

/// Reconvergence stack entry for predicated branch divergence.
#[derive(Debug, Clone, Copy)]
pub struct ReconvEntry {
    pub pc: usize,
    pub mask: u16,
}

/// State for a single wave (warp) of 16 lanes.
#[derive(Debug, Clone)]
pub struct WaveState {
    pub pc: usize,
    pub exec_mask: u16,
    /// Per-lane registers: regs[lane][reg_index]
    pub regs: [[u32; MAX_REGS]; NUM_LANES],
    /// Predicate registers: pred[p_idx] is a 16-bit mask (one bit per lane)
    pub pred: [u16; PRED_REGS],
    pub active: bool,
    pub reconv_stack: Vec<ReconvEntry>,
    /// Per-lane graphics SREGs (set by graphics pipeline before FS dispatch)
    pub gfx_sregs: Option<Box<GfxSregs>>,
}

/// Per-lane graphics special register values for fragment shading.
#[derive(Debug, Clone)]
pub struct GfxSregs {
    pub frag_x: [u32; NUM_LANES],
    pub frag_y: [u32; NUM_LANES],
    pub bary_i: [u32; NUM_LANES],
    pub bary_j: [u32; NUM_LANES],
    pub frag_z: [u32; NUM_LANES],
    pub prim_id: u32,
    pub front_face: u32,
    pub sample_mask: [u32; NUM_LANES],
}

impl Default for GfxSregs {
    fn default() -> Self {
        GfxSregs {
            frag_x: [0; NUM_LANES],
            frag_y: [0; NUM_LANES],
            bary_i: [0; NUM_LANES],
            bary_j: [0; NUM_LANES],
            frag_z: [0; NUM_LANES],
            prim_id: 0,
            front_face: 1,
            sample_mask: [0xF; NUM_LANES],
        }
    }
}

impl WaveState {
    pub fn new() -> Self {
        WaveState {
            pc: 0,
            exec_mask: 0xFFFF,
            regs: [[0u32; MAX_REGS]; NUM_LANES],
            pred: [0xFFFF; PRED_REGS],
            active: true,
            reconv_stack: Vec::with_capacity(RECONV_DEPTH),
            gfx_sregs: None,
        }
    }
}

impl Default for WaveState {
    fn default() -> Self {
        Self::new()
    }
}

/// State for one SM (streaming multiprocessor).
#[derive(Debug, Clone)]
pub struct SmState {
    pub waves: Vec<WaveState>,
    pub shared_mem: Vec<u8>,
    pub barrier_count: usize,
    pub barrier_target: usize,
    pub barrier_released: bool,
    /// Per-vertex attribute data for INTERP (set by graphics pipeline).
    /// Layout: attr_buf[vertex_idx] = Vec of f32 varying values.
    pub attr_buf: Option<AttrBuf>,
}

/// Attribute buffer for fragment shader interpolation.
/// Stores 3 vertices' worth of varying data for the current triangle.
#[derive(Debug, Clone)]
pub struct AttrBuf {
    /// Varying data per vertex: varyings[vertex_idx][varying_idx] = f32 bits
    pub varyings: [[u32; 64]; 3],
    pub varying_count: usize,
}

impl SmState {
    pub fn new(num_waves: usize) -> Self {
        SmState {
            waves: (0..num_waves).map(|_| WaveState::new()).collect(),
            shared_mem: vec![0u8; SHARED_MEM_SIZE],
            barrier_count: 0,
            barrier_target: num_waves,
            barrier_released: false,
            attr_buf: None,
        }
    }
}

/// Memory initialization for the simulator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemInit {
    pub device_memory_bytes: usize,
    #[serde(default)]
    pub blobs: Vec<MemBlob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemBlob {
    pub addr: u64,
    pub data: Vec<u8>,
}

/// Descriptor for memory access.
#[derive(Debug, Clone, Copy)]
pub struct Descriptor {
    pub base: u64,
    pub size: u64,
}

/// Parameters for initializing a streaming multiprocessor.
pub struct SmInitParams {
    pub sm_idx: usize,
    pub num_waves: usize,
    pub group_id: [u32; 3],
    pub group_size: [u32; 3],
    pub desc_root: u32,
    pub param_lo: u32,
    pub param_hi: u32,
}

/// GPU simulator state.
pub struct GpuSimulator {
    pub memory: Vec<u8>,
    pub sms: Vec<SmState>,
    pub code: Vec<u32>,
    pub trace: Vec<TraceEntry>,
    pub trace_enabled: bool,
    /// Descriptor root address (from SREG)
    pub desc_root: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEntry {
    pub sm: usize,
    pub wave: usize,
    pub pc: usize,
    pub inst: String,
}

impl GpuSimulator {
    pub fn new(memory_bytes: usize) -> Self {
        GpuSimulator {
            memory: vec![0u8; memory_bytes],
            sms: Vec::new(),
            code: Vec::new(),
            trace: Vec::new(),
            trace_enabled: false,
            desc_root: 0,
        }
    }

    pub fn load_code(&mut self, code: &[u32]) {
        self.code = code.to_vec();
    }

    pub fn write_memory(&mut self, addr: usize, data: &[u8]) {
        let end = addr + data.len();
        if end <= self.memory.len() {
            self.memory[addr..end].copy_from_slice(data);
        }
    }

    pub fn read_memory(&self, addr: usize, len: usize) -> &[u8] {
        let end = (addr + len).min(self.memory.len());
        &self.memory[addr..end]
    }

    pub fn read_u32(&self, addr: usize) -> u32 {
        if addr + 4 > self.memory.len() {
            return 0;
        }
        u32::from_le_bytes([
            self.memory[addr],
            self.memory[addr + 1],
            self.memory[addr + 2],
            self.memory[addr + 3],
        ])
    }

    pub fn write_u32(&mut self, addr: usize, val: u32) {
        if addr + 4 <= self.memory.len() {
            self.memory[addr..addr + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    pub fn read_u16_mem(&self, addr: usize) -> u16 {
        if addr + 2 > self.memory.len() {
            return 0;
        }
        u16::from_le_bytes([self.memory[addr], self.memory[addr + 1]])
    }

    pub fn write_u16_mem(&mut self, addr: usize, val: u16) {
        if addr + 2 <= self.memory.len() {
            self.memory[addr..addr + 2].copy_from_slice(&val.to_le_bytes());
        }
    }

    pub fn read_u8_mem(&self, addr: usize) -> u8 {
        if addr < self.memory.len() {
            self.memory[addr]
        } else {
            0
        }
    }

    pub fn write_u8_mem(&mut self, addr: usize, val: u8) {
        if addr < self.memory.len() {
            self.memory[addr] = val;
        }
    }

    /// Initialize an SM with waves for a workgroup dispatch.
    pub fn init_sm(&mut self, p: SmInitParams) {
        let SmInitParams {
            sm_idx,
            num_waves,
            group_id,
            group_size,
            desc_root,
            param_lo,
            param_hi,
        } = p;
        while self.sms.len() <= sm_idx {
            self.sms.push(SmState::new(0));
        }
        let sm = &mut self.sms[sm_idx];
        *sm = SmState::new(num_waves);

        let total_threads = group_size[0] * group_size[1] * group_size[2];

        for (wave_idx, wave) in sm.waves.iter_mut().enumerate() {
            let base_thread = wave_idx as u32 * NUM_LANES as u32;

            for lane in 0..NUM_LANES {
                let global_thread = base_thread + lane as u32;
                if global_thread >= total_threads {
                    // Disable this lane
                    wave.exec_mask &= !(1u16 << lane);
                    continue;
                }

                // Compute local coordinates
                let local_x = global_thread % group_size[0];
                let local_y = (global_thread / group_size[0]) % group_size[1];
                let local_z = global_thread / (group_size[0] * group_size[1]);

                // Set per-lane special register values via register init
                // SREG instruction will read from ra, but we pre-set r62/r63 for SREG sim
                // Actually, SREGs are handled in exec_wave, not via registers
                // Store the SREG values we need to return
                let _ = (local_x, local_y, local_z); // used via sreg_value below
            }

            // Store workgroup metadata accessible via sreg_value
            wave.regs[0][0] = 0; // r0 is always zero in many ISAs, but we don't enforce that
        }

        self.desc_root = desc_root as u64;
        // Store params and group info for SREG access
        // We store them in a known place: use first few registers of wave as scratch? No.
        // Instead, we'll compute them on-the-fly in sreg_value.
        // But we need the group_id, group_size, etc. per SM.
        // Store them as fields or in memory. Let's use a simpler approach:
        // We'll pass them through the SmState or compute in sreg_value.
        // For now, encode into specific memory locations.

        // Store dispatch info at a fixed location in memory (desc_root region)
        // Actually, let's just store them in the SmState. We need to extend SmState.
        // For simplicity, store as extra fields.
        // But SmState is already defined. Let me store in sm.shared_mem region or
        // extend SmState. Let me use the existing shared_mem cleverly:
        // Write dispatch metadata to the end of shared memory (won't conflict with user data).
        // Or better: add fields to SmState.

        // Store group/thread info in shared_mem prefix (bytes 0..47)
        let meta = &mut sm.shared_mem;
        meta[0..4].copy_from_slice(&group_id[0].to_le_bytes());
        meta[4..8].copy_from_slice(&group_id[1].to_le_bytes());
        meta[8..12].copy_from_slice(&group_id[2].to_le_bytes());
        meta[12..16].copy_from_slice(&group_size[0].to_le_bytes());
        meta[16..20].copy_from_slice(&group_size[1].to_le_bytes());
        meta[20..24].copy_from_slice(&group_size[2].to_le_bytes());
        meta[24..28].copy_from_slice(&desc_root.to_le_bytes());
        meta[28..32].copy_from_slice(&param_lo.to_le_bytes());
        meta[32..36].copy_from_slice(&param_hi.to_le_bytes());
    }

    /// Read special register value for a given lane in an SM.
    fn sreg_value(&self, sm_idx: usize, wave_idx: usize, lane: usize, sreg: u8) -> u32 {
        let sm = &self.sms[sm_idx];
        let meta = &sm.shared_mem;

        let group_x = u32::from_le_bytes([meta[0], meta[1], meta[2], meta[3]]);
        let group_y = u32::from_le_bytes([meta[4], meta[5], meta[6], meta[7]]);
        let group_z = u32::from_le_bytes([meta[8], meta[9], meta[10], meta[11]]);
        let size_x = u32::from_le_bytes([meta[12], meta[13], meta[14], meta[15]]);
        let size_y = u32::from_le_bytes([meta[16], meta[17], meta[18], meta[19]]);
        let _size_z = u32::from_le_bytes([meta[20], meta[21], meta[22], meta[23]]);
        let desc_root = u32::from_le_bytes([meta[24], meta[25], meta[26], meta[27]]);
        let param_lo = u32::from_le_bytes([meta[28], meta[29], meta[30], meta[31]]);
        let param_hi = u32::from_le_bytes([meta[32], meta[33], meta[34], meta[35]]);

        let base_thread = wave_idx as u32 * NUM_LANES as u32 + lane as u32;
        let local_x = base_thread % size_x;
        let local_y = if size_x > 0 {
            (base_thread / size_x) % size_y
        } else {
            0
        };
        let local_z = if size_x * size_y > 0 {
            base_thread / (size_x * size_y)
        } else {
            0
        };

        match SReg::from_u8(sreg) {
            Some(SReg::LaneId) => lane as u32,
            Some(SReg::LocalX) => local_x,
            Some(SReg::LocalY) => local_y,
            Some(SReg::LocalZ) => local_z,
            Some(SReg::GroupX) => group_x,
            Some(SReg::GroupY) => group_y,
            Some(SReg::GroupZ) => group_z,
            Some(SReg::GlobalX) => group_x * size_x + local_x,
            Some(SReg::GlobalY) => group_y * size_y + local_y,
            Some(SReg::GlobalZ) => group_z * _size_z + local_z,
            Some(SReg::DescRoot) => desc_root,
            Some(SReg::ParamLo) => param_lo,
            Some(SReg::ParamHi) => param_hi,
            // Graphics SREGs — per-lane values from gfx_sregs
            Some(SReg::VertexId) | Some(SReg::InstanceId) => {
                // Set by VS dispatch in graphics pipeline
                0
            }
            Some(SReg::FragX) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.frag_x[lane]
                } else {
                    0
                }
            }
            Some(SReg::FragY) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.frag_y[lane]
                } else {
                    0
                }
            }
            Some(SReg::BaryI) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.bary_i[lane]
                } else {
                    0
                }
            }
            Some(SReg::BaryJ) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.bary_j[lane]
                } else {
                    0
                }
            }
            Some(SReg::FragZ) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.frag_z[lane]
                } else {
                    0
                }
            }
            Some(SReg::PrimId) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.prim_id
                } else {
                    0
                }
            }
            Some(SReg::FrontFace) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.front_face
                } else {
                    1
                }
            }
            Some(SReg::SampleMask) => {
                if let Some(ref gs) = sm.waves[wave_idx].gfx_sregs {
                    gs.sample_mask[lane]
                } else {
                    0xF
                }
            }
            None => 0,
        }
    }

    /// Execute all waves in an SM round-robin until all are inactive.
    pub fn execute_sm(&mut self, sm_idx: usize, max_steps: usize) -> Result<()> {
        let mut steps = 0usize;

        loop {
            let num_waves = self.sms[sm_idx].waves.len();
            let mut any_active = false;

            for wave_idx in 0..num_waves {
                if !self.sms[sm_idx].waves[wave_idx].active {
                    continue;
                }
                any_active = true;

                if steps >= max_steps {
                    bail!("max steps ({}) exceeded", max_steps);
                }

                self.exec_wave_step(sm_idx, wave_idx)?;
                steps += 1;
            }

            if !any_active {
                break;
            }
        }

        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn exec_wave_step(&mut self, sm_idx: usize, wave_idx: usize) -> Result<()> {
        let pc = self.sms[sm_idx].waves[wave_idx].pc;
        if pc >= self.code.len() {
            self.sms[sm_idx].waves[wave_idx].active = false;
            return Ok(());
        }

        let word = self.code[pc];
        let inst = ShaderInstruction::decode(word)
            .map_err(|e| anyhow::anyhow!("decode error at pc {}: {}", pc, e))?;

        if self.trace_enabled {
            self.trace.push(TraceEntry {
                sm: sm_idx,
                wave: wave_idx,
                pc,
                inst: format!("{:?}", inst),
            });
        }

        self.sms[sm_idx].waves[wave_idx].pc = pc + 1;

        match inst {
            // ─── ALU R3 ops ──────────────────────────────────────────────
            ShaderInstruction::Add { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.wrapping_add(b));
            }
            ShaderInstruction::Sub { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.wrapping_sub(b));
            }
            ShaderInstruction::And { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a & b);
            }
            ShaderInstruction::Or { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a | b);
            }
            ShaderInstruction::Xor { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a ^ b);
            }
            ShaderInstruction::Shl { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.wrapping_shl(b & 31));
            }
            ShaderInstruction::Shr { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.wrapping_shr(b & 31));
            }
            ShaderInstruction::Sar { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    (a as i32).wrapping_shr(b & 31) as u32
                });
            }
            ShaderInstruction::Min { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    (a as i32).min(b as i32) as u32
                });
            }
            ShaderInstruction::Max { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    (a as i32).max(b as i32) as u32
                });
            }
            ShaderInstruction::Minu { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.min(b));
            }
            ShaderInstruction::Maxu { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.max(b));
            }
            ShaderInstruction::MulLo { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| a.wrapping_mul(b));
            }

            // ─── CMP ─────────────────────────────────────────────────────
            ShaderInstruction::Cmp { rd, ra, rb, cond } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                let pred_idx = (rd & 3) as usize;
                let mut pred_bits = 0u16;

                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let a = wave.regs[lane][ra as usize];
                    let b = wave.regs[lane][rb as usize];
                    let result = match cond {
                        CmpCond::Eq => a == b,
                        CmpCond::Ne => a != b,
                        CmpCond::Lt => (a as i32) < (b as i32),
                        CmpCond::Ge => (a as i32) >= (b as i32),
                        CmpCond::Le => (a as i32) <= (b as i32),
                        CmpCond::Gt => (a as i32) > (b as i32),
                        CmpCond::Ltu => a < b,
                        CmpCond::Geu => a >= b,
                    };
                    if result {
                        pred_bits |= 1 << lane;
                    }
                }

                self.sms[sm_idx].waves[wave_idx].pred[pred_idx] = pred_bits;
            }

            // ─── Predicate ops ───────────────────────────────────────────
            ShaderInstruction::Pand { rd, ra, rb } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let result = wave.pred[ra as usize & 3] & wave.pred[rb as usize & 3];
                self.sms[sm_idx].waves[wave_idx].pred[rd as usize & 3] = result;
            }
            ShaderInstruction::Por { rd, ra, rb } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let result = wave.pred[ra as usize & 3] | wave.pred[rb as usize & 3];
                self.sms[sm_idx].waves[wave_idx].pred[rd as usize & 3] = result;
            }
            ShaderInstruction::Pxor { rd, ra, rb } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let result = wave.pred[ra as usize & 3] ^ wave.pred[rb as usize & 3];
                self.sms[sm_idx].waves[wave_idx].pred[rd as usize & 3] = result;
            }
            ShaderInstruction::Pnot { rd, ra, .. } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let result = !wave.pred[ra as usize & 3];
                self.sms[sm_idx].waves[wave_idx].pred[rd as usize & 3] = result;
            }
            ShaderInstruction::Pmov { rd, ra, .. } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let result = wave.pred[ra as usize & 3];
                self.sms[sm_idx].waves[wave_idx].pred[rd as usize & 3] = result;
            }

            // ─── Branches ────────────────────────────────────────────────
            ShaderInstruction::Bra { imm18, .. } => {
                let new_pc = (pc as i64 + imm18 as i64) as usize;
                self.sms[sm_idx].waves[wave_idx].pc = new_pc;
            }
            ShaderInstruction::Pbra { rd, imm18 } => {
                let wave = &mut self.sms[sm_idx].waves[wave_idx];
                let pred_idx = (rd & 3) as usize;
                let pred_mask = wave.pred[pred_idx];
                let taken_mask = wave.exec_mask & pred_mask;
                let not_taken_mask = wave.exec_mask & !pred_mask;

                if taken_mask == 0 {
                    // All lanes not-taken: continue straight
                } else if not_taken_mask == 0 {
                    // All lanes taken: just branch
                    wave.pc = (pc as i64 + imm18 as i64) as usize;
                } else {
                    // Divergence: push reconvergence point, take branch
                    let reconv_pc = pc + 1; // reconvergence point
                    wave.reconv_stack.push(ReconvEntry {
                        pc: reconv_pc,
                        mask: not_taken_mask,
                    });
                    wave.exec_mask = taken_mask;
                    wave.pc = (pc as i64 + imm18 as i64) as usize;
                }
            }
            ShaderInstruction::Ret => {
                let wave = &mut self.sms[sm_idx].waves[wave_idx];
                if let Some(entry) = wave.reconv_stack.pop() {
                    // Reconverge: restore mask and PC
                    wave.exec_mask = entry.mask;
                    wave.pc = entry.pc;
                } else {
                    wave.active = false;
                }
            }

            // ─── Global memory ───────────────────────────────────────────
            ShaderInstruction::Ldw { rd, ra, imm12 } => {
                self.exec_load(sm_idx, wave_idx, rd, ra, imm12, 4);
            }
            ShaderInstruction::Ldb { rd, ra, imm12 } => {
                self.exec_load(sm_idx, wave_idx, rd, ra, imm12, 1);
            }
            ShaderInstruction::Ldh { rd, ra, imm12 } => {
                self.exec_load(sm_idx, wave_idx, rd, ra, imm12, 2);
            }
            ShaderInstruction::Stw { rd, ra, imm12 } => {
                self.exec_store(sm_idx, wave_idx, rd, ra, imm12, 4);
            }
            ShaderInstruction::Stb { rd, ra, imm12 } => {
                self.exec_store(sm_idx, wave_idx, rd, ra, imm12, 1);
            }
            ShaderInstruction::Sth { rd, ra, imm12 } => {
                self.exec_store(sm_idx, wave_idx, rd, ra, imm12, 2);
            }
            ShaderInstruction::Ldp { rd, ra, imm12 } => {
                // Load pointer: same as LDW for simulation purposes
                self.exec_load(sm_idx, wave_idx, rd, ra, imm12, 4);
            }

            // ─── Shared memory ───────────────────────────────────────────
            ShaderInstruction::Ldsw { rd, ra, imm12 } => {
                let sm = &self.sms[sm_idx];
                let wave = &sm.waves[wave_idx];
                let mask = wave.exec_mask;
                let mut results = [0u32; NUM_LANES];
                for (lane, result) in results.iter_mut().enumerate() {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let base = wave.regs[lane][ra as usize];
                    let addr = (base as i32 + imm12 as i32) as usize;
                    *result = if addr + 4 <= sm.shared_mem.len() {
                        u32::from_le_bytes([
                            sm.shared_mem[addr],
                            sm.shared_mem[addr + 1],
                            sm.shared_mem[addr + 2],
                            sm.shared_mem[addr + 3],
                        ])
                    } else {
                        0
                    };
                }
                for (lane, &result) in results.iter().enumerate() {
                    if mask & (1 << lane) != 0 {
                        self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = result;
                    }
                }
            }
            ShaderInstruction::Stsw { rd, ra, imm12 } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                let mut writes: Vec<(usize, u32)> = Vec::new();
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let base = wave.regs[lane][ra as usize];
                    let addr = (base as i32 + imm12 as i32) as usize;
                    let val = wave.regs[lane][rd as usize];
                    writes.push((addr, val));
                }
                for (addr, val) in writes {
                    let sm = &mut self.sms[sm_idx];
                    if addr + 4 <= sm.shared_mem.len() {
                        sm.shared_mem[addr..addr + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }

            // ─── Sync ────────────────────────────────────────────────────
            ShaderInstruction::BarWg => {
                let sm = &mut self.sms[sm_idx];
                sm.barrier_count += 1;
                if sm.barrier_count >= sm.barrier_target {
                    sm.barrier_count = 0;
                    sm.barrier_released = true;
                } else {
                    // Suspend this wave until barrier releases
                    // For simplicity, we just continue (round-robin will handle it)
                    // In a real sim we'd park the wave. Here we let it proceed
                    // since all waves in the workgroup will hit the barrier.
                }
            }
            ShaderInstruction::FenceWg | ShaderInstruction::FenceDev => {
                // Memory fence: no-op in the simulator (single-threaded)
            }

            // ─── Atomics ─────────────────────────────────────────────────
            ShaderInstruction::AtomAdd { rd, ra, rb } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                // Serialized per-lane
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let addr = self.sms[sm_idx].waves[wave_idx].regs[lane][ra as usize] as usize;
                    let addend = self.sms[sm_idx].waves[wave_idx].regs[lane][rb as usize];
                    let old = self.read_u32(addr);
                    self.write_u32(addr, old.wrapping_add(addend));
                    self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = old;
                }
            }
            ShaderInstruction::AtomCas { rd, ra, rb } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let addr = self.sms[sm_idx].waves[wave_idx].regs[lane][ra as usize] as usize;
                    let cmp_val = self.sms[sm_idx].waves[wave_idx].regs[lane][rb as usize];
                    let new_val = self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize];
                    let old = self.read_u32(addr);
                    if old == cmp_val {
                        self.write_u32(addr, new_val);
                    }
                    self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = old;
                }
            }

            // ─── SREG ────────────────────────────────────────────────────
            ShaderInstruction::Sreg { rd, ra, .. } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let val = self.sreg_value(sm_idx, wave_idx, lane, ra);
                    self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = val;
                }
            }

            // ─── Immediate ALU ───────────────────────────────────────────
            ShaderInstruction::Addi { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| a.wrapping_add(b));
            }
            ShaderInstruction::Andi { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| a & b);
            }
            ShaderInstruction::Ori { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| a | b);
            }
            ShaderInstruction::Xori { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| a ^ b);
            }
            ShaderInstruction::Shli { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| {
                    a.wrapping_shl(b & 31)
                });
            }
            ShaderInstruction::Shri { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| {
                    a.wrapping_shr(b & 31)
                });
            }

            // ─── Float ALU (Phase 2) ────────────────────────────────────
            ShaderInstruction::Fadd { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    (f32::from_bits(a) + f32::from_bits(b)).to_bits()
                });
            }
            ShaderInstruction::Fsub { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    (f32::from_bits(a) - f32::from_bits(b)).to_bits()
                });
            }
            ShaderInstruction::Fmul { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    (f32::from_bits(a) * f32::from_bits(b)).to_bits()
                });
            }
            ShaderInstruction::Frcp { rd, ra, .. } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, 0, |a, _| {
                    (1.0f32 / f32::from_bits(a)).to_bits()
                });
            }
            ShaderInstruction::I2f { rd, ra, .. } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, 0, |a, _| {
                    (a as i32 as f32).to_bits()
                });
            }
            ShaderInstruction::F2i { rd, ra, .. } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, 0, |a, _| {
                    f32::from_bits(a) as i32 as u32
                });
            }
            ShaderInstruction::Fcmp { rd, ra, rb, cond } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                let pred_idx = (rd & 3) as usize;
                let mut pred_bits = 0u16;
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let a = f32::from_bits(wave.regs[lane][ra as usize]);
                    let b = f32::from_bits(wave.regs[lane][rb as usize]);
                    let result = match cond {
                        CmpCond::Eq => a == b,
                        CmpCond::Ne => a != b,
                        CmpCond::Lt => a < b,
                        CmpCond::Ge => a >= b,
                        CmpCond::Le => a <= b,
                        CmpCond::Gt => a > b,
                        CmpCond::Ltu => a < b,
                        CmpCond::Geu => a >= b,
                    };
                    if result {
                        pred_bits |= 1 << lane;
                    }
                }
                self.sms[sm_idx].waves[wave_idx].pred[pred_idx] = pred_bits;
            }

            // ─── Float min/max/sqrt/rsq ─────────────────────────────────
            ShaderInstruction::Fmin { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    f32::from_bits(a).min(f32::from_bits(b)).to_bits()
                });
            }
            ShaderInstruction::Fmax { rd, ra, rb } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, rb, |a, b| {
                    f32::from_bits(a).max(f32::from_bits(b)).to_bits()
                });
            }
            ShaderInstruction::Fsqrt { rd, ra, .. } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, 0, |a, _| {
                    f32::from_bits(a).sqrt().to_bits()
                });
            }
            ShaderInstruction::Frsq { rd, ra, .. } => {
                self.exec_alu_r3(sm_idx, wave_idx, rd, ra, 0, |a, _| {
                    (1.0f32 / f32::from_bits(a).sqrt()).to_bits()
                });
            }

            // ─── MOV ────────────────────────────────────────────────────
            ShaderInstruction::Mov { rd, ra, imm12 } => {
                self.exec_alu_imm(sm_idx, wave_idx, rd, ra, imm12, |a, b| a.wrapping_add(b));
            }

            // ─── TEX ─────────────────────────────────────────────────────
            ShaderInstruction::Tex { rd, ra, rb, subop } => {
                self.exec_tex(sm_idx, wave_idx, rd, ra, rb, subop);
            }

            // ─── QUAD_SHFL ──────────────────────────────────────────────
            ShaderInstruction::QuadShfl { rd, ra, mode, .. } => {
                let wave = &self.sms[sm_idx].waves[wave_idx];
                let mask = wave.exec_mask;
                let mut results = [0u32; NUM_LANES];
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) == 0 {
                        continue;
                    }
                    let quad_base = lane & !3; // align to quad boundary
                    let lane_in_quad = lane & 3;
                    let src_lane = match mode {
                        // SHFL_X: swap lanes 0↔1, 2↔3 within quad
                        QuadShflMode::ShflX => quad_base + (lane_in_quad ^ 1),
                        // SHFL_Y: swap lanes 0↔2, 1↔3 within quad
                        QuadShflMode::ShflY => quad_base + (lane_in_quad ^ 2),
                    };
                    results[lane] = wave.regs[src_lane][ra as usize];
                }
                for lane in 0..NUM_LANES {
                    if mask & (1 << lane) != 0 {
                        self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = results[lane];
                    }
                }
            }

            // ─── INTERP ─────────────────────────────────────────────────
            ShaderInstruction::Interp { rd, subop, .. } => {
                self.exec_interp(sm_idx, wave_idx, rd, subop);
            }
        }

        Ok(())
    }

    fn exec_alu_r3(
        &mut self,
        sm_idx: usize,
        wave_idx: usize,
        rd: u8,
        ra: u8,
        rb: u8,
        op: impl Fn(u32, u32) -> u32,
    ) {
        let wave = &self.sms[sm_idx].waves[wave_idx];
        let mask = wave.exec_mask;
        let mut results = [0u32; NUM_LANES];
        for (lane, result) in results.iter_mut().enumerate() {
            if mask & (1 << lane) != 0 {
                *result = op(wave.regs[lane][ra as usize], wave.regs[lane][rb as usize]);
            }
        }
        for (lane, &result) in results.iter().enumerate() {
            if mask & (1 << lane) != 0 {
                self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = result;
            }
        }
    }

    fn exec_alu_imm(
        &mut self,
        sm_idx: usize,
        wave_idx: usize,
        rd: u8,
        ra: u8,
        imm12: i16,
        op: impl Fn(u32, u32) -> u32,
    ) {
        let wave = &self.sms[sm_idx].waves[wave_idx];
        let mask = wave.exec_mask;
        let imm_val = imm12 as i32 as u32;
        let mut results = [0u32; NUM_LANES];
        for (lane, result) in results.iter_mut().enumerate() {
            if mask & (1 << lane) != 0 {
                *result = op(wave.regs[lane][ra as usize], imm_val);
            }
        }
        for (lane, &result) in results.iter().enumerate() {
            if mask & (1 << lane) != 0 {
                self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = result;
            }
        }
    }

    fn exec_load(
        &mut self,
        sm_idx: usize,
        wave_idx: usize,
        rd: u8,
        ra: u8,
        imm12: i16,
        width: usize,
    ) {
        let mask = self.sms[sm_idx].waves[wave_idx].exec_mask;
        for lane in 0..NUM_LANES {
            if mask & (1 << lane) == 0 {
                continue;
            }
            let base = self.sms[sm_idx].waves[wave_idx].regs[lane][ra as usize];
            let addr = (base as i32 + imm12 as i32) as usize;
            let val = match width {
                1 => self.read_u8_mem(addr) as u32,
                2 => self.read_u16_mem(addr) as u32,
                4 => self.read_u32(addr),
                _ => 0,
            };
            self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = val;
        }
    }

    fn exec_store(
        &mut self,
        sm_idx: usize,
        wave_idx: usize,
        rd: u8,
        ra: u8,
        imm12: i16,
        width: usize,
    ) {
        let wave = &self.sms[sm_idx].waves[wave_idx];
        let mask = wave.exec_mask;
        let mut writes = Vec::new();
        for lane in 0..NUM_LANES {
            if mask & (1 << lane) == 0 {
                continue;
            }
            let base = wave.regs[lane][ra as usize];
            let addr = (base as i32 + imm12 as i32) as usize;
            let val = wave.regs[lane][rd as usize];
            writes.push((addr, val, width));
        }
        for (addr, val, width) in writes {
            match width {
                1 => self.write_u8_mem(addr, val as u8),
                2 => self.write_u16_mem(addr, val as u16),
                4 => self.write_u32(addr, val),
                _ => {}
            }
        }
    }

    /// Execute TEX instruction: texture sample.
    /// ra = packed FP16 UV coords (U[31:16] V[15:0])
    /// rb = register containing image descriptor index
    /// subop = sampler index (immediate)
    /// Returns packed RGBA8 in rd.
    #[allow(clippy::needless_range_loop)]
    fn exec_tex(&mut self, sm_idx: usize, wave_idx: usize, rd: u8, ra: u8, rb: u8, _subop: u8) {
        let wave = &self.sms[sm_idx].waves[wave_idx];
        let mask = wave.exec_mask;
        let mut results = [0u32; NUM_LANES];

        for lane in 0..NUM_LANES {
            if mask & (1 << lane) == 0 {
                continue;
            }
            let coord_packed = wave.regs[lane][ra as usize];
            let img_idx = wave.regs[lane][rb as usize];

            // Unpack FP16 UV: U = upper 16 bits, V = lower 16 bits
            let u_fp16 = (coord_packed >> 16) as u16;
            let v_fp16 = coord_packed as u16;
            let u = fp16_to_f32(u_fp16);
            let v = fp16_to_f32(v_fp16);

            // Look up image descriptor from desc_root
            let desc_addr = self.desc_root as usize + img_idx as usize * 32;
            let img_base = {
                let lo = self.read_u32(desc_addr + 8) as u64;
                let hi = self.read_u32(desc_addr + 12) as u64;
                (hi << 32) | lo
            } as usize;
            let img_size = {
                let lo = self.read_u32(desc_addr + 16) as u64;
                let hi = self.read_u32(desc_addr + 20) as u64;
                (hi << 32) | lo
            };
            // aux encodes width in lower 16 bits, height in upper 16
            let aux = self.read_u32(desc_addr + 24);
            let tex_w = (aux & 0xFFFF) as usize;
            let tex_h = (aux >> 16) as usize;

            if tex_w == 0 || tex_h == 0 || img_size == 0 {
                results[lane] = 0;
                continue;
            }

            // Nearest sampling: clamp UV to [0,1), map to texel coords
            let uc = u.clamp(0.0, 1.0 - f32::EPSILON);
            let vc = v.clamp(0.0, 1.0 - f32::EPSILON);
            let tx = (uc * tex_w as f32) as usize;
            let ty = (vc * tex_h as f32) as usize;
            let texel_addr = img_base + (ty * tex_w + tx) * 4;
            results[lane] = self.read_u32(texel_addr);
        }

        for lane in 0..NUM_LANES {
            if mask & (1 << lane) != 0 {
                self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = results[lane];
            }
        }
    }

    /// Execute INTERP instruction: hardware varying interpolation.
    /// Uses per-lane barycentrics from GfxSregs and per-vertex varyings from AttrBuf.
    #[allow(clippy::needless_range_loop)]
    fn exec_interp(&mut self, sm_idx: usize, wave_idx: usize, rd: u8, varying_idx: u8) {
        let sm = &self.sms[sm_idx];
        let wave = &sm.waves[wave_idx];
        let mask = wave.exec_mask;
        let mut results = [0u32; NUM_LANES];

        let has_attr = sm.attr_buf.is_some();
        let has_gfx = wave.gfx_sregs.is_some();

        for lane in 0..NUM_LANES {
            if mask & (1 << lane) == 0 {
                continue;
            }
            if !has_attr || !has_gfx {
                continue;
            }
            let attr = sm.attr_buf.as_ref().unwrap();
            let gs = wave.gfx_sregs.as_ref().unwrap();

            let vi = varying_idx as usize;
            if vi >= attr.varying_count {
                continue;
            }

            // Get per-vertex varying values (f32)
            let v0 = f32::from_bits(attr.varyings[0][vi]);
            let v1 = f32::from_bits(attr.varyings[1][vi]);
            let v2 = f32::from_bits(attr.varyings[2][vi]);

            // Get barycentrics for this lane
            let lambda_i = f32::from_bits(gs.bary_i[lane]);
            let lambda_j = f32::from_bits(gs.bary_j[lane]);
            let lambda_k = 1.0 - lambda_i - lambda_j;

            // SMOOTH interpolation: perspective-correct (simplified for V1)
            let interp = v0 * lambda_k + v1 * lambda_i + v2 * lambda_j;
            results[lane] = interp.to_bits();
        }

        for lane in 0..NUM_LANES {
            if mask & (1 << lane) != 0 {
                self.sms[sm_idx].waves[wave_idx].regs[lane][rd as usize] = results[lane];
            }
        }
    }
}

/// Convert FP16 (IEEE 754 half-precision) bit pattern to f32.
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            // Zero
            f32::from_bits(sign << 31)
        } else {
            // Denormalized: convert to normalized f32
            let mut m = mant;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f32_exp = ((e + 127) as u32) & 0xFF;
            f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Inf or NaN
        f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13))
    } else {
        // Normalized
        let f32_exp = (exp as i32 - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

/// Convert f32 to FP16 bit pattern.
pub fn f32_to_fp16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;

    if exp == 0 {
        // Zero or denorm → fp16 zero
        sign << 15
    } else if exp == 0xFF {
        // Inf or NaN
        (sign << 15) | (0x1F << 10) | ((mant >> 13) as u16 & 0x3FF)
    } else {
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            // Overflow → Inf
            (sign << 15) | (0x1F << 10)
        } else if new_exp <= 0 {
            // Underflow → zero
            sign << 15
        } else {
            (sign << 15) | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }
}
