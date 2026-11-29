// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for ALU R3 instructions.

use ordo::asm::assemble_shader;
use ordo::sim::{GpuSimulator, SmInitParams};

fn run_shader(src: &str) -> GpuSimulator {
    let code = assemble_shader(src).expect("assembly failed");
    let mut sim = GpuSimulator::new(1048576);
    sim.load_code(&code);
    sim.init_sm(SmInitParams {
        sm_idx: 0,
        num_waves: 1,
        group_id: [0, 0, 0],
        group_size: [16, 1, 1],
        desc_root: 0,
        param_lo: 0,
        param_hi: 0,
    });
    sim.execute_sm(0, 100000).expect("execution failed");
    sim
}

fn reg(sim: &GpuSimulator, lane: usize, reg: usize) -> u32 {
    sim.sms[0].waves[0].regs[lane][reg]
}

#[test]
fn sim_add() {
    let sim = run_shader("ADDI r1, r0, 10\nADDI r2, r0, 20\nADD r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 30, "lane {lane}");
    }
}

#[test]
fn sim_sub() {
    let sim = run_shader("ADDI r1, r0, 50\nADDI r2, r0, 20\nSUB r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 30, "lane {lane}");
    }
}

#[test]
fn sim_and() {
    let sim = run_shader("ADDI r1, r0, 0xFF\nADDI r2, r0, 0x0F\nAND r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0x0F, "lane {lane}");
    }
}

#[test]
fn sim_or() {
    let sim = run_shader("ADDI r1, r0, 0xF0\nADDI r2, r0, 0x0F\nOR r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0xFF, "lane {lane}");
    }
}

#[test]
fn sim_xor() {
    let sim = run_shader("ADDI r1, r0, 0xFF\nADDI r2, r0, 0xFF\nXOR r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0, "lane {lane}");
    }
}

#[test]
fn sim_shl() {
    let sim = run_shader("ADDI r1, r0, 1\nADDI r2, r0, 4\nSHL r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 16, "lane {lane}");
    }
}

#[test]
fn sim_shr() {
    let sim = run_shader("ADDI r1, r0, 256\nADDI r2, r0, 4\nSHR r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 16, "lane {lane}");
    }
}

#[test]
fn sim_sar() {
    // -16 >> 2 = -4 (arithmetic shift)
    let sim = run_shader("ADDI r1, r0, -16\nADDI r2, r0, 2\nSAR r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3) as i32, -4, "lane {lane}");
    }
}

#[test]
fn sim_min() {
    // Signed min: min(-5, 3) = -5
    let sim = run_shader("ADDI r1, r0, -5\nADDI r2, r0, 3\nMIN r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3) as i32, -5, "lane {lane}");
    }
}

#[test]
fn sim_max() {
    // Signed max: max(-5, 3) = 3
    let sim = run_shader("ADDI r1, r0, -5\nADDI r2, r0, 3\nMAX r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 3, "lane {lane}");
    }
}

#[test]
fn sim_minu() {
    // Unsigned min: minu(5, 3) = 3
    let sim = run_shader("ADDI r1, r0, 5\nADDI r2, r0, 3\nMINU r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 3, "lane {lane}");
    }
}

#[test]
fn sim_maxu() {
    // Unsigned max: maxu(5, 3) = 5
    let sim = run_shader("ADDI r1, r0, 5\nADDI r2, r0, 3\nMAXU r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 5, "lane {lane}");
    }
}

#[test]
fn sim_mul_lo() {
    let sim = run_shader("ADDI r1, r0, 7\nADDI r2, r0, 6\nMUL_LO r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 42, "lane {lane}");
    }
}

#[test]
fn sim_wrapping_add() {
    // 0xFFFFFFFF + 1 = 0 (wrapping)
    let sim = run_shader("ADDI r1, r0, -1\nADDI r2, r0, 1\nADD r3, r1, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0, "lane {lane}");
    }
}

#[test]
fn sim_mov_reg() {
    // MOV r2, r1 (2-operand register move)
    let sim = run_shader("ADDI r1, r0, 42\nMOV r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 42, "lane {lane}");
    }
}

#[test]
fn sim_mov_imm() {
    // MOV r2, r1, 10 (3-operand: rd = ra + sext(imm12))
    let sim = run_shader("ADDI r1, r0, 5\nMOV r2, r1, 10\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 15, "lane {lane}");
    }
}
