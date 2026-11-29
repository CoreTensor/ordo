// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for immediate ALU instructions (ADDI, ANDI, ORI, XORI, SHLI, SHRI).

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
fn sim_addi() {
    let sim = run_shader("ADDI r1, r0, 42\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 42, "lane {lane}");
    }
}

#[test]
fn sim_addi_negative() {
    let sim = run_shader("ADDI r1, r0, -10\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1) as i32, -10, "lane {lane}");
    }
}

#[test]
fn sim_andi() {
    let sim = run_shader("ADDI r1, r0, 0xFF\nANDI r2, r1, 0x0F\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 0x0F, "lane {lane}");
    }
}

#[test]
fn sim_ori() {
    let sim = run_shader("ADDI r1, r0, 0xF0\nORI r2, r1, 0x0F\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 0xFF, "lane {lane}");
    }
}

#[test]
fn sim_xori() {
    let sim = run_shader("ADDI r1, r0, 0xFF\nXORI r2, r1, 0xFF\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 0, "lane {lane}");
    }
}

#[test]
fn sim_shli() {
    let sim = run_shader("ADDI r1, r0, 1\nSHLI r2, r1, 8\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 256, "lane {lane}");
    }
}

#[test]
fn sim_shri() {
    let sim = run_shader("ADDI r1, r0, 256\nSHRI r2, r1, 4\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 16, "lane {lane}");
    }
}

#[test]
fn sim_addi_chain() {
    let sim = run_shader("ADDI r1, r0, 10\nADDI r2, r1, 20\nADDI r3, r2, 30\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 10, "lane {lane}");
        assert_eq!(reg(&sim, lane, 2), 30, "lane {lane}");
        assert_eq!(reg(&sim, lane, 3), 60, "lane {lane}");
    }
}
