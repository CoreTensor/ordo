// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for global memory load/store instructions.

use ordo::asm::assemble_shader;
use ordo::sim::{GpuSimulator, SmInitParams};

fn reg(sim: &GpuSimulator, lane: usize, reg: usize) -> u32 {
    sim.sms[0].waves[0].regs[lane][reg]
}

fn run_shader_with_mem(src: &str, setup: impl FnOnce(&mut GpuSimulator)) -> GpuSimulator {
    let code = assemble_shader(src).expect("assembly failed");
    let mut sim = GpuSimulator::new(1048576);
    setup(&mut sim);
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

#[test]
fn sim_stw_ldw() {
    // Store a value then load it back
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 42\n\
         ADDI r2, r0, 0\n\
         STW r1, r2, 256\n\
         LDW r3, r2, 256\n\
         RET",
        |_| {},
    );
    // All lanes wrote 42 to the same address and read it back
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 42, "lane {lane}");
    }
}

#[test]
fn sim_stb_ldb() {
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0xAB\n\
         ADDI r2, r0, 0\n\
         STB r1, r2, 512\n\
         LDB r3, r2, 512\n\
         RET",
        |_| {},
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0xAB, "lane {lane}");
    }
}

#[test]
fn sim_sth_ldh() {
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0x7FF\n\
         ADDI r2, r0, 0\n\
         STH r1, r2, 768\n\
         LDH r3, r2, 768\n\
         RET",
        |_| {},
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0x7FF, "lane {lane}");
    }
}

#[test]
fn sim_ldw_preloaded() {
    // Pre-load memory, then read it
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0\n\
         LDW r2, r1, 0\n\
         RET",
        |sim| {
            sim.write_u32(0, 0xDEADBEEF);
        },
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 0xDEADBEEF, "lane {lane}");
    }
}

#[test]
fn sim_stw_ldw_offset() {
    // Use non-zero base register + offset
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 100\n\
         ADDI r2, r0, 42\n\
         STW r2, r1, 56\n\
         LDW r3, r1, 56\n\
         RET",
        |_| {},
    );
    // Address = 100 + 56 = 156
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 42, "lane {lane}");
    }
}

#[test]
fn sim_ldp() {
    // LDP works same as LDW in simulation
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0\n\
         LDP r2, r1, 0\n\
         RET",
        |sim| {
            sim.write_u32(0, 0x12345678);
        },
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 0x12345678, "lane {lane}");
    }
}
