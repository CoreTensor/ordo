// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for ATOM_ADD and ATOM_CAS.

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
fn sim_atom_add() {
    // All 16 lanes atomically add 1 to the same address
    // Result should be 16 (each lane adds 1 serially)
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0\n\
         ADDI r2, r0, 1\n\
         ATOM_ADD r3, r1, r2\n\
         RET",
        |sim| {
            sim.write_u32(0, 0); // initial value
        },
    );
    // Final value at address 0 should be 16 (16 lanes each adding 1)
    assert_eq!(sim.read_u32(0), 16);
    // Each lane's r3 should have the old value it saw (0..15 in some order)
    // Since lanes are serialized, lane 0 sees 0, lane 1 sees 1, etc.
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), lane as u32, "lane {lane}");
    }
}

#[test]
fn sim_atom_add_nonzero() {
    // Start with value 100, each lane adds 5
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0\n\
         ADDI r2, r0, 5\n\
         ATOM_ADD r3, r1, r2\n\
         RET",
        |sim| {
            sim.write_u32(0, 100);
        },
    );
    assert_eq!(sim.read_u32(0), 100 + 16 * 5);
    assert_eq!(reg(&sim, 0, 3), 100); // first lane sees initial
}

#[test]
fn sim_atom_cas_success() {
    // CAS: if mem[addr] == rb, write rd; return old value
    // Compare value in rb = 0 (matches initial), new value in rd = 42
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0\n\
         ADDI r2, r0, 0\n\
         ADDI r3, r0, 42\n\
         ATOM_CAS r3, r1, r2\n\
         RET",
        |sim| {
            sim.write_u32(0, 0); // initial = 0
        },
    );
    // Only lane 0 succeeds (CAS changes 0→42), subsequent lanes see 42 != 0
    assert_eq!(sim.read_u32(0), 42);
    assert_eq!(reg(&sim, 0, 3), 0); // old value = 0
}

#[test]
fn sim_atom_cas_failure() {
    // CAS: compare value doesn't match → no write
    let sim = run_shader_with_mem(
        "ADDI r1, r0, 0\n\
         ADDI r2, r0, 999\n\
         ADDI r3, r0, 42\n\
         ATOM_CAS r3, r1, r2\n\
         RET",
        |sim| {
            sim.write_u32(0, 0); // initial = 0, compare = 999, won't match
        },
    );
    assert_eq!(sim.read_u32(0), 0); // unchanged
    // All lanes get old value = 0
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 0, "lane {lane}");
    }
}
