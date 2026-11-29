// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for BRA, PBRA divergence/reconvergence, and RET.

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
fn sim_bra_forward() {
    // BRA skips over ADDI r2
    let sim = run_shader(
        "ADDI r1, r0, 1\n\
         BRA skip\n\
         ADDI r2, r0, 99\n\
         skip:\n\
         ADDI r3, r0, 42\n\
         RET",
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 1, "lane {lane}");
        assert_eq!(reg(&sim, lane, 2), 0, "lane {lane} r2 should be skipped");
        assert_eq!(reg(&sim, lane, 3), 42, "lane {lane}");
    }
}

#[test]
fn sim_bra_backward_loop() {
    // Simple loop: r1 counts from 0 to 5
    let sim = run_shader(
        "ADDI r1, r0, 0\n\
         ADDI r2, r0, 5\n\
         loop:\n\
         ADDI r1, r1, 1\n\
         CMP.LT p0, r1, r2\n\
         PBRA p0, loop\n\
         RET",
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 5, "lane {lane}");
    }
}

#[test]
fn sim_ret_deactivates_wave() {
    let sim = run_shader("ADDI r1, r0, 42\nRET\nADDI r2, r0, 99");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 42, "lane {lane}");
        assert_eq!(reg(&sim, lane, 2), 0, "lane {lane} should not execute");
    }
}

#[test]
fn sim_pbra_all_taken() {
    // All lanes have same value → all take branch → skip ADDI r2
    let sim = run_shader(
        "ADDI r1, r0, 1\n\
         ADDI r3, r0, 1\n\
         CMP.EQ p0, r1, r3\n\
         PBRA p0, skip\n\
         ADDI r2, r0, 99\n\
         skip:\n\
         ADDI r4, r0, 42\n\
         RET",
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 0, "lane {lane} should skip");
        assert_eq!(reg(&sim, lane, 4), 42, "lane {lane}");
    }
}

#[test]
fn sim_pbra_none_taken() {
    // All lanes false → none take branch → execute ADDI r2
    let sim = run_shader(
        "ADDI r1, r0, 1\n\
         ADDI r3, r0, 2\n\
         CMP.EQ p0, r1, r3\n\
         PBRA p0, skip\n\
         ADDI r2, r0, 99\n\
         skip:\n\
         ADDI r4, r0, 42\n\
         RET",
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 2), 99, "lane {lane} should execute");
        assert_eq!(reg(&sim, lane, 4), 42, "lane {lane}");
    }
}
