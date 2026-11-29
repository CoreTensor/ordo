// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for shared memory (LDSW/STSW) and BAR_WG.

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
fn sim_stsw_ldsw() {
    // Store to shared mem then load back
    // Use addresses beyond the metadata region (bytes 0..36 are used for SREG metadata)
    let sim = run_shader(
        "ADDI r1, r0, 42\n\
         ADDI r2, r0, 100\n\
         STSW r1, r2, 0\n\
         LDSW r3, r2, 0\n\
         RET",
    );
    // All lanes wrote 42 to shared_mem[100] and read it back
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 42, "lane {lane}");
    }
}

#[test]
fn sim_shared_mem_different_offsets() {
    // Store different values at different offsets, read them back
    let sim = run_shader(
        "ADDI r1, r0, 10\n\
         ADDI r2, r0, 20\n\
         ADDI r10, r0, 200\n\
         STSW r1, r10, 0\n\
         STSW r2, r10, 4\n\
         LDSW r3, r10, 0\n\
         LDSW r4, r10, 4\n\
         RET",
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3), 10, "lane {lane}");
        assert_eq!(reg(&sim, lane, 4), 20, "lane {lane}");
    }
}

#[test]
fn sim_bar_wg_single_wave() {
    // BAR_WG with single wave should not deadlock
    let sim = run_shader(
        "ADDI r1, r0, 1\n\
         BAR_WG\n\
         ADDI r2, r0, 2\n\
         RET",
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 1);
        assert_eq!(reg(&sim, lane, 2), 2);
    }
}

#[test]
fn sim_fence_wg_noop() {
    let sim = run_shader("ADDI r1, r0, 42\nFENCE_WG\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 42);
    }
}

#[test]
fn sim_fence_dev_noop() {
    let sim = run_shader("ADDI r1, r0, 42\nFENCE_DEV\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 42);
    }
}
