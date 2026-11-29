// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for SREG (special register) instruction.

use ordo::asm::assemble_shader;
use ordo::sim::{GpuSimulator, SmInitParams};

fn reg(sim: &GpuSimulator, lane: usize, reg: usize) -> u32 {
    sim.sms[0].waves[0].regs[lane][reg]
}

fn run_shader_dispatch(src: &str, group_id: [u32; 3], group_size: [u32; 3]) -> GpuSimulator {
    let code = assemble_shader(src).expect("assembly failed");
    let mut sim = GpuSimulator::new(1048576);
    sim.load_code(&code);
    let total = group_size[0] * group_size[1] * group_size[2];
    let num_waves = total.div_ceil(16) as usize;
    sim.init_sm(SmInitParams {
        sm_idx: 0,
        num_waves,
        group_id,
        group_size,
        desc_root: 0x1000,
        param_lo: 0xAAAA,
        param_hi: 0xBBBB,
    });
    sim.execute_sm(0, 100000).expect("execution failed");
    sim
}

#[test]
fn sim_sreg_lane_id() {
    let sim = run_shader_dispatch("SREG r1, LANE_ID\nRET", [0, 0, 0], [16, 1, 1]);
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), lane as u32, "lane {lane}");
    }
}

#[test]
fn sim_sreg_local_x() {
    let sim = run_shader_dispatch("SREG r1, LOCAL_X\nRET", [0, 0, 0], [16, 1, 1]);
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), lane as u32, "lane {lane}");
    }
}

#[test]
fn sim_sreg_local_y() {
    // 4x4x1 workgroup: local_y = thread / 4
    let sim = run_shader_dispatch("SREG r1, LOCAL_Y\nRET", [0, 0, 0], [4, 4, 1]);
    for lane in 0..16 {
        let expected = lane as u32 / 4;
        assert_eq!(reg(&sim, lane, 1), expected, "lane {lane}");
    }
}

#[test]
fn sim_sreg_local_z() {
    // 4x2x2 workgroup: local_z = thread / (4*2)
    let sim = run_shader_dispatch("SREG r1, LOCAL_Z\nRET", [0, 0, 0], [4, 2, 2]);
    for lane in 0..16 {
        let expected = lane as u32 / 8;
        assert_eq!(reg(&sim, lane, 1), expected, "lane {lane}");
    }
}

#[test]
fn sim_sreg_group_xyz() {
    let sim = run_shader_dispatch(
        "SREG r1, GROUP_X\nSREG r2, GROUP_Y\nSREG r3, GROUP_Z\nRET",
        [3, 7, 11],
        [16, 1, 1],
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 3, "lane {lane}");
        assert_eq!(reg(&sim, lane, 2), 7, "lane {lane}");
        assert_eq!(reg(&sim, lane, 3), 11, "lane {lane}");
    }
}

#[test]
fn sim_sreg_global_x() {
    // group_id=(2,0,0), group_size=(16,1,1) → global_x = 2*16 + local_x
    let sim = run_shader_dispatch("SREG r1, GLOBAL_X\nRET", [2, 0, 0], [16, 1, 1]);
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 32 + lane as u32, "lane {lane}");
    }
}

#[test]
fn sim_sreg_desc_root() {
    let sim = run_shader_dispatch("SREG r1, DESC_ROOT\nRET", [0, 0, 0], [16, 1, 1]);
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 0x1000, "lane {lane}");
    }
}

#[test]
fn sim_sreg_param() {
    let sim = run_shader_dispatch(
        "SREG r1, PARAM_LO\nSREG r2, PARAM_HI\nRET",
        [0, 0, 0],
        [16, 1, 1],
    );
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 1), 0xAAAA, "lane {lane}");
        assert_eq!(reg(&sim, lane, 2), 0xBBBB, "lane {lane}");
    }
}
