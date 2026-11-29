// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for float ALU instructions (FADD, FSUB, FMUL, FRCP, FMIN, FMAX, FSQRT, FRSQ, I2F, F2I, FCMP).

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

fn regf(sim: &GpuSimulator, lane: usize, r: usize) -> f32 {
    f32::from_bits(reg(sim, lane, r))
}

#[test]
fn sim_i2f() {
    let sim = run_shader("ADDI r1, r0, 42\nI2F r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 42.0, "lane {lane}");
    }
}

#[test]
fn sim_i2f_negative() {
    // -10 via sign extension of imm12
    let sim = run_shader("ADDI r1, r0, -10\nI2F r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), -10.0, "lane {lane}");
    }
}

#[test]
fn sim_f2i() {
    let sim = run_shader("ADDI r1, r0, 7\nI2F r2, r1\nF2I r3, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3) as i32, 7, "lane {lane}");
    }
}

#[test]
fn sim_f2i_negative() {
    let sim = run_shader("ADDI r1, r0, -5\nI2F r2, r1\nF2I r3, r2\nRET");
    for lane in 0..16 {
        assert_eq!(reg(&sim, lane, 3) as i32, -5, "lane {lane}");
    }
}

#[test]
fn sim_fadd() {
    let sim = run_shader(
        "ADDI r1, r0, 3\nI2F r1, r1\n\
         ADDI r2, r0, 4\nI2F r2, r2\n\
         FADD r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), 7.0, "lane {lane}");
    }
}

#[test]
fn sim_fsub() {
    let sim = run_shader(
        "ADDI r1, r0, 10\nI2F r1, r1\n\
         ADDI r2, r0, 3\nI2F r2, r2\n\
         FSUB r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), 7.0, "lane {lane}");
    }
}

#[test]
fn sim_fmul() {
    let sim = run_shader(
        "ADDI r1, r0, 6\nI2F r1, r1\n\
         ADDI r2, r0, 7\nI2F r2, r2\n\
         FMUL r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), 42.0, "lane {lane}");
    }
}

#[test]
fn sim_frcp() {
    let sim = run_shader("ADDI r1, r0, 4\nI2F r1, r1\nFRCP r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 0.25, "lane {lane}");
    }
}

#[test]
fn sim_frcp_one() {
    let sim = run_shader("ADDI r1, r0, 1\nI2F r1, r1\nFRCP r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 1.0, "lane {lane}");
    }
}

#[test]
fn sim_fcmp_eq() {
    let sim = run_shader(
        "ADDI r1, r0, 5\nI2F r1, r1\n\
         ADDI r2, r0, 5\nI2F r2, r2\n\
         FCMP.EQ p0, r1, r2\nRET",
    );
    // All lanes should have pred true (5.0 == 5.0)
    assert_eq!(sim.sms[0].waves[0].pred[0], 0xFFFF);
}

#[test]
fn sim_fcmp_lt() {
    let sim = run_shader(
        "ADDI r1, r0, 3\nI2F r1, r1\n\
         ADDI r2, r0, 5\nI2F r2, r2\n\
         FCMP.LT p0, r1, r2\nRET",
    );
    // 3.0 < 5.0 is true for all lanes
    assert_eq!(sim.sms[0].waves[0].pred[0], 0xFFFF);
}

#[test]
fn sim_fcmp_gt_false() {
    let sim = run_shader(
        "ADDI r1, r0, 3\nI2F r1, r1\n\
         ADDI r2, r0, 5\nI2F r2, r2\n\
         FCMP.GT p0, r1, r2\nRET",
    );
    // 3.0 > 5.0 is false for all lanes
    assert_eq!(sim.sms[0].waves[0].pred[0], 0x0000);
}

#[test]
fn sim_float_compound() {
    // Compute (3 + 4) * 2 = 14.0
    let sim = run_shader(
        "ADDI r1, r0, 3\nI2F r1, r1\n\
         ADDI r2, r0, 4\nI2F r2, r2\n\
         FADD r3, r1, r2\n\
         ADDI r4, r0, 2\nI2F r4, r4\n\
         FMUL r5, r3, r4\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 5), 14.0, "lane {lane}");
    }
}

#[test]
fn sim_float_division_via_rcp() {
    // 10 / 5 = 10 * rcp(5) = 2.0
    let sim = run_shader(
        "ADDI r1, r0, 10\nI2F r1, r1\n\
         ADDI r2, r0, 5\nI2F r2, r2\n\
         FRCP r3, r2\n\
         FMUL r4, r1, r3\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 4), 2.0, "lane {lane}");
    }
}

#[test]
fn sim_fmin() {
    // fmin(3.0, 7.0) = 3.0
    let sim = run_shader(
        "ADDI r1, r0, 3\nI2F r1, r1\n\
         ADDI r2, r0, 7\nI2F r2, r2\n\
         FMIN r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), 3.0, "lane {lane}");
    }
}

#[test]
fn sim_fmin_negative() {
    // fmin(-2.0, 5.0) = -2.0
    let sim = run_shader(
        "ADDI r1, r0, -2\nI2F r1, r1\n\
         ADDI r2, r0, 5\nI2F r2, r2\n\
         FMIN r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), -2.0, "lane {lane}");
    }
}

#[test]
fn sim_fmax() {
    // fmax(3.0, 7.0) = 7.0
    let sim = run_shader(
        "ADDI r1, r0, 3\nI2F r1, r1\n\
         ADDI r2, r0, 7\nI2F r2, r2\n\
         FMAX r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), 7.0, "lane {lane}");
    }
}

#[test]
fn sim_fmax_negative() {
    // fmax(-2.0, 5.0) = 5.0
    let sim = run_shader(
        "ADDI r1, r0, -2\nI2F r1, r1\n\
         ADDI r2, r0, 5\nI2F r2, r2\n\
         FMAX r3, r1, r2\nRET",
    );
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 3), 5.0, "lane {lane}");
    }
}

#[test]
fn sim_fsqrt() {
    // sqrt(16.0) = 4.0
    let sim = run_shader("ADDI r1, r0, 16\nI2F r1, r1\nFSQRT r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 4.0, "lane {lane}");
    }
}

#[test]
fn sim_fsqrt_one() {
    // sqrt(1.0) = 1.0
    let sim = run_shader("ADDI r1, r0, 1\nI2F r1, r1\nFSQRT r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 1.0, "lane {lane}");
    }
}

#[test]
fn sim_frsq() {
    // 1/sqrt(4.0) = 0.5
    let sim = run_shader("ADDI r1, r0, 4\nI2F r1, r1\nFRSQ r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 0.5, "lane {lane}");
    }
}

#[test]
fn sim_frsq_one() {
    // 1/sqrt(1.0) = 1.0
    let sim = run_shader("ADDI r1, r0, 1\nI2F r1, r1\nFRSQ r2, r1\nRET");
    for lane in 0..16 {
        assert_eq!(regf(&sim, lane, 2), 1.0, "lane {lane}");
    }
}
