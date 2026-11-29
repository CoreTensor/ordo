// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for CMP conditions and predicate operations.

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

fn pred(sim: &GpuSimulator, p: usize) -> u16 {
    sim.sms[0].waves[0].pred[p]
}

#[test]
fn sim_cmp_eq_true() {
    let sim = run_shader("ADDI r1, r0, 5\nADDI r2, r0, 5\nCMP.EQ p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF); // all lanes true
}

#[test]
fn sim_cmp_eq_false() {
    let sim = run_shader("ADDI r1, r0, 5\nADDI r2, r0, 6\nCMP.EQ p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0x0000); // all lanes false
}

#[test]
fn sim_cmp_ne() {
    let sim = run_shader("ADDI r1, r0, 5\nADDI r2, r0, 6\nCMP.NE p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_lt_signed() {
    // -1 < 1 = true (signed)
    let sim = run_shader("ADDI r1, r0, -1\nADDI r2, r0, 1\nCMP.LT p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_ge() {
    let sim = run_shader("ADDI r1, r0, 5\nADDI r2, r0, 5\nCMP.GE p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_le() {
    let sim = run_shader("ADDI r1, r0, 3\nADDI r2, r0, 5\nCMP.LE p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_gt() {
    let sim = run_shader("ADDI r1, r0, 7\nADDI r2, r0, 5\nCMP.GT p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_ltu() {
    // Unsigned: 1 < 0xFFFFFFFF
    let sim = run_shader("ADDI r1, r0, 1\nADDI r2, r0, -1\nCMP.LTU p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_geu() {
    // Unsigned: 0xFFFFFFFF >= 1
    let sim = run_shader("ADDI r1, r0, -1\nADDI r2, r0, 1\nCMP.GEU p0, r1, r2\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
}

#[test]
fn sim_cmp_multiple_preds() {
    let sim = run_shader(
        "ADDI r1, r0, 5\nADDI r2, r0, 5\nADDI r3, r0, 6\n\
         CMP.EQ p0, r1, r2\nCMP.NE p1, r1, r3\nCMP.LT p2, r1, r3\nCMP.GT p3, r1, r3\nRET",
    );
    assert_eq!(pred(&sim, 0), 0xFFFF); // 5 == 5
    assert_eq!(pred(&sim, 1), 0xFFFF); // 5 != 6
    assert_eq!(pred(&sim, 2), 0xFFFF); // 5 < 6
    assert_eq!(pred(&sim, 3), 0x0000); // 5 > 6 = false
}

#[test]
fn sim_pand() {
    let sim = run_shader(
        "ADDI r1, r0, 1\nADDI r2, r0, 1\nADDI r3, r0, 2\n\
         CMP.EQ p0, r1, r2\nCMP.EQ p1, r1, r3\nPAND p2, p0, p1\nRET",
    );
    assert_eq!(pred(&sim, 0), 0xFFFF);
    assert_eq!(pred(&sim, 1), 0x0000);
    assert_eq!(pred(&sim, 2), 0x0000); // true AND false = false
}

#[test]
fn sim_por() {
    let sim = run_shader(
        "ADDI r1, r0, 1\nADDI r2, r0, 1\nADDI r3, r0, 2\n\
         CMP.EQ p0, r1, r2\nCMP.EQ p1, r1, r3\nPOR p2, p0, p1\nRET",
    );
    assert_eq!(pred(&sim, 2), 0xFFFF); // true OR false = true
}

#[test]
fn sim_pxor() {
    let sim = run_shader(
        "ADDI r1, r0, 1\nADDI r2, r0, 1\n\
         CMP.EQ p0, r1, r2\nCMP.EQ p1, r1, r2\nPXOR p2, p0, p1\nRET",
    );
    assert_eq!(pred(&sim, 2), 0x0000); // true XOR true = false
}

#[test]
fn sim_pnot() {
    let sim = run_shader("ADDI r1, r0, 1\nADDI r2, r0, 2\nCMP.EQ p0, r1, r2\nPNOT p1, p0\nRET");
    assert_eq!(pred(&sim, 0), 0x0000);
    assert_eq!(pred(&sim, 1), 0xFFFF);
}

#[test]
fn sim_pmov() {
    let sim = run_shader("ADDI r1, r0, 1\nADDI r2, r0, 1\nCMP.EQ p0, r1, r2\nPMOV p1, p0\nRET");
    assert_eq!(pred(&sim, 0), 0xFFFF);
    assert_eq!(pred(&sim, 1), 0xFFFF);
}
