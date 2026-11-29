// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! End-to-end test: predicated.s — PBRA divergence demo.

use ordo::asm::assemble_shader;
use ordo::sim::{GpuSimulator, SmInitParams};

const PREDICATED_SRC: &str = include_str!("../examples/predicated.s");

#[test]
fn e2e_predicated_divergence() {
    let kernel = assemble_shader(PREDICATED_SRC).expect("assemble predicated");
    let mut sim = GpuSimulator::new(1048576);
    sim.load_code(&kernel);
    sim.init_sm(SmInitParams {
        sm_idx: 0,
        num_waves: 1,
        group_id: [0, 0, 0],
        group_size: [16, 1, 1],
        desc_root: 0,
        param_lo: 0,
        param_hi: 0,
    });
    sim.execute_sm(0, 100000).expect("execute shader");

    // Lanes 0..7: r1 = 100, lanes 8..15: r1 = 200
    for lane in 0..8 {
        assert_eq!(
            sim.sms[0].waves[0].regs[lane][1], 100,
            "lane {} should be 100",
            lane
        );
    }
    for lane in 8..16 {
        assert_eq!(
            sim.sms[0].waves[0].regs[lane][1], 200,
            "lane {} should be 200",
            lane
        );
    }
}
