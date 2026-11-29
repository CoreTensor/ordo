// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! End-to-end test: assemble vector_add kernel, dispatch via cmd sim, verify.

use ordo::asm::assemble_shader;
use ordo::sim::{GpuSimulator, SmInitParams};

const VECTOR_ADD_SRC: &str = include_str!("../examples/vector_add.s");

#[test]
fn e2e_vector_add() {
    let kernel = assemble_shader(VECTOR_ADD_SRC).expect("assemble vector_add");

    let n = 16;
    let mut sim = GpuSimulator::new(1048576);

    // Memory layout:
    // 0x1000..0x103F: A array (16 u32)
    // 0x2000..0x203F: B array (16 u32)
    // 0x3000..0x303F: C array (16 u32, output)
    // 0x4000..0x400B: param block (addr_A, addr_B, addr_C)
    // 0x10000..: kernel code

    let addr_a = 0x1000u32;
    let addr_b = 0x2000u32;
    let addr_c = 0x3000u32;
    let param_addr = 0x4000u32;

    // Write A and B arrays
    for i in 0..n {
        sim.write_u32(addr_a as usize + i * 4, (i as u32 + 1) * 10); // A[i] = (i+1)*10
        sim.write_u32(addr_b as usize + i * 4, (i as u32 + 1) * 3); // B[i] = (i+1)*3
    }

    // Write parameter block
    sim.write_u32(param_addr as usize, addr_a);
    sim.write_u32(param_addr as usize + 4, addr_b);
    sim.write_u32(param_addr as usize + 8, addr_c);

    // Load kernel code at 0x10000
    let code_addr = 0x10000usize;
    for (i, word) in kernel.iter().enumerate() {
        sim.write_u32(code_addr + i * 4, *word);
    }

    // Load code into the simulator's code slot and dispatch
    sim.load_code(&kernel);
    sim.init_sm(SmInitParams {
        sm_idx: 0,
        num_waves: 1,
        group_id: [0, 0, 0],
        group_size: [16, 1, 1],
        desc_root: 0,
        param_lo: param_addr,
        param_hi: 0,
    });
    sim.execute_sm(0, 100000).expect("execute shader");

    // Verify C[i] = A[i] + B[i]
    for i in 0..n {
        let expected = (i as u32 + 1) * 10 + (i as u32 + 1) * 3;
        let actual = sim.read_u32(addr_c as usize + i * 4);
        assert_eq!(
            actual, expected,
            "C[{}]: expected {}, got {}",
            i, expected, actual
        );
    }
}
