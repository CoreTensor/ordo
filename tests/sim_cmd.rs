// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for command processor simulator.

use ordo::cmd_asm::assemble_cmd;
use ordo::sim::GpuSimulator;
use std::collections::HashMap;

fn run_cmd(src: &str) -> GpuSimulator {
    run_cmd_with_mem(src, |_| {})
}

fn run_cmd_with_mem(src: &str, setup: impl FnOnce(&mut GpuSimulator)) -> GpuSimulator {
    let symbols = HashMap::new();
    let words = assemble_cmd(src, &symbols).expect("cmd assembly failed");
    let mut sim = GpuSimulator::new(1048576);
    setup(&mut sim);
    ordo::sim_cmd::execute_cmd(&mut sim, &words, 100000).expect("cmd execution failed");
    sim
}

#[test]
fn cmd_nop() {
    let _sim = run_cmd("NOP");
    // Should complete without error
}

#[test]
fn cmd_write_mmio() {
    let sim = run_cmd("WRITE_MMIO addr=0x100 data=0xDEADBEEF");
    assert_eq!(sim.read_u32(0x100), 0xDEADBEEF);
}

#[test]
fn cmd_copy() {
    let sim = run_cmd_with_mem("COPY dst_addr=0x2000 src_addr=0x1000 bytes=16", |sim| {
        for i in 0..4 {
            sim.write_u32(0x1000 + i * 4, 0x11111111 * (i as u32 + 1));
        }
    });
    for i in 0..4 {
        assert_eq!(
            sim.read_u32(0x2000 + i * 4),
            0x11111111 * (i as u32 + 1),
            "word {i}"
        );
    }
}

#[test]
fn cmd_fill() {
    let sim = run_cmd("FILL addr=0x3000 bytes=16 pattern=0xAABBCCDD");
    for i in 0..4 {
        assert_eq!(sim.read_u32(0x3000 + i * 4), 0xAABBCCDD, "word {i}");
    }
}

#[test]
fn cmd_signal_wait_fence() {
    // SIGNAL then WAIT should not error
    let _sim = run_cmd(
        "SIGNAL_FENCE fence_addr=0x100 fence_value=42\n\
         WAIT_FENCE fence_addr=0x100 fence_value=42 timeout=1000",
    );
}

#[test]
fn cmd_copy_2d() {
    let sim = run_cmd_with_mem(
        "COPY_2D dst_addr=0x2000 src_addr=0x1000 width=8 height=2 dst_pitch=16 src_pitch=16",
        |sim| {
            // Write 2 rows of 8 bytes at src, with 16-byte pitch
            for i in 0..8 {
                sim.write_u8_mem(0x1000 + i, (i + 1) as u8);
            }
            for i in 0..8 {
                sim.write_u8_mem(0x1010 + i, (i + 0x10) as u8);
            }
        },
    );
    // Verify dst
    for i in 0..8 {
        assert_eq!(sim.read_u8_mem(0x2000 + i), (i + 1) as u8, "row0 byte {i}");
    }
    for i in 0..8 {
        assert_eq!(
            sim.read_u8_mem(0x2010 + i),
            (i + 0x10) as u8,
            "row1 byte {i}"
        );
    }
}

#[test]
fn cmd_tlb_inv() {
    // TLB_INV is a no-op in the simulator
    let _sim = run_cmd("TLB_INV asid=0");
}

#[test]
fn cmd_multiple() {
    let sim = run_cmd(
        "WRITE_MMIO addr=0x100 data=1\n\
         WRITE_MMIO addr=0x104 data=2\n\
         WRITE_MMIO addr=0x108 data=3",
    );
    assert_eq!(sim.read_u32(0x100), 1);
    assert_eq!(sim.read_u32(0x104), 2);
    assert_eq!(sim.read_u32(0x108), 3);
}
