// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for TEX, QUAD_SHFL, and INTERP shader instructions.

use ordo::asm::assemble_shader;
use ordo::sim::{AttrBuf, GfxSregs, GpuSimulator, NUM_LANES, SmInitParams, f32_to_fp16};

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

fn reg(sim: &GpuSimulator, lane: usize, r: usize) -> u32 {
    sim.sms[0].waves[0].regs[lane][r]
}

fn regf(sim: &GpuSimulator, lane: usize, r: usize) -> f32 {
    f32::from_bits(reg(sim, lane, r))
}

// ─── QUAD_SHFL tests ────────────────────────────────────────────────────

#[test]
fn sim_quad_shfl_x() {
    // SHFL_X swaps lanes 0↔1, 2↔3 per quad
    // Set lane 0 to 100, lane 1 to 200 using SREG LANE_ID + scale
    let sim = run_shader(
        "SREG r1, LANE_ID\n\
         ADDI r2, r1, 1\n\
         QUAD_SHFL.SHFL_X r3, r2\n\
         RET",
    );
    // r2[lane] = lane_id + 1
    // After SHFL_X: r3[0] = r2[1] = 2, r3[1] = r2[0] = 1,
    //               r3[2] = r2[3] = 4, r3[3] = r2[2] = 3
    assert_eq!(reg(&sim, 0, 3), 2); // was lane1's value
    assert_eq!(reg(&sim, 1, 3), 1); // was lane0's value
    assert_eq!(reg(&sim, 2, 3), 4); // was lane3's value
    assert_eq!(reg(&sim, 3, 3), 3); // was lane2's value
    // Second quad
    assert_eq!(reg(&sim, 4, 3), 6);
    assert_eq!(reg(&sim, 5, 3), 5);
}

#[test]
fn sim_quad_shfl_y() {
    // SHFL_Y swaps lanes 0↔2, 1↔3 per quad
    let sim = run_shader(
        "SREG r1, LANE_ID\n\
         ADDI r2, r1, 10\n\
         QUAD_SHFL.SHFL_Y r3, r2\n\
         RET",
    );
    // r2[lane] = lane_id + 10
    // After SHFL_Y: r3[0] = r2[2] = 12, r3[2] = r2[0] = 10
    //               r3[1] = r2[3] = 13, r3[3] = r2[1] = 11
    assert_eq!(reg(&sim, 0, 3), 12);
    assert_eq!(reg(&sim, 1, 3), 13);
    assert_eq!(reg(&sim, 2, 3), 10);
    assert_eq!(reg(&sim, 3, 3), 11);
}

#[test]
fn sim_quad_shfl_dfdx() {
    // Compute dFdx: val_right - val_left using SHFL_X
    // Set each lane's value to lane_id * 3 (as float)
    let sim = run_shader(
        "SREG r1, LANE_ID\n\
         I2F r2, r1\n\
         ADDI r5, r0, 3\n\
         I2F r5, r5\n\
         FMUL r2, r2, r5\n\
         QUAD_SHFL.SHFL_X r3, r2\n\
         FSUB r4, r3, r2\n\
         RET",
    );
    // r2[0]=0, r2[1]=3, r2[2]=6, r2[3]=9
    // SHFL_X: r3[0]=3, r3[1]=0, r3[2]=9, r3[3]=6
    // r4[0] = 3-0 = 3.0, r4[1] = 0-3 = -3.0
    assert_eq!(regf(&sim, 0, 4), 3.0);
    assert_eq!(regf(&sim, 1, 4), -3.0);
}

// ─── TEX tests ──────────────────────────────────────────────────────────

#[test]
fn sim_tex_nearest() {
    // Set up a 2x2 RGBA8 texture at address 0x10000
    // Descriptor at desc_root + 0*32:
    //   dtype=2 (IMAGE2D), base=0x10000, size=16, aux=(2 | (2<<16))
    let code = assemble_shader(
        "TEX r3, r1, r2, 0\n\
         RET",
    );
    let code = code.expect("assembly");
    let mut sim = GpuSimulator::new(1048576);
    sim.load_code(&code);

    let desc_root = 0x20000u64;
    sim.desc_root = desc_root;

    // Write image descriptor at desc_root + 0
    let desc_addr = desc_root as usize;
    sim.write_u32(desc_addr, 2); // dtype = IMAGE2D
    sim.write_u32(desc_addr + 4, 0); // flags
    sim.write_u32(desc_addr + 8, 0x10000); // base lo
    sim.write_u32(desc_addr + 12, 0); // base hi
    sim.write_u32(desc_addr + 16, 16); // size lo (2*2*4)
    sim.write_u32(desc_addr + 20, 0); // size hi
    sim.write_u32(desc_addr + 24, 2 | (2 << 16)); // aux: width=2, height=2

    // Write texture data (2x2 RGBA8)
    let tex_base = 0x10000usize;
    sim.write_u32(tex_base, 0xFF0000FF); // [0,0] = Red, Alpha=FF
    sim.write_u32(tex_base + 4, 0xFF00FF00); // [1,0] = Green
    sim.write_u32(tex_base + 8, 0xFFFF0000); // [0,1] = Blue
    sim.write_u32(tex_base + 12, 0xFFFFFFFF); // [1,1] = White

    sim.init_sm(SmInitParams {
        sm_idx: 0,
        num_waves: 1,
        group_id: [0, 0, 0],
        group_size: [16, 1, 1],
        desc_root: desc_root as u32,
        param_lo: 0,
        param_hi: 0,
    });

    // Set r1 = packed UV (u=0.25, v=0.25 → texel 0,0)
    // and r2 = image descriptor index = 0
    let u_fp16 = f32_to_fp16(0.25);
    let v_fp16 = f32_to_fp16(0.25);
    let packed_uv = ((u_fp16 as u32) << 16) | (v_fp16 as u32);
    for lane in 0..NUM_LANES {
        sim.sms[0].waves[0].regs[lane][1] = packed_uv;
        sim.sms[0].waves[0].regs[lane][2] = 0; // desc idx 0
    }

    sim.execute_sm(0, 100000).expect("execution");

    // Should read texel [0,0] = 0xFF0000FF
    for lane in 0..NUM_LANES {
        assert_eq!(sim.sms[0].waves[0].regs[lane][3], 0xFF0000FF, "lane {lane}");
    }
}

#[test]
fn sim_tex_different_coords() {
    // Same 2x2 texture, but sample different texels per lane
    let code = assemble_shader("TEX r3, r1, r2, 0\nRET").expect("assembly");
    let mut sim = GpuSimulator::new(1048576);
    sim.load_code(&code);

    let desc_root = 0x20000u64;
    sim.desc_root = desc_root;

    let desc_addr = desc_root as usize;
    sim.write_u32(desc_addr, 2);
    sim.write_u32(desc_addr + 8, 0x10000);
    sim.write_u32(desc_addr + 16, 16);
    sim.write_u32(desc_addr + 24, 2 | (2 << 16));

    let tex_base = 0x10000usize;
    let colors = [0xAABBCCDD, 0x11223344, 0x55667788, 0x99AABBCC];
    for (i, &c) in colors.iter().enumerate() {
        sim.write_u32(tex_base + i * 4, c);
    }

    sim.init_sm(SmInitParams {
        sm_idx: 0,
        num_waves: 1,
        group_id: [0, 0, 0],
        group_size: [16, 1, 1],
        desc_root: desc_root as u32,
        param_lo: 0,
        param_hi: 0,
    });

    // Lane 0: UV(0.25, 0.25) → texel [0,0]
    // Lane 1: UV(0.75, 0.25) → texel [1,0]
    let coords = [(0.25, 0.25), (0.75, 0.25)];
    for (lane, &(u, v)) in coords.iter().enumerate() {
        let packed = ((f32_to_fp16(u) as u32) << 16) | (f32_to_fp16(v) as u32);
        sim.sms[0].waves[0].regs[lane][1] = packed;
        sim.sms[0].waves[0].regs[lane][2] = 0;
    }
    // Other lanes use (0,0)
    for lane in 2..NUM_LANES {
        sim.sms[0].waves[0].regs[lane][1] = 0;
        sim.sms[0].waves[0].regs[lane][2] = 0;
    }

    sim.execute_sm(0, 100000).expect("execution");

    assert_eq!(sim.sms[0].waves[0].regs[0][3], colors[0]);
    assert_eq!(sim.sms[0].waves[0].regs[1][3], colors[1]);
}

// ─── INTERP tests ───────────────────────────────────────────────────────

#[test]
fn sim_interp_smooth() {
    // Test INTERP with pre-configured attribute buffer and barycentrics
    let code = assemble_shader("INTERP r3, 0\nRET").expect("assembly");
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

    // Set up attribute buffer with 3 vertices, 1 varying
    let mut attr = AttrBuf {
        varyings: [[0; 64]; 3],
        varying_count: 1,
    };
    // Varying 0: v0=1.0, v1=2.0, v2=3.0
    attr.varyings[0][0] = 1.0f32.to_bits();
    attr.varyings[1][0] = 2.0f32.to_bits();
    attr.varyings[2][0] = 3.0f32.to_bits();
    sim.sms[0].attr_buf = Some(attr);

    // Set up gfx_sregs with barycentrics for lane 0
    // bary_i=0.5, bary_j=0.25 → lambda_k = 0.25
    // result = 1.0*0.25 + 2.0*0.5 + 3.0*0.25 = 0.25 + 1.0 + 0.75 = 2.0
    let mut gs = GfxSregs::default();
    for lane in 0..NUM_LANES {
        gs.bary_i[lane] = 0.5f32.to_bits();
        gs.bary_j[lane] = 0.25f32.to_bits();
    }
    sim.sms[0].waves[0].gfx_sregs = Some(Box::new(gs));

    sim.execute_sm(0, 100000).expect("execution");

    for lane in 0..NUM_LANES {
        let val = f32::from_bits(sim.sms[0].waves[0].regs[lane][3]);
        assert!(
            (val - 2.0).abs() < 0.001,
            "lane {lane}: expected 2.0, got {val}"
        );
    }
}

#[test]
fn sim_interp_vertex_values() {
    // Test INTERP at each vertex corner (bary at vertex)
    let code = assemble_shader("INTERP r3, 0\nRET").expect("assembly");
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

    let mut attr = AttrBuf {
        varyings: [[0; 64]; 3],
        varying_count: 1,
    };
    attr.varyings[0][0] = 10.0f32.to_bits();
    attr.varyings[1][0] = 20.0f32.to_bits();
    attr.varyings[2][0] = 30.0f32.to_bits();
    sim.sms[0].attr_buf = Some(attr);

    let mut gs = GfxSregs::default();
    // Lane 0: at vertex 0 (bary_i=0, bary_j=0 → k=1) → v0 = 10.0
    gs.bary_i[0] = 0.0f32.to_bits();
    gs.bary_j[0] = 0.0f32.to_bits();
    // Lane 1: at vertex 1 (bary_i=1, bary_j=0 → k=0) → v1 = 20.0
    gs.bary_i[1] = 1.0f32.to_bits();
    gs.bary_j[1] = 0.0f32.to_bits();
    // Lane 2: at vertex 2 (bary_i=0, bary_j=1 → k=0) → v2 = 30.0
    gs.bary_i[2] = 0.0f32.to_bits();
    gs.bary_j[2] = 1.0f32.to_bits();
    // Fill rest with centroid
    for lane in 3..NUM_LANES {
        gs.bary_i[lane] = (1.0f32 / 3.0).to_bits();
        gs.bary_j[lane] = (1.0f32 / 3.0).to_bits();
    }
    sim.sms[0].waves[0].gfx_sregs = Some(Box::new(gs));

    sim.execute_sm(0, 100000).expect("execution");

    let eps = 0.001;
    let v0 = f32::from_bits(sim.sms[0].waves[0].regs[0][3]);
    let v1 = f32::from_bits(sim.sms[0].waves[0].regs[1][3]);
    let v2 = f32::from_bits(sim.sms[0].waves[0].regs[2][3]);
    assert!((v0 - 10.0).abs() < eps, "v0={v0}");
    assert!((v1 - 20.0).abs() < eps, "v1={v1}");
    assert!((v2 - 30.0).abs() < eps, "v2={v2}");

    // Centroid: (10 + 20 + 30) / 3 = 20.0
    let vc = f32::from_bits(sim.sms[0].waves[0].regs[3][3]);
    assert!((vc - 20.0).abs() < eps, "centroid={vc}");
}
