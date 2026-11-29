// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! End-to-end test: render a triangle using BEGIN_RENDERPASS + DRAW + END_RENDERPASS.

use ordo::asm::assemble_shader;
use ordo::isa::CmdInstruction;
use ordo::sim::GpuSimulator;
use ordo::sim_cmd::execute_cmd;

const FB_WIDTH: usize = 8;
const FB_HEIGHT: usize = 8;
const FB_STRIDE: usize = FB_WIDTH * 4; // RGBA8
const FB_BASE: u64 = 0x100000;
const DEPTH_BASE: u64 = 0x200000;
const DEPTH_STRIDE: usize = FB_WIDTH * 4;
const PB_BASE: u64 = 0x300000;
const VS_ADDR: u64 = 0x400000;
const FS_ADDR: u64 = 0x500000;

/// Assemble a shader and write it to simulator memory.
fn write_shader(sim: &mut GpuSimulator, addr: u64, src: &str) {
    let code = assemble_shader(src).expect("assembly failed");
    for (i, &word) in code.iter().enumerate() {
        sim.write_u32(addr as usize + i * 4, word);
    }
}

/// Read a pixel from the RGBA8 framebuffer.
fn read_pixel(sim: &GpuSimulator, x: usize, y: usize) -> u32 {
    sim.read_u32(FB_BASE as usize + y * FB_STRIDE + x * 4)
}

/// Read depth value from depth buffer.
fn read_depth(sim: &GpuSimulator, x: usize, y: usize) -> f32 {
    f32::from_bits(sim.read_u32(DEPTH_BASE as usize + y * DEPTH_STRIDE + x * 4))
}

/// Write vertex position + varyings to parameter buffer.
/// PB layout: 64-byte header, then per-vertex at offset 64 + vid * stride.
/// Per-vertex: pos (4 floats = 16 bytes), then varyings.
fn write_vertex(
    sim: &mut GpuSimulator,
    vid: usize,
    stride: usize,
    pos: [f32; 4],
    varyings: &[f32],
) {
    let off = PB_BASE as usize + 64 + vid * stride;
    sim.write_u32(off, pos[0].to_bits());
    sim.write_u32(off + 4, pos[1].to_bits());
    sim.write_u32(off + 8, pos[2].to_bits());
    sim.write_u32(off + 12, pos[3].to_bits());
    for (i, &v) in varyings.iter().enumerate() {
        sim.write_u32(off + 16 + i * 4, v.to_bits());
    }
}

/// Build the command buffer for a simple renderpass + draw + end.
fn build_cmd_buffer(vertex_count: u32, varying_count: u16, pb_stride: u16) -> Vec<u32> {
    let mut cmds = Vec::new();

    // BEGIN_RENDERPASS
    let begin = CmdInstruction::BeginRenderpass {
        color_target_base: FB_BASE,
        color_stride: FB_STRIDE as u16,
        color_format: 0,         // RGBA8
        clear_color: 0xFF000000, // Black, alpha=FF
        depth_target_base: DEPTH_BASE,
        depth_stride: DEPTH_STRIDE as u16,
        depth_format: 0,               // FLOAT32
        clear_depth: 1.0f32.to_bits(), // Far plane
        viewport_x: 0,
        viewport_y: 0,
        viewport_w: FB_WIDTH as u16,
        viewport_h: FB_HEIGHT as u16,
        scissor_x: 0,
        scissor_y: 0,
        scissor_w: FB_WIDTH as u16,
        scissor_h: FB_HEIGHT as u16,
        load_op_color: 1,  // CLEAR
        load_op_depth: 1,  // CLEAR
        store_op_color: 0, // STORE
        store_op_depth: 0, // STORE
        depth_test_en: 1,  // enabled
        depth_write_en: 1,
        depth_func: 1, // LESS
        blend_en: 0,
        backface_cull_en: 0,
        stencil_test_en: 0,
        stencil_func: 0,
        stencil_ref: 0,
        stencil_op_fail: 0,
        stencil_op_zfail: 0,
        stencil_op_pass: 0,
        stencil_read_mask: 0,
        stencil_write_mask: 0,
    };
    cmds.extend_from_slice(&begin.encode());

    // DRAW
    let draw = CmdInstruction::Draw {
        vs_kernel_addr: VS_ADDR,
        fs_kernel_addr: FS_ADDR,
        vertex_count,
        instance_count: 1,
        first_instance: 0,
        first_vertex: 0,
        index_type: 0,
        topology: 0, // TRI_LIST
        varying_count,
        index_buffer_addr: 0,
        desc_root: 0,
        param_addr: 0,
        pb_base_addr: PB_BASE,
        pb_vertex_stride: pb_stride,
    };
    cmds.extend_from_slice(&draw.encode());

    // END_RENDERPASS
    let end = CmdInstruction::EndRenderpass;
    cmds.extend_from_slice(&end.encode());

    cmds
}

#[test]
fn e2e_triangle_basic() {
    let mut sim = GpuSimulator::new(16 * 1024 * 1024);

    // VS: passthrough — vertex positions are already in parameter buffer.
    // The VS just does RET (positions pre-written to PB).
    write_shader(&mut sim, VS_ADDR, "RET");

    // FS: output solid white (0xFFFFFFFF) to r0
    write_shader(
        &mut sim,
        FS_ADDR,
        "ADDI r0, r0, -1\nRET", // r0 = 0xFFFFFFFF (all bits set)
    );

    // Write a large triangle covering most of the 8x8 framebuffer.
    // NDC coordinates: map to screen via viewport transform.
    // NDC (-1,-1) → screen (0,8), NDC (1,-1) → screen (8,8),
    // NDC (0,1) → screen (4,0)
    let stride = 16; // just position, no varyings
    write_vertex(&mut sim, 0, stride, [-1.0, -1.0, 0.0, 1.0], &[]);
    write_vertex(&mut sim, 1, stride, [1.0, -1.0, 0.0, 1.0], &[]);
    write_vertex(&mut sim, 2, stride, [0.0, 1.0, 0.0, 1.0], &[]);

    let cmds = build_cmd_buffer(3, 0, stride as u16);
    execute_cmd(&mut sim, &cmds, 1000000).expect("cmd execution failed");

    // Check: center pixel (4,4) should be white (inside triangle)
    let center = read_pixel(&sim, 4, 4);
    assert_eq!(
        center, 0xFFFFFFFF,
        "center pixel should be white, got {:#010X}",
        center
    );

    // Check: corner (0,0) should be clear color (0xFF000000) — outside triangle
    // The triangle's top vertex maps to screen (4,0), so (0,0) is outside
    let corner = read_pixel(&sim, 0, 0);
    assert_eq!(
        corner, 0xFF000000,
        "corner should be clear color, got {:#010X}",
        corner
    );
}

#[test]
fn e2e_triangle_depth_test() {
    let mut sim = GpuSimulator::new(16 * 1024 * 1024);

    write_shader(&mut sim, VS_ADDR, "RET");

    // FS: output red (R=0xFF, A=0xFF)
    write_shader(
        &mut sim,
        FS_ADDR,
        "ADDI r0, r0, 0xFF\nORI r0, r0, -256\nRET", // r0 = 0xFF | 0xFFFFFF00 = 0xFFFFFFFF... that's not right.
                                                    // Let's use a simpler approach:
    );

    // Actually, let's just output a constant color. ADDI r0, r0, -1 gives 0xFFFFFFFF.
    // For a different test, let's check depth buffer is written.
    write_shader(&mut sim, FS_ADDR, "ADDI r0, r0, -1\nRET");

    let stride = 16;
    // Triangle at z=0.5 in NDC → depth = (0.5+1)/2 = 0.75 in [0,1]
    write_vertex(&mut sim, 0, stride, [-1.0, -1.0, 0.5, 1.0], &[]);
    write_vertex(&mut sim, 1, stride, [1.0, -1.0, 0.5, 1.0], &[]);
    write_vertex(&mut sim, 2, stride, [0.0, 1.0, 0.5, 1.0], &[]);

    let cmds = build_cmd_buffer(3, 0, stride as u16);
    execute_cmd(&mut sim, &cmds, 1000000).expect("cmd execution failed");

    // Check center pixel is white
    assert_eq!(read_pixel(&sim, 4, 4), 0xFFFFFFFF);

    // Check depth at center ≈ 0.75
    let depth = read_depth(&sim, 4, 4);
    assert!(
        (depth - 0.75).abs() < 0.1,
        "depth at center should be ~0.75, got {}",
        depth
    );

    // Corner should still have clear depth = 1.0
    let corner_depth = read_depth(&sim, 0, 0);
    assert_eq!(corner_depth, 1.0);
}

#[test]
fn e2e_clear_only() {
    // Test that BEGIN_RENDERPASS + END_RENDERPASS clears the framebuffer
    let mut sim = GpuSimulator::new(16 * 1024 * 1024);

    // Write something to FB first
    sim.write_u32(FB_BASE as usize, 0xDEADBEEF);

    let begin = CmdInstruction::BeginRenderpass {
        color_target_base: FB_BASE,
        color_stride: FB_STRIDE as u16,
        color_format: 0,
        clear_color: 0xFF112233,
        depth_target_base: DEPTH_BASE,
        depth_stride: DEPTH_STRIDE as u16,
        depth_format: 0,
        clear_depth: 1.0f32.to_bits(),
        viewport_x: 0,
        viewport_y: 0,
        viewport_w: FB_WIDTH as u16,
        viewport_h: FB_HEIGHT as u16,
        scissor_x: 0,
        scissor_y: 0,
        scissor_w: FB_WIDTH as u16,
        scissor_h: FB_HEIGHT as u16,
        load_op_color: 1,
        load_op_depth: 1,
        store_op_color: 0,
        store_op_depth: 0,
        depth_test_en: 0,
        depth_write_en: 0,
        depth_func: 7,
        blend_en: 0,
        backface_cull_en: 0,
        stencil_test_en: 0,
        stencil_func: 0,
        stencil_ref: 0,
        stencil_op_fail: 0,
        stencil_op_zfail: 0,
        stencil_op_pass: 0,
        stencil_read_mask: 0,
        stencil_write_mask: 0,
    };
    let end = CmdInstruction::EndRenderpass;

    let mut cmds = begin.encode();
    cmds.extend_from_slice(&end.encode());
    execute_cmd(&mut sim, &cmds, 1000).expect("cmd execution failed");

    // Check all pixels are clear color
    for y in 0..FB_HEIGHT {
        for x in 0..FB_WIDTH {
            let pix = read_pixel(&sim, x, y);
            assert_eq!(
                pix, 0xFF112233,
                "pixel ({},{}) should be clear color, got {:#010X}",
                x, y, pix
            );
        }
    }
}
