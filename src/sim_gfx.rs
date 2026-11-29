// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Graphics pipeline: rasterization, fragment shading, ROP.
//!
//! Implements BEGIN_RENDERPASS, DRAW, END_RENDERPASS command processing.

use crate::isa::ShaderInstruction;
use crate::sim::{
    AttrBuf, GfxSregs, GpuSimulator, MAX_CODE_SIZE, NUM_LANES, SmInitParams, f32_to_fp16,
};
use anyhow::{Result, bail};

/// Render pass state, created by BEGIN_RENDERPASS.
#[derive(Debug, Clone)]
pub struct RenderPassState {
    pub color_target_base: u64,
    pub color_stride: u16,
    pub color_format: u8,
    pub clear_color: u32,
    pub depth_target_base: u64,
    pub depth_stride: u16,
    pub depth_format: u8,
    pub clear_depth: u32,
    pub viewport_x: u16,
    pub viewport_y: u16,
    pub viewport_w: u16,
    pub viewport_h: u16,
    pub scissor_x: u16,
    pub scissor_y: u16,
    pub scissor_w: u16,
    pub scissor_h: u16,
    pub load_op_color: u8,
    pub load_op_depth: u8,
    pub store_op_color: u8,
    pub store_op_depth: u8,
    pub depth_test_en: bool,
    pub depth_write_en: bool,
    pub depth_func: u8,
    pub blend_en: bool,
    pub backface_cull_en: bool,
}

impl RenderPassState {
    /// Bytes per pixel for the configured color format.
    pub fn color_bpp(&self) -> usize {
        match self.color_format {
            0 => 4,  // RGBA8
            1 => 8,  // RGBA16F
            2 => 16, // RGBA32F
            _ => 4,
        }
    }
}

/// Screen-space vertex after perspective divide + viewport transform.
#[derive(Debug, Clone, Copy)]
struct ScreenVert {
    x: f32,
    y: f32,
    z: f32, // depth in [0,1]
    #[allow(dead_code)]
    w_inv: f32,
}

/// A fragment ready for shading.
#[derive(Debug, Clone, Copy)]
struct Fragment {
    x: u32,
    y: u32,
    bary_i: f32,
    bary_j: f32,
    depth: f32,
}

/// Execute a draw call within an active render pass.
#[allow(clippy::too_many_arguments)]
pub fn execute_draw(
    sim: &mut GpuSimulator,
    rp: &RenderPassState,
    vs_kernel_addr: u64,
    fs_kernel_addr: u64,
    vertex_count: u32,
    first_vertex: u32,
    varying_count: u16,
    desc_root: u32,
    param_addr: u64,
    pb_base_addr: u64,
    pb_vertex_stride: u16,
    max_steps: usize,
) -> Result<()> {
    // ─── Phase 1: Vertex Shading ───────────────────────────────────────
    let vs_code = load_shader_code(sim, vs_kernel_addr)?;
    let pb_base = pb_base_addr as usize;
    let stride = pb_vertex_stride as usize;
    let param_lo = (param_addr & 0xFFFFFFFF) as u32;
    let param_hi = (param_addr >> 32) as u32;

    // Execute VS in batches of 16 vertices
    let num_vs_waves = vertex_count.div_ceil(16) as usize;
    for wave_i in 0..num_vs_waves {
        let base_vid = first_vertex + wave_i as u32 * 16;
        sim.load_code(&vs_code);
        sim.init_sm(SmInitParams {
            sm_idx: 0,
            num_waves: 1,
            group_id: [0, 0, 0],
            group_size: [16, 1, 1],
            desc_root,
            param_lo,
            param_hi,
        });
        // Set VERTEX_ID per lane
        let wave = &mut sim.sms[0].waves[0];
        for lane in 0..NUM_LANES {
            let vid = base_vid + lane as u32;
            if vid >= first_vertex + vertex_count {
                wave.exec_mask &= !(1u16 << lane);
            }
            // Store vertex_id in r62 for SREG to read (we'll use direct reg preload)
            // Actually, VS reads VERTEX_ID via SREG instruction.
            // We need to set it so sreg_value returns the right thing.
            // For now, preload it into a known register. The shader uses
            // "SREG rd, VERTEX_ID" which calls sreg_value.
            // We'll set it via shared_mem metadata extension or gfx_sregs.
            // Simplest: use gfx_sregs with vertex_id in frag_x (repurposed for VS).
            // Better: just preload r62 with vertex_id and have VS use that.
            wave.regs[lane][62] = vid;
        }
        sim.execute_sm(0, max_steps)?;
    }

    // ─── Phase 2: Read parameter buffer ────────────────────────────────
    // PB layout: 64-byte header, then per-vertex at offset 64 + vid * stride
    // Per-vertex: position at [0:15] (4 floats), varyings at [16:N]
    let mut positions = Vec::with_capacity(vertex_count as usize);
    let mut vertex_varyings = Vec::with_capacity(vertex_count as usize);

    for vid in 0..vertex_count {
        let vert_off = pb_base + 64 + (first_vertex + vid) as usize * stride;
        let px = f32::from_bits(sim.read_u32(vert_off));
        let py = f32::from_bits(sim.read_u32(vert_off + 4));
        let pz = f32::from_bits(sim.read_u32(vert_off + 8));
        let pw = f32::from_bits(sim.read_u32(vert_off + 12));
        positions.push([px, py, pz, pw]);

        let mut varyings = Vec::with_capacity(varying_count as usize);
        for vi in 0..varying_count as usize {
            let val = sim.read_u32(vert_off + 16 + vi * 4);
            varyings.push(val);
        }
        vertex_varyings.push(varyings);
    }

    // ─── Phase 3: Primitive Assembly + Rasterization ───────────────────
    let num_tris = vertex_count / 3;
    let fs_code = load_shader_code(sim, fs_kernel_addr)?;

    for tri_idx in 0..num_tris {
        let i0 = (tri_idx * 3) as usize;
        let i1 = i0 + 1;
        let i2 = i0 + 2;

        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];

        // Perspective divide
        let sv0 = perspective_divide_viewport(p0, rp);
        let sv1 = perspective_divide_viewport(p1, rp);
        let sv2 = perspective_divide_viewport(p2, rp);

        // Backface culling
        let signed_area = edge_function(sv0.x, sv0.y, sv1.x, sv1.y, sv2.x, sv2.y);
        let front_face = signed_area > 0.0;
        if rp.backface_cull_en && !front_face {
            continue;
        }
        // If back-face, flip winding for correct barycentrics
        let (sv0, sv1, sv2, area) = if front_face {
            (sv0, sv1, sv2, signed_area)
        } else {
            (sv0, sv2, sv1, -signed_area)
        };

        if area.abs() < f32::EPSILON {
            continue;
        }

        // Rasterize: bounding box
        let min_x = sv0
            .x
            .min(sv1.x)
            .min(sv2.x)
            .max(rp.viewport_x as f32)
            .floor() as i32;
        let min_y = sv0
            .y
            .min(sv1.y)
            .min(sv2.y)
            .max(rp.viewport_y as f32)
            .floor() as i32;
        let max_x = sv0
            .x
            .max(sv1.x)
            .max(sv2.x)
            .min((rp.viewport_x + rp.viewport_w) as f32)
            .ceil() as i32;
        let max_y = sv0
            .y
            .max(sv1.y)
            .max(sv2.y)
            .min((rp.viewport_y + rp.viewport_h) as f32)
            .ceil() as i32;

        // Collect fragments
        let mut fragments = Vec::new();
        let inv_area = 1.0 / area;

        for py in min_y..max_y {
            for px in min_x..max_x {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;

                let w0 = edge_function(sv1.x, sv1.y, sv2.x, sv2.y, fx, fy);
                let w1 = edge_function(sv2.x, sv2.y, sv0.x, sv0.y, fx, fy);
                let w2 = edge_function(sv0.x, sv0.y, sv1.x, sv1.y, fx, fy);

                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let b0 = w0 * inv_area;
                    let b1 = w1 * inv_area;
                    let depth = sv0.z * b0 + sv1.z * b1 + sv2.z * (1.0 - b0 - b1);

                    fragments.push(Fragment {
                        x: px as u32,
                        y: py as u32,
                        bary_i: b1,
                        bary_j: 1.0 - b0 - b1,
                        depth,
                    });
                }
            }
        }

        if fragments.is_empty() {
            continue;
        }

        // ─── Phase 4: Fragment Shading ─────────────────────────────────
        // Set up attribute buffer for INTERP
        let mut attr = AttrBuf {
            varyings: [[0; 64]; 3],
            varying_count: varying_count as usize,
        };
        // Vertex indices: need to handle front_face flip
        let (vi0, vi1, vi2) = if front_face {
            (i0, i1, i2)
        } else {
            (i0, i2, i1)
        };
        for (vi, vv) in vertex_varyings[vi0]
            .iter()
            .take(varying_count as usize)
            .enumerate()
        {
            attr.varyings[0][vi] = *vv;
            attr.varyings[1][vi] = vertex_varyings[vi1][vi];
            attr.varyings[2][vi] = vertex_varyings[vi2][vi];
        }

        // Process fragments in waves of 16
        for chunk in fragments.chunks(NUM_LANES) {
            sim.load_code(&fs_code);
            sim.init_sm(SmInitParams {
                sm_idx: 0,
                num_waves: 1,
                group_id: [0, 0, 0],
                group_size: [16, 1, 1],
                desc_root,
                param_lo,
                param_hi,
            });

            sim.sms[0].attr_buf = Some(attr.clone());

            let wave = &mut sim.sms[0].waves[0];
            let mut gs = GfxSregs {
                prim_id: tri_idx,
                front_face: if front_face { 1 } else { 0 },
                ..Default::default()
            };

            // Disable lanes beyond fragment count
            let mut mask = 0u16;
            for (lane, frag) in chunk.iter().enumerate() {
                mask |= 1 << lane;
                gs.frag_x[lane] = frag.x;
                gs.frag_y[lane] = frag.y;
                gs.bary_i[lane] = frag.bary_i.to_bits();
                gs.bary_j[lane] = frag.bary_j.to_bits();
                gs.frag_z[lane] = frag.depth.to_bits();
                gs.sample_mask[lane] = 0xF;
            }
            wave.exec_mask = mask;
            wave.gfx_sregs = Some(Box::new(gs));

            sim.execute_sm(0, max_steps)?;

            // ─── Phase 5: ROP ──────────────────────────────────────────
            for (lane, frag) in chunk.iter().enumerate() {
                if mask & (1 << lane) == 0 {
                    continue;
                }

                // Depth test
                if rp.depth_test_en {
                    let depth_addr = rp.depth_target_base as usize
                        + frag.y as usize * rp.depth_stride as usize
                        + frag.x as usize * 4;
                    let stored = f32::from_bits(sim.read_u32(depth_addr));
                    if !depth_test(rp.depth_func, frag.depth, stored) {
                        continue;
                    }
                    if rp.depth_write_en {
                        sim.write_u32(depth_addr, frag.depth.to_bits());
                    }
                }

                // Read FS color output from r0
                let color_out = sim.sms[0].waves[0].regs[lane][0];

                // Color write with optional alpha blend
                let bpp = rp.color_bpp();
                let color_addr = rp.color_target_base as usize
                    + frag.y as usize * rp.color_stride as usize
                    + frag.x as usize * bpp;

                let final_color = if rp.blend_en && rp.color_format == 0 {
                    // RGBA8 alpha blend
                    let dst = sim.read_u32(color_addr);
                    alpha_blend_rgba8(color_out, dst)
                } else {
                    color_out
                };

                match rp.color_format {
                    0 => {
                        // RGBA8: single u32
                        sim.write_u32(color_addr, final_color);
                    }
                    1 => {
                        // RGBA16F: 4 × fp16 = 8 bytes
                        // color_out is packed RGBA8, convert to 4 fp16
                        let r = (final_color & 0xFF) as f32 / 255.0;
                        let g = ((final_color >> 8) & 0xFF) as f32 / 255.0;
                        let b = ((final_color >> 16) & 0xFF) as f32 / 255.0;
                        let a = ((final_color >> 24) & 0xFF) as f32 / 255.0;
                        let lo = (f32_to_fp16(r) as u32) | ((f32_to_fp16(g) as u32) << 16);
                        let hi = (f32_to_fp16(b) as u32) | ((f32_to_fp16(a) as u32) << 16);
                        sim.write_u32(color_addr, lo);
                        sim.write_u32(color_addr + 4, hi);
                    }
                    2 => {
                        // RGBA32F: 4 × f32 = 16 bytes
                        let r = (final_color & 0xFF) as f32 / 255.0;
                        let g = ((final_color >> 8) & 0xFF) as f32 / 255.0;
                        let b = ((final_color >> 16) & 0xFF) as f32 / 255.0;
                        let a = ((final_color >> 24) & 0xFF) as f32 / 255.0;
                        sim.write_u32(color_addr, r.to_bits());
                        sim.write_u32(color_addr + 4, g.to_bits());
                        sim.write_u32(color_addr + 8, b.to_bits());
                        sim.write_u32(color_addr + 12, a.to_bits());
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(())
}

/// Clear a render target based on render pass load ops.
pub fn clear_render_targets(sim: &mut GpuSimulator, rp: &RenderPassState) {
    // Clear color (load_op_color == 1 = CLEAR)
    if rp.load_op_color == 1 && rp.color_stride > 0 {
        let bpp = rp.color_bpp();
        for y in 0..rp.viewport_h as usize {
            for x in 0..rp.viewport_w as usize {
                let addr = rp.color_target_base as usize
                    + (rp.viewport_y as usize + y) * rp.color_stride as usize
                    + (rp.viewport_x as usize + x) * bpp;
                sim.write_u32(addr, rp.clear_color);
                // For RGBA16F/32F, clear_color is just written as u32 for first word
            }
        }
    }

    // Clear depth (load_op_depth == 1 = CLEAR)
    if rp.load_op_depth == 1 && rp.depth_stride > 0 {
        for y in 0..rp.viewport_h as usize {
            for x in 0..rp.viewport_w as usize {
                let addr = rp.depth_target_base as usize
                    + (rp.viewport_y as usize + y) * rp.depth_stride as usize
                    + (rp.viewport_x as usize + x) * 4;
                sim.write_u32(addr, rp.clear_depth);
            }
        }
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn load_shader_code(sim: &GpuSimulator, addr: u64) -> Result<Vec<u32>> {
    let code_addr = addr as usize;
    let mut code = Vec::new();
    let mut off = 0;
    loop {
        if off >= MAX_CODE_SIZE {
            break;
        }
        let word = sim.read_u32(code_addr + off);
        match ShaderInstruction::decode(word) {
            Ok(_) => {
                code.push(word);
                off += 4;
            }
            Err(_) => break,
        }
    }
    if code.is_empty() {
        bail!("no valid shader code at {:#x}", addr);
    }
    Ok(code)
}

/// Perspective divide + viewport transform.
fn perspective_divide_viewport(pos: [f32; 4], rp: &RenderPassState) -> ScreenVert {
    let w = pos[3];
    let w_inv = if w.abs() > f32::EPSILON { 1.0 / w } else { 1.0 };

    // NDC: [-1, 1] range
    let ndc_x = pos[0] * w_inv;
    let ndc_y = pos[1] * w_inv;
    let ndc_z = pos[2] * w_inv;

    // Viewport transform: NDC [-1,1] → screen pixels
    let vx = rp.viewport_x as f32;
    let vy = rp.viewport_y as f32;
    let vw = rp.viewport_w as f32;
    let vh = rp.viewport_h as f32;

    let sx = vx + (ndc_x + 1.0) * 0.5 * vw;
    let sy = vy + (1.0 - ndc_y) * 0.5 * vh; // flip Y: NDC +Y is up, screen +Y is down
    let sz = (ndc_z + 1.0) * 0.5; // map to [0,1]

    ScreenVert {
        x: sx,
        y: sy,
        z: sz.clamp(0.0, 1.0),
        w_inv,
    }
}

/// Edge function: positive if (px,py) is on the left side of edge (ax,ay)→(bx,by).
fn edge_function(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

/// Depth test: returns true if fragment passes.
fn depth_test(func: u8, frag_depth: f32, stored_depth: f32) -> bool {
    match func {
        0 => false,                                             // NEVER
        1 => frag_depth < stored_depth,                         // LESS
        2 => (frag_depth - stored_depth).abs() < f32::EPSILON,  // EQUAL
        3 => frag_depth <= stored_depth,                        // LEQUAL
        4 => frag_depth > stored_depth,                         // GREATER
        5 => (frag_depth - stored_depth).abs() >= f32::EPSILON, // NOTEQUAL
        6 => frag_depth >= stored_depth,                        // GEQUAL
        7 => true,                                              // ALWAYS
        _ => true,
    }
}

/// Alpha blend two RGBA8 colors (src over dst).
fn alpha_blend_rgba8(src: u32, dst: u32) -> u32 {
    let sr = src & 0xFF;
    let sg = (src >> 8) & 0xFF;
    let sb = (src >> 16) & 0xFF;
    let sa = (src >> 24) & 0xFF;

    let dr = dst & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = (dst >> 16) & 0xFF;
    let da = (dst >> 24) & 0xFF;

    let inv_sa = 255 - sa;
    let or = (sr * sa + dr * inv_sa + 127) / 255;
    let og = (sg * sa + dg * inv_sa + 127) / 255;
    let ob = (sb * sa + db * inv_sa + 127) / 255;
    let oa = (sa * sa + da * inv_sa + 127) / 255;

    (or & 0xFF) | ((og & 0xFF) << 8) | ((ob & 0xFF) << 16) | ((oa & 0xFF) << 24)
}
