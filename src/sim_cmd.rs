// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Command processor simulator.

use crate::isa::{CmdInstruction, ShaderInstruction};
use crate::sim::GpuSimulator;
use crate::sim_gfx::{self, RenderPassState};
use anyhow::{Result, bail};
use std::collections::HashMap;

/// Fence tracking for SIGNAL_FENCE / WAIT_FENCE.
#[derive(Debug, Default)]
pub struct FenceTracker {
    pub fences: HashMap<u64, u64>, // addr -> current value
}

impl FenceTracker {
    pub fn signal(&mut self, addr: u64, value: u64) {
        self.fences.insert(addr, value);
    }

    pub fn check(&self, addr: u64, value: u64) -> bool {
        self.fences.get(&addr).copied().unwrap_or(0) >= value
    }
}

/// Execute a command buffer on the simulator.
pub fn execute_cmd(sim: &mut GpuSimulator, cmd_words: &[u32], max_steps: usize) -> Result<()> {
    let mut fences = FenceTracker::default();
    let mut steps = 0usize;
    let mut pc = 0usize;
    let mut render_pass: Option<RenderPassState> = None;

    while pc < cmd_words.len() {
        if steps >= max_steps {
            bail!("cmd max steps ({}) exceeded", max_steps);
        }

        let (inst, size) = CmdInstruction::decode(&cmd_words[pc..])?;
        pc += size;
        steps += 1;

        match inst {
            CmdInstruction::Nop => {}

            CmdInstruction::WriteMmio { addr, data } => {
                sim.write_u32(addr as usize, data);
            }

            CmdInstruction::IndirectBuffer { addr, size } => {
                // Read nested command buffer from device memory
                let buf_addr = addr as usize;
                let buf_size = size as usize;
                if !buf_size.is_multiple_of(4) {
                    bail!("indirect buffer size not aligned to 4");
                }
                let num_words = buf_size / 4;
                let mut nested_words = Vec::with_capacity(num_words);
                for i in 0..num_words {
                    nested_words.push(sim.read_u32(buf_addr + i * 4));
                }
                execute_cmd(sim, &nested_words, max_steps.saturating_sub(steps))?;
            }

            CmdInstruction::SignalFence {
                fence_addr,
                fence_value,
            } => {
                fences.signal(fence_addr, fence_value);
            }

            CmdInstruction::WaitFence {
                fence_addr,
                fence_value,
                ..
            } => {
                if !fences.check(fence_addr, fence_value) {
                    // In a real sim, we'd block. Here we just warn.
                    // The fence might have been signaled by a previous command.
                }
            }

            CmdInstruction::Dispatch {
                kernel_addr,
                param_addr,
                desc_root,
                grid_x,
                grid_y,
                grid_z,
                group_x,
                group_y,
                group_z,
            } => {
                execute_dispatch(
                    sim,
                    kernel_addr,
                    param_addr,
                    desc_root,
                    [grid_x, grid_y, grid_z],
                    [group_x, group_y, group_z],
                    max_steps.saturating_sub(steps),
                )?;
            }

            CmdInstruction::Copy {
                dst_addr,
                src_addr,
                bytes,
            } => {
                let src = dst_addr as usize; // temp
                let n = bytes as usize;
                let data: Vec<u8> = sim.read_memory(src_addr as usize, n).to_vec();
                sim.write_memory(dst_addr as usize, &data);
                let _ = src;
            }

            CmdInstruction::Copy2d {
                dst_addr,
                src_addr,
                width,
                height,
                dst_pitch,
                src_pitch,
            } => {
                for row in 0..height {
                    let src_off = src_addr as usize + (row * src_pitch as u32) as usize;
                    let dst_off = dst_addr as usize + (row * dst_pitch as u32) as usize;
                    let data: Vec<u8> = sim.read_memory(src_off, width as usize).to_vec();
                    sim.write_memory(dst_off, &data);
                }
            }

            CmdInstruction::Fill {
                addr,
                bytes,
                pattern,
            } => {
                let pat = pattern.to_le_bytes();
                let base = addr as usize;
                for i in (0..bytes as usize).step_by(4) {
                    let remaining = (bytes as usize - i).min(4);
                    sim.write_memory(base + i, &pat[..remaining]);
                }
            }

            CmdInstruction::TlbInv { .. } => {
                // TLB invalidation: no-op in simulator
            }

            CmdInstruction::BeginRenderpass {
                color_target_base,
                color_stride,
                color_format,
                clear_color,
                depth_target_base,
                depth_stride,
                depth_format,
                clear_depth,
                viewport_x,
                viewport_y,
                viewport_w,
                viewport_h,
                scissor_x,
                scissor_y,
                scissor_w,
                scissor_h,
                load_op_color,
                load_op_depth,
                store_op_color,
                store_op_depth,
                depth_test_en,
                depth_write_en,
                depth_func,
                blend_en,
                backface_cull_en,
                ..
            } => {
                let rp = RenderPassState {
                    color_target_base,
                    color_stride,
                    color_format,
                    clear_color,
                    depth_target_base,
                    depth_stride,
                    depth_format,
                    clear_depth,
                    viewport_x,
                    viewport_y,
                    viewport_w,
                    viewport_h,
                    scissor_x,
                    scissor_y,
                    scissor_w,
                    scissor_h,
                    load_op_color,
                    load_op_depth,
                    store_op_color,
                    store_op_depth,
                    depth_test_en: depth_test_en != 0,
                    depth_write_en: depth_write_en != 0,
                    depth_func,
                    blend_en: blend_en != 0,
                    backface_cull_en: backface_cull_en != 0,
                };
                sim_gfx::clear_render_targets(sim, &rp);
                render_pass = Some(rp);
            }
            CmdInstruction::Draw {
                vs_kernel_addr,
                fs_kernel_addr,
                vertex_count,
                first_vertex,
                varying_count,
                desc_root,
                param_addr,
                pb_base_addr,
                pb_vertex_stride,
                ..
            } => {
                let rp = render_pass
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DRAW without active render pass"))?;
                sim_gfx::execute_draw(
                    sim,
                    rp,
                    vs_kernel_addr,
                    fs_kernel_addr,
                    vertex_count,
                    first_vertex,
                    varying_count,
                    desc_root,
                    param_addr,
                    pb_base_addr,
                    pb_vertex_stride,
                    max_steps.saturating_sub(steps),
                )?;
            }
            CmdInstruction::EndRenderpass => {
                render_pass = None;
            }
        }
    }

    Ok(())
}

fn execute_dispatch(
    sim: &mut GpuSimulator,
    kernel_addr: u64,
    param_addr: u64,
    desc_root: u32,
    grid: [u16; 3],
    group_size: [u16; 3],
    max_steps: usize,
) -> Result<()> {
    // Load kernel code from memory
    let code_addr = kernel_addr as usize;
    // Read code words until we hit an invalid opcode or RET
    let mut code = Vec::new();
    let mut off = 0;
    loop {
        let word = sim.read_u32(code_addr + off);
        if off >= crate::sim::MAX_CODE_SIZE {
            break;
        }
        // Try to decode; stop at end
        match ShaderInstruction::decode(word) {
            Ok(_) => {
                code.push(word);
                off += 4;
            }
            Err(_) => break,
        }
    }

    if code.is_empty() {
        bail!("no valid shader code at kernel address {:#x}", kernel_addr);
    }

    sim.load_code(&code);

    let param_lo = (param_addr & 0xFFFFFFFF) as u32;
    let param_hi = (param_addr >> 32) as u32;

    // Dispatch workgroups
    let mut sm_idx = 0;
    for gz in 0..grid[2] as u32 {
        for gy in 0..grid[1] as u32 {
            for gx in 0..grid[0] as u32 {
                let total_threads =
                    group_size[0] as u32 * group_size[1] as u32 * group_size[2] as u32;
                let num_waves = total_threads.div_ceil(16) as usize;

                sim.init_sm(crate::sim::SmInitParams {
                    sm_idx,
                    num_waves,
                    group_id: [gx, gy, gz],
                    group_size: [
                        group_size[0] as u32,
                        group_size[1] as u32,
                        group_size[2] as u32,
                    ],
                    desc_root,
                    param_lo,
                    param_hi,
                });

                sim.execute_sm(sm_idx, max_steps)?;
                sm_idx += 1;
            }
        }
    }

    Ok(())
}
