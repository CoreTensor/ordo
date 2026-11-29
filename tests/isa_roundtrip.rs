// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
use ordo::enum_tables::{CmpCond, QuadShflMode};
use ordo::isa::{CmdHeader, CmdInstruction, ShaderInstruction};

#[test]
fn roundtrip_shader_r3_add() {
    let inst = ShaderInstruction::Add {
        rd: 1,
        ra: 2,
        rb: 3,
    };
    let word = inst.encode();
    let decoded = ShaderInstruction::decode(word).unwrap();
    assert_eq!(inst, decoded);
}

#[test]
fn roundtrip_shader_r3_sub() {
    let inst = ShaderInstruction::Sub {
        rd: 10,
        ra: 20,
        rb: 30,
    };
    let word = inst.encode();
    let decoded = ShaderInstruction::decode(word).unwrap();
    assert_eq!(inst, decoded);
}

#[test]
fn roundtrip_shader_r3_all_alu() {
    let ops: Vec<fn(u8, u8, u8) -> ShaderInstruction> = vec![
        |rd, ra, rb| ShaderInstruction::Add { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Sub { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::And { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Or { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Xor { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Shl { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Shr { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Sar { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Min { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Max { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Minu { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Maxu { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::MulLo { rd, ra, rb },
    ];
    for (i, mk) in ops.iter().enumerate() {
        let inst = mk(1, 2, 3);
        let word = inst.encode();
        let decoded = ShaderInstruction::decode(word).unwrap();
        assert_eq!(inst, decoded, "ALU op index {} failed roundtrip", i);
    }
}

#[test]
fn roundtrip_shader_cmp() {
    for cond in [
        CmpCond::Eq,
        CmpCond::Ne,
        CmpCond::Lt,
        CmpCond::Ge,
        CmpCond::Le,
        CmpCond::Gt,
        CmpCond::Ltu,
        CmpCond::Geu,
    ] {
        let inst = ShaderInstruction::Cmp {
            rd: 0,
            ra: 5,
            rb: 6,
            cond,
        };
        let word = inst.encode();
        let decoded = ShaderInstruction::decode(word).unwrap();
        assert_eq!(inst, decoded, "CMP {:?} failed roundtrip", cond);
    }
}

#[test]
fn roundtrip_shader_pred_ops() {
    let inst = ShaderInstruction::Pand {
        rd: 0,
        ra: 1,
        rb: 2,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Por {
        rd: 1,
        ra: 2,
        rb: 3,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Pxor {
        rd: 2,
        ra: 3,
        rb: 0,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Pnot {
        rd: 3,
        ra: 1,
        rb: 0,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Pmov {
        rd: 0,
        ra: 2,
        rb: 0,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_imm12() {
    // Positive immediate
    let inst = ShaderInstruction::Addi {
        rd: 1,
        ra: 2,
        imm12: 42,
    };
    let word = inst.encode();
    let decoded = ShaderInstruction::decode(word).unwrap();
    assert_eq!(inst, decoded);

    // Negative immediate
    let inst = ShaderInstruction::Addi {
        rd: 3,
        ra: 4,
        imm12: -100,
    };
    let word = inst.encode();
    let decoded = ShaderInstruction::decode(word).unwrap();
    assert_eq!(inst, decoded);

    // Max positive
    let inst = ShaderInstruction::Addi {
        rd: 5,
        ra: 6,
        imm12: 2047,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    // Max negative
    let inst = ShaderInstruction::Addi {
        rd: 7,
        ra: 8,
        imm12: -2048,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_all_imm_alu() {
    let ops: Vec<fn(u8, u8, i16) -> ShaderInstruction> = vec![
        |rd, ra, imm12| ShaderInstruction::Addi { rd, ra, imm12 },
        |rd, ra, imm12| ShaderInstruction::Andi { rd, ra, imm12 },
        |rd, ra, imm12| ShaderInstruction::Ori { rd, ra, imm12 },
        |rd, ra, imm12| ShaderInstruction::Xori { rd, ra, imm12 },
        |rd, ra, imm12| ShaderInstruction::Shli { rd, ra, imm12 },
        |rd, ra, imm12| ShaderInstruction::Shri { rd, ra, imm12 },
    ];
    for (i, mk) in ops.iter().enumerate() {
        let inst = mk(1, 2, 7);
        let word = inst.encode();
        let decoded = ShaderInstruction::decode(word).unwrap();
        assert_eq!(inst, decoded, "IMM ALU op {} failed roundtrip", i);
    }
}

#[test]
fn roundtrip_shader_imm18_bra() {
    let inst = ShaderInstruction::Bra { rd: 0, imm18: 100 };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Bra { rd: 0, imm18: -50 };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    // Max range
    let inst = ShaderInstruction::Bra {
        rd: 0,
        imm18: 131071,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Bra {
        rd: 0,
        imm18: -131072,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_imm18_pbra() {
    let inst = ShaderInstruction::Pbra { rd: 2, imm18: -10 };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_noarg() {
    let inst = ShaderInstruction::Ret;
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::BarWg;
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::FenceWg;
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::FenceDev;
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_memory() {
    let inst = ShaderInstruction::Ldw {
        rd: 1,
        ra: 2,
        imm12: 0x10,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Stw {
        rd: 3,
        ra: 4,
        imm12: -8,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Ldb {
        rd: 5,
        ra: 6,
        imm12: 0,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Ldh {
        rd: 7,
        ra: 8,
        imm12: 4,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Stb {
        rd: 9,
        ra: 10,
        imm12: 1,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Sth {
        rd: 11,
        ra: 12,
        imm12: 2,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Ldp {
        rd: 13,
        ra: 14,
        imm12: 0,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_shared_mem() {
    let inst = ShaderInstruction::Ldsw {
        rd: 1,
        ra: 2,
        imm12: 0x100,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::Stsw {
        rd: 3,
        ra: 4,
        imm12: -4,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_atomic() {
    let inst = ShaderInstruction::AtomAdd {
        rd: 1,
        ra: 2,
        rb: 3,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());

    let inst = ShaderInstruction::AtomCas {
        rd: 4,
        ra: 5,
        rb: 6,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_sreg() {
    let inst = ShaderInstruction::Sreg {
        rd: 5,
        ra: 7,
        rb: 0,
    };
    assert_eq!(inst, ShaderInstruction::decode(inst.encode()).unwrap());
}

#[test]
fn roundtrip_shader_max_regs() {
    // Max register index is 63 (6-bit field)
    let inst = ShaderInstruction::Add {
        rd: 63,
        ra: 63,
        rb: 63,
    };
    let decoded = ShaderInstruction::decode(inst.encode()).unwrap();
    assert_eq!(inst, decoded);
}

// ─── Command instruction roundtrips ──────────────────────────────────────────

#[test]
fn roundtrip_cmd_nop() {
    let inst = CmdInstruction::Nop;
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 1);
}

#[test]
fn roundtrip_cmd_write_mmio() {
    let inst = CmdInstruction::WriteMmio {
        addr: 0x1000,
        data: 0xDEAD,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 3);
}

#[test]
fn roundtrip_cmd_dispatch() {
    let inst = CmdInstruction::Dispatch {
        kernel_addr: 0x1000_0000,
        param_addr: 0x2000_0000,
        desc_root: 0x3000,
        grid_x: 4,
        grid_y: 2,
        grid_z: 1,
        group_x: 64,
        group_y: 1,
        group_z: 1,
    };
    let words = inst.encode();
    assert_eq!(words.len(), 9); // 1 header + 8 payload
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 9);
}

#[test]
fn roundtrip_cmd_signal_fence() {
    let inst = CmdInstruction::SignalFence {
        fence_addr: 0xFFFF_FFFF_0000,
        fence_value: 42,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 5);
}

#[test]
fn roundtrip_cmd_wait_fence() {
    let inst = CmdInstruction::WaitFence {
        fence_addr: 0x1000,
        fence_value: 99,
        timeout: 1000,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 6);
}

#[test]
fn roundtrip_cmd_copy() {
    let inst = CmdInstruction::Copy {
        dst_addr: 0x2000,
        src_addr: 0x1000,
        bytes: 256,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 6);
}

#[test]
fn roundtrip_cmd_copy_2d() {
    let inst = CmdInstruction::Copy2d {
        dst_addr: 0x3000,
        src_addr: 0x4000,
        width: 128,
        height: 64,
        dst_pitch: 256,
        src_pitch: 256,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 8);
}

#[test]
fn roundtrip_cmd_fill() {
    let inst = CmdInstruction::Fill {
        addr: 0x5000,
        bytes: 4096,
        pattern: 0xCAFEBABE,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 5);
}

#[test]
fn roundtrip_cmd_indirect_buffer() {
    let inst = CmdInstruction::IndirectBuffer {
        addr: 0x8000,
        size: 1024,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 4);
}

#[test]
fn roundtrip_cmd_tlb_inv() {
    let inst = CmdInstruction::TlbInv { asid: 3 };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 2);
}

// ─── Graphics shader instruction roundtrips ─────────────────────────────────

#[test]
fn roundtrip_shader_float_alu() {
    let ops: Vec<fn(u8, u8, u8) -> ShaderInstruction> = vec![
        |rd, ra, rb| ShaderInstruction::Fadd { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Fsub { rd, ra, rb },
        |rd, ra, rb| ShaderInstruction::Fmul { rd, ra, rb },
    ];
    for (i, mk) in ops.iter().enumerate() {
        let inst = mk(10, 20, 30);
        let decoded = ShaderInstruction::decode(inst.encode()).unwrap();
        assert_eq!(inst, decoded, "float ALU op {} failed", i);
    }
}

#[test]
fn roundtrip_shader_float_unary() {
    // FRCP, I2F, F2I: rd + ra, rb=0
    let frcp = ShaderInstruction::Frcp {
        rd: 1,
        ra: 2,
        rb: 0,
    };
    assert_eq!(frcp, ShaderInstruction::decode(frcp.encode()).unwrap());

    let i2f = ShaderInstruction::I2f {
        rd: 3,
        ra: 4,
        rb: 0,
    };
    assert_eq!(i2f, ShaderInstruction::decode(i2f.encode()).unwrap());

    let f2i = ShaderInstruction::F2i {
        rd: 5,
        ra: 6,
        rb: 0,
    };
    assert_eq!(f2i, ShaderInstruction::decode(f2i.encode()).unwrap());
}

#[test]
fn roundtrip_shader_fcmp() {
    for cond in [CmpCond::Eq, CmpCond::Lt, CmpCond::Ge, CmpCond::Ne] {
        let inst = ShaderInstruction::Fcmp {
            rd: 0,
            ra: 1,
            rb: 2,
            cond,
        };
        let decoded = ShaderInstruction::decode(inst.encode()).unwrap();
        assert_eq!(inst, decoded, "FCMP {:?} failed", cond);
    }
}

#[test]
fn roundtrip_shader_tex() {
    let inst = ShaderInstruction::Tex {
        rd: 3,
        ra: 1,
        rb: 2,
        subop: 5,
    };
    let decoded = ShaderInstruction::decode(inst.encode()).unwrap();
    assert_eq!(inst, decoded);
}

#[test]
fn roundtrip_shader_quad_shfl() {
    for mode in [QuadShflMode::ShflX, QuadShflMode::ShflY] {
        let inst = ShaderInstruction::QuadShfl {
            rd: 4,
            ra: 5,
            rb: 0,
            mode,
        };
        let decoded = ShaderInstruction::decode(inst.encode()).unwrap();
        assert_eq!(inst, decoded, "QUAD_SHFL {:?} failed", mode);
    }
}

#[test]
fn roundtrip_shader_interp() {
    let inst = ShaderInstruction::Interp {
        rd: 7,
        ra: 0,
        rb: 0,
        subop: 42,
    };
    let decoded = ShaderInstruction::decode(inst.encode()).unwrap();
    assert_eq!(inst, decoded);
}

// ─── Graphics command roundtrips ─────────────────────────────────────────────

#[test]
fn roundtrip_cmd_begin_renderpass() {
    let inst = CmdInstruction::BeginRenderpass {
        color_target_base: 0x100000,
        color_stride: 256,
        color_format: 0,
        clear_color: 0xFF000000,
        depth_target_base: 0x200000,
        depth_stride: 256,
        depth_format: 0,
        clear_depth: 1.0f32.to_bits(),
        viewport_x: 0,
        viewport_y: 0,
        viewport_w: 64,
        viewport_h: 48,
        scissor_x: 0,
        scissor_y: 0,
        scissor_w: 64,
        scissor_h: 48,
        load_op_color: 1,
        load_op_depth: 1,
        store_op_color: 0,
        store_op_depth: 0,
        depth_test_en: 1,
        depth_write_en: 1,
        depth_func: 1,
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
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 17); // 1 header + 16 payload
}

#[test]
fn roundtrip_cmd_draw() {
    let inst = CmdInstruction::Draw {
        vs_kernel_addr: 0x400000,
        fs_kernel_addr: 0x500000,
        vertex_count: 3,
        instance_count: 1,
        first_instance: 0,
        first_vertex: 0,
        index_type: 0,
        topology: 0,
        varying_count: 2,
        index_buffer_addr: 0,
        desc_root: 0x1000,
        param_addr: 0,
        pb_base_addr: 0x300000,
        pb_vertex_stride: 24,
    };
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 17); // 1 header + 16 payload
}

#[test]
fn roundtrip_cmd_end_renderpass() {
    let inst = CmdInstruction::EndRenderpass;
    let words = inst.encode();
    let (decoded, size) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, decoded);
    assert_eq!(size, 1); // header only
}

#[test]
fn cmd_header_roundtrip() {
    let header = CmdHeader {
        op: 0x20,
        engine: 1,
        nwords: 8,
        flags: 0x0F,
    };
    let word = header.encode();
    let decoded = CmdHeader::decode(word);
    assert_eq!(header, decoded);
}
