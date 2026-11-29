// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for isatool code generation.

use ordo::isa_spec::IsaSpec;
use ordo::isatool_codegen::{
    generate_docs, generate_kernel_header, generate_python, generate_vhdl_pkg, generate_vhdl_types,
};

fn load_spec() -> IsaSpec {
    let toml_str = std::fs::read_to_string("isa.toml").expect("could not read isa.toml");
    toml::from_str(&toml_str).expect("could not parse isa.toml")
}

#[test]
fn gen_python_nonempty() {
    let spec = load_spec();
    let py = generate_python(&spec);
    assert!(!py.is_empty());
    assert!(py.contains("SHADER_OP_ADD"));
    assert!(py.contains("CMD_OP_NOP"));
    assert!(py.contains("SREG_LANE_ID"));
    assert!(py.contains("SHADER_OPCODES"));
}

#[test]
fn gen_docs_nonempty() {
    let spec = load_spec();
    let md = generate_docs(&spec);
    assert!(!md.is_empty());
    assert!(md.contains("## Shader Instructions"));
    assert!(md.contains("## Command Instructions"));
    assert!(md.contains("ADD"));
    assert!(md.contains("NOP"));
}

#[test]
fn gen_python_all_opcodes() {
    let spec = load_spec();
    let py = generate_python(&spec);
    for inst in &spec.shader_instructions {
        let expected = format!("SHADER_OP_{}", inst.name.to_ascii_uppercase());
        assert!(py.contains(&expected), "missing {}", expected);
    }
    for inst in &spec.cmd_instructions {
        let expected = format!("CMD_OP_{}", inst.name.to_ascii_uppercase());
        assert!(py.contains(&expected), "missing {}", expected);
    }
}

#[test]
fn gen_kernel_header_engine_class_defines() {
    let spec = load_spec();
    let h = generate_kernel_header(&spec);
    assert!(h.contains("ORDO_ENGINE_GFXC"));
    assert!(h.contains("ORDO_ENGINE_ASYNC_C"));
    assert!(h.contains("ORDO_ENGINE_COPY"));
    assert!(h.contains("ORDO_ENGINE_ANY"));
}

#[test]
fn gen_kernel_header_engine_defines_before_mapping() {
    let spec = load_spec();
    let h = generate_kernel_header(&spec);
    let engine_pos = h.find("ORDO_ENGINE_GFXC").expect("no engine define");
    let mapping_pos = h.find("ordo_cmd_engine_class").expect("no engine class fn");
    assert!(
        engine_pos < mapping_pos,
        "engine defines must appear before mapping function"
    );
}

#[test]
fn gen_kernel_header_hw_structs() {
    let spec = load_spec();
    let h = generate_kernel_header(&spec);

    // ctx_entry struct
    assert!(h.contains("ORDO_CTX_ENTRY_SIZE"));
    assert!(h.contains("struct ordo_hw_ctx_entry"));
    assert!(h.contains("__packed"));
    assert!(h.contains("ORDO_CTX_FLAG_ENABLE"));

    // queue_desc struct
    assert!(h.contains("ORDO_QUEUE_DESC_SIZE"));
    assert!(h.contains("struct ordo_hw_queue_desc"));
    assert!(h.contains("ORDO_Q_FLAG_ENABLE"));
    assert!(h.contains("ORDO_Q_FLAG_CLASS_GFXC"));
    assert!(h.contains("ORDO_Q_FLAG_CLASS_ASY"));
    assert!(h.contains("ORDO_Q_FLAG_CLASS_COPY"));

    // fault_entry struct
    assert!(h.contains("ORDO_FAULT_ENTRY_SIZE"));
    assert!(h.contains("struct ordo_hw_fault_entry"));
}

#[test]
fn gen_kernel_header_data_driven_engine_mapping() {
    let spec = load_spec();
    let h = generate_kernel_header(&spec);
    // DISPATCH should map to GFXC
    assert!(h.contains("case ORDO_CMD_OP_DISPATCH:"));
    assert!(h.contains("return ORDO_ENGINE_GFXC;"));
    // COPY/COPY_2D/FILL should map to COPY
    assert!(h.contains("case ORDO_CMD_OP_COPY:"));
    assert!(h.contains("case ORDO_CMD_OP_COPY_2D:"));
    assert!(h.contains("case ORDO_CMD_OP_FILL:"));
    assert!(h.contains("return ORDO_ENGINE_COPY;"));
}

// ─── Graphics codegen tests ──────────────────────────────────────────────────

#[test]
fn gen_python_graphics_enums() {
    let spec = load_spec();
    let py = generate_python(&spec);
    assert!(py.contains("TEX_FILTER_NEAREST"));
    assert!(py.contains("TEX_FILTER_BILINEAR"));
    assert!(py.contains("DEPTH_FUNC_LESS"));
    assert!(py.contains("DEPTH_FUNC_ALWAYS"));
    assert!(py.contains("QUAD_SHFL_MODE_SHFL_X"));
    assert!(py.contains("QUAD_SHFL_MODE_SHFL_Y"));
    assert!(py.contains("INTERP_MODE_SMOOTH"));
    assert!(py.contains("TOPOLOGY_TRI_LIST"));
    assert!(py.contains("LOAD_OP_CLEAR"));
    assert!(py.contains("STORE_OP_STORE"));
}

#[test]
fn gen_kernel_header_graphics_enums() {
    let spec = load_spec();
    let h = generate_kernel_header(&spec);
    assert!(h.contains("enum ordo_tex_filter"));
    assert!(h.contains("ORDO_TEX_FILTER_NEAREST"));
    assert!(h.contains("enum ordo_depth_func"));
    assert!(h.contains("ORDO_DEPTH_FUNC_LESS"));
    assert!(h.contains("enum ordo_quad_shfl_mode"));
    assert!(h.contains("ORDO_QUAD_SHFL_SHFL_X"));
    assert!(h.contains("enum ordo_interp_mode"));
    assert!(h.contains("ORDO_INTERP_SMOOTH"));
    assert!(h.contains("enum ordo_topology"));
    assert!(h.contains("ORDO_TOPO_TRI_LIST"));
}

#[test]
fn gen_kernel_header_graphics_cmd_engine_mapping() {
    let spec = load_spec();
    let h = generate_kernel_header(&spec);
    // Graphics commands should map to GFXC engine
    assert!(h.contains("case ORDO_CMD_OP_BEGIN_RENDERPASS:"));
    assert!(h.contains("case ORDO_CMD_OP_DRAW:"));
    assert!(h.contains("case ORDO_CMD_OP_END_RENDERPASS:"));
}

#[test]
fn gen_docs_graphics_enums() {
    let spec = load_spec();
    let md = generate_docs(&spec);
    assert!(md.contains("### Texture Filter"));
    assert!(md.contains("### Depth Function"));
    assert!(md.contains("### Quad Shuffle Mode"));
    assert!(md.contains("### Interpolation Mode"));
    assert!(md.contains("### Topology"));
}

// ─── VHDL pkg tests ─────────────────────────────────────────────────────────

#[test]
fn gen_vhdl_pkg_nonempty() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(!vhdl.is_empty());
    assert!(vhdl.contains("package gpu_isa_pkg is"));
    assert!(vhdl.contains("end package gpu_isa_pkg;"));
    assert!(vhdl.contains("package body gpu_isa_pkg is"));
}

#[test]
fn gen_vhdl_pkg_constants() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("GPU_LANES"));
    assert!(vhdl.contains("GPU_MAX_REGS"));
    assert!(vhdl.contains("GPU_PAGE_SIZE"));
    assert!(vhdl.contains("GPU_PAGE_OFFSET_BITS"));
    assert!(vhdl.contains("GPU_IB_STACK_DEPTH"));
}

#[test]
fn gen_vhdl_pkg_engine_ids() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("ENGINE_GFXC"));
    assert!(vhdl.contains("ENGINE_ASYNC_C"));
    assert!(vhdl.contains("ENGINE_COPY"));
}

#[test]
fn gen_vhdl_pkg_cmd_opcodes() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("OPC_NOP"));
    assert!(vhdl.contains("OPC_DISPATCH"));
    assert!(vhdl.contains("OPC_COPY"));
    assert!(vhdl.contains("OPC_TLB_INV"));
}

#[test]
fn gen_vhdl_pkg_isa_opcodes() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    // Check all 36 shader opcodes are present
    for inst in &spec.shader_instructions {
        let expected = format!("ISA_{}", inst.name.to_ascii_uppercase());
        assert!(vhdl.contains(&expected), "missing {}", expected);
    }
}

#[test]
fn gen_vhdl_pkg_enums() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("CMP_EQ"));
    assert!(vhdl.contains("CMP_GEU"));
    assert!(vhdl.contains("SREG_LANE_ID"));
    assert!(vhdl.contains("SREG_PARAM_HI"));
    assert!(vhdl.contains("FAULT_PAGE_NOT_PRESENT"));
    assert!(vhdl.contains("FAULT_WATCHDOG_TIMEOUT"));
    // Graphics enums
    assert!(vhdl.contains("TEX_FILTER_NEAREST"));
    assert!(vhdl.contains("DEPTH_FUNC_LESS"));
    assert!(vhdl.contains("DEPTH_FUNC_ALWAYS"));
    assert!(vhdl.contains("QUAD_SHFL_SHFL_X"));
    assert!(vhdl.contains("INTERP_SMOOTH"));
    assert!(vhdl.contains("TOPO_TRI_LIST"));
    assert!(vhdl.contains("LOAD_OP_CLEAR"));
    assert!(vhdl.contains("STORE_OP_STORE"));
    // Graphics SREGs
    assert!(vhdl.contains("SREG_VERTEX_ID"));
    assert!(vhdl.contains("SREG_FRAG_X"));
    assert!(vhdl.contains("SREG_BARY_I"));
}

#[test]
fn gen_vhdl_pkg_flags() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("CTX_FLAG_ENABLE"));
    assert!(vhdl.contains("CTX_FLAG_PRIVILEGED"));
    assert!(vhdl.contains("Q_FLAG_ENABLE"));
    assert!(vhdl.contains("Q_FLAG_IRQ_ON_SUB"));
    assert!(vhdl.contains("Q_FLAG_CLASS_GFXC"));
    assert!(vhdl.contains("Q_FLAG_CLASS_ASY"));
    assert!(vhdl.contains("Q_FLAG_CLASS_COPY"));
}

#[test]
fn gen_vhdl_pkg_kobj() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("KOBJ_MAGIC"));
    assert!(vhdl.contains("4B4F424A"));
    assert!(vhdl.contains("KOBJ_ISA_VER"));
    assert!(vhdl.contains("0001"));
    assert!(vhdl.contains("KOBJ_FLAG_USES_IMAGES"));
    assert!(vhdl.contains("KOBJ_FLAG_USES_ATOMICS"));
    assert!(vhdl.contains("KOBJ_FLAG_USES_SHARED"));
    assert!(vhdl.contains("KOBJ_FLAG_RAW_PTR"));
}

#[test]
fn gen_vhdl_pkg_desc_types() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("DESC_TYPE_NULL"));
    assert!(vhdl.contains("DESC_TYPE_BUFFER"));
    assert!(vhdl.contains("DESC_TYPE_IMAGE2D"));
    assert!(vhdl.contains("DESC_TYPE_SAMPLER"));
}

// ─── VHDL types tests ───────────────────────────────────────────────────────

#[test]
fn gen_vhdl_types_records() {
    let spec = load_spec();
    let vhdl = generate_vhdl_types(&spec);
    assert!(vhdl.contains("package gpu_types_gen_pkg is"));
    assert!(vhdl.contains("type gpu_context_t is record"));
    assert!(vhdl.contains("type queue_desc_t is record"));
    assert!(vhdl.contains("type fault_entry_t is record"));
    assert!(vhdl.contains("type cmd_header_t is record"));
}

#[test]
fn gen_vhdl_types_inits() {
    let spec = load_spec();
    let vhdl = generate_vhdl_types(&spec);
    assert!(vhdl.contains("GPU_CONTEXT_INIT"));
    assert!(vhdl.contains("QUEUE_DESC_INIT"));
    assert!(vhdl.contains("FAULT_ENTRY_INIT"));
    assert!(vhdl.contains("CMD_HEADER_INIT"));
}

#[test]
fn gen_vhdl_types_kobj_desc() {
    let spec = load_spec();
    let vhdl = generate_vhdl_types(&spec);
    assert!(vhdl.contains("type kernel_obj_header_t is record"));
    assert!(vhdl.contains("KERNEL_OBJ_HEADER_INIT"));
    assert!(vhdl.contains("type descriptor_t is record"));
    assert!(vhdl.contains("DESCRIPTOR_INIT"));
}

#[test]
fn gen_vhdl_pkg_dma_fault_codes() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("FAULT_DMA_READ_ERROR"));
    assert!(vhdl.contains("x\"00000008\""));
    assert!(vhdl.contains("FAULT_DMA_WRITE_ERROR"));
    assert!(vhdl.contains("x\"00000009\""));
}

#[test]
fn gen_vhdl_pkg_stencil_shader_varying_enums() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    for name in [
        "STENCIL_KEEP",
        "STENCIL_INVERT",
        "SHADER_COMPUTE",
        "SHADER_FRAGMENT",
        "VARYING_FLOAT32",
        "VARYING_FLOAT16X2",
    ] {
        assert!(vhdl.contains(name), "missing {}", name);
    }
}

#[test]
fn gen_vhdl_pkg_uses_safe_numeric() {
    let spec = load_spec();
    let vhdl = generate_vhdl_pkg(&spec);
    assert!(vhdl.contains("use work.safe_numeric_pkg.all;"));
    assert!(vhdl.contains("return safe_to_nat(unsigned(v));"));
    assert!(!vhdl.contains("to_integer("));
}

#[test]
fn gen_vhdl_types_no_underscore_identifiers() {
    // A leading underscore is not a legal VHDL identifier; padding and
    // reserved fields must be omitted from the generated records.
    let spec = load_spec();
    let vhdl = generate_vhdl_types(&spec);
    for line in vhdl.lines() {
        let t = line.trim_start();
        assert!(!t.starts_with('_'), "illegal VHDL identifier: {}", line);
    }
}
