// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for isatool check (ISA spec validation).

use ordo::isa_spec::{IsaSpec, validate_spec};

fn load_spec() -> IsaSpec {
    let toml_str = std::fs::read_to_string("isa.toml").expect("could not read isa.toml");
    toml::from_str(&toml_str).expect("could not parse isa.toml")
}

#[test]
fn isatool_check_passes() {
    let spec = load_spec();
    let (errors, _warnings) = validate_spec(&spec);
    assert!(errors.is_empty(), "validation errors: {:?}", errors);
}

#[test]
fn isatool_spec_has_shader_instructions() {
    let spec = load_spec();
    assert!(spec.shader_instructions.len() >= 40);
}

#[test]
fn isatool_spec_has_cmd_instructions() {
    let spec = load_spec();
    assert!(spec.cmd_instructions.len() >= 10);
}

#[test]
fn isatool_spec_has_formats() {
    let spec = load_spec();
    assert!(spec.formats.len() >= 3);
}

#[test]
fn isatool_spec_has_enums() {
    let spec = load_spec();
    assert!(!spec.enums.cmp_cond.is_empty());
    assert!(!spec.enums.sreg.is_empty());
    assert!(!spec.enums.fault_code.is_empty());
    // Graphics enums
    assert!(!spec.enums.tex_filter.is_empty());
    assert!(!spec.enums.tex_wrap.is_empty());
    assert!(!spec.enums.color_format.is_empty());
    assert!(!spec.enums.depth_format.is_empty());
    assert!(!spec.enums.depth_func.is_empty());
    assert!(!spec.enums.blend_mode.is_empty());
    assert!(!spec.enums.interp_mode.is_empty());
    assert!(!spec.enums.quad_shfl_mode.is_empty());
    assert!(!spec.enums.index_type.is_empty());
    assert!(!spec.enums.topology.is_empty());
    assert!(!spec.enums.load_op.is_empty());
    assert!(!spec.enums.store_op.is_empty());
}

#[test]
fn isatool_spec_has_graphics_instructions() {
    let spec = load_spec();
    let shader_names: Vec<_> = spec
        .shader_instructions
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert!(shader_names.contains(&"TEX"));
    assert!(shader_names.contains(&"QUAD_SHFL"));
    assert!(shader_names.contains(&"INTERP"));
    assert!(shader_names.contains(&"FADD"));
    assert!(shader_names.contains(&"FCMP"));

    let cmd_names: Vec<_> = spec
        .cmd_instructions
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert!(cmd_names.contains(&"BEGIN_RENDERPASS"));
    assert!(cmd_names.contains(&"DRAW"));
    assert!(cmd_names.contains(&"END_RENDERPASS"));
}

#[test]
fn isatool_spec_has_constants() {
    let spec = load_spec();
    assert!(spec.constants.contains_key("gpu_lanes"));
    assert!(spec.constants.contains_key("gpu_max_regs"));
}
