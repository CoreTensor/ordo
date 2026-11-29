// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Roundtrip test: assemble → disassemble → assemble all example files.

use ordo::asm::{assemble_shader, disasm_shader};
use ordo::cmd_asm::{assemble_cmd, disasm_cmd};
use ordo::isa::ShaderInstruction;
use std::collections::HashMap;

fn shader_roundtrip(src: &str) {
    let words1 = assemble_shader(src).expect("first assembly");
    // Disassemble
    let mut disasm = String::new();
    for word in &words1 {
        let inst = ShaderInstruction::decode(*word).expect("decode");
        disasm.push_str(&disasm_shader(&inst));
        disasm.push('\n');
    }
    // Reassemble
    let words2 = assemble_shader(&disasm).expect("second assembly");
    assert_eq!(
        words1, words2,
        "roundtrip mismatch:\n--- original ---\n{}\n--- disasm ---\n{}",
        src, disasm
    );
}

fn cmd_roundtrip(src: &str) {
    let symbols = HashMap::new();
    let words1 = assemble_cmd(src, &symbols).expect("first cmd assembly");
    let disasm_lines = disasm_cmd(&words1).expect("cmd disassembly");
    let disasm = disasm_lines.join("\n");
    let words2 = assemble_cmd(&disasm, &symbols).expect("second cmd assembly");
    assert_eq!(words1, words2, "cmd roundtrip mismatch");
}

#[test]
fn roundtrip_vector_add() {
    let src = include_str!("../examples/vector_add.s");
    shader_roundtrip(src);
}

#[test]
fn roundtrip_predicated() {
    let src = include_str!("../examples/predicated.s");
    shader_roundtrip(src);
}

#[test]
fn roundtrip_dispatch_add() {
    let src = include_str!("../examples/dispatch_add.cmd");
    cmd_roundtrip(src);
}
