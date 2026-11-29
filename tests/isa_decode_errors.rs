// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
use ordo::isa::{CmdHeader, CmdInstruction, IsaError, ShaderInstruction};

#[test]
fn shader_invalid_opcode() {
    let word = 0xFF_u32; // invalid shader opcode
    match ShaderInstruction::decode(word) {
        Err(IsaError::InvalidShaderOpcode(0xFF)) => {}
        other => panic!("expected InvalidShaderOpcode, got {:?}", other),
    }
}

#[test]
fn shader_invalid_opcode_zero() {
    let word = 0x00_u32; // opcode 0 is not defined
    match ShaderInstruction::decode(word) {
        Err(IsaError::InvalidShaderOpcode(0x00)) => {}
        other => panic!("expected InvalidShaderOpcode, got {:?}", other),
    }
}

#[test]
fn shader_invalid_cmp_cond() {
    // CMP with subop=63 (invalid condition)
    let word = 0x10_u32 | (63u32 << 26);
    match ShaderInstruction::decode(word) {
        Err(IsaError::InvalidEnum(63)) => {}
        other => panic!("expected InvalidEnum, got {:?}", other),
    }
}

#[test]
fn cmd_invalid_opcode() {
    let header = CmdHeader {
        op: 0xFE,
        engine: 0,
        nwords: 0,
        flags: 0,
    };
    let words = vec![header.encode()];
    match CmdInstruction::decode(&words) {
        Err(IsaError::InvalidCmdOpcode(0xFE)) => {}
        other => panic!("expected InvalidCmdOpcode, got {:?}", other),
    }
}

#[test]
fn cmd_truncated_empty() {
    let words: Vec<u32> = vec![];
    match CmdInstruction::decode(&words) {
        Err(IsaError::Truncated) => {}
        other => panic!("expected Truncated, got {:?}", other),
    }
}

#[test]
fn cmd_truncated_payload() {
    // DISPATCH needs 8 payload words, but we only provide 2
    let header = CmdHeader {
        op: 0x20,
        engine: 0,
        nwords: 8,
        flags: 0,
    };
    let words = vec![header.encode(), 0, 0];
    match CmdInstruction::decode(&words) {
        Err(IsaError::Truncated) => {}
        other => panic!("expected Truncated, got {:?}", other),
    }
}

#[test]
fn cmd_wrong_nwords() {
    // NOP should have nwords=0, but we say nwords=5
    let header = CmdHeader {
        op: 0x01,
        engine: 0,
        nwords: 5,
        flags: 0,
    };
    let words = vec![header.encode(), 0, 0, 0, 0, 0];
    match CmdInstruction::decode(&words) {
        Err(IsaError::InvalidPayload(0x01)) => {}
        other => panic!("expected InvalidPayload, got {:?}", other),
    }
}

#[test]
fn cmd_dispatch_wrong_nwords() {
    // DISPATCH expects nwords=8 but header says 4
    let header = CmdHeader {
        op: 0x20,
        engine: 0,
        nwords: 4,
        flags: 0,
    };
    let mut words = vec![header.encode()];
    words.extend(std::iter::repeat_n(0u32, 4));
    match CmdInstruction::decode(&words) {
        Err(IsaError::InvalidPayload(0x20)) => {}
        other => panic!("expected InvalidPayload, got {:?}", other),
    }
}

#[test]
fn shader_opcode_gap() {
    // Opcodes between defined ranges should be invalid
    for op in [
        0x0E_u8, 0x0F, 0x11, 0x17, 0x23, 0x37, 0x45, 0x52, 0x61, 0x77,
    ] {
        let word = op as u32;
        assert!(
            ShaderInstruction::decode(word).is_err(),
            "opcode {:#x} should be invalid",
            op
        );
    }
}
