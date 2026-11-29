// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
use ordo::asm::{assemble_shader, disasm_shader};
use ordo::isa::ShaderInstruction;

/// Assemble -> encode -> decode -> disassemble -> assemble -> compare
fn shader_roundtrip(src: &str) {
    let words1 = assemble_shader(src).unwrap();
    assert!(
        !words1.is_empty(),
        "assembled no instructions from: {}",
        src
    );

    // Decode and disassemble
    let mut disasm_lines = Vec::new();
    for word in &words1 {
        let inst = ShaderInstruction::decode(*word).unwrap();
        disasm_lines.push(disasm_shader(&inst));
    }
    let disasm_text = disasm_lines.join("\n") + "\n";

    // Re-assemble (note: labels are lost, so only test label-free programs)
    let words2 = assemble_shader(&disasm_text).unwrap();
    assert_eq!(
        words1, words2,
        "roundtrip mismatch:\noriginal: {}\ndisasm: {}",
        src, disasm_text
    );
}

#[test]
fn roundtrip_alu_ops() {
    shader_roundtrip("ADD r1, r2, r3\nSUB r4, r5, r6\nMUL_LO r7, r8, r9\n");
}

#[test]
fn roundtrip_cmp() {
    shader_roundtrip("CMP.EQ p0, r1, r2\nCMP.LT p1, r3, r4\n");
}

#[test]
fn roundtrip_imm12() {
    shader_roundtrip("ADDI r1, r2, 42\nANDI r3, r4, -1\nSHLI r5, r6, 5\n");
}

#[test]
fn roundtrip_memory() {
    shader_roundtrip("LDW r1, r2, 16\nSTW r3, r4, -4\nLDB r5, r6, 0\n");
}

#[test]
fn roundtrip_noarg() {
    shader_roundtrip("BAR_WG\nFENCE_WG\nFENCE_DEV\nRET\n");
}

#[test]
fn roundtrip_sreg() {
    shader_roundtrip("SREG r5, LANE_ID\nSREG r6, GLOBAL_X\n");
}

#[test]
fn roundtrip_pred() {
    shader_roundtrip("PAND p0, p1, p2\nPOR p1, p2, p3\nPNOT p3, p0\nPMOV p0, p2\n");
}

#[test]
fn roundtrip_branch_literal() {
    // Use literal offsets (not labels) so disasm roundtrip works
    shader_roundtrip("BRA 5\nPBRA p0, -3\n");
}

#[test]
fn roundtrip_atomic() {
    shader_roundtrip("ATOM_ADD r1, r2, r3\nATOM_CAS r4, r5, r6\n");
}

#[test]
fn roundtrip_shared_mem() {
    shader_roundtrip("LDSW r1, r2, 256\nSTSW r3, r4, -8\n");
}

#[test]
fn roundtrip_float_alu() {
    shader_roundtrip("FADD r1, r2, r3\nFSUB r4, r5, r6\nFMUL r7, r8, r9\n");
}

#[test]
fn roundtrip_float_unary() {
    shader_roundtrip("FRCP r1, r2\nI2F r3, r4\nF2I r5, r6\n");
}

#[test]
fn roundtrip_fcmp() {
    shader_roundtrip("FCMP.EQ p0, r1, r2\nFCMP.LT p1, r3, r4\n");
}

#[test]
fn roundtrip_tex() {
    shader_roundtrip("TEX r3, r1, r2, 0\n");
}

#[test]
fn roundtrip_quad_shfl() {
    shader_roundtrip("QUAD_SHFL.SHFL_X r4, r5\nQUAD_SHFL.SHFL_Y r6, r7\n");
}

#[test]
fn roundtrip_interp() {
    shader_roundtrip("INTERP r3, 0\nINTERP r5, 7\n");
}

#[test]
fn roundtrip_fmin_fmax() {
    shader_roundtrip("FMIN r1, r2, r3\nFMAX r4, r5, r6\n");
}

#[test]
fn roundtrip_fsqrt_frsq() {
    shader_roundtrip("FSQRT r1, r2\nFRSQ r3, r4\n");
}

#[test]
fn roundtrip_mov_reg() {
    shader_roundtrip("MOV r1, r2\n");
}

#[test]
fn roundtrip_mov_imm() {
    shader_roundtrip("MOV r1, r2, 42\n");
}
