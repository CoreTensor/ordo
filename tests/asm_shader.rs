// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
use ordo::asm::{assemble_shader, disasm_shader};
use ordo::enum_tables::{CmpCond, QuadShflMode};
use ordo::isa::ShaderInstruction;

#[test]
fn asm_basic_r3() {
    let src = "ADD r1, r2, r3\nSUB r4, r5, r6\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 2);
    let i0 = ShaderInstruction::decode(words[0]).unwrap();
    assert_eq!(
        i0,
        ShaderInstruction::Add {
            rd: 1,
            ra: 2,
            rb: 3
        }
    );
    let i1 = ShaderInstruction::decode(words[1]).unwrap();
    assert_eq!(
        i1,
        ShaderInstruction::Sub {
            rd: 4,
            ra: 5,
            rb: 6
        }
    );
}

#[test]
fn asm_all_alu_ops() {
    let src = "\
ADD r0, r1, r2
SUB r0, r1, r2
AND r0, r1, r2
OR r0, r1, r2
XOR r0, r1, r2
SHL r0, r1, r2
SHR r0, r1, r2
SAR r0, r1, r2
MIN r0, r1, r2
MAX r0, r1, r2
MINU r0, r1, r2
MAXU r0, r1, r2
MUL_LO r0, r1, r2
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 13);
}

#[test]
fn asm_cmp_conditions() {
    let src = "\
CMP.EQ p0, r1, r2
CMP.NE p1, r3, r4
CMP.LT p2, r5, r6
CMP.GE p3, r7, r8
CMP.LE p0, r9, r10
CMP.GT p1, r11, r12
CMP.LTU p2, r13, r14
CMP.GEU p3, r15, r16
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 8);

    let conds = [
        CmpCond::Eq,
        CmpCond::Ne,
        CmpCond::Lt,
        CmpCond::Ge,
        CmpCond::Le,
        CmpCond::Gt,
        CmpCond::Ltu,
        CmpCond::Geu,
    ];
    for (i, expected_cond) in conds.iter().enumerate() {
        match ShaderInstruction::decode(words[i]).unwrap() {
            ShaderInstruction::Cmp { cond, .. } => assert_eq!(cond, *expected_cond),
            other => panic!("expected Cmp, got {:?}", other),
        }
    }
}

#[test]
fn asm_pred_ops() {
    let src = "\
PAND p0, p1, p2
POR p1, p2, p3
PXOR p2, p0, p1
PNOT p3, p0
PMOV p0, p2
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 5);
}

#[test]
fn asm_imm12() {
    let src = "\
ADDI r1, r2, 42
ANDI r3, r4, -1
ORI r5, r6, 0xFF
XORI r7, r8, 0
SHLI r9, r10, 5
SHRI r11, r12, 3
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 6);
    assert_eq!(
        ShaderInstruction::decode(words[0]).unwrap(),
        ShaderInstruction::Addi {
            rd: 1,
            ra: 2,
            imm12: 42
        }
    );
}

#[test]
fn asm_memory() {
    let src = "\
LDW r1, r2, 0x10
STW r3, r4, -4
LDB r5, r6, 0
STB r7, r8, 1
LDH r9, r10, 2
STH r11, r12, -2
LDP r13, r14, 0
LDSW r15, r16, 0x100
STSW r17, r18, -8
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 9);
}

#[test]
fn asm_branch_label() {
    let src = "\
    ADDI r1, r0, 1
loop:
    ADD r2, r2, r1
    BRA loop
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 3);
    // BRA at position 2 should jump to position 1 (loop label)
    // offset = 1 - 2 = -1
    match ShaderInstruction::decode(words[2]).unwrap() {
        ShaderInstruction::Bra { imm18, .. } => assert_eq!(imm18, -1),
        other => panic!("expected Bra, got {:?}", other),
    }
}

#[test]
fn asm_branch_forward() {
    let src = "\
    BRA skip
    ADD r1, r2, r3
skip:
    RET
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 3);
    // BRA at position 0 should jump to position 2 (skip label)
    // offset = 2 - 0 = 2
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::Bra { imm18, .. } => assert_eq!(imm18, 2),
        other => panic!("expected Bra, got {:?}", other),
    }
}

#[test]
fn asm_pbra() {
    let src = "\
    PBRA p0, skip
    ADD r1, r2, r3
skip:
    RET
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 3);
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::Pbra { rd, imm18 } => {
            assert_eq!(rd, 0);
            assert_eq!(imm18, 2);
        }
        other => panic!("expected Pbra, got {:?}", other),
    }
}

#[test]
fn asm_equ() {
    let src = "\
.equ OFFSET 16
ADDI r1, r0, OFFSET
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 1);
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::Addi { imm12, .. } => assert_eq!(imm12, 16),
        other => panic!("expected Addi, got {:?}", other),
    }
}

#[test]
fn asm_noarg() {
    let src = "RET\nBAR_WG\nFENCE_WG\nFENCE_DEV\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 4);
    assert_eq!(
        ShaderInstruction::decode(words[0]).unwrap(),
        ShaderInstruction::Ret
    );
    assert_eq!(
        ShaderInstruction::decode(words[1]).unwrap(),
        ShaderInstruction::BarWg
    );
    assert_eq!(
        ShaderInstruction::decode(words[2]).unwrap(),
        ShaderInstruction::FenceWg
    );
    assert_eq!(
        ShaderInstruction::decode(words[3]).unwrap(),
        ShaderInstruction::FenceDev
    );
}

#[test]
fn asm_sreg() {
    let src = "SREG r5, LANE_ID\nSREG r6, GLOBAL_X\nSREG r7, DESC_ROOT\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 3);
    assert_eq!(
        ShaderInstruction::decode(words[0]).unwrap(),
        ShaderInstruction::Sreg {
            rd: 5,
            ra: 0,
            rb: 0
        } // LANE_ID = 0
    );
    assert_eq!(
        ShaderInstruction::decode(words[1]).unwrap(),
        ShaderInstruction::Sreg {
            rd: 6,
            ra: 7,
            rb: 0
        } // GLOBAL_X = 7
    );
    assert_eq!(
        ShaderInstruction::decode(words[2]).unwrap(),
        ShaderInstruction::Sreg {
            rd: 7,
            ra: 10,
            rb: 0
        } // DESC_ROOT = 10
    );
}

#[test]
fn asm_atomic() {
    let src = "ATOM_ADD r1, r2, r3\nATOM_CAS r4, r5, r6\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 2);
}

#[test]
fn asm_comments() {
    let src = "\
# This is a comment
ADD r1, r2, r3  # inline comment
# Another comment
RET
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 2);
}

#[test]
fn asm_case_insensitive() {
    let src = "add r1, r2, r3\nRET\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 2);
}

#[test]
fn asm_error_unknown_mnemonic() {
    let src = "BADOP r1, r2, r3\n";
    assert!(assemble_shader(src).is_err());
}

#[test]
fn asm_error_bad_register() {
    let src = "ADD r64, r0, r0\n";
    assert!(assemble_shader(src).is_err());
}

#[test]
fn asm_error_imm12_overflow() {
    let src = "ADDI r1, r0, 3000\n";
    assert!(assemble_shader(src).is_err());
}

// ─── Graphics instructions ───────────────────────────────────────────────────

#[test]
fn asm_float_alu() {
    let src = "\
FADD r1, r2, r3
FSUB r4, r5, r6
FMUL r7, r8, r9
FRCP r10, r11
I2F r12, r13
F2I r14, r15
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 6);
}

#[test]
fn asm_fcmp() {
    let src = "\
FCMP.EQ p0, r1, r2
FCMP.LT p1, r3, r4
FCMP.GE p2, r5, r6
";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 3);
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::Fcmp { cond, .. } => assert_eq!(cond, CmpCond::Eq),
        other => panic!("expected Fcmp, got {:?}", other),
    }
}

#[test]
fn asm_tex() {
    let src = "TEX r3, r1, r2, 0\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 1);
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::Tex {
            rd, ra, rb, subop, ..
        } => {
            assert_eq!(rd, 3);
            assert_eq!(ra, 1);
            assert_eq!(rb, 2);
            assert_eq!(subop, 0);
        }
        other => panic!("expected Tex, got {:?}", other),
    }
}

#[test]
fn asm_quad_shfl() {
    let src = "QUAD_SHFL.SHFL_X r4, r5\nQUAD_SHFL.SHFL_Y r6, r7\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 2);
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::QuadShfl { rd, ra, mode, .. } => {
            assert_eq!(rd, 4);
            assert_eq!(ra, 5);
            assert_eq!(mode, QuadShflMode::ShflX);
        }
        other => panic!("expected QuadShfl, got {:?}", other),
    }
    match ShaderInstruction::decode(words[1]).unwrap() {
        ShaderInstruction::QuadShfl { mode, .. } => {
            assert_eq!(mode, QuadShflMode::ShflY);
        }
        other => panic!("expected QuadShfl, got {:?}", other),
    }
}

#[test]
fn asm_interp() {
    let src = "INTERP r3, 0\nINTERP r5, 7\n";
    let words = assemble_shader(src).unwrap();
    assert_eq!(words.len(), 2);
    match ShaderInstruction::decode(words[0]).unwrap() {
        ShaderInstruction::Interp { rd, subop, .. } => {
            assert_eq!(rd, 3);
            assert_eq!(subop, 0);
        }
        other => panic!("expected Interp, got {:?}", other),
    }
    match ShaderInstruction::decode(words[1]).unwrap() {
        ShaderInstruction::Interp { rd, subop, .. } => {
            assert_eq!(rd, 5);
            assert_eq!(subop, 7);
        }
        other => panic!("expected Interp, got {:?}", other),
    }
}

#[test]
fn disasm_roundtrip_simple() {
    let insts = vec![
        ShaderInstruction::Add {
            rd: 1,
            ra: 2,
            rb: 3,
        },
        ShaderInstruction::Cmp {
            rd: 0,
            ra: 5,
            rb: 6,
            cond: CmpCond::Lt,
        },
        ShaderInstruction::Addi {
            rd: 7,
            ra: 8,
            imm12: -10,
        },
        ShaderInstruction::Bra { rd: 0, imm18: 42 },
        ShaderInstruction::Ret,
        ShaderInstruction::Sreg {
            rd: 5,
            ra: 0,
            rb: 0,
        },
    ];
    for inst in &insts {
        let text = disasm_shader(inst);
        assert!(!text.is_empty(), "disasm of {:?} was empty", inst);
    }
}
