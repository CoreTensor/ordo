// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
use ordo::cmd_asm::{assemble_cmd, disasm_cmd};
use ordo::isa::CmdInstruction;
use std::collections::HashMap;

#[test]
fn cmd_asm_nop() {
    let src = "NOP\n";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let (inst, _) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(inst, CmdInstruction::Nop);
}

#[test]
fn cmd_asm_dispatch() {
    let src = "DISPATCH kernel_addr=0x1000 param_addr=0x2000 desc_root=0x3000 grid_x=4 grid_y=2 grid_z=1 group_x=64 group_y=1 group_z=1\n";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let (inst, _) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(
        inst,
        CmdInstruction::Dispatch {
            kernel_addr: 0x1000,
            param_addr: 0x2000,
            desc_root: 0x3000,
            grid_x: 4,
            grid_y: 2,
            grid_z: 1,
            group_x: 64,
            group_y: 1,
            group_z: 1,
        }
    );
}

#[test]
fn cmd_asm_signal_fence() {
    let src = "SIGNAL_FENCE fence_addr=0x100 fence_value=42\n";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let (inst, _) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(
        inst,
        CmdInstruction::SignalFence {
            fence_addr: 0x100,
            fence_value: 42,
        }
    );
}

#[test]
fn cmd_asm_copy() {
    let src = "COPY dst_addr=0x2000 src_addr=0x1000 bytes=256\n";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let (inst, _) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(
        inst,
        CmdInstruction::Copy {
            dst_addr: 0x2000,
            src_addr: 0x1000,
            bytes: 256,
        }
    );
}

#[test]
fn cmd_asm_fill() {
    let src = "FILL addr=0x5000 bytes=4096 pattern=0xCAFEBABE\n";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let (inst, _) = CmdInstruction::decode(&words).unwrap();
    assert_eq!(
        inst,
        CmdInstruction::Fill {
            addr: 0x5000,
            bytes: 4096,
            pattern: 0xCAFEBABE,
        }
    );
}

#[test]
fn cmd_asm_multi_instr() {
    let src = "\
NOP
COPY dst_addr=0x2000 src_addr=0x1000 bytes=64
SIGNAL_FENCE fence_addr=0x100 fence_value=1
";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    // NOP=1 + COPY=6 + SIGNAL_FENCE=5 = 12 words
    assert_eq!(words.len(), 12);

    let mut offset = 0;
    let (i0, s0) = CmdInstruction::decode(&words[offset..]).unwrap();
    assert_eq!(i0, CmdInstruction::Nop);
    offset += s0;

    let (i1, s1) = CmdInstruction::decode(&words[offset..]).unwrap();
    assert!(matches!(i1, CmdInstruction::Copy { .. }));
    offset += s1;

    let (i2, _) = CmdInstruction::decode(&words[offset..]).unwrap();
    assert!(matches!(i2, CmdInstruction::SignalFence { .. }));
}

#[test]
fn cmd_disasm_roundtrip() {
    let src = "\
NOP
COPY dst_addr=0x2000 src_addr=0x1000 bytes=64
SIGNAL_FENCE fence_addr=0x100 fence_value=1
";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let lines = disasm_cmd(&words).unwrap();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0], "NOP");
    assert!(lines[1].starts_with("COPY"));
    assert!(lines[2].starts_with("SIGNAL_FENCE"));
}

#[test]
fn cmd_asm_equ() {
    let src = "\
.equ KERN_ADDR 0x10000
.equ PARAM_ADDR 0x20000
DISPATCH kernel_addr=KERN_ADDR param_addr=PARAM_ADDR desc_root=0 grid_x=1 grid_y=1 grid_z=1 group_x=16 group_y=1 group_z=1
";
    let words = assemble_cmd(src, &HashMap::new()).unwrap();
    let (inst, _) = CmdInstruction::decode(&words).unwrap();
    match inst {
        CmdInstruction::Dispatch {
            kernel_addr,
            param_addr,
            ..
        } => {
            assert_eq!(kernel_addr, 0x10000);
            assert_eq!(param_addr, 0x20000);
        }
        other => panic!("expected Dispatch, got {:?}", other),
    }
}

#[test]
fn cmd_asm_error_unknown() {
    let src = "BADCMD foo=1\n";
    assert!(assemble_cmd(src, &HashMap::new()).is_err());
}
