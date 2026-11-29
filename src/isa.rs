// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! ISA types: ShaderInstruction, CmdInstruction, CmdHeader, errors.

use thiserror::Error;

pub use crate::enum_tables::{CmpCond, FaultCode, SReg};
pub use crate::hw_constants::*;
pub use crate::instruction_gen::{CmdInstruction, ShaderInstruction};

#[derive(Debug, Error)]
pub enum IsaError {
    #[error("invalid shader opcode {0:#x}")]
    InvalidShaderOpcode(u8),
    #[error("invalid cmd opcode {0:#x}")]
    InvalidCmdOpcode(u8),
    #[error("truncated instruction")]
    Truncated,
    #[error("invalid payload for cmd opcode {0:#x}")]
    InvalidPayload(u8),
    #[error("invalid enum value {0}")]
    InvalidEnum(u8),
}

/// Command processor instruction header (32-bit).
/// Layout: op[7:0] | engine[15:8] | nwords[23:16] | flags[31:24]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CmdHeader {
    pub op: u8,
    pub engine: u8,
    pub nwords: u8,
    pub flags: u8,
}

impl CmdHeader {
    pub fn encode(&self) -> u32 {
        (self.op as u32)
            | ((self.engine as u32) << 8)
            | ((self.nwords as u32) << 16)
            | ((self.flags as u32) << 24)
    }

    pub fn decode(word: u32) -> CmdHeader {
        CmdHeader {
            op: (word & 0xFF) as u8,
            engine: ((word >> 8) & 0xFF) as u8,
            nwords: ((word >> 16) & 0xFF) as u8,
            flags: ((word >> 24) & 0xFF) as u8,
        }
    }
}

pub fn u64_to_words(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

pub fn words_to_u64(lo: u32, hi: u32) -> u64 {
    (lo as u64) | ((hi as u64) << 32)
}

/// Sign-extend a 12-bit value to i16.
pub fn sext12(v: u32) -> i16 {
    let v = v & 0xFFF;
    if v & 0x800 != 0 {
        (v | 0xFFFFF000) as i32 as i16
    } else {
        v as i16
    }
}

/// Sign-extend an 18-bit value to i32.
pub fn sext18(v: u32) -> i32 {
    let v = v & 0x3FFFF;
    if v & 0x20000 != 0 {
        (v | 0xFFFC0000) as i32
    } else {
        v as i32
    }
}
