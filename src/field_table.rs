// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Instruction field encode/decode tables (generated + hand-written glue).

use crate::isa::{CmdHeader, u64_to_words, words_to_u64};
use crate::isa_tables::{cmd_nwords_for_opcode, cmd_opcode_from_mnemonic};
use anyhow::{Result, bail};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmdFieldKind {
    U32,
    U64,
    Bitfield,
}

#[derive(Debug, Clone, Copy)]
pub struct CmdFieldDesc {
    pub name: &'static str,
    pub word: u16,
    pub kind: CmdFieldKind,
    pub lo_bit: u8,
    pub hi_bit: u8,
}

include!(concat!(env!("OUT_DIR"), "/format_tables.rs"));

/// Assemble a command processor instruction from mnemonic + key=value operands.
pub fn assemble_cmd_instruction(
    mnemonic: &str,
    ops: &HashMap<String, String>,
    symbols: &HashMap<String, u64>,
) -> Result<Vec<u32>> {
    let opcode = cmd_opcode_from_mnemonic(mnemonic)
        .ok_or_else(|| anyhow::anyhow!("unknown cmd mnemonic {}", mnemonic))?;
    let nwords = cmd_nwords_for_opcode(opcode)
        .ok_or_else(|| anyhow::anyhow!("unknown cmd opcode {:#x}", opcode))?;
    let fields = cmd_fields_for_opcode(opcode).unwrap_or(&[]);

    validate_cmd_operands(fields, ops)?;

    let header = CmdHeader {
        op: opcode,
        engine: 0,
        nwords: nwords as u8,
        flags: 0,
    };
    let mut words = vec![0u32; 1 + nwords as usize];
    words[0] = header.encode();

    for fd in fields {
        let idx = fd.word as usize; // 1-based word maps to words[] index
        match fd.kind {
            CmdFieldKind::U32 => {
                let val = parse_u32(get(ops, fd.name)?, symbols)?;
                words[idx] = val;
            }
            CmdFieldKind::U64 => {
                let val = parse_u64(get(ops, fd.name)?, symbols)?;
                let [lo, hi] = u64_to_words(val);
                words[idx] = lo;
                words[idx + 1] = hi;
            }
            CmdFieldKind::Bitfield => {
                let width = fd.hi_bit - fd.lo_bit + 1;
                let val = if width <= 16 {
                    parse_u16(get(ops, fd.name)?, symbols)? as u32
                } else {
                    parse_u32(get(ops, fd.name)?, symbols)?
                };
                words[idx] |= val << fd.lo_bit;
            }
        }
    }

    Ok(words)
}

/// Disassemble a command instruction's payload to key=value text.
pub fn disasm_cmd_instruction(op: u8, payload: &[u32]) -> String {
    let fields = match cmd_fields_for_opcode(op) {
        Some(f) => f,
        None => {
            let parts: Vec<String> = payload
                .iter()
                .enumerate()
                .map(|(i, w)| format!("W{}=0x{:08X}", i + 1, w))
                .collect();
            return parts.join(" ");
        }
    };

    if fields.is_empty() {
        return String::new();
    }

    let mut parts = Vec::new();
    for fd in fields {
        let idx = fd.word as usize - 1; // convert 1-based word to 0-based payload index
        match fd.kind {
            CmdFieldKind::U32 => {
                parts.push(format!("{}=0x{:X}", fd.name, payload[idx]));
            }
            CmdFieldKind::U64 => {
                let val = words_to_u64(payload[idx], payload[idx + 1]);
                parts.push(format!("{}=0x{:X}", fd.name, val));
            }
            CmdFieldKind::Bitfield => {
                let width = fd.hi_bit - fd.lo_bit + 1;
                let mask = (1u32 << width) - 1;
                let val = (payload[idx] >> fd.lo_bit) & mask;
                parts.push(format!("{}={}", fd.name, val));
            }
        }
    }

    parts.join(" ")
}

fn validate_cmd_operands(fields: &[CmdFieldDesc], ops: &HashMap<String, String>) -> Result<()> {
    let mut allowed = std::collections::HashSet::with_capacity(fields.len());
    for fd in fields {
        allowed.insert(fd.name);
    }
    for k in ops.keys() {
        if !allowed.contains(k.as_str()) {
            bail!("unknown operand {}", k);
        }
    }
    Ok(())
}

// Parse helpers

pub fn parse_u64(s: &str, symbols: &HashMap<String, u64>) -> Result<u64> {
    if let Some(v) = symbols.get(s) {
        return Ok(*v);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return Ok(u64::from_str_radix(hex, 16)?);
    }
    Ok(s.parse::<u64>()?)
}

pub fn parse_u32(s: &str, symbols: &HashMap<String, u64>) -> Result<u32> {
    let v = parse_u64(s, symbols)?;
    if v > u32::MAX as u64 {
        bail!("value {} overflows u32", v);
    }
    Ok(v as u32)
}

pub fn parse_u16(s: &str, symbols: &HashMap<String, u64>) -> Result<u16> {
    let v = parse_u64(s, symbols)?;
    if v > u16::MAX as u64 {
        bail!("value {} overflows u16", v);
    }
    Ok(v as u16)
}

pub fn parse_i16(s: &str, symbols: &HashMap<String, u64>) -> Result<i16> {
    if let Some(v) = symbols.get(s) {
        return Ok(*v as i16);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let v = u16::from_str_radix(hex, 16)?;
        return Ok(v as i16);
    }
    if s.starts_with('-') {
        return Ok(s.parse::<i16>()?);
    }
    Ok(s.parse::<i16>()?)
}

pub fn parse_i32(s: &str, symbols: &HashMap<String, u64>) -> Result<i32> {
    if let Some(v) = symbols.get(s) {
        return Ok(*v as i32);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let v = u32::from_str_radix(hex, 16)?;
        return Ok(v as i32);
    }
    if s.starts_with('-') {
        return Ok(s.parse::<i32>()?);
    }
    Ok(s.parse::<i32>()?)
}

pub fn get<'a>(ops: &'a HashMap<String, String>, k: &str) -> Result<&'a str> {
    ops.get(k)
        .map(|s| s.as_str())
        .ok_or_else(|| anyhow::anyhow!("missing operand {}", k))
}
