// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Command processor assembler: text -> binary Vec<u32>.
//!
//! Luna-style key=value syntax:
//!   DISPATCH kernel_addr=0x1000 param_addr=0x2000 ...
//!   NOP
//!   SIGNAL_FENCE fence_addr=0x100 fence_value=42

use crate::field_table;
use crate::isa::CmdInstruction;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct Line {
    mnemonic: String,
    operands: HashMap<String, String>,
    lineno: usize,
}

/// Assemble command processor source text into binary words.
pub fn assemble_cmd(src: &str, symbols: &HashMap<String, u64>) -> Result<Vec<u32>> {
    let (lines, mut local_symbols) = parse_lines(src)?;
    for (k, v) in symbols {
        local_symbols.insert(k.clone(), *v);
    }

    let mut words = Vec::with_capacity(lines.len() * 4);
    for line in &lines {
        let encoded =
            field_table::assemble_cmd_instruction(&line.mnemonic, &line.operands, &local_symbols)
                .with_context(|| format!("line {}: {}", line.lineno, line.mnemonic))?;
        words.extend(encoded);
    }
    Ok(words)
}

/// Disassemble command words to text lines.
pub fn disasm_cmd(words: &[u32]) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    let mut pc = 0usize;

    while pc < words.len() {
        let (inst, size) =
            CmdInstruction::decode(&words[pc..]).with_context(|| format!("at word {}", pc))?;
        let header = crate::isa::CmdHeader::decode(words[pc]);
        let mnemonic = crate::isa_tables::cmd_mnemonic_for_opcode(header.op).unwrap_or("UNKNOWN");
        let payload = &words[pc + 1..pc + size];
        let fields = field_table::disasm_cmd_instruction(header.op, payload);
        let _ = inst; // use decode for validation
        if fields.is_empty() {
            lines.push(mnemonic.to_string());
        } else {
            lines.push(format!("{} {}", mnemonic, fields));
        }
        pc += size;
    }

    Ok(lines)
}

fn parse_lines(src: &str) -> Result<(Vec<Line>, HashMap<String, u64>)> {
    let mut lines = Vec::new();
    let mut symbols: HashMap<String, u64> = HashMap::new();

    for (idx, raw) in src.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        // .equ directive
        if line.starts_with(".equ") || line.starts_with(".EQU") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                bail!(".equ expects NAME VALUE at line {}", lineno);
            }
            let val = field_table::parse_u64(parts[2], &symbols)
                .with_context(|| format!(".equ at line {}", lineno))?;
            symbols.insert(parts[1].to_string(), val);
            continue;
        }

        let mut parts = line.splitn(2, ' ');
        let mnemonic = parts.next().unwrap().trim().to_uppercase();
        let mut operands = HashMap::with_capacity(8);

        if let Some(rest) = parts.next() {
            let normalized = rest.replace(',', " ");
            for op in normalized.split_whitespace() {
                if op.is_empty() {
                    continue;
                }
                let mut kv = op.splitn(2, '=');
                let k = kv.next().unwrap().trim();
                let v = kv
                    .next()
                    .ok_or_else(|| {
                        anyhow::anyhow!("operand {} missing '=' at line {}", op, lineno)
                    })?
                    .trim();
                operands.insert(k.to_string(), v.to_string());
            }
        }

        lines.push(Line {
            mnemonic,
            operands,
            lineno,
        });
    }

    Ok((lines, symbols))
}
