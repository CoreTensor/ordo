// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Shader assembler: text assembly source -> binary Vec<u32>.
//!
//! Syntax:
//!   ADD r1, r2, r3       # R3 format
//!   CMP.EQ p0, r1, r2   # CMP with condition suffix
//!   ADDI r1, r2, 42      # IMM12 format
//!   BRA label            # IMM18 (PC-relative)
//!   PBRA p0, label       # predicated branch
//!   LDW r1, r2, 0x10    # memory IMM12
//!   SREG r5, LANE_ID     # special register
//!   BAR_WG               # no operands
//!   label:               # label definition
//!   .equ NAME VALUE      # constant definition
//!   # comment

use crate::enum_tables::{CmpCond, SReg};
use crate::isa::ShaderInstruction;
use crate::isa_tables::{shader_format_for_opcode, shader_opcode_from_mnemonic};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct Line {
    mnemonic: String,
    suffix: Option<String>, // e.g., "EQ" from "CMP.EQ"
    operands: Vec<String>,
    lineno: usize,
}

/// Assemble shader source text into binary words.
pub fn assemble_shader(src: &str) -> Result<Vec<u32>> {
    let (lines, symbols) = parse_lines(src)?;

    let mut words = Vec::with_capacity(lines.len());
    for (word_idx, line) in lines.iter().enumerate() {
        let inst = assemble_one(line, &symbols, word_idx).with_context(|| {
            format!(
                "line {}: {} {}",
                line.lineno,
                line.mnemonic,
                line.operands.join(", ")
            )
        })?;
        words.push(inst.encode());
    }
    Ok(words)
}

fn parse_lines(src: &str) -> Result<(Vec<Line>, HashMap<String, i64>)> {
    let mut lines = Vec::new();
    let mut symbols: HashMap<String, i64> = HashMap::new();
    let mut word_pos = 0i64; // current position in words

    // First pass: collect labels and lines
    for (idx, raw) in src.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        // Label definition
        if line.ends_with(':') {
            let label = line.trim_end_matches(':').trim();
            if label.is_empty() {
                bail!("empty label at line {}", lineno);
            }
            if symbols.contains_key(label) {
                bail!("duplicate label {} at line {}", label, lineno);
            }
            symbols.insert(label.to_string(), word_pos);
            continue;
        }

        // .equ directive
        if line.starts_with(".equ") || line.starts_with(".EQU") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                bail!(".equ expects NAME VALUE at line {}", lineno);
            }
            let val =
                parse_int(parts[2]).with_context(|| format!(".equ value at line {}", lineno))?;
            symbols.insert(parts[1].to_string(), val);
            continue;
        }

        // Instruction line
        let normalized = line.replace(',', " ");
        let mut parts = normalized.split_whitespace();
        let mnemonic_full = parts.next().unwrap().to_uppercase();

        // Split mnemonic.suffix (e.g., CMP.EQ)
        let (mnemonic, suffix) = if let Some(dot_pos) = mnemonic_full.find('.') {
            (
                mnemonic_full[..dot_pos].to_string(),
                Some(mnemonic_full[dot_pos + 1..].to_string()),
            )
        } else {
            (mnemonic_full, None)
        };

        let operands: Vec<String> = parts
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        lines.push(Line {
            mnemonic,
            suffix,
            operands,
            lineno,
        });
        word_pos += 1; // each shader instruction is 1 word
    }

    Ok((lines, symbols))
}

fn assemble_one(
    line: &Line,
    symbols: &HashMap<String, i64>,
    word_idx: usize,
) -> Result<ShaderInstruction> {
    let mnemonic = &line.mnemonic;

    // Special case: CMP.cond / FCMP.cond
    if mnemonic == "CMP" {
        return assemble_cmp(line, symbols, false);
    }
    if mnemonic == "FCMP" {
        return assemble_cmp(line, symbols, true);
    }

    // QUAD_SHFL.mode
    if mnemonic == "QUAD_SHFL" {
        return assemble_quad_shfl(line);
    }

    // INTERP rd, varying_idx
    if mnemonic == "INTERP" {
        return assemble_interp(line);
    }

    // MOV rd, ra (2-operand shorthand: rd = ra + 0)
    if mnemonic == "MOV" && line.operands.len() == 2 {
        let rd = parse_reg(&line.operands[0])?;
        let ra = parse_reg(&line.operands[1])?;
        return Ok(ShaderInstruction::Mov { rd, ra, imm12: 0 });
    }

    let opcode = shader_opcode_from_mnemonic(mnemonic)
        .ok_or_else(|| anyhow::anyhow!("unknown mnemonic {}", mnemonic))?;
    let format = shader_format_for_opcode(opcode)
        .ok_or_else(|| anyhow::anyhow!("no format for opcode {:#x}", opcode))?;

    match format {
        "R3" => assemble_r3(mnemonic, opcode, &line.operands, symbols),
        "IMM12" => assemble_imm12(mnemonic, opcode, &line.operands, symbols),
        "IMM18" => assemble_imm18(mnemonic, opcode, &line.operands, symbols, word_idx),
        "NOARG" => assemble_noarg(mnemonic, opcode),
        _ => bail!("unknown format {}", format),
    }
}

fn assemble_cmp(
    line: &Line,
    _symbols: &HashMap<String, i64>,
    is_float: bool,
) -> Result<ShaderInstruction> {
    let name = if is_float { "FCMP" } else { "CMP" };
    let cond_str = line
        .suffix
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("{} requires condition suffix (e.g., {}.EQ)", name, name))?;
    let cond = CmpCond::parse(cond_str)
        .ok_or_else(|| anyhow::anyhow!("unknown {} condition {}", name, cond_str))?;

    if line.operands.len() != 3 {
        bail!("{}.{} expects 3 operands: pred, ra, rb", name, cond_str);
    }

    let rd = parse_pred(&line.operands[0])?;
    let ra = parse_reg(&line.operands[1])?;
    let rb = parse_reg(&line.operands[2])?;

    if is_float {
        Ok(ShaderInstruction::Fcmp { rd, ra, rb, cond })
    } else {
        Ok(ShaderInstruction::Cmp { rd, ra, rb, cond })
    }
}

fn assemble_quad_shfl(line: &Line) -> Result<ShaderInstruction> {
    use crate::enum_tables::QuadShflMode;
    let mode_str = line.suffix.as_ref().ok_or_else(|| {
        anyhow::anyhow!("QUAD_SHFL requires mode suffix (e.g., QUAD_SHFL.SHFL_X)")
    })?;
    let mode = QuadShflMode::parse(mode_str)
        .ok_or_else(|| anyhow::anyhow!("unknown QUAD_SHFL mode {}", mode_str))?;
    if line.operands.len() != 2 {
        bail!("QUAD_SHFL.{} expects 2 operands: rd, ra", mode_str);
    }
    let rd = parse_reg(&line.operands[0])?;
    let ra = parse_reg(&line.operands[1])?;
    Ok(ShaderInstruction::QuadShfl {
        rd,
        ra,
        rb: 0,
        mode,
    })
}

fn assemble_interp(line: &Line) -> Result<ShaderInstruction> {
    if line.operands.len() != 2 {
        bail!("INTERP expects 2 operands: rd, varying_idx");
    }
    let rd = parse_reg(&line.operands[0])?;
    let idx = parse_int(&line.operands[1])? as u8;
    Ok(ShaderInstruction::Interp {
        rd,
        ra: 0,
        rb: 0,
        subop: idx,
    })
}

fn assemble_r3(
    mnemonic: &str,
    _opcode: u8,
    operands: &[String],
    _symbols: &HashMap<String, i64>,
) -> Result<ShaderInstruction> {
    // SREG special case: SREG rd, SREG_NAME
    if mnemonic == "SREG" {
        if operands.len() != 2 {
            bail!("SREG expects 2 operands: rd, sreg_name");
        }
        let rd = parse_reg(&operands[0])?;
        let sreg = SReg::parse(&operands[1])
            .ok_or_else(|| anyhow::anyhow!("unknown special register {}", operands[1]))?;
        return Ok(ShaderInstruction::Sreg {
            rd,
            ra: sreg as u8,
            rb: 0,
        });
    }

    // Predicate ops with 2 operands (PNOT, PMOV)
    if mnemonic == "PNOT" || mnemonic == "PMOV" {
        if operands.len() != 2 {
            bail!("{} expects 2 operands: pd, pa", mnemonic);
        }
        let rd = parse_pred(&operands[0])?;
        let ra = parse_pred(&operands[1])?;
        return match mnemonic {
            "PNOT" => Ok(ShaderInstruction::Pnot { rd, ra, rb: 0 }),
            "PMOV" => Ok(ShaderInstruction::Pmov { rd, ra, rb: 0 }),
            _ => unreachable!(),
        };
    }

    // Predicate ops with 3 operands (PAND, POR, PXOR)
    if mnemonic.starts_with('P') && matches!(mnemonic, "PAND" | "POR" | "PXOR") {
        if operands.len() != 3 {
            bail!("{} expects 3 operands: pd, pa, pb", mnemonic);
        }
        let rd = parse_pred(&operands[0])?;
        let ra = parse_pred(&operands[1])?;
        let rb = parse_pred(&operands[2])?;
        return match mnemonic {
            "PAND" => Ok(ShaderInstruction::Pand { rd, ra, rb }),
            "POR" => Ok(ShaderInstruction::Por { rd, ra, rb }),
            "PXOR" => Ok(ShaderInstruction::Pxor { rd, ra, rb }),
            _ => unreachable!(),
        };
    }

    // 2-operand R3 instructions: FRCP, I2F, F2I, FSQRT, FRSQ
    if matches!(mnemonic, "FRCP" | "I2F" | "F2I" | "FSQRT" | "FRSQ") {
        if operands.len() != 2 {
            bail!("{} expects 2 operands: rd, ra", mnemonic);
        }
        let rd = parse_reg(&operands[0])?;
        let ra = parse_reg(&operands[1])?;
        return match mnemonic {
            "FRCP" => Ok(ShaderInstruction::Frcp { rd, ra, rb: 0 }),
            "I2F" => Ok(ShaderInstruction::I2f { rd, ra, rb: 0 }),
            "F2I" => Ok(ShaderInstruction::F2i { rd, ra, rb: 0 }),
            "FSQRT" => Ok(ShaderInstruction::Fsqrt { rd, ra, rb: 0 }),
            "FRSQ" => Ok(ShaderInstruction::Frsq { rd, ra, rb: 0 }),
            _ => unreachable!(),
        };
    }

    // TEX rd, ra, rb, sampler_idx (4 operands)
    if mnemonic == "TEX" {
        if operands.len() != 4 {
            bail!("TEX expects 4 operands: rd, rCoordUV, rImgIdx, sampler_idx");
        }
        let rd = parse_reg(&operands[0])?;
        let ra = parse_reg(&operands[1])?;
        let rb = parse_reg(&operands[2])?;
        let subop = parse_int(&operands[3])? as u8;
        return Ok(ShaderInstruction::Tex { rd, ra, rb, subop });
    }

    // Standard R3: rd, ra, rb
    if operands.len() != 3 {
        bail!("{} expects 3 operands: rd, ra, rb", mnemonic);
    }
    let rd = parse_reg(&operands[0])?;
    let ra = parse_reg(&operands[1])?;
    let rb = parse_reg(&operands[2])?;

    match mnemonic {
        "ADD" => Ok(ShaderInstruction::Add { rd, ra, rb }),
        "SUB" => Ok(ShaderInstruction::Sub { rd, ra, rb }),
        "AND" => Ok(ShaderInstruction::And { rd, ra, rb }),
        "OR" => Ok(ShaderInstruction::Or { rd, ra, rb }),
        "XOR" => Ok(ShaderInstruction::Xor { rd, ra, rb }),
        "SHL" => Ok(ShaderInstruction::Shl { rd, ra, rb }),
        "SHR" => Ok(ShaderInstruction::Shr { rd, ra, rb }),
        "SAR" => Ok(ShaderInstruction::Sar { rd, ra, rb }),
        "MIN" => Ok(ShaderInstruction::Min { rd, ra, rb }),
        "MAX" => Ok(ShaderInstruction::Max { rd, ra, rb }),
        "MINU" => Ok(ShaderInstruction::Minu { rd, ra, rb }),
        "MAXU" => Ok(ShaderInstruction::Maxu { rd, ra, rb }),
        "MUL_LO" => Ok(ShaderInstruction::MulLo { rd, ra, rb }),
        "ATOM_ADD" => Ok(ShaderInstruction::AtomAdd { rd, ra, rb }),
        "ATOM_CAS" => Ok(ShaderInstruction::AtomCas { rd, ra, rb }),
        "FADD" => Ok(ShaderInstruction::Fadd { rd, ra, rb }),
        "FSUB" => Ok(ShaderInstruction::Fsub { rd, ra, rb }),
        "FMUL" => Ok(ShaderInstruction::Fmul { rd, ra, rb }),
        "FMIN" => Ok(ShaderInstruction::Fmin { rd, ra, rb }),
        "FMAX" => Ok(ShaderInstruction::Fmax { rd, ra, rb }),
        other => bail!("unknown R3 mnemonic {}", other),
    }
}

fn assemble_imm12(
    mnemonic: &str,
    _opcode: u8,
    operands: &[String],
    symbols: &HashMap<String, i64>,
) -> Result<ShaderInstruction> {
    if operands.len() != 3 {
        bail!("{} expects 3 operands: rd, ra, imm12", mnemonic);
    }
    let rd = parse_reg(&operands[0])?;
    let ra = parse_reg(&operands[1])?;
    let imm12 = resolve_imm12(&operands[2], symbols)?;

    match mnemonic {
        "ADDI" => Ok(ShaderInstruction::Addi { rd, ra, imm12 }),
        "ANDI" => Ok(ShaderInstruction::Andi { rd, ra, imm12 }),
        "ORI" => Ok(ShaderInstruction::Ori { rd, ra, imm12 }),
        "XORI" => Ok(ShaderInstruction::Xori { rd, ra, imm12 }),
        "SHLI" => Ok(ShaderInstruction::Shli { rd, ra, imm12 }),
        "SHRI" => Ok(ShaderInstruction::Shri { rd, ra, imm12 }),
        "LDW" => Ok(ShaderInstruction::Ldw { rd, ra, imm12 }),
        "LDB" => Ok(ShaderInstruction::Ldb { rd, ra, imm12 }),
        "LDH" => Ok(ShaderInstruction::Ldh { rd, ra, imm12 }),
        "STW" => Ok(ShaderInstruction::Stw { rd, ra, imm12 }),
        "STB" => Ok(ShaderInstruction::Stb { rd, ra, imm12 }),
        "STH" => Ok(ShaderInstruction::Sth { rd, ra, imm12 }),
        "LDP" => Ok(ShaderInstruction::Ldp { rd, ra, imm12 }),
        "LDSW" => Ok(ShaderInstruction::Ldsw { rd, ra, imm12 }),
        "STSW" => Ok(ShaderInstruction::Stsw { rd, ra, imm12 }),
        "MOV" => Ok(ShaderInstruction::Mov { rd, ra, imm12 }),
        other => bail!("unknown IMM12 mnemonic {}", other),
    }
}

fn assemble_imm18(
    mnemonic: &str,
    _opcode: u8,
    operands: &[String],
    symbols: &HashMap<String, i64>,
    lineno: usize,
) -> Result<ShaderInstruction> {
    match mnemonic {
        "BRA" => {
            if operands.len() != 1 {
                bail!("BRA expects 1 operand: target");
            }
            let imm18 = resolve_branch_target(&operands[0], symbols, lineno)?;
            Ok(ShaderInstruction::Bra { rd: 0, imm18 })
        }
        "PBRA" => {
            if operands.len() != 2 {
                bail!("PBRA expects 2 operands: pred, target");
            }
            let rd = parse_pred(&operands[0])?;
            let imm18 = resolve_branch_target(&operands[1], symbols, lineno)?;
            Ok(ShaderInstruction::Pbra { rd, imm18 })
        }
        other => bail!("unknown IMM18 mnemonic {}", other),
    }
}

fn assemble_noarg(mnemonic: &str, _opcode: u8) -> Result<ShaderInstruction> {
    match mnemonic {
        "RET" => Ok(ShaderInstruction::Ret),
        "BAR_WG" => Ok(ShaderInstruction::BarWg),
        "FENCE_WG" => Ok(ShaderInstruction::FenceWg),
        "FENCE_DEV" => Ok(ShaderInstruction::FenceDev),
        other => bail!("unknown NOARG mnemonic {}", other),
    }
}

// ─── Parse helpers ───────────────────────────────────────────────────────────

/// Parse register "rN" or "R N" -> N (0..63)
fn parse_reg(s: &str) -> Result<u8> {
    let s = s.trim();
    let num_str = if s.starts_with('r') || s.starts_with('R') {
        &s[1..]
    } else {
        bail!("expected register (r0-r63), got {}", s);
    };
    let n: u8 = num_str
        .parse()
        .with_context(|| format!("invalid register number: {}", s))?;
    if n > 63 {
        bail!("register index {} out of range (0-63)", n);
    }
    Ok(n)
}

/// Parse predicate register "pN" or "PN" -> N (0..3)
fn parse_pred(s: &str) -> Result<u8> {
    let s = s.trim();
    let num_str = if s.starts_with('p') || s.starts_with('P') {
        &s[1..]
    } else {
        bail!("expected predicate register (p0-p3), got {}", s);
    };
    let n: u8 = num_str
        .parse()
        .with_context(|| format!("invalid predicate register: {}", s))?;
    if n > 3 {
        bail!("predicate register {} out of range (0-3)", n);
    }
    Ok(n)
}

/// Parse integer literal or symbol reference
fn parse_int(s: &str) -> Result<i64> {
    let s = s.trim();
    if s.starts_with('-') {
        return Ok(s.parse::<i64>()?);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return Ok(i64::from_str_radix(hex, 16)?);
    }
    Ok(s.parse::<i64>()?)
}

/// Resolve an imm12 operand (literal or symbol)
fn resolve_imm12(s: &str, symbols: &HashMap<String, i64>) -> Result<i16> {
    let s = s.trim();
    if let Some(v) = symbols.get(s) {
        let v = *v;
        if !(-2048..=2047).contains(&v) {
            bail!("symbol {} value {} out of imm12 range", s, v);
        }
        return Ok(v as i16);
    }
    let v = parse_int(s)?;
    if !(-2048..=2047).contains(&v) {
        bail!("immediate {} out of imm12 range (-2048..2047)", v);
    }
    Ok(v as i16)
}

/// Resolve branch target: label -> PC-relative offset, or literal offset
fn resolve_branch_target(
    s: &str,
    symbols: &HashMap<String, i64>,
    current_word_pos: usize,
) -> Result<i32> {
    let s = s.trim();
    if let Some(target_pos) = symbols.get(s) {
        // PC-relative: target = PC + sext(imm18) * 4
        // So imm18 = (target_pos - current_word_pos)
        // (positions are in words, branch offset is in words)
        let offset = *target_pos - current_word_pos as i64;
        if !(-131072..=131071).contains(&offset) {
            bail!("branch to {} too far: offset {}", s, offset);
        }
        return Ok(offset as i32);
    }
    let v = parse_int(s)?;
    if !(-131072..=131071).contains(&v) {
        bail!("branch offset {} out of imm18 range", v);
    }
    Ok(v as i32)
}

/// Disassemble a single shader instruction to text.
pub fn disasm_shader(inst: &ShaderInstruction) -> String {
    match inst {
        ShaderInstruction::Add { rd, ra, rb } => format!("ADD r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Sub { rd, ra, rb } => format!("SUB r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::And { rd, ra, rb } => format!("AND r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Or { rd, ra, rb } => format!("OR r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Xor { rd, ra, rb } => format!("XOR r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Shl { rd, ra, rb } => format!("SHL r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Shr { rd, ra, rb } => format!("SHR r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Sar { rd, ra, rb } => format!("SAR r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Min { rd, ra, rb } => format!("MIN r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Max { rd, ra, rb } => format!("MAX r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Minu { rd, ra, rb } => format!("MINU r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Maxu { rd, ra, rb } => format!("MAXU r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::MulLo { rd, ra, rb } => format!("MUL_LO r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Cmp { rd, ra, rb, cond } => {
            format!("CMP.{} p{}, r{}, r{}", cond.name(), rd, ra, rb)
        }
        ShaderInstruction::Pand { rd, ra, rb } => format!("PAND p{}, p{}, p{}", rd, ra, rb),
        ShaderInstruction::Por { rd, ra, rb } => format!("POR p{}, p{}, p{}", rd, ra, rb),
        ShaderInstruction::Pxor { rd, ra, rb } => format!("PXOR p{}, p{}, p{}", rd, ra, rb),
        ShaderInstruction::Pnot { rd, ra, .. } => format!("PNOT p{}, p{}", rd, ra),
        ShaderInstruction::Pmov { rd, ra, .. } => format!("PMOV p{}, p{}", rd, ra),
        ShaderInstruction::Bra { imm18, .. } => format!("BRA {}", imm18),
        ShaderInstruction::Pbra { rd, imm18 } => format!("PBRA p{}, {}", rd, imm18),
        ShaderInstruction::Ret => "RET".to_string(),
        ShaderInstruction::Ldw { rd, ra, imm12 } => format!("LDW r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Ldb { rd, ra, imm12 } => format!("LDB r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Ldh { rd, ra, imm12 } => format!("LDH r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Stw { rd, ra, imm12 } => format!("STW r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Stb { rd, ra, imm12 } => format!("STB r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Sth { rd, ra, imm12 } => format!("STH r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Ldp { rd, ra, imm12 } => format!("LDP r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Ldsw { rd, ra, imm12 } => format!("LDSW r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Stsw { rd, ra, imm12 } => format!("STSW r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::BarWg => "BAR_WG".to_string(),
        ShaderInstruction::FenceWg => "FENCE_WG".to_string(),
        ShaderInstruction::FenceDev => "FENCE_DEV".to_string(),
        ShaderInstruction::AtomAdd { rd, ra, rb } => format!("ATOM_ADD r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::AtomCas { rd, ra, rb } => format!("ATOM_CAS r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Sreg { rd, ra, .. } => {
            let sreg_name = SReg::from_u8(*ra)
                .map(|s| s.name().to_string())
                .unwrap_or_else(|| format!("{}", ra));
            format!("SREG r{}, {}", rd, sreg_name)
        }
        ShaderInstruction::Addi { rd, ra, imm12 } => format!("ADDI r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Andi { rd, ra, imm12 } => format!("ANDI r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Ori { rd, ra, imm12 } => format!("ORI r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Xori { rd, ra, imm12 } => format!("XORI r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Shli { rd, ra, imm12 } => format!("SHLI r{}, r{}, {}", rd, ra, imm12),
        ShaderInstruction::Shri { rd, ra, imm12 } => format!("SHRI r{}, r{}, {}", rd, ra, imm12),
        // Graphics shader instructions
        ShaderInstruction::Tex { rd, ra, rb, subop } => {
            format!("TEX r{}, r{}, r{}, {}", rd, ra, rb, subop)
        }
        ShaderInstruction::QuadShfl { rd, ra, mode, .. } => {
            format!("QUAD_SHFL.{} r{}, r{}", mode.name(), rd, ra)
        }
        ShaderInstruction::Interp { rd, subop, .. } => {
            format!("INTERP r{}, {}", rd, subop)
        }
        // Float ALU
        ShaderInstruction::Fadd { rd, ra, rb } => format!("FADD r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Fsub { rd, ra, rb } => format!("FSUB r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Fmul { rd, ra, rb } => format!("FMUL r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Frcp { rd, ra, .. } => format!("FRCP r{}, r{}", rd, ra),
        ShaderInstruction::I2f { rd, ra, .. } => format!("I2F r{}, r{}", rd, ra),
        ShaderInstruction::F2i { rd, ra, .. } => format!("F2I r{}, r{}", rd, ra),
        ShaderInstruction::Fcmp { rd, ra, rb, cond } => {
            format!("FCMP.{} p{}, r{}, r{}", cond.name(), rd, ra, rb)
        }
        ShaderInstruction::Fmin { rd, ra, rb } => format!("FMIN r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Fmax { rd, ra, rb } => format!("FMAX r{}, r{}, r{}", rd, ra, rb),
        ShaderInstruction::Fsqrt { rd, ra, .. } => format!("FSQRT r{}, r{}", rd, ra),
        ShaderInstruction::Frsq { rd, ra, .. } => format!("FRSQ r{}, r{}", rd, ra),
        ShaderInstruction::Mov { rd, ra, imm12 } => {
            if *imm12 == 0 {
                format!("MOV r{}, r{}", rd, ra)
            } else {
                format!("MOV r{}, r{}, {}", rd, ra, imm12)
            }
        }
    }
}
