// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! CLI: Ordo disassembler (ordo-disasm).

use anyhow::Result;
use clap::Parser;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Ordo GPU disassembler — shader and command processor")]
struct Args {
    /// Input binary file
    file: PathBuf,

    /// Disassembly mode
    #[arg(long, default_value = "shader")]
    mode: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    match args.mode.as_str() {
        "shader" => disasm_shader(&args.file),
        "cmd" => disasm_cmd(&args.file),
        other => anyhow::bail!("unknown mode: {} (use 'shader' or 'cmd')", other),
    }
}

fn disasm_shader(path: &std::path::Path) -> Result<()> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        anyhow::bail!("file size not multiple of 4");
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    for (pc, word) in words.iter().enumerate() {
        let inst = ordo::isa::ShaderInstruction::decode(*word)?;
        let text = ordo::asm::disasm_shader(&inst);
        println!("{:06}  {:08X}  {}", pc, word, text);
    }

    Ok(())
}

fn disasm_cmd(path: &std::path::Path) -> Result<()> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        anyhow::bail!("file size not multiple of 4");
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    let lines = ordo::cmd_asm::disasm_cmd(&words)?;
    for (i, line) in lines.iter().enumerate() {
        println!("{:06}  {}", i, line);
    }

    Ok(())
}
