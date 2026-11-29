// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! CLI: Ordo assembler (ordo-asm).

use clap::Parser;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Ordo GPU assembler — shader and command processor")]
struct Args {
    /// Input assembly file
    input: PathBuf,

    /// Output binary file
    #[arg(short, long)]
    output: PathBuf,

    /// Assembly mode
    #[arg(long, default_value = "shader")]
    mode: String,

    /// Dump decoded JSON
    #[arg(long)]
    dump_json: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let src = fs::read_to_string(&args.input)?;

    let words = match args.mode.as_str() {
        "shader" => ordo::asm::assemble_shader(&src)?,
        "cmd" => ordo::cmd_asm::assemble_cmd(&src, &HashMap::new())?,
        other => anyhow::bail!("unknown mode: {} (use 'shader' or 'cmd')", other),
    };

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    fs::write(&args.output, bytes)?;

    if let Some(json_path) = args.dump_json {
        match args.mode.as_str() {
            "shader" => {
                let mut insts = Vec::with_capacity(words.len());
                for w in &words {
                    let inst = ordo::isa::ShaderInstruction::decode(*w)?;
                    insts.push(inst);
                }
                fs::write(json_path, serde_json::to_string_pretty(&insts)?)?;
            }
            "cmd" => {
                let mut insts = Vec::new();
                let mut i = 0;
                while i < words.len() {
                    let (inst, size) = ordo::isa::CmdInstruction::decode(&words[i..])?;
                    insts.push(inst);
                    i += size;
                }
                fs::write(json_path, serde_json::to_string_pretty(&insts)?)?;
            }
            _ => {}
        }
    }

    Ok(())
}
