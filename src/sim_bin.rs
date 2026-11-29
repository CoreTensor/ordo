// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! CLI: Ordo GPU simulator (ordo-sim).

use clap::Parser;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Ordo GPU simulator — execute shader and command programs")]
struct Args {
    /// Input command buffer file (.cmd binary)
    input: PathBuf,

    /// Memory initialization JSON file
    #[arg(long)]
    mem: Option<PathBuf>,

    /// Enable instruction trace
    #[arg(long)]
    trace: bool,

    /// Maximum execution steps
    #[arg(long, default_value = "1000000")]
    max_steps: usize,

    /// Mode: cmd or shader
    #[arg(long, default_value = "cmd")]
    mode: String,

    /// Device memory size in bytes
    #[arg(long, default_value = "1048576")]
    mem_size: usize,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let bytes = fs::read(&args.input)?;
    if bytes.len() % 4 != 0 {
        anyhow::bail!("file size not multiple of 4");
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    let mut sim = ordo::sim::GpuSimulator::new(args.mem_size);
    sim.trace_enabled = args.trace;

    // Load memory init
    if let Some(mem_path) = &args.mem {
        let mem_json = fs::read_to_string(mem_path)?;
        let mem_init: ordo::sim::MemInit = serde_json::from_str(&mem_json)?;
        sim = ordo::sim::GpuSimulator::new(mem_init.device_memory_bytes);
        sim.trace_enabled = args.trace;
        for blob in &mem_init.blobs {
            sim.write_memory(blob.addr as usize, &blob.data);
        }
    }

    match args.mode.as_str() {
        "cmd" => {
            ordo::sim_cmd::execute_cmd(&mut sim, &words, args.max_steps)?;
        }
        "shader" => {
            sim.load_code(&words);
            sim.init_sm(ordo::sim::SmInitParams {
                sm_idx: 0,
                num_waves: 1,
                group_id: [0, 0, 0],
                group_size: [16, 1, 1],
                desc_root: 0,
                param_lo: 0,
                param_hi: 0,
            });
            sim.execute_sm(0, args.max_steps)?;
        }
        other => anyhow::bail!("unknown mode: {}", other),
    }

    if args.trace {
        for entry in &sim.trace {
            println!(
                "SM{} W{} PC{:04}: {}",
                entry.sm, entry.wave, entry.pc, entry.inst
            );
        }
    }

    Ok(())
}
