// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! CLI: Ordo ISA tool (ordo-isatool).

use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Ordo ISA tool — validate and generate from isa.toml and hw.toml")]
struct Args {
    /// Path to isa.toml (default: isa.toml in crate root)
    #[arg(long, default_value = "isa.toml")]
    spec: PathBuf,

    /// Path to hw.toml (default: hw.toml in crate root)
    #[arg(long, default_value = "hw.toml")]
    hw_spec: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate the ISA spec (and hw.toml if present)
    Check,
    /// Generate output files
    Gen {
        /// Generate Python bindings
        #[arg(long)]
        python: bool,
        /// Generate Linux kernel-compatible C header
        #[arg(long)]
        kernel_header: bool,
        /// Generate hardware register header from hw.toml
        #[arg(long)]
        hw_header: bool,
        /// Generate Markdown docs
        #[arg(long)]
        docs: bool,
        /// Generate VHDL-2008 constants package (gpu_isa_pkg.vhd)
        #[arg(long)]
        vhdl_pkg: bool,
        /// Generate VHDL-2008 types package (gpu_types_gen_pkg.vhd)
        #[arg(long)]
        vhdl_types: bool,
        /// Generate VHDL-2008 hardware constants package (gpu_hw_pkg.vhd)
        #[arg(long)]
        vhdl_hw_pkg: bool,
        /// Output directory
        #[arg(long, short, default_value = ".")]
        output: PathBuf,
        /// Prefix generated VHDL with an SPDX header using this license
        /// identifier (e.g. CERN-OHL-S-2.0); copyright holder is set by
        /// --spdx-copyright
        #[arg(long)]
        spdx_license: Option<String>,
        /// SPDX-FileCopyrightText value used with --spdx-license
        #[arg(long, default_value = "2026 CoreTensor Inc.")]
        spdx_copyright: String,
    },
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let toml_str = fs::read_to_string(&args.spec)?;
    let spec: ordo::isa_spec::IsaSpec = toml::from_str(&toml_str)?;

    match args.command {
        Command::Check => {
            let (errors, warnings) = ordo::isa_spec::validate_spec(&spec);
            for w in &warnings {
                eprintln!("warning: {}", w);
            }
            for e in &errors {
                eprintln!("error: {}", e);
            }
            if errors.is_empty() {
                println!(
                    "isa.toml OK: {} shader instructions, {} cmd instructions, {} formats",
                    spec.shader_instructions.len(),
                    spec.cmd_instructions.len(),
                    spec.formats.len()
                );
            } else {
                anyhow::bail!("{} errors found in isa.toml", errors.len());
            }

            // Also validate hw.toml if it exists
            if args.hw_spec.exists() {
                let hw_str = fs::read_to_string(&args.hw_spec)?;
                let hw: ordo::hw_spec::HwSpec = toml::from_str(&hw_str)?;
                let (hw_errors, hw_warnings) = ordo::hw_spec::validate_hw_spec(&hw);
                for w in &hw_warnings {
                    eprintln!("warning: {}", w);
                }
                for e in &hw_errors {
                    eprintln!("error: {}", e);
                }
                if hw_errors.is_empty() {
                    println!(
                        "hw.toml OK: {} registers, {} interrupt bits",
                        hw.registers.len(),
                        hw.interrupts.bits.len()
                    );
                } else {
                    anyhow::bail!("{} errors found in hw.toml", hw_errors.len());
                }
            }
        }
        Command::Gen {
            python,
            kernel_header,
            hw_header,
            docs,
            vhdl_pkg,
            vhdl_types,
            vhdl_hw_pkg,
            output,
            spdx_license,
            spdx_copyright,
        } => {
            // REUSE-IgnoreStart
            let vhdl_header = match &spdx_license {
                Some(lic) => format!(
                    "-- SPDX-FileCopyrightText: {}\n-- SPDX-License-Identifier: {}\n--\n",
                    spdx_copyright, lic
                ),
                None => String::new(),
            };
            // REUSE-IgnoreEnd
            let any = python
                || kernel_header
                || hw_header
                || docs
                || vhdl_pkg
                || vhdl_types
                || vhdl_hw_pkg;
            if !any {
                anyhow::bail!(
                    "specify at least one of --python, --kernel-header, --hw-header, --docs, --vhdl-pkg, --vhdl-types, --vhdl-hw-pkg"
                );
            }

            fs::create_dir_all(&output)?;

            if python {
                let content = ordo::isatool_codegen::generate_python(&spec);
                let path = output.join("ordo_isa.py");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
            if kernel_header {
                let content = ordo::isatool_codegen::generate_kernel_header(&spec);
                let path = output.join("ordo_isa_kern.h");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
            if hw_header {
                let hw_str = fs::read_to_string(&args.hw_spec)?;
                let hw: ordo::hw_spec::HwSpec = toml::from_str(&hw_str)?;
                let content = ordo::isatool_codegen::generate_hw_header(&hw);
                let path = output.join("ordo_regs.h");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
            if docs {
                let content = ordo::isatool_codegen::generate_docs(&spec);
                let path = output.join("isa_opcodes.md");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
            if vhdl_pkg {
                let content =
                    vhdl_header.clone() + &ordo::isatool_codegen::generate_vhdl_pkg(&spec);
                let path = output.join("gpu_isa_pkg.vhd");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
            if vhdl_types {
                let content =
                    vhdl_header.clone() + &ordo::isatool_codegen::generate_vhdl_types(&spec);
                let path = output.join("gpu_types_gen_pkg.vhd");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
            if vhdl_hw_pkg {
                let hw_str = fs::read_to_string(&args.hw_spec)?;
                let hw: ordo::hw_spec::HwSpec = toml::from_str(&hw_str)?;
                let content =
                    vhdl_header.clone() + &ordo::isatool_codegen::generate_vhdl_hw_pkg(&hw);
                let path = output.join("gpu_hw_pkg.vhd");
                fs::write(&path, &content)?;
                println!("wrote {}", path.display());
            }
        }
    }

    Ok(())
}
