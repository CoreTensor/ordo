// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Ordo: GPU ISA toolchain — assembler, disassembler, simulator.

pub mod asm;
pub mod cmd_asm;
pub mod enum_tables;
pub mod field_table;
pub mod hw_constants;
pub mod hw_spec;
pub mod instruction_gen;
pub mod isa;
pub mod isa_spec;
pub mod isa_tables;
pub mod isatool_codegen;
pub mod sim;
pub mod sim_cmd;
pub mod sim_gfx;

pub const WORD_SIZE: usize = 4;
