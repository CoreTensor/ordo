<!--
SPDX-FileCopyrightText: 2026 CoreTensor Inc.
SPDX-License-Identifier: Apache-2.0
-->

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Ordo is the ISA specification, simulator and toolchain for the ordo GPU architecture. Single Rust crate, four binaries: `ordo-asm` (assembler), `ordo-disasm` (disassembler), `ordo-sim` (simulator), `ordo-isatool` (ISA validator/codegen).

## Commands

```bash
cargo build                      # build all
cargo test                       # run all tests
cargo test --test sim_alu        # run one test file
cargo test sim_alu::sim_add      # run one test function
cargo clippy                     # lint
cargo fmt --check                # check formatting
cargo run --bin ordo-isatool -- check                     # validate isa.toml + hw.toml
cargo run --bin ordo-isatool -- gen --kernel-header       # generate ordo_isa_kern.h
cargo run --bin ordo-isatool -- gen --hw-header           # generate ordo_regs.h from hw.toml
cargo run --bin ordo-isatool -- gen --vhdl-pkg            # generate gpu_isa_pkg.vhd
cargo run --bin ordo-isatool -- gen --vhdl-types          # generate gpu_types_gen_pkg.vhd
cargo run --bin ordo-isatool -- gen --vhdl-hw-pkg         # generate gpu_hw_pkg.vhd
cargo run --bin ordo-isatool -- gen --python              # generate ordo_isa.py
cargo run --bin ordo-isatool -- gen --docs                # generate isa_opcodes.md
```

## Architecture

**isa.toml** is the single source of truth. `build.rs` parses it and generates `enum_tables.rs`, `hw_constants.rs`, `instruction_gen.rs`, `isa_tables.rs`, and `format_tables.rs` into the build output directory. These are `include!`'d from `src/`.

**Two-layer ISA:**
- Shader instructions: 32-bit fixed-width, 4 formats (R3, IMM12, IMM18, NOARG), 58 instructions
- Command processor instructions: variable-length packets with CmdHeader + payload words, 13 instructions

**Key modules:**
- `isa.rs` — ShaderInstruction/CmdInstruction enums, encode/decode
- `asm.rs` — shader assembler and disassembler (labels, .equ, sign-extension)
- `cmd_asm.rs` — command processor assembler/disassembler
- `sim.rs` — GPU simulator core (functional, not cycle-accurate): WaveState (16-lane SIMD), SmState, GpuSimulator
- `sim_cmd.rs` — command processor simulator, dispatches shader execution
- `isatool_codegen.rs` — generates Python, C kernel header, hw header, VHDL packages, and docs from isa.toml/hw.toml
- `field_table.rs` — CMD field encode/decode tables

**Simulator model:** 16-wide SIMD waves with predication and branch reconvergence stack. Configurable SMs, each with shared memory and multiple wave slots.

**Hardware constants** (from isa.toml): 16 lanes, 64 regs/lane, 16 wave slots/SM, 16KB shared mem/SM, 2 SMs, 4 predicate regs, 4KB pages.

## Test Patterns

Tests use a common helper pattern: assemble shader text → load into GpuSimulator → init SM → execute → assert register/memory values. See `tests/sim_alu.rs` for the canonical example with `run_shader()` and `reg()` helpers.

Test files are organized by domain: `sim_*.rs` (simulator), `asm_*.rs` (assembler), `isa_*.rs` (encoding), `e2e_*.rs` (end-to-end kernels), `isatool_*.rs` (tooling).

## Downstream

The CoreTensor `gpu` repository pins ordo as a submodule and commits the
generated VHDL packages; its `make check-isa` fails if they drift from
what the pinned ordo generates. Spec changes land here first.

## Licensing

Apache-2.0, copyright CoreTensor Inc. New files carry the SPDX header.
The kernel-header generator stamps its output `GPL-2.0 OR MIT` (an output
license, independent of this repository's license).
