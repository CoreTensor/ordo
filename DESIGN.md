<!--
SPDX-FileCopyrightText: 2026 CoreTensor Inc.
SPDX-License-Identifier: Apache-2.0
-->

# Ordo architecture and toolchain design

The TOML specifications define what software encodes and what the GPU
decodes. The Rust tools and generated hardware packages interpret the
same definitions. The simulator provides an executable model of the
architectural state and memory effects, while the GPU RTL implements
the pipelines and interfaces that perform the work.

```mermaid
flowchart TB
    ISA["isa.toml: instructions and structures"] --> BUILD["Rust build-time tables"]
    HW["hw.toml: MMIO, PCI and page geometry"] --> BUILD
    ISA & HW --> GEN["ordo-isatool"]
    BUILD --> ASM["Shader and command encoders"]
    BUILD --> SIM["Command and wave simulator"]
    ASM -->|Encoded programs and packets| SIM
    GEN --> VHDL["VHDL packages"]
    GEN --> C["C headers, Python and Markdown"]
```

## The two instruction interfaces

| Interface | Format and consumer |
| --- | --- |
| Shader | One 32-bit word, using R3, IMM12, IMM18 or NOARG. Waves execute integer and floating-point arithmetic, predicates, branches, loads/stores, atomics and graphics operations. |
| Command processor | Header followed by zero to eight DWORDs. The header carries opcode, engine, length and flags. The command front end dispatches work, copies/fills memory, handles fences and issues render-pass or draw operations. |

The model has 16 lanes per wave. A wave has per-lane registers, predicate
and active masks, and a reconvergence stack. An SM holds multiple wave
slots and per-SM shared memory. The model executes decoded commands and
updates architectural state, including main memory and descriptor-backed
accesses. The machine's default limits include 64 registers per lane,
16 wave slots and 16 KiB of shared memory per SM.

## From source to functional execution

1. The shader assembler resolves labels and constants and encodes
   instruction words. The command assembler uses packet field tables for
   the host command stream. The disassembler exposes shader encodings in
   readable form.
2. The command simulator decodes packets against simulated memory,
   including kernel headers and dispatch parameters. It initializes
   workgroup and wave state for shader execution.
3. The shader simulator applies lane masks and predicate state, branch
   reconvergence and instruction semantics, then updates registers and
   simulated memory. This model describes functional effects. Memory
   fences and TLB invalidation are no-ops in the functional model,
   and it has no cycle-accurate PCI, DMA or scheduling model.

See [shader encoding](src/isa.rs), [command execution](src/sim_cmd.rs),
[wave execution](src/sim.rs) and the [worked examples](examples).

## Generated interfaces

[isa.toml](isa.toml) supplies encodings, enums and structure layouts.
[hw.toml](hw.toml) supplies host-visible hardware definitions. The Rust
build script derives its tables at compile time. The standalone ISA tool
validates the specifications and emits the downstream forms below.

| Target | Generator flag | Output file |
|---|---|---|
| Rust (build-time) | automatic via `build.rs` | `enum_tables.rs`, `isa_tables.rs`, etc. |
| Linux kernel C header | `--kernel-header` | `ordo_isa_kern.h` |
| HW register C header | `--hw-header` | `ordo_regs.h` |
| VHDL constants package | `--vhdl-pkg` | `gpu_isa_pkg.vhd` |
| VHDL types package | `--vhdl-types` | `gpu_types_gen_pkg.vhd` |
| VHDL hardware package | `--vhdl-hw-pkg` | `gpu_hw_pkg.vhd` |
| Python bindings | `--python` | `ordo_isa.py` |
| Markdown docs | `--docs` | `isa_opcodes.md` |

Generate everything at once:

```bash
cargo run --release --bin ordo-isatool -- gen \
    --kernel-header --hw-header \
    --vhdl-pkg --vhdl-types --vhdl-hw-pkg \
    --python --docs \
    -o generated/
```

Add `--spdx-license <SPDX-ID>` to prefix the generated VHDL with an SPDX
copyright/license header (copyright text from `--spdx-copyright`, default
`2026 CoreTensor Inc.`); the gpu repository uses `--spdx-license
CERN-OHL-S-2.0`.

The VHDL constants package uses `safe_to_nat` from `safe_numeric_pkg`
(CoreTensor `common` repository), which must be compiled first.



## Integrating with the GPU

The [GPU RTL](https://github.com/CoreTensor/gpu) pins Ordo and commits the
three generated VHDL packages. Normal HDL analysis reads the checked-in
packages. A spec change lands in Ordo first, then the consumer updates
its pin, runs `make gen-isa`, and validates with `make check-isa` and
`make check`. A documentation-only change needs no regenerated package.
Current RTL wiring and the standalone stages are described in the
[GPU design](https://github.com/CoreTensor/gpu/blob/main/DESIGN.md).

## Verification

`cargo run --bin ordo-isatool -- check` validates the specifications.
`cargo test` runs encoding round trips, simulator tests, generated-output
checks and end-to-end kernels. A typical simulator test assembles a
shader, initializes simulated SM state, executes the program, then
asserts register or memory results. See [tests](tests) and
[CONTRIBUTING.md](CONTRIBUTING.md).
