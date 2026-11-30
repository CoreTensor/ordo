<!--
SPDX-FileCopyrightText: 2026 CoreTensor Inc.
SPDX-License-Identifier: Apache-2.0
-->

# Ordo GPU architecture and toolchain

Ordo defines the shader ISA, command packets and host-visible hardware
structures for the CoreTensor GPU. Its Rust tools assemble and
disassemble programs, run them in a functional GPU model, and generate
the definitions used by host software and the VHDL implementation.

```mermaid
flowchart LR
    SPEC["ISA and hardware TOML"] --> TOOLS["Rust toolchain"]
    SPEC --> GEN["Interface generator"]
    TOOLS --> SIM["Functional GPU model"]
    GEN --> RTL["VHDL packages"]
    GEN --> HOST["Host headers and bindings"]
```

| Contract | Defined here |
| --- | --- |
| Shader execution | 32-bit shader instructions for 16-lane waves, including predicates, memory, branches and graphics operations. |
| Command processing | Variable-length command packets for dispatch, copy, fences, synchronization and draws. |
| Host/device ABI | Instruction encodings, shared structures, MMIO and PCI constants, and page-table geometry. |
| Functional model | Command decoding, workgroup dispatch and architectural shader state. RTL timing and hardware integration are validated in the GPU repository. |

## Build and verify

```sh
cargo run --bin ordo-isatool -- check
cargo run --bin ordo-asm -- examples/vector_add.s -o out.bin
cargo run --bin ordo-sim -- examples/dispatch_add.cmd
cargo test
```

The Rust tests exercise encodings, code generation, shader behavior
and end-to-end command streams. The VHDL consumer pins Ordo and checks
generated RTL packages with `make check-isa`.

See [DESIGN.md](DESIGN.md) for integration and implementation details and [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.

## License

Copyright 2026 CoreTensor Inc.

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

The Linux kernel C header produced by `--kernel-header` is stamped
`GPL-2.0 OR MIT` so it can be used in a kernel driver; that output
license is independent of the license of this tool.
