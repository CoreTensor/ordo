<!--
SPDX-FileCopyrightText: 2026 CoreTensor Inc.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to ordo

## Where issues and pull requests go

| Topic | Repository |
|---|---|
| ISA spec (`isa.toml`, `hw.toml`), assembler, simulator, code generators | **ordo** (here) |
| GPU RTL implementing the ISA | **gpu** |

## Workflow

1. Fork and create a branch.
2. Make the change and run `cargo test`, `cargo clippy` and
   `cargo fmt --check`.
3. ISA changes affect the gpu RTL: after this repository's pull request
   merges, update the ordo pin in `gpu` and regenerate its VHDL packages
   (`make gen-isa`, then `make check`) in a separate pull request.
4. Keep commits focused, with descriptive messages.

New files carry the SPDX header used throughout the repository
(copyright CoreTensor Inc., license Apache-2.0).

## Contribution terms

This repository is licensed under Apache-2.0. Unless you state
otherwise, contributions you submit are licensed under the same terms
(Apache-2.0, section 5).
