// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! CLI tests for `ordo-isatool gen`.

use assert_cmd::Command;

fn out_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ordo-isatool-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn gen_vhdl_with_spdx_header() {
    let d = out_dir("spdx");
    Command::cargo_bin("ordo-isatool")
        .unwrap()
        .args([
            "gen",
            "--vhdl-pkg",
            "--vhdl-hw-pkg",
            "--spdx-license",
            "CERN-OHL-S-2.0",
            "-o",
        ])
        .arg(&d)
        .assert()
        .success();
    for f in ["gpu_isa_pkg.vhd", "gpu_hw_pkg.vhd"] {
        let s = std::fs::read_to_string(d.join(f)).unwrap();
        // REUSE-IgnoreStart
        assert!(
            s.starts_with(
                "-- SPDX-FileCopyrightText: 2026 CoreTensor Inc.\n-- SPDX-License-Identifier: CERN-OHL-S-2.0\n--\n"
            ),
            "{} header: {:?}",
            f,
            &s[..120.min(s.len())]
        );
        // REUSE-IgnoreEnd
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn gen_vhdl_without_spdx_header_by_default() {
    let d = out_dir("nospdx");
    Command::cargo_bin("ordo-isatool")
        .unwrap()
        .args(["gen", "--vhdl-pkg", "-o"])
        .arg(&d)
        .assert()
        .success();
    let s = std::fs::read_to_string(d.join("gpu_isa_pkg.vhd")).unwrap();
    assert!(s.starts_with("-- gpu_isa_pkg.vhd\n"));
    let _ = std::fs::remove_dir_all(&d);
}
