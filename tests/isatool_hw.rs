// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Tests for hw.toml parsing and hw header generation.

use ordo::hw_spec::{HwSpec, validate_hw_spec};
use ordo::isatool_codegen::{generate_hw_header, generate_vhdl_hw_pkg};

fn load_hw_spec() -> HwSpec {
    let toml_str = std::fs::read_to_string("hw.toml").expect("could not read hw.toml");
    toml::from_str(&toml_str).expect("could not parse hw.toml")
}

#[test]
fn hw_spec_parses() {
    let hw = load_hw_spec();
    assert_eq!(hw.pci.vendor_id, 0x1234);
    assert!(!hw.registers.is_empty());
    assert!(!hw.interrupts.bits.is_empty());
    assert_eq!(hw.page_table.levels, 4);
    assert_eq!(hw.pci.pci_class, Some(0x030200));
    assert!(hw.graphics.is_some());
}

#[test]
fn hw_spec_validates() {
    let hw = load_hw_spec();
    let (errors, _warnings) = validate_hw_spec(&hw);
    assert!(errors.is_empty(), "hw.toml validation errors: {:?}", errors);
}

#[test]
fn gen_hw_header_content() {
    let hw = load_hw_spec();
    let h = generate_hw_header(&hw);

    // Guard
    assert!(h.contains("#ifndef ORDO_REGS_H"));
    assert!(h.contains("#define ORDO_REGS_H"));

    // Includes ordo_isa_kern.h
    assert!(h.contains("#include \"ordo_isa_kern.h\""));

    // PCI IDs
    assert!(h.contains("ORDO_PCI_VENDOR_ID"));
    assert!(h.contains("ORDO_PCI_DEVICE_ID"));

    // Registers
    assert!(h.contains("ORDO_REG_DEVICE_ID"));
    assert!(h.contains("ORDO_REG_INTR_STATUS"));
    assert!(h.contains("ORDO_REG_DOORBELL_BASE"));

    // Expected device ID
    assert!(h.contains("ORDO_DEVICE_ID_EXPECTED"));

    // Register bitfields
    assert!(h.contains("ORDO_DEVICE_CAPS_NUM_SMS_SHIFT"));
    assert!(h.contains("ORDO_DEVICE_CAPS_ENGINE_MASK_MASK"));

    // Interrupts
    assert!(h.contains("ORDO_INTR_CMD_DONE"));
    assert!(h.contains("ORDO_INTR_FAULT"));
    assert!(h.contains("ORDO_INTR_ALL"));

    // MSI-X
    assert!(h.contains("ORDO_MSIX_VEC_CMD_DONE"));
    assert!(h.contains("ORDO_MSIX_NUM_VECTORS"));

    // Doorbell
    assert!(h.contains("ORDO_DOORBELL(qid)"));

    // Limits
    assert!(h.contains("ORDO_MAX_CONTEXTS"));
    assert!(h.contains("ORDO_NUM_ENGINES"));

    // Page table
    assert!(h.contains("ORDO_PT_LEVELS"));
    assert!(h.contains("ORDO_PT_ENTRIES"));
    assert!(h.contains("ORDO_PT_L4_SHIFT"));
    assert!(h.contains("ORDO_PTE_PRESENT"));
    assert!(h.contains("ORDO_PTE_PPN_MASK"));

    // VA range
    assert!(h.contains("ORDO_VA_BITS"));
    assert!(h.contains("ORDO_VA_USER_START"));

    // Ring
    assert!(h.contains("ORDO_RING_MIN_SIZE"));
    assert!(h.contains("ORDO_FAULT_RING_DEFAULT_SIZE"));

    // PCI class
    assert!(h.contains("ORDO_PCI_CLASS"));
    assert!(h.contains("0x030200"));

    // Graphics registers
    assert!(h.contains("ORDO_REG_SCANOUT_CTRL"));
    assert!(h.contains("ORDO_REG_FB_BASE_LO"));

    // Graphics interrupts
    assert!(h.contains("ORDO_INTR_VSYNC"));
    assert!(h.contains("ORDO_INTR_RENDERPASS_DONE"));
}

#[test]
fn gen_vhdl_hw_pkg_content() {
    let hw = load_hw_spec();
    let vhdl = generate_vhdl_hw_pkg(&hw);

    // Package structure
    assert!(vhdl.contains("package gpu_hw_pkg is"));
    assert!(vhdl.contains("end package gpu_hw_pkg;"));

    // Hardware limits
    assert!(vhdl.contains("GPU_NUM_CONTEXTS"));
    assert!(vhdl.contains("GPU_QUEUES_PER_CTX"));
    assert!(vhdl.contains("GPU_TOTAL_QUEUES"));
    assert!(vhdl.contains("GPU_NUM_ENGINES"));

    // MMIO offsets
    assert!(vhdl.contains("MMIO_DEVICE_ID"));
    assert!(vhdl.contains("MMIO_DEVICE_CAPS"));
    assert!(vhdl.contains("MMIO_DOORBELL_BASE"));

    // Device ID value
    assert!(vhdl.contains("GPU_DEVICE_ID_VAL"));
    assert!(vhdl.contains("00060001"));

    // MSI-X vectors
    assert!(vhdl.contains("GPU_MSIX_VEC_CMD_DONE"));
    assert!(vhdl.contains("GPU_MSIX_VEC_COPY_DONE"));
    assert!(vhdl.contains("GPU_MSIX_NUM_VECTORS"));

    // Graphics registers
    assert!(vhdl.contains("MMIO_SCANOUT_CTRL"));
    assert!(vhdl.contains("MMIO_FB_BASE_LO"));

    // Graphics MSI-X
    assert!(vhdl.contains("GPU_MSIX_VEC_VSYNC"));
    assert!(vhdl.contains("GPU_MSIX_VEC_RENDERPASS_DONE"));
}
