// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! Hardware specification TOML schema (serde types for hw.toml parsing).

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct HwSpec {
    pub pci: PciSection,
    #[serde(default)]
    pub registers: Vec<RegisterSpec>,
    pub interrupts: InterruptSection,
    pub page_table: PageTableSection,
    pub va_range: VaRangeSection,
    pub limits: LimitsSection,
    pub ring: RingSection,
    pub doorbell: DoorbellSection,
    #[serde(default)]
    pub graphics: Option<GraphicsSection>,
}

#[derive(Debug, Deserialize)]
pub struct PciSection {
    pub vendor_id: u32,
    pub device_id: u32,
    pub expected_device_id: u64,
    #[serde(default)]
    pub pci_class: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct RegisterSpec {
    pub name: String,
    pub offset: u32,
    pub access: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub fields: Vec<RegisterField>,
}

#[derive(Debug, Deserialize)]
pub struct RegisterField {
    pub name: String,
    pub lo: u8,
    pub hi: u8,
}

#[derive(Debug, Deserialize)]
pub struct InterruptSection {
    pub bits: Vec<InterruptBit>,
    #[serde(default)]
    pub msix: Vec<MsixEntry>,
}

#[derive(Debug, Deserialize)]
pub struct InterruptBit {
    pub name: String,
    pub bit: u8,
}

#[derive(Debug, Deserialize)]
pub struct MsixEntry {
    pub name: String,
    pub vector: u8,
}

#[derive(Debug, Deserialize)]
pub struct PageTableSection {
    pub levels: u32,
    pub va_bits: u32,
    pub page_size: u32,
    pub ppn_lo: u32,
    pub ppn_hi: u32,
    #[serde(default)]
    pub pte_flags: Vec<PteFlag>,
}

#[derive(Debug, Deserialize)]
pub struct PteFlag {
    pub name: String,
    pub bit: u8,
}

#[derive(Debug, Deserialize)]
pub struct VaRangeSection {
    pub user_start: u64,
}

#[derive(Debug, Deserialize)]
pub struct LimitsSection {
    pub max_contexts: u32,
    pub queues_per_ctx: u32,
    pub max_queues: u32,
    pub num_engines: u32,
}

#[derive(Debug, Deserialize)]
pub struct RingSection {
    pub min_size: u32,
    pub max_size: u32,
    pub fault_ring_default_size: u32,
}

#[derive(Debug, Deserialize)]
pub struct DoorbellSection {
    pub stride: u32,
}

#[derive(Debug, Deserialize)]
pub struct GraphicsSection {
    pub tile_size: u32,
    pub max_fb_width: u32,
    pub max_fb_height: u32,
    pub max_texture_size: u32,
    pub num_rops: u32,
}

/// Validate the hardware spec. Returns (errors, warnings).
pub fn validate_hw_spec(spec: &HwSpec) -> (Vec<String>, Vec<String>) {
    let mut errors = Vec::new();
    let warnings = Vec::new();

    // Validate register offsets are unique and 4-byte aligned
    {
        let mut seen_offset = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        let valid_access = ["RO", "RW", "WO", "W1C"];
        for reg in &spec.registers {
            if !seen_offset.insert(reg.offset) {
                errors.push(format!("duplicate register offset 0x{:04X}", reg.offset));
            }
            if !seen_name.insert(&reg.name) {
                errors.push(format!("duplicate register name '{}'", reg.name));
            }
            if reg.offset % 4 != 0 {
                errors.push(format!(
                    "register '{}' offset 0x{:04X} not 4-byte aligned",
                    reg.name, reg.offset
                ));
            }
            if !valid_access.contains(&reg.access.as_str()) {
                errors.push(format!(
                    "register '{}' has invalid access type '{}'",
                    reg.name, reg.access
                ));
            }
            // Validate register fields
            for f in &reg.fields {
                if f.lo > f.hi {
                    errors.push(format!(
                        "register '{}' field '{}' lo ({}) > hi ({})",
                        reg.name, f.name, f.lo, f.hi
                    ));
                }
                if f.hi > 31 {
                    errors.push(format!(
                        "register '{}' field '{}' hi ({}) exceeds 31",
                        reg.name, f.name, f.hi
                    ));
                }
            }
        }
    }

    // Validate interrupt bits are unique
    {
        let mut seen_bit = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for intr in &spec.interrupts.bits {
            if !seen_bit.insert(intr.bit) {
                errors.push(format!("duplicate interrupt bit {}", intr.bit));
            }
            if !seen_name.insert(&intr.name) {
                errors.push(format!("duplicate interrupt name '{}'", intr.name));
            }
        }
    }

    // Validate page_size is power of 2
    if !spec.page_table.page_size.is_power_of_two() {
        errors.push(format!(
            "page_size {} is not a power of 2",
            spec.page_table.page_size
        ));
    }

    // Validate ppn range
    if spec.page_table.ppn_lo > spec.page_table.ppn_hi {
        errors.push(format!(
            "ppn_lo ({}) > ppn_hi ({})",
            spec.page_table.ppn_lo, spec.page_table.ppn_hi
        ));
    }

    // Validate ring constraints
    if !spec.ring.min_size.is_power_of_two() {
        errors.push(format!(
            "ring min_size {} is not a power of 2",
            spec.ring.min_size
        ));
    }
    if !spec.ring.max_size.is_power_of_two() {
        errors.push(format!(
            "ring max_size {} is not a power of 2",
            spec.ring.max_size
        ));
    }

    (errors, warnings)
}
