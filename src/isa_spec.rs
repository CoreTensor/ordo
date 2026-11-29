// SPDX-FileCopyrightText: 2026 CoreTensor Inc.
// SPDX-License-Identifier: Apache-2.0
//
//! ISA specification TOML schema (serde types for isa.toml parsing).
//! Shared between build.rs and library code.

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct IsaSpec {
    pub formats: Vec<FormatSpec>,
    #[serde(default)]
    pub enums: EnumsSection,
    #[serde(default)]
    pub shader_instructions: Vec<ShaderInstructionSpec>,
    #[serde(default)]
    pub cmd_instructions: Vec<CmdInstructionSpec>,
    #[serde(default)]
    pub constants: std::collections::BTreeMap<String, toml::Value>,
    #[serde(default)]
    pub hw_structs: Vec<HwStructSpec>,
    #[serde(default)]
    #[allow(dead_code)]
    pub kernel_object: Option<KernelObjectSection>,
}

#[derive(Debug, Deserialize)]
pub struct FormatSpec {
    pub name: String,
}

#[derive(Debug, Default, Deserialize)]
pub struct EnumsSection {
    #[serde(default)]
    pub cmp_cond: Vec<EnumEntry>,
    #[serde(default)]
    pub sreg: Vec<EnumEntry>,
    #[serde(default)]
    pub fault_code: Vec<EnumEntry>,
    #[serde(default)]
    pub engine_class: Vec<EnumEntry>,
    #[serde(default)]
    pub desc_type: Vec<EnumEntry>,
    #[serde(default)]
    pub kobj_flag: Vec<EnumEntry>,
    #[serde(default)]
    pub tex_filter: Vec<EnumEntry>,
    #[serde(default)]
    pub tex_wrap: Vec<EnumEntry>,
    #[serde(default)]
    pub color_format: Vec<EnumEntry>,
    #[serde(default)]
    pub depth_format: Vec<EnumEntry>,
    #[serde(default)]
    pub depth_func: Vec<EnumEntry>,
    #[serde(default)]
    pub blend_mode: Vec<EnumEntry>,
    #[serde(default)]
    pub interp_mode: Vec<EnumEntry>,
    #[serde(default)]
    pub quad_shfl_mode: Vec<EnumEntry>,
    #[serde(default)]
    pub index_type: Vec<EnumEntry>,
    #[serde(default)]
    pub topology: Vec<EnumEntry>,
    #[serde(default)]
    pub load_op: Vec<EnumEntry>,
    #[serde(default)]
    pub store_op: Vec<EnumEntry>,
    #[serde(default)]
    pub stencil_op: Vec<EnumEntry>,
    #[serde(default)]
    pub shader_type: Vec<EnumEntry>,
    #[serde(default)]
    pub varying_format: Vec<EnumEntry>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct KernelObjectSection {
    pub magic: u64,
    pub isa_version: u64,
}

#[derive(Debug, Deserialize)]
pub struct EnumEntry {
    pub name: String,
    pub value: u8,
}

#[derive(Debug, Deserialize)]
pub struct ShaderInstructionSpec {
    pub name: String,
    pub opcode: u8,
    pub format: String,
    pub variant: Option<String>,
    #[serde(default)]
    pub subop_type: Option<String>,
    pub summary: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CmdInstructionSpec {
    pub name: String,
    pub opcode: u8,
    pub nwords: u16,
    pub variant: Option<String>,
    pub summary: Option<String>,
    #[serde(default)]
    pub engine_class: Option<String>,
    #[serde(default)]
    pub payload: Vec<PayloadField>,
}

#[derive(Debug, Deserialize)]
pub struct PayloadField {
    pub word: u16,
    pub name: String,
    #[serde(rename = "type")]
    pub ty: String,
    pub bits: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct HwStructSpec {
    pub name: String,
    pub size: u32,
    #[serde(default)]
    pub fields: Vec<HwStructField>,
    #[serde(default)]
    pub flags: Vec<HwStructFlag>,
}

#[derive(Debug, Deserialize)]
pub struct HwStructField {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: String,
    pub offset: u32,
}

#[derive(Debug, Deserialize)]
pub struct HwStructFlag {
    pub name: String,
    pub bit: Option<u8>,
    pub lo: Option<u8>,
    pub hi: Option<u8>,
}

/// Parse bitfield "lo..hi" notation, returning (lo, hi).
pub fn parse_bits(bits: &str) -> (u32, u32) {
    let parts: Vec<&str> = bits.split("..").collect();
    if parts.len() != 2 {
        panic!("invalid bitfield bits {}", bits);
    }
    let lo: u32 = parts[0].parse().expect("bitfield lo");
    let hi: u32 = parts[1].parse().expect("bitfield hi");
    (lo, hi)
}

/// Convert SCREAMING_CASE to CamelCase for enum variant names.
pub fn to_camel_case(name: &str) -> String {
    let parts: Vec<&str> = name.split('_').collect();
    let mut result = String::new();
    for part in parts {
        if part.is_empty() {
            continue;
        }
        let mut chars = part.chars();
        result.push(chars.next().unwrap().to_ascii_uppercase());
        for c in chars {
            result.push(c.to_ascii_lowercase());
        }
    }
    result
}

/// Validate the ISA spec. Returns (errors, warnings).
pub fn validate_spec(spec: &IsaSpec) -> (Vec<String>, Vec<String>) {
    let mut errors = Vec::new();
    let warnings = Vec::new();

    // Validate format names
    let format_names: std::collections::HashSet<&str> =
        spec.formats.iter().map(|f| f.name.as_str()).collect();

    // Validate cmp_cond enum
    {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in &spec.enums.cmp_cond {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate cmp_cond value 0x{:02X}", e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate cmp_cond name {}", e.name));
            }
        }
    }

    // Validate sreg enum
    {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in &spec.enums.sreg {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate sreg value 0x{:02X}", e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate sreg name {}", e.name));
            }
        }
    }

    // Validate fault_code enum
    {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in &spec.enums.fault_code {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate fault_code value 0x{:02X}", e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate fault_code name {}", e.name));
            }
        }
    }

    // Validate desc_type enum
    {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in &spec.enums.desc_type {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate desc_type value 0x{:02X}", e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate desc_type name {}", e.name));
            }
        }
    }

    // Validate kobj_flag enum
    {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in &spec.enums.kobj_flag {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate kobj_flag value {}", e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate kobj_flag name {}", e.name));
            }
            if e.value > 31 {
                errors.push(format!(
                    "kobj_flag '{}' bit index {} exceeds 31",
                    e.name, e.value
                ));
            }
        }
    }

    // Validate graphics enums (12 new)
    for (enum_name, entries) in [
        ("tex_filter", &spec.enums.tex_filter),
        ("tex_wrap", &spec.enums.tex_wrap),
        ("color_format", &spec.enums.color_format),
        ("depth_format", &spec.enums.depth_format),
        ("depth_func", &spec.enums.depth_func),
        ("blend_mode", &spec.enums.blend_mode),
        ("interp_mode", &spec.enums.interp_mode),
        ("quad_shfl_mode", &spec.enums.quad_shfl_mode),
        ("index_type", &spec.enums.index_type),
        ("topology", &spec.enums.topology),
        ("load_op", &spec.enums.load_op),
        ("store_op", &spec.enums.store_op),
        ("stencil_op", &spec.enums.stencil_op),
        ("shader_type", &spec.enums.shader_type),
        ("varying_format", &spec.enums.varying_format),
    ] {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in entries {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate {} value 0x{:02X}", enum_name, e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate {} name {}", enum_name, e.name));
            }
        }
    }

    // Validate shader instructions
    let mut seen_shader_op = std::collections::HashSet::new();
    let mut seen_shader_name = std::collections::HashSet::new();
    for inst in &spec.shader_instructions {
        if !seen_shader_op.insert(inst.opcode) {
            errors.push(format!(
                "duplicate shader opcode 0x{:02X} ({})",
                inst.opcode, inst.name
            ));
        }
        if !seen_shader_name.insert(&inst.name) {
            errors.push(format!("duplicate shader mnemonic {}", inst.name));
        }
        if !format_names.contains(inst.format.as_str()) {
            errors.push(format!(
                "shader instruction {} references unknown format {}",
                inst.name, inst.format
            ));
        }
    }

    // Validate engine_class enum
    {
        let mut seen_val = std::collections::HashSet::new();
        let mut seen_name = std::collections::HashSet::new();
        for e in &spec.enums.engine_class {
            if !seen_val.insert(e.value) {
                errors.push(format!("duplicate engine_class value 0x{:02X}", e.value));
            }
            if !seen_name.insert(&e.name) {
                errors.push(format!("duplicate engine_class name {}", e.name));
            }
        }
    }

    let engine_class_names: std::collections::HashSet<&str> = spec
        .enums
        .engine_class
        .iter()
        .map(|e| e.name.as_str())
        .collect();

    // Validate cmd instructions
    let mut seen_cmd_op = std::collections::HashSet::new();
    let mut seen_cmd_name = std::collections::HashSet::new();
    for inst in &spec.cmd_instructions {
        if !seen_cmd_op.insert(inst.opcode) {
            errors.push(format!(
                "duplicate cmd opcode 0x{:02X} ({})",
                inst.opcode, inst.name
            ));
        }
        if !seen_cmd_name.insert(&inst.name) {
            errors.push(format!("duplicate cmd mnemonic {}", inst.name));
        }

        // Validate payload fields
        let mut max_word = 0u16;
        let mut per_word_bits = std::collections::HashMap::<u16, u32>::new();
        for f in &inst.payload {
            let mut end_word = f.word;
            if f.ty == "u64" {
                end_word = f.word + 1;
            }
            if end_word > max_word {
                max_word = end_word;
            }
            if f.ty == "bitfield" {
                let bits = f.bits.as_ref().expect("bitfield needs bits");
                let (lo, hi) = parse_bits(bits);
                if lo > hi || hi > 31 {
                    errors.push(format!(
                        "invalid bitfield range {} for {} in {}",
                        bits, f.name, inst.name
                    ));
                }
                let mask = ((1u32 << (hi - lo + 1)) - 1) << lo;
                let used = per_word_bits.entry(f.word).or_insert(0);
                if (*used & mask) != 0 {
                    errors.push(format!(
                        "overlapping bitfields at word {} in {}",
                        f.word, inst.name
                    ));
                }
                *used |= mask;
            }
        }
        if !inst.payload.is_empty() && max_word > inst.nwords {
            errors.push(format!(
                "nwords mismatch for {}: payload max word {} exceeds nwords {}",
                inst.name, max_word, inst.nwords
            ));
        }

        // Validate engine_class reference
        if let Some(ref ec) = inst.engine_class
            && !engine_class_names.is_empty()
            && !engine_class_names.contains(ec.as_str())
        {
            errors.push(format!(
                "cmd {} references unknown engine_class '{}'",
                inst.name, ec
            ));
        }
    }

    // Validate hw_structs
    {
        let valid_types = ["u8", "u16", "u32", "u64"];
        let mut seen_struct_name = std::collections::HashSet::new();
        for hs in &spec.hw_structs {
            if !seen_struct_name.insert(&hs.name) {
                errors.push(format!("duplicate hw_struct name '{}'", hs.name));
            }
            // Validate fields fit within declared size
            for f in &hs.fields {
                let type_size: u32 = match f.ty.as_str() {
                    "u8" => 1,
                    "u16" => 2,
                    "u32" => 4,
                    "u64" => 8,
                    _ => {
                        errors.push(format!(
                            "hw_struct '{}' field '{}' has invalid type '{}'",
                            hs.name, f.name, f.ty
                        ));
                        continue;
                    }
                };
                if !valid_types.contains(&f.ty.as_str()) {
                    errors.push(format!(
                        "hw_struct '{}' field '{}' has invalid type '{}'",
                        hs.name, f.name, f.ty
                    ));
                }
                if f.offset + type_size > hs.size {
                    errors.push(format!(
                        "hw_struct '{}' field '{}' at offset {} extends beyond size {}",
                        hs.name, f.name, f.offset, hs.size
                    ));
                }
            }
            // Validate flags
            for flag in &hs.flags {
                let is_single = flag.bit.is_some();
                let is_multi = flag.lo.is_some() && flag.hi.is_some();
                if !is_single && !is_multi {
                    errors.push(format!(
                        "hw_struct '{}' flag '{}' must have either 'bit' or 'lo'+'hi'",
                        hs.name, flag.name
                    ));
                }
                if let (Some(lo), Some(hi)) = (flag.lo, flag.hi)
                    && lo > hi
                {
                    errors.push(format!(
                        "hw_struct '{}' flag '{}' lo ({}) > hi ({})",
                        hs.name, flag.name, lo, hi
                    ));
                }
            }
        }
    }

    (errors, warnings)
}
