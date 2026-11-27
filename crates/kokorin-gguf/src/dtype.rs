/// GGML tensor dtype ids as stored in GGUF tensor infos
/// (the llama.cpp `ggml_type` enum).
///
/// Ids without a variant here parse as [`GgmlDType::Unknown`] — the header
/// still parses, but any use of the tensor fails loud. Sizes follow
/// `GGML_QUANT_SIZES` (element count per block, bytes per block).
#[allow(non_camel_case_types)] // llama.cpp spelling is the domain language here
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    BF16,
    Unknown(u32),
}

impl GgmlDType {
    pub fn from_u32(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::BF16 => 30,
            Self::Unknown(id) => id,
        }
    }

    /// Lower-case llama.cpp name, matching the manifest export script.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q2_K => "q2_k",
            Self::Q3_K => "q3_k",
            Self::Q4_K => "q4_k",
            Self::Q5_K => "q5_k",
            Self::Q6_K => "q6_k",
            Self::BF16 => "bf16",
            Self::Unknown(_) => "unknown",
        }
    }

    /// `(elements per block, bytes per block)`; `None` when the id is
    /// unknown (or Q8_K, which kokorin never stores).
    pub fn block_geometry(self) -> Option<(u64, u64)> {
        if let Some(geom) = crate::dequant::get_custom_dequant_geometry(self) {
            return Some(geom);
        }
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 24)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2_K => Some((256, 84)),
            Self::Q3_K => Some((256, 110)),
            Self::Q4_K => Some((256, 144)),
            Self::Q5_K => Some((256, 176)),
            Self::Q6_K => Some((256, 210)),
            Self::Unknown(_) => None,
        }
    }

    /// Packed byte length of `n_elements` elements; `None` when the
    /// geometry is unknown.
    pub fn byte_len(self, n_elements: u64) -> Option<u64> {
        let (block_elems, block_bytes) = self.block_geometry()?;
        Some(n_elements.div_ceil(block_elems) * block_bytes)
    }

    /// Whether CPU dequant to f32 is implemented in this crate.
    pub fn supports_dequant(self) -> bool {
        matches!(
            self,
            Self::F32 | Self::F16 | Self::BF16 | Self::Q8_0 | Self::Q4_0 | Self::Q4_K | Self::Q6_K
        ) || crate::dequant::has_dequant_handler(self)
    }
}
