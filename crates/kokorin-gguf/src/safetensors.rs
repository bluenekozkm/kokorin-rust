//! Minimal safetensors reader: parses BF16/F16/F32 tensors and fails loud
//! on any other dtype or a malformed header. Consumers keep
//! their own policy — the VAE loader (kokorin-vae `weights.rs`) still
//! rejects every non-BF16 entry per the VAE bf16-only weights rule.
//!
//! Header layout follows the upstream reference reader: an
//! 8-byte LE header length, a JSON header, then the data region. Keys are
//! enumerated in sorted order (serde_json's default map).

use crate::error::Error;
use memmap2::Mmap;
use serde_json::Value;
use std::fs::File;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeTensorsDtype {
    Bf16,
    F16,
    F32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SafeTensorsEntry {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: SafeTensorsDtype,
    /// Byte range within the data region (after the header).
    pub byte_start: u64,
    pub byte_end: u64,
}

impl SafeTensorsEntry {
    pub fn n_elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// Parsed safetensors header (BF16/F16/F32 tensors).
#[derive(Clone, Debug)]
pub struct SafeTensorsMeta {
    entries: Vec<SafeTensorsEntry>,
    header_len: u64,
}

impl SafeTensorsMeta {
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 8 {
            return Err(Error::StTooShort);
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let header_end = 8u64
            .checked_add(header_len)
            .ok_or(Error::StHeaderTooLarge {
                header_len,
                file_len: bytes.len() as u64,
            })?;
        if header_end > bytes.len() as u64 {
            return Err(Error::StHeaderTooLarge {
                header_len,
                file_len: bytes.len() as u64,
            });
        }
        let header: Value =
            serde_json::from_slice(&bytes[8..header_end as usize]).map_err(|err| {
                Error::StBadHeader {
                    message: err.to_string(),
                }
            })?;
        let Some(object) = header.as_object() else {
            return Err(Error::StBadHeader {
                message: "header is not a JSON object".to_owned(),
            });
        };

        let data_len = bytes.len() as u64 - header_end;
        let mut entries = Vec::with_capacity(object.len());
        for (name, info) in object {
            if name == "__metadata__" {
                continue;
            }
            let dtype = string_field(info, name, "dtype")?;
            let dtype = match dtype {
                "BF16" => SafeTensorsDtype::Bf16,
                "F16" => SafeTensorsDtype::F16,
                "F32" => SafeTensorsDtype::F32,
                other => {
                    return Err(Error::StUnsupportedDtype {
                        key: name.clone(),
                        found: other.to_owned(),
                    });
                }
            };
            let shape = shape_field(info, name)?;
            let (byte_start, byte_end) = offsets_field(info, name)?;
            if byte_end < byte_start || byte_end > data_len {
                return Err(Error::StOffsetsOutOfBounds {
                    key: name.clone(),
                    start: byte_start,
                    end: byte_end,
                    data_len,
                });
            }
            entries.push(SafeTensorsEntry {
                name: name.clone(),
                shape,
                dtype,
                byte_start,
                byte_end,
            });
        }

        let mut sorted = entries.clone();
        sorted.sort_by_key(|entry| (entry.byte_start, entry.byte_end));
        for pair in sorted.windows(2) {
            if pair[0].byte_end > pair[1].byte_start {
                return Err(Error::StOverlap {
                    a: pair[0].name.clone(),
                    b: pair[1].name.clone(),
                });
            }
        }

        Ok(Self {
            entries,
            header_len,
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|entry| entry.name.as_str())
    }

    pub fn find(&self, name: &str) -> Option<&SafeTensorsEntry> {
        self.entries
            .iter()
            .find(|entry| entry.name.as_str() == name)
    }

    /// Absolute byte range of `name` inside the whole file image.
    fn absolute_range(&self, entry: &SafeTensorsEntry) -> (u64, u64) {
        let base = 8 + self.header_len;
        (base + entry.byte_start, base + entry.byte_end)
    }

    pub fn tensor<'a>(
        &'a self,
        bytes: &'a [u8],
        name: &str,
    ) -> Result<SafeTensorsTensor<'a>, Error> {
        let entry = self
            .find(name)
            .ok_or_else(|| Error::StTensorNotFound(name.to_owned()))?;
        let (start, end) = self.absolute_range(entry);
        debug_assert!(end <= bytes.len() as u64);
        Ok(SafeTensorsTensor {
            entry,
            data: &bytes[start as usize..end as usize],
        })
    }
}

/// A borrowed bf16 tensor slice.
#[derive(Clone, Copy, Debug)]
pub struct SafeTensorsTensor<'a> {
    entry: &'a SafeTensorsEntry,
    data: &'a [u8],
}

impl<'a> SafeTensorsTensor<'a> {
    pub fn name(&self) -> &str {
        &self.entry.name
    }

    pub fn shape(&self) -> &[u64] {
        &self.entry.shape
    }

    pub fn dtype(&self) -> SafeTensorsDtype {
        self.entry.dtype
    }

    pub fn n_elements(&self) -> u64 {
        self.entry.n_elements()
    }

    /// Raw payload bytes.
    pub fn raw_bytes(&self) -> &[u8] {
        self.data
    }

    /// Dequantizes tensor to f32 values.
    pub fn dequant_f32(&self) -> Vec<f32> {
        match self.entry.dtype {
            SafeTensorsDtype::Bf16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    f32::from_bits(u32::from(bits) << 16)
                })
                .collect(),
            SafeTensorsDtype::F16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    half::f16::from_bits(bits).to_f32()
                })
                .collect(),
            SafeTensorsDtype::F32 => self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
        }
    }

    /// Dequantizes tensor to bf16 values.
    pub fn dequant_bf16(&self) -> Vec<half::bf16> {
        match self.entry.dtype {
            SafeTensorsDtype::Bf16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| half::bf16::from_le_bytes([pair[0], pair[1]]))
                .collect(),
            SafeTensorsDtype::F16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let f = half::f16::from_le_bytes([pair[0], pair[1]]).to_f32();
                    half::bf16::from_f32(f)
                })
                .collect(),
            SafeTensorsDtype::F32 => self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| half::bf16::from_f32(f32::from_le_bytes(*chunk)))
                .collect(),
        }
    }
}

/// An open safetensors file: owns the mapping, exposes the parsed header.
#[derive(Debug)]
pub struct SafeTensorsFile {
    mmap: Mmap,
    meta: SafeTensorsMeta,
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let meta = SafeTensorsMeta::parse(&mmap)?;
        Ok(Self { mmap, meta })
    }

    pub fn meta(&self) -> &SafeTensorsMeta {
        &self.meta
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.meta.names()
    }

    pub fn tensor_count(&self) -> usize {
        self.meta.tensor_count()
    }

    pub fn tensor(&self, name: &str) -> Result<SafeTensorsTensor<'_>, Error> {
        self.meta.tensor(&self.mmap, name)
    }
}

fn string_field<'v>(info: &'v Value, key: &str, field: &'static str) -> Result<&'v str, Error> {
    let value = info.get(field).ok_or_else(|| Error::StMissingField {
        key: key.to_owned(),
        field,
    })?;
    value.as_str().ok_or_else(|| Error::StBadHeader {
        message: format!("field {field:?} of {key:?} is not a string"),
    })
}

fn shape_field(info: &Value, key: &str) -> Result<Vec<u64>, Error> {
    let value = info.get("shape").ok_or_else(|| Error::StMissingField {
        key: key.to_owned(),
        field: "shape",
    })?;
    let array = value.as_array().ok_or_else(|| Error::StBadHeader {
        message: format!("field \"shape\" of {key:?} is not an array"),
    })?;
    array
        .iter()
        .map(|dim| {
            dim.as_u64().ok_or_else(|| Error::StBadHeader {
                message: format!("shape of {key:?} contains a non-integer dimension"),
            })
        })
        .collect()
}

fn offsets_field(info: &Value, key: &str) -> Result<(u64, u64), Error> {
    let value = info
        .get("data_offsets")
        .ok_or_else(|| Error::StMissingField {
            key: key.to_owned(),
            field: "data_offsets",
        })?;
    let array = value.as_array().ok_or_else(|| Error::StBadHeader {
        message: format!("field \"data_offsets\" of {key:?} is not an array"),
    })?;
    if array.len() != 2 {
        return Err(Error::StBadHeader {
            message: format!("data_offsets of {key:?} is not a [start, end] pair"),
        });
    }
    let start = array[0].as_u64().ok_or_else(|| Error::StBadHeader {
        message: format!("data_offsets of {key:?} has a non-integer start"),
    })?;
    let end = array[1].as_u64().ok_or_else(|| Error::StBadHeader {
        message: format!("data_offsets of {key:?} has a non-integer end"),
    })?;
    Ok((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn build_st(header: serde_json::Value, data: &[u8]) -> Vec<u8> {
        let header_bytes = serde_json::to_string(&header).unwrap().into_bytes();
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(data);
        out
    }

    fn bf16_payload(n: usize) -> Vec<u8> {
        // bf16 bit patterns 0x3F80 (1.0), 0x4000 (2.0), 0xC000 (-2.0), ...
        let bits = [
            0x3F80u16, 0x4000, 0xC000, 0x4200, 0x0000, 0x3F80, 0x4100, 0x4480,
        ];
        (0..n)
            .flat_map(|i| bits[i % bits.len()].to_le_bytes())
            .collect()
    }

    #[test]
    fn parses_bf16_file_and_skips_metadata_key() {
        let payload = bf16_payload(12);
        let bytes = build_st(
            json!({
                "__metadata__": {"format": "pt"},
                "decoder.conv_in.weight": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]},
                "decoder.conv_out.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [16, 24]}
            }),
            &payload,
        );
        let meta = SafeTensorsMeta::parse(&bytes).unwrap();
        assert_eq!(meta.tensor_count(), 2);
        let first = meta.tensor(&bytes, "decoder.conv_in.weight").unwrap();
        assert_eq!(first.shape(), &[4, 2]);
        assert_eq!(first.n_elements(), 8);
        assert_eq!(first.raw_bytes().len(), 16);
        assert_eq!(first.dequant_f32()[0], 1.0);
        assert_eq!(first.dequant_f32()[2], -2.0);
        let second = meta.tensor(&bytes, "decoder.conv_out.weight").unwrap();
        assert_eq!(second.dequant_f32().len(), 4);
        assert!(matches!(
            meta.tensor(&bytes, "absent"),
            Err(Error::StTensorNotFound(_))
        ));
    }

    #[test]
    fn unsupported_dtype_fails_loud() {
        let bytes = build_st(
            json!({"w": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}),
            &[0],
        );
        assert!(matches!(
            SafeTensorsMeta::parse(&bytes),
            Err(Error::StUnsupportedDtype { .. })
        ));
    }

    #[test]
    fn parses_f16_and_f32_entries_and_dequantizes() {
        // f16 bit patterns: 1.0, -2.0; f32 LE payload: 0.25, -0.5.
        let mut payload = Vec::new();
        payload.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        payload.extend_from_slice(&half::f16::from_f32(-2.0).to_le_bytes());
        payload.extend_from_slice(&0.25f32.to_le_bytes());
        payload.extend_from_slice(&(-0.5f32).to_le_bytes());
        let bytes = build_st(
            json!({
                "a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
            }),
            &payload,
        );
        let meta = SafeTensorsMeta::parse(&bytes).unwrap();
        let a = meta.tensor(&bytes, "a").unwrap();
        assert_eq!(a.dtype(), SafeTensorsDtype::F16);
        assert_eq!(a.dequant_f32(), vec![1.0, -2.0]);
        assert_eq!(
            a.dequant_bf16(),
            vec![half::bf16::from_f32(1.0), half::bf16::from_f32(-2.0)]
        );
        let b = meta.tensor(&bytes, "b").unwrap();
        assert_eq!(b.dtype(), SafeTensorsDtype::F32);
        assert_eq!(b.dequant_f32(), vec![0.25, -0.5]);
        assert_eq!(
            b.dequant_bf16(),
            vec![half::bf16::from_f32(0.25), half::bf16::from_f32(-0.5)]
        );
    }

    #[test]
    fn offsets_beyond_data_fail_loud() {
        let bytes = build_st(
            json!({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 9999]}}),
            &[0; 4],
        );
        assert!(matches!(
            SafeTensorsMeta::parse(&bytes),
            Err(Error::StOffsetsOutOfBounds { .. })
        ));
    }

    #[test]
    fn overlapping_entries_fail_loud() {
        let bytes = build_st(
            json!({
                "a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                "b": {"dtype": "BF16", "shape": [2], "data_offsets": [2, 6]}
            }),
            &[0; 6],
        );
        assert!(matches!(
            SafeTensorsMeta::parse(&bytes),
            Err(Error::StOverlap { .. })
        ));
    }

    #[test]
    fn truncated_and_bad_headers_fail_loud() {
        assert!(matches!(
            SafeTensorsMeta::parse(&[0, 0, 0]),
            Err(Error::StTooShort)
        ));
        let mut bytes = build_st(
            json!({"w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}),
            &[0; 2],
        );
        bytes[0..8].copy_from_slice(&1_000_000u64.to_le_bytes());
        assert!(matches!(
            SafeTensorsMeta::parse(&bytes),
            Err(Error::StHeaderTooLarge { .. })
        ));
        let bad = {
            let mut v = (4u64).to_le_bytes().to_vec();
            v.extend_from_slice(b"{not");
            v
        };
        assert!(matches!(
            SafeTensorsMeta::parse(&bad),
            Err(Error::StBadHeader { .. })
        ));
    }

    #[test]
    fn parses_238_synthetic_keys() {
        // The real VAE file has 238 tensors; a synthetic file of the same
        // arity must parse completely.
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_owned(), json!({"format": "pt"}));
        let mut payload = Vec::new();
        for i in 0..238 {
            let start = payload.len();
            payload.extend_from_slice(&bf16_payload(2));
            header.insert(
                format!("tensor_{i:03}"),
                json!({"dtype": "BF16", "shape": [2], "data_offsets": [start, payload.len()]}),
            );
        }
        let bytes = build_st(Value::Object(header), &payload);
        let meta = SafeTensorsMeta::parse(&bytes).unwrap();
        assert_eq!(meta.tensor_count(), 238);
        assert_eq!(meta.find("tensor_137").unwrap().n_elements(), 2);
        assert!(meta.tensor(&bytes, "tensor_237").is_ok());
    }
}
