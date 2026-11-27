use crate::cursor::Cursor;
use crate::dtype::GgmlDType;
use crate::error::Error;
use crate::metadata::{self, GgufValue};
use memmap2::Mmap;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

/// One GGUF tensor info, exactly as stored in the file.
///
/// `dims_gguf` is innermost-first (GGUF convention): a torch-shaped
/// `[out, in]` linear weight is stored as `[in, out]`. Use
/// [`TensorInfo::shape_row_major`] for the reversed, row-major shape.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims_gguf: Vec<u64>,
    pub dtype: GgmlDType,
    /// Raw dtype id as stored (differs from `dtype.id()` only for
    /// [`GgmlDType::Unknown`]).
    pub dtype_id: u32,
    /// Byte offset of the tensor data, relative to the start of the
    /// aligned data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims_gguf.iter().product()
    }

    /// Row-major shape (torch convention): the stored GGUF dims reversed.
    pub fn shape_row_major(&self) -> Vec<u64> {
        self.dims_gguf.iter().rev().copied().collect()
    }

    /// Packed byte length; errors loud for unknown dtypes, whose geometry
    /// kokorin cannot verify.
    pub fn byte_len(&self) -> Result<u64, Error> {
        self.dtype
            .byte_len(self.n_elements())
            .ok_or(Error::UnknownDtype(self.dtype_id))
    }

    /// Elements per row = innermost (first stored) dim; a 1-D tensor is a
    /// single row.
    pub fn row_len_elements(&self) -> u64 {
        self.dims_gguf.first().copied().unwrap_or(1)
    }

    /// Number of rows = product of all dims except the innermost one.
    pub fn n_rows(&self) -> u64 {
        self.dims_gguf.iter().skip(1).product()
    }
}

/// Parsed GGUF v3 header: metadata KVs, tensor infos, alignment, and the
/// absolute byte offset where the data section starts.
///
/// Cheap to re-parse over an existing mapping; tensors are borrowed from
/// the same bytes via [`GgufMeta::tensor`], so [`kokorin-mem`]'s store can
/// own the mapping while this type stays on the stack.
#[derive(Clone, Debug)]
pub struct GgufMeta {
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<TensorInfo>,
    alignment: u64,
    data_start: u64,
}

impl GgufMeta {
    /// Parse the header of a full GGUF file image.
    ///
    /// Mirrors `qwen21_dit_fp8.read_gguf_bf16_tensors`: magic + version 3,
    /// `n_tensors`/`n_kv`, KVs, alignment from `general.alignment`
    /// (floored at 32), tensor infos, then the data start rounded up to
    /// the alignment. Kokorin additionally rejects duplicate names and
    /// tensor ranges that exceed the file.
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut cursor = Cursor::new(bytes);
        if cursor.read_bytes(4)? != b"GGUF" {
            return Err(Error::BadMagic);
        }
        let version = cursor.read_u32()?;
        if version != 3 {
            return Err(Error::UnsupportedVersion(version));
        }
        let n_tensors = cursor.read_u64()?;
        let n_kv = cursor.read_u64()?;
        if n_tensors > bytes.len() as u64 || n_kv > bytes.len() as u64 {
            return Err(Error::ImplausibleCounts {
                n_tensors,
                n_kv,
                file_len: bytes.len(),
            });
        }

        let mut kv = Vec::with_capacity(n_kv.min(1024) as usize);
        for _ in 0..n_kv {
            let key = cursor.read_string()?;
            let value_type = cursor.read_u32()?;
            let value = metadata::parse_value(&mut cursor, value_type)?;
            kv.push((key, value));
        }

        let alignment = kv
            .iter()
            .find(|(key, _)| key == "general.alignment")
            .and_then(|(_, value)| value.as_u64())
            .map_or(32, |value| value.max(32));

        let mut tensors = Vec::with_capacity(n_tensors.min(4096) as usize);
        let mut seen = HashSet::new();
        for _ in 0..n_tensors {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()?;
            if n_dims > 64 {
                return Err(Error::ImplausibleDims {
                    tensor: name,
                    n_dims,
                });
            }
            let mut dims_gguf = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims_gguf.push(cursor.read_u64()?);
            }
            let dtype_id = cursor.read_u32()?;
            let dtype = GgmlDType::from_u32(dtype_id);
            let offset = cursor.read_u64()?;
            if !seen.insert(name.clone()) {
                return Err(Error::DuplicateTensor(name));
            }
            tensors.push(TensorInfo {
                name,
                dims_gguf,
                dtype,
                dtype_id,
                offset,
            });
        }

        let data_start = cursor.pos().div_ceil(alignment as usize) as u64 * alignment;
        let data_available = (bytes.len() as u64).saturating_sub(data_start);
        for tensor in &tensors {
            if let Some(byte_len) = tensor.dtype.byte_len(tensor.n_elements()) {
                let end = tensor.offset.saturating_add(byte_len);
                if end > data_available {
                    return Err(Error::TensorOutOfRange {
                        tensor: tensor.name.clone(),
                        dtype: tensor.dtype,
                        offset: tensor.offset,
                        needed: byte_len,
                        available: data_available,
                    });
                }
            }
        }

        Ok(Self {
            kv,
            tensors,
            alignment,
            data_start,
        })
    }

    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.kv
            .iter()
            .find(|(candidate, _)| candidate == key)
            .map(|(_, value)| value)
    }

    pub fn kv_entries(&self) -> impl Iterator<Item = (&str, &GgufValue)> {
        self.kv.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn kv_count(&self) -> usize {
        self.kv.len()
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|tensor| tensor.name.as_str())
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors
            .iter()
            .find(|tensor| tensor.name.as_str() == name)
    }

    /// Borrow the raw tensor data of `name` out of the file image.
    pub fn tensor<'a>(&'a self, bytes: &'a [u8], name: &str) -> Result<GgufTensor<'a>, Error> {
        let info = self
            .find(name)
            .ok_or_else(|| Error::TensorNotFound(name.to_owned()))?;
        let byte_len = info.byte_len()?;
        let start = self.data_start.saturating_add(info.offset);
        let end = start.saturating_add(byte_len);
        if end > bytes.len() as u64 {
            return Err(Error::TensorOutOfRange {
                tensor: info.name.clone(),
                dtype: info.dtype,
                offset: info.offset,
                needed: byte_len,
                available: (bytes.len() as u64).saturating_sub(self.data_start),
            });
        }
        Ok(GgufTensor {
            info,
            data: &bytes[start as usize..end as usize],
        })
    }
}

/// A borrowed GGUF tensor: raw packed bytes plus its [`TensorInfo`].
///
/// Dequantization methods live in `crate::dequant` and dispatch on the
/// dtype read from metadata.
#[derive(Clone, Copy, Debug)]
pub struct GgufTensor<'a> {
    pub info: &'a TensorInfo,
    pub data: &'a [u8],
}

impl GgufTensor<'_> {
    pub fn name(&self) -> &str {
        &self.info.name
    }

    pub fn dtype(&self) -> GgmlDType {
        self.info.dtype
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.data
    }

    pub fn n_elements(&self) -> u64 {
        self.info.n_elements()
    }

    pub fn shape_row_major(&self) -> Vec<u64> {
        self.info.shape_row_major()
    }

    pub fn byte_len(&self) -> u64 {
        self.data.len() as u64
    }
}

/// An open GGUF file: owns the file handle and its mapping, exposes the
/// parsed header.
///
/// The raw `File` stays open alongside the mapping so large tensors can be
/// streamed straight from disk into pinned staging buffers
/// (`kokorin_backend::upload_file_range`) instead of faulting the mapping
/// page-by-page through a pageable memcpy.
///
/// For process-lifetime mappings owned by a store, use [`GgufMeta::parse`]
/// over the mapped slice instead and keep this type for one-shot loads.
#[derive(Debug)]
pub struct GgufFile {
    file: File,
    mmap: Mmap,
    meta: GgufMeta,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let meta = GgufMeta::parse(&mmap)?;
        Ok(Self { file, mmap, meta })
    }

    pub fn meta(&self) -> &GgufMeta {
        &self.meta
    }

    /// The open file handle, for offset-based streaming reads.
    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn tensor(&self, name: &str) -> Result<GgufTensor<'_>, Error> {
        self.meta.tensor(&self.mmap, name)
    }

    /// Raw payload of a BF16 tensor: the tensor info plus its mapped bytes as
    /// little-endian bf16 bit patterns (two bytes per element, row-major).
    ///
    /// Feeds the GPU vision-tower load, which uploads the raw bf16 weights
    /// without dequantizing (BF16-only tower weights; anything else fails
    /// loud with [`Error::WrongDtype`]).
    pub fn tensor_bf16_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), Error> {
        let GgufTensor { info, data } = self.tensor(name)?;
        if info.dtype != GgmlDType::BF16 {
            return Err(Error::WrongDtype {
                tensor: info.name.clone(),
                found: info.dtype,
            });
        }
        Ok((info, data))
    }

    /// Absolute span of `name`'s packed payload inside the file: the tensor
    /// info plus `(offset_in_file, byte_len)`. Feeds a streaming upload that
    /// never touches the mapping.
    pub fn tensor_file_span(&self, name: &str) -> Result<(&TensorInfo, u64, u64), Error> {
        let info = self
            .meta
            .find(name)
            .ok_or_else(|| Error::TensorNotFound(name.to_owned()))?;
        let byte_len = info.byte_len()?;
        let offset_in_file = self.meta.data_start.saturating_add(info.offset);
        Ok((info, offset_in_file, byte_len))
    }

    /// Hand the mapping to a long-lived owner (e.g. an `Arc<Mmap>` store).
    /// The parsed header is dropped; re-parse over the mapping if needed.
    pub fn into_mmap(self) -> Mmap {
        self.mmap
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{f16_bits, GgufBuilder};

    fn sample_file() -> Vec<u8> {
        // dims are GGUF (innermost-first): stored [4, 3] → row-major [3, 4]
        let bf16: Vec<u8> = [
            0x3F80u16, 0x4000, 0xC000, 0x4200, 0x0000, 0x3F80, 0x4100, 0x4480, 0x4800, 0x4A00,
            0x4C00, 0x4E00,
        ]
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
        GgufBuilder::new()
            .kv_str("general.architecture", "qwen21")
            .kv_u32("general.alignment", 32)
            .tensor("w", &[4, 3], 30, bf16)
            .build()
    }

    #[test]
    fn parses_header_and_reverses_dims() {
        let bytes = sample_file();
        let meta = GgufMeta::parse(&bytes).unwrap();
        assert_eq!(meta.kv_count(), 2);
        assert_eq!(
            meta.metadata("general.architecture").unwrap().as_str(),
            Some("qwen21")
        );
        assert_eq!(
            meta.metadata("general.alignment").unwrap().as_u64(),
            Some(32)
        );
        assert_eq!(meta.tensor_count(), 1);
        assert_eq!(meta.alignment(), 32);
        assert_eq!(meta.data_start() % 32, 0);

        let info = meta.find("w").unwrap();
        assert_eq!(info.dims_gguf, vec![4, 3]);
        assert_eq!(info.shape_row_major(), vec![3, 4]);
        assert_eq!(info.n_elements(), 12);
        assert_eq!(info.row_len_elements(), 4);
        assert_eq!(info.n_rows(), 3);
        assert_eq!(info.dtype, GgmlDType::BF16);
        assert_eq!(info.byte_len().unwrap(), 24);

        let tensor = meta.tensor(&bytes, "w").unwrap();
        assert_eq!(tensor.raw_bytes().len(), 24);
        assert_eq!(tensor.dequant_f32().unwrap()[0], 1.0);
        assert_eq!(tensor.dequant_f32().unwrap()[2], -2.0);
    }

    #[test]
    fn missing_tensor_fails_loud() {
        let bytes = sample_file();
        let meta = GgufMeta::parse(&bytes).unwrap();
        assert!(matches!(
            meta.tensor(&bytes, "nope"),
            Err(Error::TensorNotFound(_))
        ));
    }

    #[test]
    fn bad_magic_and_version_fail_loud() {
        assert!(matches!(GgufMeta::parse(b"NOPE"), Err(Error::BadMagic)));
        let mut bytes = sample_file();
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            GgufMeta::parse(&bytes),
            Err(Error::UnsupportedVersion(2))
        ));
    }

    #[test]
    fn truncated_header_fails_loud() {
        let bytes = sample_file();
        assert!(matches!(
            GgufMeta::parse(&bytes[..10]),
            Err(Error::TruncatedHeader)
        ));
    }

    #[test]
    fn offset_beyond_file_fails_loud() {
        let bytes = sample_file();
        let mut corrupt = bytes.clone();
        // The single tensor's offset u64 sits right before the alignment
        // padding: magic(4) + version(4) + counts(16) + both KVs(79) +
        // name(9) + n_dims(4) + dims(16) + dtype(4) = 136.
        let offset_pos = 136;
        corrupt[offset_pos..offset_pos + 8].copy_from_slice(&1_000_000u64.to_le_bytes());
        assert!(matches!(
            GgufMeta::parse(&corrupt),
            Err(Error::TensorOutOfRange { .. })
        ));
    }

    #[test]
    fn alignment_kv_rounds_data_start_up() {
        let bf16: Vec<u8> = (0..8u16).flat_map(|b| b.to_le_bytes()).collect();
        let bytes = GgufBuilder::new()
            .kv_u32("general.alignment", 64)
            .tensor("t", &[8], 30, bf16)
            .build();
        let meta = GgufMeta::parse(&bytes).unwrap();
        assert_eq!(meta.alignment(), 64);
        assert_eq!(meta.data_start() % 64, 0);
        // Pad bytes between infos and data must not corrupt the tensor.
        assert_eq!(meta.tensor(&bytes, "t").unwrap().raw_bytes().len(), 16);
    }

    #[test]
    fn open_via_mmap_reads_the_same_bytes() {
        let bytes = sample_file();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let file = GgufFile::open(&path).unwrap();
        assert_eq!(file.meta().tensor_count(), 1);
        assert_eq!(file.tensor("w").unwrap().dequant_f32().unwrap()[0], 1.0);
        assert_eq!(f16_bits(1.0), [0x00, 0x3C]);
    }

    #[test]
    fn tensor_file_span_matches_mapped_bytes() {
        let bytes = sample_file();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let file = GgufFile::open(&path).unwrap();

        let (info, offset, len) = file.tensor_file_span("w").unwrap();
        assert_eq!(info.name, "w");
        assert_eq!(len, 24);
        use std::os::unix::fs::FileExt;
        let mut via_pread = vec![0u8; len as usize];
        file.file().read_exact_at(&mut via_pread, offset).unwrap();
        assert_eq!(via_pread, file.tensor("w").unwrap().raw_bytes());
        assert!(file.tensor_file_span("nope").is_err());
    }
}
