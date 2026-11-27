use crate::error::DitError;
use kokorin_gguf::{GgmlDType, GgufTensor, SafeTensorsFile};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Target linear modules within a transformer block that LoRA can adapt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoraTarget {
    AttnQ,
    AttnK,
    AttnV,
    AttnOut,
    MlpGate,
    MlpProj,
    MlpDown,
}

impl LoraTarget {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AttnQ => "attn.to_q",
            Self::AttnK => "attn.to_k",
            Self::AttnV => "attn.to_v",
            Self::AttnOut => "attn.to_out.0",
            Self::MlpGate => "img_mlp.gate_layer",
            Self::MlpProj => "img_mlp.proj",
            Self::MlpDown => "img_mlp.out",
        }
    }
}

/// A low-rank adaptation (LoRA) layer: `y = base + B(A(x)) * (alpha / rank)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraLayer {
    /// Matrix A with shape `[rank, in_features]`.
    pub lora_a: Vec<f32>,
    /// Matrix B with shape `[out_features, rank]`.
    pub lora_b: Vec<f32>,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
}

impl LoraLayer {
    pub fn new(
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self, DitError> {
        if rank == 0 {
            return Err(DitError::LoraRankMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if lora_a.len() != rank * in_features {
            return Err(DitError::InvalidShape(format!(
                "lora_a length {} != rank ({rank}) * in_features ({in_features})",
                lora_a.len()
            )));
        }
        if lora_b.len() != out_features * rank {
            return Err(DitError::InvalidShape(format!(
                "lora_b length {} != out_features ({out_features}) * rank ({rank})",
                lora_b.len()
            )));
        }

        Ok(Self {
            lora_a,
            lora_b,
            in_features,
            out_features,
            rank,
            alpha,
        })
    }

    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }
}

/// Applies LoRA adapter in-place: `base_output += B(A(x)) * (alpha / rank)`.
///
/// Supports contiguous inputs of shape `[M, in_features]` and base_output of shape `[M, out_features]`.
pub fn apply_lora(base_output: &mut [f32], x: &[f32], lora: &LoraLayer) {
    if lora.in_features == 0 || lora.out_features == 0 || lora.rank == 0 {
        return;
    }
    if !x.len().is_multiple_of(lora.in_features) {
        return;
    }

    let m = x.len() / lora.in_features;
    if base_output.len() < m * lora.out_features {
        return;
    }

    let scale = lora.scale();
    let mut mid = vec![0.0f32; lora.rank];

    for seq in 0..m {
        let x_offset = seq * lora.in_features;
        let out_offset = seq * lora.out_features;
        let x_slice = &x[x_offset..x_offset + lora.in_features];

        // 1. mid = x @ A^T (shape [rank])
        for (r, mid_val) in mid.iter_mut().enumerate() {
            let a_offset = r * lora.in_features;
            let mut sum = 0.0f32;
            for (j, &xj) in x_slice.iter().enumerate() {
                sum += xj * lora.lora_a[a_offset + j];
            }
            *mid_val = sum;
        }

        // 2. base_output += (mid @ B^T) * scale (shape [out_features])
        for i in 0..lora.out_features {
            let b_offset = i * lora.rank;
            let mut sum = 0.0f32;
            for (r, &mr) in mid.iter().enumerate() {
                sum += mr * lora.lora_b[b_offset + r];
            }
            base_output[out_offset + i] += sum * scale;
        }
    }
}

/// Adapters applied to a single transformer block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockLora {
    pub attn_q: Vec<LoraLayer>,
    pub attn_k: Vec<LoraLayer>,
    pub attn_v: Vec<LoraLayer>,
    pub attn_out: Vec<LoraLayer>,
    pub mlp_gate: Vec<LoraLayer>,
    pub mlp_proj: Vec<LoraLayer>,
    pub mlp_down: Vec<LoraLayer>,
}

impl BlockLora {
    pub fn is_empty(&self) -> bool {
        self.attn_q.is_empty()
            && self.attn_k.is_empty()
            && self.attn_v.is_empty()
            && self.attn_out.is_empty()
            && self.mlp_gate.is_empty()
            && self.mlp_proj.is_empty()
            && self.mlp_down.is_empty()
    }

    pub fn get_target(&self, target: LoraTarget) -> &[LoraLayer] {
        match target {
            LoraTarget::AttnQ => &self.attn_q,
            LoraTarget::AttnK => &self.attn_k,
            LoraTarget::AttnV => &self.attn_v,
            LoraTarget::AttnOut => &self.attn_out,
            LoraTarget::MlpGate => &self.mlp_gate,
            LoraTarget::MlpProj => &self.mlp_proj,
            LoraTarget::MlpDown => &self.mlp_down,
        }
    }

    pub fn add_target(&mut self, target: LoraTarget, layer: LoraLayer) {
        match target {
            LoraTarget::AttnQ => self.attn_q.push(layer),
            LoraTarget::AttnK => self.attn_k.push(layer),
            LoraTarget::AttnV => self.attn_v.push(layer),
            LoraTarget::AttnOut => self.attn_out.push(layer),
            LoraTarget::MlpGate => self.mlp_gate.push(layer),
            LoraTarget::MlpProj => self.mlp_proj.push(layer),
            LoraTarget::MlpDown => self.mlp_down.push(layer),
        }
    }

    pub fn extend(&mut self, other: BlockLora) {
        self.attn_q.extend(other.attn_q);
        self.attn_k.extend(other.attn_k);
        self.attn_v.extend(other.attn_v);
        self.attn_out.extend(other.attn_out);
        self.mlp_gate.extend(other.mlp_gate);
        self.mlp_proj.extend(other.mlp_proj);
        self.mlp_down.extend(other.mlp_down);
    }

    /// Merges this block's LoRA into a single CPU `DitBlockTensors`.
    ///
    /// Fails loud when a layer's `in_features`/`out_features` do not match
    /// the target block tensor's dimensions.
    pub fn merge_into_block(
        &self,
        block_idx: usize,
        block_tensors: &mut crate::streaming::DitBlockTensors,
        hidden_dim: usize,
    ) -> Result<(), DitError> {
        if self.is_empty() {
            return Ok(());
        }
        for &target in &[
            LoraTarget::AttnQ,
            LoraTarget::AttnK,
            LoraTarget::AttnV,
            LoraTarget::AttnOut,
            LoraTarget::MlpGate,
            LoraTarget::MlpProj,
            LoraTarget::MlpDown,
        ] {
            let layers = self.get_target(target);
            if layers.is_empty() {
                continue;
            }

            let (weight_slice, in_dim, out_dim) = match target {
                LoraTarget::AttnQ => (&mut block_tensors.attn_q, hidden_dim, hidden_dim),
                LoraTarget::AttnK => (&mut block_tensors.attn_k, hidden_dim, hidden_dim),
                LoraTarget::AttnV => (&mut block_tensors.attn_v, hidden_dim, hidden_dim),
                LoraTarget::AttnOut => (&mut block_tensors.attn_out, hidden_dim, hidden_dim),
                LoraTarget::MlpGate => {
                    let inter = block_tensors.mlp_gate.len() / hidden_dim;
                    (&mut block_tensors.mlp_gate, hidden_dim, inter)
                }
                LoraTarget::MlpProj => {
                    let inter = block_tensors.mlp_proj.len() / hidden_dim;
                    (&mut block_tensors.mlp_proj, hidden_dim, inter)
                }
                LoraTarget::MlpDown => {
                    let inter = block_tensors.mlp_out.len() / hidden_dim;
                    (&mut block_tensors.mlp_out, inter, hidden_dim)
                }
            };

            for layer in layers {
                if layer.in_features != in_dim || layer.out_features != out_dim {
                    return Err(DitError::LoraError(format!(
                        "LoRA dimension mismatch for block {block_idx} ({}): layer is \
                         [in={}, out={}], block tensor expects [in={in_dim}, out={out_dim}]",
                        target.as_str(),
                        layer.in_features,
                        layer.out_features
                    )));
                }
                accumulate_lora_delta(weight_slice, layer, in_dim, out_dim);
            }
        }
        Ok(())
    }
}

/// `w[out, in] += scale · B·A` in f32, row-major — the shared merge kernel of
/// [`BlockLora::merge_into_block`] (CPU tensor path) and [`merge_tensor_raw`]
/// (raw packed path), so both residencies add bit-identical deltas.
pub(crate) fn accumulate_lora_delta(
    w: &mut [f32],
    layer: &LoraLayer,
    in_dim: usize,
    out_dim: usize,
) {
    let scale = layer.scale();
    let r = layer.rank;
    for row in 0..out_dim {
        let b_offset = row * r;
        let w_offset = row * in_dim;
        for col in 0..in_dim {
            let mut delta = 0.0f32;
            for k in 0..r {
                delta += layer.lora_b[b_offset + k] * layer.lora_a[k * in_dim + col];
            }
            w[w_offset + col] += scale * delta;
        }
    }
}

/// The seven merge targets in [`BlockLora`] field order — indexes the
/// [`StreamMergeCache`] per-block slot rows and mirrors the target walk of
/// [`BlockLora::merge_into_block`].
pub const STREAM_MERGE_TARGETS: [LoraTarget; 7] = [
    LoraTarget::AttnQ,
    LoraTarget::AttnK,
    LoraTarget::AttnV,
    LoraTarget::AttnOut,
    LoraTarget::MlpGate,
    LoraTarget::MlpProj,
    LoraTarget::MlpDown,
];

/// Merges `layers` into a GGUF tensor's raw packed bytes, returning new bytes
/// of the SAME dtype and length: dequantize once on host, add every layer's
/// `scale · B·A` in f32 (row-major `[out_features, in_features]`, the
/// orientation [`BlockLora::merge_into_block`] merges), and pack back with the
/// dtype's native convention — Q8_0 goes through the backend oracle
/// `kokorin_backend::requant_q8_f32_cpu` (bit-identical to the GPU requant
/// kernel the resident bake writes back with), F16/F32/BF16 store
/// little-endian exactly as the GGUF dequant readers expect.
///
/// Fails loud on an element-count mismatch, a layer dimension mismatch, an
/// `in_features` that is not a whole Q8_0 block, or an unsupported source
/// dtype.
pub fn merge_tensor_raw(
    tensor: &GgufTensor<'_>,
    layers: &[LoraLayer],
    in_features: usize,
    out_features: usize,
) -> Result<Vec<u8>, DitError> {
    if tensor.n_elements() as usize != in_features * out_features {
        return Err(DitError::InvalidShape(format!(
            "stream-merge tensor '{}' has {} elements, expected {out_features} x {in_features}",
            tensor.name(),
            tensor.n_elements()
        )));
    }
    for layer in layers {
        if layer.in_features != in_features || layer.out_features != out_features {
            return Err(DitError::LoraError(format!(
                "LoRA dimension mismatch for '{}' ({}): layer is [in={}, out={}], tensor expects \
                 [in={in_features}, out={out_features}]",
                tensor.name(),
                tensor.dtype().name(),
                layer.in_features,
                layer.out_features
            )));
        }
    }
    let mut merged = tensor.dequant_f32().map_err(|e| {
        DitError::LoraError(format!(
            "stream-merge dequant of '{}' failed: {e}",
            tensor.name()
        ))
    })?;
    for layer in layers {
        accumulate_lora_delta(&mut merged, layer, in_features, out_features);
    }
    let packed = match tensor.dtype() {
        GgmlDType::Q8_0 => {
            if !in_features.is_multiple_of(kokorin_backend::Q8_0_BLOCK_ELEMS) {
                return Err(DitError::InvalidShape(format!(
                    "Q8_0 stream-merge needs in_features as a multiple of {}, got \
                     {in_features} ('{}')",
                    kokorin_backend::Q8_0_BLOCK_ELEMS,
                    tensor.name()
                )));
            }
            kokorin_backend::requant_q8_f32_cpu(&merged, in_features)
        }
        GgmlDType::F32 => merged.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlDType::F16 => merged
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        GgmlDType::BF16 => merged
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        other => {
            return Err(DitError::InvalidShape(format!(
                "stream-merge does not support source dtype {} ('{}')",
                other.name(),
                tensor.name()
            )))
        }
    };
    if packed.len() != tensor.raw_bytes().len() {
        return Err(DitError::InvalidShape(format!(
            "stream-merge packed {} bytes for '{}' but the source tensor holds {}",
            packed.len(),
            tensor.name(),
            tensor.raw_bytes().len()
        )));
    }
    Ok(packed)
}

/// Per-block, per-target cache of merged raw weight bytes for the
/// storage-streamed GPU path
/// ([`BlockStreamer::load_block_gpu_lora`](crate::streaming::BlockStreamer::load_block_gpu_lora)):
/// the FIRST step that touches an adapted tensor runs
/// [`merge_tensor_raw`] once (CPU dequant + f32 delta + requant to the
/// source dtype) and every later step uploads the memoized packed bytes
/// through the same mapped-raw + GPU dequant/transpose pipeline as an
/// un-adapted block. The per-step cost of an adapted streamed block is
/// therefore the un-adapted cost — the CPU merge never runs inside the
/// denoise loop again.
///
/// Built once per adapter generation in `DitModel::set_lora`, which fails
/// loud on a second attach, so the cache always reflects exactly one
/// adapter. Merge errors are memoized per slot and re-raised on every
/// step — a broken merge fails the job loud instead of silently retrying.
/// Host cost: the merged packed bytes of the adapted targets (≈ their raw
/// weight footprint) held for the model's lifetime; un-adapted targets
/// never occupy a slot.
/// One memoized merge outcome: the merged packed bytes, or the reason the
/// merge failed (re-raised on every read — no silent retry divergence).
type MergeSlot = OnceLock<Result<Arc<Vec<u8>>, String>>;

#[derive(Default)]
pub struct StreamMergeCache {
    blocks: Vec<[MergeSlot; STREAM_MERGE_TARGETS.len()]>,
}

impl StreamMergeCache {
    /// Cache with no slots (no adapter attached).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Cache sized for `num_blocks` blocks, built at attach time.
    pub fn new(num_blocks: usize) -> Self {
        Self {
            blocks: (0..num_blocks)
                .map(|_| std::array::from_fn(|_| OnceLock::new()))
                .collect(),
        }
    }

    /// True when no slot exists (no adapter attached).
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Merged raw bytes of `tensor` with the block's `layers` for target
    /// `target_idx` (a [`STREAM_MERGE_TARGETS`] position) applied, built on
    /// first request and memoized.
    pub fn merged_tensor(
        &self,
        block_idx: usize,
        target_idx: usize,
        tensor: &GgufTensor<'_>,
        layers: &[LoraLayer],
        in_features: usize,
        out_features: usize,
    ) -> Result<Arc<Vec<u8>>, DitError> {
        let slot = self
            .blocks
            .get(block_idx)
            .and_then(|slots| slots.get(target_idx))
            .ok_or_else(|| {
                DitError::LoraError(format!(
                    "stream-merge cache has no slot for block {block_idx} target {target_idx}: \
                     the cache is built at set_lora over config.num_blocks blocks"
                ))
            })?;
        let built = slot.get_or_init(|| {
            merge_tensor_raw(tensor, layers, in_features, out_features)
                .map(Arc::new)
                .map_err(|e| e.to_string())
        });
        match built {
            Ok(bytes) => Ok(bytes.clone()),
            Err(msg) => Err(DitError::LoraError(format!(
                "stream-merge of block {block_idx} {} failed: {msg}",
                STREAM_MERGE_TARGETS[target_idx].as_str()
            ))),
        }
    }
}

/// Full DiT LoRA model holding adapters across all transformer blocks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DitLoraModel {
    pub blocks: Vec<BlockLora>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatrixRole {
    A,
    B,
    Alpha,
}

fn parse_lora_key(raw_name: &str) -> Option<(usize, LoraTarget, MatrixRole)> {
    let mut raw = raw_name;
    for prefix in ["diffusion_model.", "lora_unet_", "model."] {
        if let Some(rest) = raw.strip_prefix(prefix) {
            raw = rest;
        }
    }

    let role = if raw.contains("lora_A")
        || raw.contains("lora_down")
        || raw.contains(".down.")
        || raw.contains("_down.")
    {
        MatrixRole::A
    } else if raw.contains("lora_B")
        || raw.contains("lora_up")
        || raw.contains(".up.")
        || raw.contains("_up.")
    {
        MatrixRole::B
    } else if raw.ends_with(".alpha") || raw.contains("lora_alpha") {
        MatrixRole::Alpha
    } else {
        return None;
    };

    let mut block_idx = None;
    for b_prefix in ["transformer_blocks.", "transformer_blocks_", "blk.", "blk_"] {
        if let Some((_, rest)) = raw.split_once(b_prefix) {
            let idx_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(num) = idx_str.parse::<usize>() {
                block_idx = Some(num);
                break;
            }
        }
    }
    let block_idx = block_idx?;

    let target = if raw.contains("attn.to_q") || raw.contains("attn_to_q") || raw.contains(".to_q")
    {
        LoraTarget::AttnQ
    } else if raw.contains("attn.to_k") || raw.contains("attn_to_k") || raw.contains(".to_k") {
        LoraTarget::AttnK
    } else if raw.contains("attn.to_v") || raw.contains("attn_to_v") || raw.contains(".to_v") {
        LoraTarget::AttnV
    } else if raw.contains("attn.to_out.0")
        || raw.contains("attn_to_out_0")
        || raw.contains("attn.to_out")
        || raw.contains("attn_to_out")
        || raw.contains(".to_out.0")
        || raw.contains(".to_out")
    {
        LoraTarget::AttnOut
    } else if raw.contains("img_mlp.gate_layer")
        || raw.contains("img_mlp_gate")
        || raw.contains("ffn_gate")
    {
        LoraTarget::MlpGate
    } else if raw.contains("img_mlp.proj") || raw.contains("img_mlp_proj") || raw.contains("ffn_up")
    {
        LoraTarget::MlpProj
    } else if raw.contains("img_mlp.out") || raw.contains("img_mlp_out") || raw.contains("ffn_down")
    {
        LoraTarget::MlpDown
    } else {
        return None;
    };

    Some((block_idx, target, role))
}

/// Inserts `name` keyed by `(block_idx, target)` and fails loud when another
/// tensor already maps to the same block/target/role — a silently shadowed
/// adapter would apply the wrong weights.
fn insert_key_unique(
    map: &mut HashMap<(usize, LoraTarget), String>,
    key: (usize, LoraTarget),
    name: &str,
) -> Result<(), DitError> {
    if let Some(prev) = map.insert(key, name.to_string()) {
        return Err(DitError::LoraError(format!(
            "LoRA file has duplicate tensors for block {} ({}): '{prev}' and '{name}' both map to \
             the same target and role",
            key.0,
            key.1.as_str()
        )));
    }
    Ok(())
}

/// Glob-lite pattern match: `*` matches any run of characters; everything
/// else must appear verbatim, in order. Without `*` the match is exact.
/// `transformer_blocks.*.attn.to_q` therefore matches
/// `transformer_blocks.0.attn.to_q` (the naive `replace(".*", "")` trick
/// collapsed the wildcard into its neighbors and matched nothing).
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let mut segments = pattern.split('*');
    let first = segments.next().expect("split always yields one segment");
    let Some(mut cursor) = text.strip_prefix(first) else {
        return false;
    };
    let rest: Vec<&str> = segments.collect();
    let Some((last, mids)) = rest.split_last() else {
        // No `*` in the pattern: `strip_prefix` above already enforced
        // exact equality.
        return true;
    };
    for mid in mids {
        match cursor.find(mid) {
            Some(pos) => cursor = &cursor[pos + mid.len()..],
            None => return false,
        }
    }
    cursor.ends_with(last)
}

impl DitLoraModel {
    pub fn new(num_blocks: usize) -> Self {
        Self {
            blocks: vec![BlockLora::default(); num_blocks],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.iter().all(|b| b.is_empty())
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn block(&self, idx: usize) -> Option<&BlockLora> {
        self.blocks.get(idx)
    }

    /// Merges another `DitLoraModel` into this one by extending each block's layer list.
    pub fn merge(&mut self, other: DitLoraModel) {
        if other.blocks.len() > self.blocks.len() {
            self.blocks.resize(other.blocks.len(), BlockLora::default());
        }
        for (i, other_block) in other.blocks.into_iter().enumerate() {
            self.blocks[i].extend(other_block);
        }
    }

    /// Loads LoRA weights from a `.safetensors` file.
    ///
    /// - `path`: absolute path to the safetensors file.
    /// - `strength`: multiplier applied to `(alpha / rank)`.
    /// - `targets_filter`: optional list of glob-style target patterns
    ///   (`*` matches any run of characters, e.g. `transformer_blocks.*.attn.to_q`);
    ///   `None` loads every parsed target.
    pub fn from_safetensors(
        path: &Path,
        strength: f64,
        targets_filter: Option<&[String]>,
    ) -> Result<Self, DitError> {
        let file = SafeTensorsFile::open(path)?;
        let strength = strength as f32;

        let mut a_keys: HashMap<(usize, LoraTarget), String> = HashMap::new();
        let mut b_keys: HashMap<(usize, LoraTarget), String> = HashMap::new();
        let mut alpha_map: HashMap<(usize, LoraTarget), f32> = HashMap::new();
        let mut max_block = 0usize;

        for name in file.names() {
            if let Some((block_idx, target, role)) = parse_lora_key(name) {
                if block_idx > max_block {
                    max_block = block_idx;
                }
                match role {
                    MatrixRole::A => {
                        insert_key_unique(&mut a_keys, (block_idx, target), name)?;
                    }
                    MatrixRole::B => {
                        insert_key_unique(&mut b_keys, (block_idx, target), name)?;
                    }
                    MatrixRole::Alpha => {
                        let t = file.tensor(name).map_err(|err| {
                            DitError::LoraError(format!(
                                "failed to read LoRA alpha tensor {name}: {err}"
                            ))
                        })?;
                        let vals = t.dequant_f32();
                        if vals.is_empty() {
                            return Err(DitError::LoraError(format!(
                                "LoRA alpha tensor {name} has no elements"
                            )));
                        }
                        if alpha_map.insert((block_idx, target), vals[0]).is_some() {
                            return Err(DitError::LoraError(format!(
                                "LoRA file has duplicate alpha tensors for block {block_idx} ({}): '{name}'",
                                target.as_str()
                            )));
                        }
                    }
                }
            }
        }

        // Fail loud on unpaired tensors: an A without its B (or vice versa)
        // can never be applied. Keys `parse_lora_key` rejects (text-encoder,
        // unknown modules) are legitimately ignored — everything it parsed
        // must pair up.
        let mut orphans: Vec<String> = Vec::new();
        for (&(block_idx, target), a_name) in &a_keys {
            if !b_keys.contains_key(&(block_idx, target)) {
                orphans.push(format!(
                    "{a_name} (block {block_idx}, {}): lora_A without a matching lora_B",
                    target.as_str()
                ));
            }
        }
        for (&(block_idx, target), b_name) in &b_keys {
            if !a_keys.contains_key(&(block_idx, target)) {
                orphans.push(format!(
                    "{b_name} (block {block_idx}, {}): lora_B without a matching lora_A",
                    target.as_str()
                ));
            }
        }
        if !orphans.is_empty() {
            orphans.sort();
            return Err(DitError::LoraError(format!(
                "LoRA file has unpaired A/B tensors: {}",
                orphans.join("; ")
            )));
        }

        let num_blocks = max_block + 1;
        let mut model = Self::new(num_blocks);

        for (&(block_idx, target), a_name) in &a_keys {
            // Apply targets filter if supplied
            if let Some(patterns) = targets_filter {
                let target_name = target.as_str();
                let full_pattern = format!("transformer_blocks.{block_idx}.{target_name}");
                let matched = patterns
                    .iter()
                    .any(|p| wildcard_match(p, &full_pattern) || wildcard_match(p, target_name));
                if !matched {
                    continue;
                }
            }

            let Some(b_name) = b_keys.get(&(block_idx, target)) else {
                return Err(DitError::LoraError(format!(
                    "LoRA A tensor {a_name} (block {block_idx}, {}) has no matching B tensor",
                    target.as_str()
                )));
            };

            let tensor_a = file.tensor(a_name)?;
            let tensor_b = file.tensor(b_name)?;

            let shape_a = tensor_a.shape();
            let shape_b = tensor_b.shape();

            if shape_a.len() < 2 || shape_b.len() < 2 {
                return Err(DitError::LoraError(format!(
                    "LoRA tensor shapes must be at least 2D: {a_name} ({shape_a:?}), {b_name} ({shape_b:?})"
                )));
            }

            // Standard convention:
            // A has shape [rank, in_features]
            // B has shape [out_features, rank]
            let rank = shape_a[0] as usize;
            let in_features = shape_a[1] as usize;
            let out_features = shape_b[0] as usize;
            let rank_b = shape_b[1] as usize;

            if rank != rank_b {
                return Err(DitError::LoraError(format!(
                    "LoRA rank mismatch for {a_name} ({rank}) vs {b_name} ({rank_b})"
                )));
            }

            let alpha = alpha_map
                .get(&(block_idx, target))
                .copied()
                .unwrap_or(rank as f32);

            let lora_a = tensor_a.dequant_f32();
            let lora_b = tensor_b.dequant_f32();

            let layer = LoraLayer::new(
                lora_a,
                lora_b,
                in_features,
                out_features,
                rank,
                alpha * strength,
            )?;

            model.blocks[block_idx].add_target(target, layer);
        }

        Ok(model)
    }

    /// In-place weight baking into CPU block tensors:
    /// `W_base[out, in] += scale * (B @ A)[out, in]`.
    pub fn merge_into_cpu_blocks(
        &self,
        blocks: &mut [crate::streaming::DitBlockTensors],
        hidden_dim: usize,
    ) -> Result<(), DitError> {
        for (i, block_tensors) in blocks.iter_mut().enumerate() {
            if let Some(block_lora) = self.block(i) {
                block_lora.merge_into_block(i, block_tensors, hidden_dim)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lora_linear_forward_numerical_equivalence() {
        let in_features = 4;
        let out_features = 3;
        let rank = 2;
        let alpha = 4.0;
        let scale = alpha / rank as f32; // 2.0

        // A: [2, 4]
        let lora_a = vec![1.0, 0.5, -0.5, 2.0, 0.0, 1.5, 1.0, -1.0];
        // B: [3, 2]
        let lora_b = vec![1.0, -1.0, 0.5, 2.0, -2.0, 0.5];

        let layer = LoraLayer::new(
            lora_a.clone(),
            lora_b.clone(),
            in_features,
            out_features,
            rank,
            alpha,
        )
        .unwrap();

        // Base weight: [3, 4]
        let w_base = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2];

        // x: [2, 4]
        let x = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 1.5, -2.0];

        // 1. Dynamic apply_lora approach
        let mut y1 = crate::block::linear(&x, &w_base, in_features, out_features);
        apply_lora(&mut y1, &x, &layer);

        // 2. Merged weight approach: W_merged = W_base + scale * (B @ A)
        let mut w_merged = w_base.clone();
        for i in 0..out_features {
            for j in 0..in_features {
                let mut sum = 0.0;
                for r in 0..rank {
                    sum += lora_b[i * rank + r] * lora_a[r * in_features + j];
                }
                w_merged[i * in_features + j] += scale * sum;
            }
        }
        let y2 = crate::block::linear(&x, &w_merged, in_features, out_features);

        for (v1, v2) in y1.iter().zip(&y2) {
            assert!((v1 - v2).abs() < 1e-5, "Mismatch: {v1} vs {v2}");
        }
    }

    #[test]
    fn test_parse_lora_keys() {
        let k1 = "transformer_blocks.0.attn.to_q.lora_A.default.weight";
        let (b, t, r) = parse_lora_key(k1).expect("parse k1");
        assert_eq!(b, 0);
        assert_eq!(t, LoraTarget::AttnQ);
        assert_eq!(r, MatrixRole::A);

        let k2 = "diffusion_model.transformer_blocks.15.attn.to_out.0.lora_B.weight";
        let (b, t, r) = parse_lora_key(k2).expect("parse k2");
        assert_eq!(b, 15);
        assert_eq!(t, LoraTarget::AttnOut);
        assert_eq!(r, MatrixRole::B);

        let k3 = "transformer_blocks.31.img_mlp.gate_layer.alpha";
        let (b, t, r) = parse_lora_key(k3).expect("parse k3");
        assert_eq!(b, 31);
        assert_eq!(t, LoraTarget::MlpGate);
        assert_eq!(r, MatrixRole::Alpha);
    }

    /// Tensor dtype for the synthetic safetensors writer.
    #[derive(Clone, Copy)]
    enum TestDtype {
        Bf16,
        F16,
        F32,
    }

    impl TestDtype {
        fn as_str(self) -> &'static str {
            match self {
                TestDtype::Bf16 => "BF16",
                TestDtype::F16 => "F16",
                TestDtype::F32 => "F32",
            }
        }

        /// Encodes `values` (all exactly representable) in this dtype.
        fn payload(self, values: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                match self {
                    TestDtype::Bf16 => {
                        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes())
                    }
                    TestDtype::F16 => out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes()),
                    TestDtype::F32 => out.extend_from_slice(&v.to_le_bytes()),
                }
            }
            out
        }
    }

    /// Writes a tiny safetensors file: 8-byte LE header length + JSON header
    /// `{"name": {"dtype", "shape", "data_offsets"}}` + raw payload.
    fn write_safetensors<S: AsRef<str>>(
        dir: &Path,
        tensors: &[(S, TestDtype, Vec<u64>, Vec<f32>)],
    ) -> std::path::PathBuf {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, values) in tensors {
            let start = payload.len();
            payload.extend_from_slice(&dtype.payload(values));
            header.insert(
                name.as_ref().to_owned(),
                serde_json::json!({
                    "dtype": dtype.as_str(),
                    "shape": shape,
                    "data_offsets": [start, payload.len()],
                }),
            );
        }
        let header_bytes = serde_json::to_string(&header)
            .expect("serialize header")
            .into_bytes();
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);

        let path = dir.join("synthetic_lora.safetensors");
        std::fs::write(&path, &out).expect("write synthetic safetensors");
        path
    }

    // All values below are exactly representable in bf16/f16/f32.
    const A_VALUES: [f32; 8] = [1.0, 0.5, -0.5, 2.0, 0.0, 1.5, 1.0, -1.0]; // [rank=2, in=4]
    const B_VALUES: [f32; 6] = [1.0, -1.0, 0.5, 2.0, -2.0, 0.5]; // [out=3, rank=2]

    const RANK: usize = 2;
    const IN_FEATURES: usize = 4;
    const OUT_FEATURES: usize = 3;

    /// One (block 0, target) A/B pair plus an optional alpha, in `dtype`.
    fn ab_pair(
        prefix: &str,
        dtype: TestDtype,
        alpha: Option<f32>,
    ) -> Vec<(String, TestDtype, Vec<u64>, Vec<f32>)> {
        let mut tensors = vec![
            (
                format!("{prefix}.lora_A.default.weight"),
                dtype,
                vec![RANK as u64, IN_FEATURES as u64],
                A_VALUES.to_vec(),
            ),
            (
                format!("{prefix}.lora_B.default.weight"),
                dtype,
                vec![OUT_FEATURES as u64, RANK as u64],
                B_VALUES.to_vec(),
            ),
        ];
        if let Some(a) = alpha {
            tensors.push((format!("{prefix}.alpha"), TestDtype::F32, vec![1], vec![a]));
        }
        tensors
    }

    #[test]
    fn synthetic_safetensors_bf16_f16_f32_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut tensors = Vec::new();
        // Diffusers-style keys: block 0 q/k/v in the three dtypes; only to_q
        // carries an alpha key (6.0 -> scale 3.0 at rank 2).
        tensors.extend(ab_pair(
            "transformer_blocks.0.attn.to_q",
            TestDtype::Bf16,
            Some(6.0),
        ));
        tensors.extend(ab_pair(
            "transformer_blocks.0.attn.to_k",
            TestDtype::F16,
            None,
        ));
        tensors.extend(ab_pair(
            "transformer_blocks.0.attn.to_v",
            TestDtype::F32,
            None,
        ));
        let path = write_safetensors(dir.path(), &tensors);

        let model = DitLoraModel::from_safetensors(&path, 1.0, None).expect("load lora");
        assert_eq!(model.block_count(), 1);
        let block = model.block(0).expect("block 0");

        // BF16 pair, alpha key applied: scale = alpha / rank = 3.0.
        assert_eq!(block.attn_q.len(), 1);
        let q = &block.attn_q[0];
        assert_eq!(q.rank, RANK);
        assert_eq!(q.in_features, IN_FEATURES);
        assert_eq!(q.out_features, OUT_FEATURES);
        assert_eq!(q.lora_a, A_VALUES.to_vec());
        assert_eq!(q.lora_b, B_VALUES.to_vec());
        assert!((q.alpha - 6.0).abs() < 1e-6, "alpha = {}", q.alpha);
        assert!((q.scale() - 3.0).abs() < 1e-6);

        // F16 pair, no alpha key: default alpha = rank -> scale 1.0.
        assert_eq!(block.attn_k.len(), 1);
        let k = &block.attn_k[0];
        assert_eq!(k.lora_a, A_VALUES.to_vec());
        assert_eq!(k.lora_b, B_VALUES.to_vec());
        assert!((k.scale() - 1.0).abs() < 1e-6);

        // F32 pair.
        assert_eq!(block.attn_v.len(), 1);
        assert_eq!(block.attn_v[0].lora_a, A_VALUES.to_vec());
        assert_eq!(block.attn_v[0].lora_b, B_VALUES.to_vec());

        // Untouched targets stay empty.
        assert!(block.attn_out.is_empty());
        assert!(block.mlp_gate.is_empty());
        assert!(block.mlp_proj.is_empty());
        assert!(block.mlp_down.is_empty());
    }

    #[test]
    fn synthetic_safetensors_strength_multiplies_alpha() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tensors = ab_pair(
            "diffusion_model.transformer_blocks.0.attn.to_out.0",
            TestDtype::Bf16,
            Some(4.0),
        );
        let path = write_safetensors(dir.path(), &tensors);

        let model = DitLoraModel::from_safetensors(&path, 0.5, None).expect("load lora");
        let layer = &model.block(0).unwrap().attn_out[0];
        // alpha * strength = 4.0 * 0.5 = 2.0 -> scale = 2.0 / 2 = 1.0.
        assert!((layer.alpha - 2.0).abs() < 1e-6);
        assert!((layer.scale() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn synthetic_safetensors_targets_filter_excludes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut tensors = Vec::new();
        tensors.extend(ab_pair(
            "transformer_blocks.0.attn.to_q",
            TestDtype::Bf16,
            None,
        ));
        tensors.extend(ab_pair(
            "transformer_blocks.0.attn.to_k",
            TestDtype::Bf16,
            None,
        ));
        let path = write_safetensors(dir.path(), &tensors);

        let model = DitLoraModel::from_safetensors(&path, 1.0, Some(&["attn.to_q".to_string()]))
            .expect("load lora");
        let block = model.block(0).expect("block 0");
        assert_eq!(block.attn_q.len(), 1, "filtered-in target must load");
        assert!(
            block.attn_k.is_empty(),
            "filtered-out target must be excluded"
        );
    }

    #[test]
    fn synthetic_safetensors_targets_filter_mid_wildcard() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut tensors = Vec::new();
        tensors.extend(ab_pair(
            "transformer_blocks.0.attn.to_q",
            TestDtype::Bf16,
            None,
        ));
        tensors.extend(ab_pair(
            "transformer_blocks.1.attn.to_q",
            TestDtype::Bf16,
            None,
        ));
        tensors.extend(ab_pair(
            "transformer_blocks.1.attn.to_k",
            TestDtype::Bf16,
            None,
        ));
        let path = write_safetensors(dir.path(), &tensors);

        // Mid-pattern wildcard must match both blocks' to_q, never to_k.
        let model = DitLoraModel::from_safetensors(
            &path,
            1.0,
            Some(&["transformer_blocks.*.attn.to_q".to_string()]),
        )
        .expect("load lora");
        assert_eq!(model.block(0).expect("block 0").attn_q.len(), 1);
        assert_eq!(model.block(1).expect("block 1").attn_q.len(), 1);
        assert!(model.block(1).expect("block 1").attn_k.is_empty());

        // Block-scoped wildcard: only block 1, all of its targets.
        let model = DitLoraModel::from_safetensors(
            &path,
            1.0,
            Some(&["transformer_blocks.1.*".to_string()]),
        )
        .expect("load lora");
        assert!(model.block(0).expect("block 0").is_empty());
        let block1 = model.block(1).expect("block 1");
        assert_eq!(block1.attn_q.len(), 1);
        assert_eq!(block1.attn_k.len(), 1);
    }

    #[test]
    fn synthetic_safetensors_duplicate_role_fails_loud() {
        let dir = tempfile::tempdir().expect("tempdir");
        let a1 = "transformer_blocks.0.attn.to_q.lora_A.default.weight";
        // Same (block, target, role) via a differently-styled key.
        let a2 = "diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight";
        let path = write_safetensors(
            dir.path(),
            &[
                (
                    a1,
                    TestDtype::Bf16,
                    vec![RANK as u64, IN_FEATURES as u64],
                    A_VALUES.to_vec(),
                ),
                (
                    a2,
                    TestDtype::Bf16,
                    vec![RANK as u64, IN_FEATURES as u64],
                    A_VALUES.to_vec(),
                ),
            ],
        );
        let err = DitLoraModel::from_safetensors(&path, 1.0, None)
            .expect_err("duplicate role tensors must fail loud");
        let msg = err.to_string();
        assert!(
            msg.contains("duplicate") && msg.contains(a1) && msg.contains(a2),
            "error must name both shadowing tensors, got: {msg}"
        );
    }

    #[test]
    fn synthetic_safetensors_duplicate_alpha_fails_loud() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_safetensors(
            dir.path(),
            &[
                (
                    "transformer_blocks.0.attn.to_q.alpha",
                    TestDtype::F32,
                    vec![1],
                    vec![6.0],
                ),
                (
                    "transformer_blocks.0.attn.to_q.lora_alpha",
                    TestDtype::F32,
                    vec![1],
                    vec![8.0],
                ),
            ],
        );
        let err = DitLoraModel::from_safetensors(&path, 1.0, None)
            .expect_err("duplicate alpha tensors must fail loud");
        assert!(err.to_string().contains("duplicate alpha"), "got: {err}");
    }

    #[test]
    fn synthetic_safetensors_orphan_a_fails_loud() {
        let dir = tempfile::tempdir().expect("tempdir");
        let orphan = "transformer_blocks.0.attn.to_q.lora_A.default.weight";
        let path = write_safetensors(
            dir.path(),
            &[(
                orphan,
                TestDtype::Bf16,
                vec![RANK as u64, IN_FEATURES as u64],
                A_VALUES.to_vec(),
            )],
        );

        let err = DitLoraModel::from_safetensors(&path, 1.0, None)
            .expect_err("orphan lora_A must fail loud");
        let msg = err.to_string();
        assert!(
            msg.contains(orphan) && msg.contains("lora_A without a matching lora_B"),
            "error must name the orphan key, got: {msg}"
        );
    }

    #[test]
    fn synthetic_safetensors_orphan_b_fails_loud() {
        let dir = tempfile::tempdir().expect("tempdir");
        let orphan = "transformer_blocks.0.attn.to_q.lora_B.default.weight";
        let path = write_safetensors(
            dir.path(),
            &[(
                orphan,
                TestDtype::Bf16,
                vec![OUT_FEATURES as u64, RANK as u64],
                B_VALUES.to_vec(),
            )],
        );

        let err = DitLoraModel::from_safetensors(&path, 1.0, None)
            .expect_err("orphan lora_B must fail loud");
        let msg = err.to_string();
        assert!(
            msg.contains(orphan) && msg.contains("lora_B without a matching lora_A"),
            "error must name the orphan key, got: {msg}"
        );
    }

    #[test]
    fn synthetic_safetensors_rank_mismatch_fails_loud() {
        let dir = tempfile::tempdir().expect("tempdir");
        let a_name = "transformer_blocks.0.attn.to_q.lora_A.default.weight";
        let b_name = "transformer_blocks.0.attn.to_q.lora_B.default.weight";
        // A claims rank 4, B claims rank 2.
        let path = write_safetensors(
            dir.path(),
            &[
                (
                    a_name,
                    TestDtype::Bf16,
                    vec![4, IN_FEATURES as u64],
                    vec![0.5; 4 * IN_FEATURES],
                ),
                (
                    b_name,
                    TestDtype::Bf16,
                    vec![OUT_FEATURES as u64, 2],
                    vec![0.5; OUT_FEATURES * 2],
                ),
            ],
        );

        let err = DitLoraModel::from_safetensors(&path, 1.0, None)
            .expect_err("rank mismatch must fail loud");
        let msg = err.to_string();
        assert!(
            msg.contains("rank mismatch") && msg.contains(a_name) && msg.contains(b_name),
            "error must name both tensors, got: {msg}"
        );
    }

    #[test]
    fn merge_dimension_mismatch_fails_loud() {
        // rank 2, in 4, out 3 — does not match the hidden-4 attn_q tensor.
        let layer = LoraLayer::new(
            A_VALUES.to_vec(),
            B_VALUES.to_vec(),
            IN_FEATURES,
            OUT_FEATURES,
            RANK,
            2.0,
        )
        .expect("layer");
        let mut block_lora = BlockLora::default();
        block_lora.add_target(LoraTarget::AttnQ, layer);

        let mut block_tensors = crate::streaming::DitBlockTensors {
            block_idx: 3,
            attn_q: vec![0.0; 4 * 4],
            attn_k: vec![0.0; 4 * 4],
            attn_v: vec![0.0; 4 * 4],
            attn_out: vec![0.0; 4 * 4],
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
            mlp_gate: vec![0.0; 4 * 6],
            mlp_proj: vec![0.0; 4 * 6],
            mlp_out: vec![0.0; 4 * 6],
        };

        let err = block_lora
            .merge_into_block(3, &mut block_tensors, 4)
            .expect_err("dimension mismatch must fail loud");
        let msg = err.to_string();
        assert!(
            msg.contains("block 3")
                && msg.contains("attn.to_q")
                && msg.contains("in=4")
                && msg.contains("out=3"),
            "error must carry block index, target and dims, got: {msg}"
        );
        // The mismatched tensor must be untouched.
        assert!(block_tensors.attn_q.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn merge_matching_dimensions_succeeds() {
        let layer = LoraLayer::new(
            vec![1.0, 0.0, 0.0, 1.0], // A: [2, 2] identity
            vec![2.0, 0.0, 0.0, 2.0], // B: [2, 2] = 2 * I
            2,
            2,
            2,
            2.0,
        )
        .expect("layer");
        let mut block_lora = BlockLora::default();
        block_lora.add_target(LoraTarget::AttnQ, layer);

        let mut block_tensors = crate::streaming::DitBlockTensors {
            block_idx: 0,
            attn_q: vec![1.0; 4],
            attn_k: vec![1.0; 4],
            attn_v: vec![1.0; 4],
            attn_out: vec![1.0; 4],
            q_norm: vec![1.0; 2],
            k_norm: vec![1.0; 2],
            mlp_gate: vec![0.0; 2],
            mlp_proj: vec![0.0; 2],
            mlp_out: vec![0.0; 2],
        };
        block_lora
            .merge_into_block(0, &mut block_tensors, 2)
            .expect("matching dims must merge");
        // scale = alpha / rank = 1.0; B@A = 2I -> attn_q += 2 on the diagonal.
        assert_eq!(block_tensors.attn_q, vec![3.0, 1.0, 1.0, 3.0]);
        assert_eq!(block_tensors.attn_k, vec![1.0; 4]);
    }
}
