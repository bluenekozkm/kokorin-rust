use serde::{Deserialize, Serialize};

/// Side resolution multiple constraint (32 pixels).
pub const RESOLUTION_MULTIPLE: i64 = 32;

/// Minimum valid image side length in pixels.
pub const MIN_SIDE: i64 = 256;

/// Maximum valid image side length in pixels.
pub const MAX_SIDE: i64 = 2048;

/// Minimum allowed denoise step count.
pub const MIN_STEPS: i64 = 1;

/// Maximum allowed denoise step count.
pub const MAX_STEPS: i64 = 150;

/// Minimum guidance scale (1.0 = unconditional / no CFG).
pub const MIN_CFG: f64 = 1.0;

/// Maximum guidance scale.
pub const MAX_CFG: f64 = 8.0;

/// Minimum preview step interval (0 disables previews).
pub const MIN_PREVIEW_EVERY: i64 = 0;

/// Maximum preview step interval.
pub const MAX_PREVIEW_EVERY: i64 = 100;

/// Maximum valid deterministic seed value (2^32 - 1).
pub const MAX_SEED: i64 = (1 << 32) - 1;

/// Maximum supported number of reference images.
pub const MAX_REFS: usize = 10;

/// Default entry capacity for the embedding cache.
pub const DEFAULT_EMBED_CACHE_MAX_ENTRIES: i64 = 24;

/// Whitelisted dimensions for reference image resizing.
pub const OUTPUT_RESOLUTIONS: [i64; 5] = [512, 768, 1024, 1280, 1536];

/// Top-level configuration structure parsed from configuration file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub models: ModelsConfig,
    /// LoRA adapters applied on top of the DiT.
    #[serde(default)]
    pub lora: Vec<LoraConfig>,
    #[serde(default)]
    pub memory: MemoryConfig,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
}

/// Model weights file paths. Paths must be non-empty and absolute.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelsConfig {
    pub dit: DitConfig,
    pub text_encoder: TextEncoderConfig,
    pub vae: VaeConfig,
}

/// DiT model weights path and quantization settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DitConfig {
    pub path: String,
    /// Quantization format (`auto` detects from metadata).
    #[serde(default)]
    pub quant: Quant,
}

/// Text and multimodal encoder model paths and quantization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextEncoderConfig {
    /// Language model path.
    pub lm: String,
    /// Multimodal projector and vision tower path.
    pub mmproj: String,
    /// Quantization format override.
    #[serde(default)]
    pub quant: Quant,
}

/// VAE model weights path (safetensors format).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaeConfig {
    pub path: String,
}

/// Configuration for a single LoRA adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub path: String,
    pub strength: f64,
    /// Target modules for adapter application.
    #[serde(default = "default_targets")]
    pub targets: LoraTargets,
}

/// Target modules for LoRA application.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LoraTargets {
    /// String designation (`"default"` selects standard target patterns).
    Default(String),
    /// Explicit list of target module patterns.
    List(Vec<String>),
}

impl LoraTargets {
    /// True when the default target module set is selected.
    pub fn is_default(&self) -> bool {
        matches!(self, LoraTargets::Default(targets) if targets == "default")
    }

    /// Explicit target patterns, or `None` if default targets are selected.
    pub fn patterns(&self) -> Option<&[String]> {
        match self {
            LoraTargets::Default(_) => None,
            LoraTargets::List(patterns) => Some(patterns),
        }
    }
}

pub(crate) fn default_targets() -> LoraTargets {
    LoraTargets::Default("default".to_string())
}

/// Weight quantization formats supported in GGUF.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
#[serde(rename_all = "lowercase")]
pub enum Quant {
    #[default]
    Auto,
    Bf16,
    Q8_0,
    Q6_K,
    Q5_K_M,
    Q4_K_M,
}

/// Background weight prefetch policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Prefetch {
    Auto,
    On,
    Off,
}

/// Memory residency mode for DiT weights in VRAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DitWeightResidency {
    #[default]
    Auto,
    Q8,
    Bf16,
}

/// Where the prefix KV cache lives while a job denoises.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvCacheStorage {
    /// Resident device buffers (the classic path; the cache counts against
    /// the denoise phase's VRAM need).
    #[default]
    Device,
    /// Pinned host RAM; every decode step streams each block's prefix K/V
    /// back to the card over PCIe. The denoise phase's VRAM need excludes
    /// the cache; the host side is gated on MemAvailable instead.
    #[serde(rename = "host_pinned")]
    HostPinned,
}

/// Hardware acceleration backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Hip,
    Vulkan,
}

/// VAE decoding computation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeMode {
    GpuBanded,
    CpuFp32,
}

/// Reference image encoding backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RefEncodeBackend {
    GpuBanded,
    CpuFp32,
}

/// Execution device for the vision tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VisionBackend {
    Gpu,
    Cpu,
}

/// Host and device memory allocation budgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    pub max_ram_gib: f64,
    pub ram_cache_gib: f64,
    pub headroom_gib: f64,
    pub gate_margin_gib: f64,
    pub fill_chunk_rows: i64,
    pub prefetch: Prefetch,
    pub dit_weight_residency: DitWeightResidency,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            max_ram_gib: 26.0,
            ram_cache_gib: 10.0,
            headroom_gib: 4.0,
            gate_margin_gib: 1.0,
            fill_chunk_rows: 16384,
            prefetch: Prefetch::Auto,
            dit_weight_residency: DitWeightResidency::Auto,
        }
    }
}

/// HTTP server network and caching parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub listen: String,
    pub embed_cache_max_entries: i64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:7860".to_string(),
            embed_cache_max_entries: DEFAULT_EMBED_CACHE_MAX_ENTRIES,
        }
    }
}

/// Inference runtime generation parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub backend: Backend,
    pub steps: i64,
    pub seed: Option<i64>,
    pub height: i64,
    pub width: i64,
    pub true_cfg_scale: f64,
    pub negative_prompt: String,
    pub use_kv_cache: bool,
    pub kv_cache_storage: KvCacheStorage,
    pub output_resolution: i64,
    pub preview_every: i64,
    pub decode: DecodeMode,
    pub ref_encode_backend: RefEncodeBackend,
    pub vision_backend: VisionBackend,
    pub band_rows: i64,
    pub tile_cols: i64,
    pub yield_every: i64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            backend: Backend::Hip,
            steps: 40,
            seed: None,
            height: 832,
            width: 1216,
            true_cfg_scale: 1.0,
            negative_prompt: String::new(),
            use_kv_cache: true,
            kv_cache_storage: KvCacheStorage::Device,
            output_resolution: 1024,
            preview_every: 0,
            decode: DecodeMode::GpuBanded,
            ref_encode_backend: RefEncodeBackend::GpuBanded,
            vision_backend: VisionBackend::Gpu,
            band_rows: 32,
            tile_cols: 0,
            yield_every: 4,
        }
    }
}
