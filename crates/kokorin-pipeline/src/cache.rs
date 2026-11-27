//! EmbedCache with SHA-256 keying and LRU eviction policy.

use crate::error::PipelineError;
use kokorin_encoder::EncoderOutput;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::path::Path;

/// Cache-key version `v5`: covers the current reference preprocessing
/// (white-composite alpha over opaque white, 1024-side LANCZOS thumbnail
/// cap, LANCZOS resize to `output_resolution²` per-ref geometry) and the
/// per-reference vision-unit encoder contract. Embeddings computed by older
/// builds are stale: the `v4::` entries can never be read under `v5::` keys
/// and are recomputed on the next run.
pub const CACHE_VERSION: &str = "v5";
pub const DEFAULT_MAX_ENTRIES: usize = 24;

/// Computes the order-sensitive SHA-256 digest over the per-ref hex digests:
/// hashes the concatenated ASCII bytes of the per-file sha256 digests in
/// reference order.
pub fn combined_ref_sha<T: AsRef<str>>(ref_hashes: &[T]) -> String {
    let mut hasher = Sha256::new();
    for h in ref_hashes {
        hasher.update(h.as_ref().as_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// Generates a positive prompt embed cache key.
pub fn embed_key_pos(ref_sha: &str, output_resolution: u32, prompt: &str) -> String {
    let short_sha = if ref_sha.len() >= 16 {
        &ref_sha[..16]
    } else {
        ref_sha
    };
    format!("{CACHE_VERSION}::pos::{short_sha}::{output_resolution}::{prompt}")
}

/// Generates a negative prompt embed cache key.
pub fn embed_key_neg(ref_sha: &str, output_resolution: u32, negative_prompt: &str) -> String {
    let short_sha = if ref_sha.len() >= 16 {
        &ref_sha[..16]
    } else {
        ref_sha
    };
    format!("{CACHE_VERSION}::neg::{short_sha}::{output_resolution}::{negative_prompt}")
}

/// Computes cache key from prompt, resolution, and reference image hashes.
pub fn compute_cache_key<T: AsRef<str>>(
    prompt: &str,
    output_resolution: u32,
    ref_hashes: &[T],
    is_negative: bool,
) -> String {
    let ref_sha = combined_ref_sha(ref_hashes);
    if is_negative {
        embed_key_neg(&ref_sha, output_resolution, prompt)
    } else {
        embed_key_pos(&ref_sha, output_resolution, prompt)
    }
}

/// LRU Embed cache storing up to `max_entries` (default 24) `EncoderOutput` entries.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbedCache {
    max_entries: usize,
    entries: HashMap<String, EncoderOutput>,
    access_order: VecDeque<String>,
}

impl Default for EmbedCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_ENTRIES)
    }
}

impl EmbedCache {
    pub fn new(max_entries: usize) -> Self {
        let cap = if max_entries == 0 { 1 } else { max_entries };
        Self {
            max_entries: cap,
            entries: HashMap::with_capacity(cap),
            access_order: VecDeque::with_capacity(cap),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Dynamically updates the maximum capacity, evicting oldest LRU entries if needed.
    pub fn set_max_entries(&mut self, max_entries: usize) {
        let cap = if max_entries == 0 { 1 } else { max_entries };
        self.max_entries = cap;
        while self.entries.len() > self.max_entries {
            if let Some(oldest) = self.access_order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
    }

    /// Peeks an entry without promoting its LRU access order.
    pub fn peek(&self, key: &str) -> Option<&EncoderOutput> {
        self.entries.get(key)
    }

    /// Returns an iterator over cached keys.
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Retrieves an entry and promotes it to most-recently used.
    pub fn get(&mut self, key: &str) -> Option<&EncoderOutput> {
        if self.entries.contains_key(key) {
            self.touch(key);
            self.entries.get(key)
        } else {
            None
        }
    }

    /// Inserts or updates an entry, evicting the oldest entry if capacity is exceeded.
    pub fn insert(&mut self, key: String, output: EncoderOutput) {
        if self.entries.contains_key(&key) {
            self.entries.insert(key.clone(), output);
            self.touch(&key);
            return;
        }

        while self.entries.len() >= self.max_entries {
            if let Some(oldest) = self.access_order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }

        self.entries.insert(key.clone(), output);
        self.access_order.push_back(key);
    }

    /// Removes an entry by key if present.
    pub fn remove(&mut self, key: &str) -> Option<EncoderOutput> {
        if let Some(pos) = self.access_order.iter().position(|k| k == key) {
            self.access_order.remove(pos);
        }
        self.entries.remove(key)
    }

    /// Clears all cached entries.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.access_order.clear();
    }

    /// Saves cache entries to JSON file.
    pub fn save_to_file(&self, path: &Path) -> Result<(), PipelineError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| PipelineError::CacheError(e.to_string()))?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Loads cache entries from JSON file.
    pub fn load_from_file(path: &Path) -> Result<Self, PipelineError> {
        let content = std::fs::read_to_string(path)?;
        let cache: Self =
            serde_json::from_str(&content).map_err(|e| PipelineError::CacheError(e.to_string()))?;
        Ok(cache)
    }

    fn touch(&mut self, key: &str) {
        if let Some(pos) = self.access_order.iter().position(|k| k == key) {
            self.access_order.remove(pos);
        }
        self.access_order.push_back(key.to_string());
    }
}
