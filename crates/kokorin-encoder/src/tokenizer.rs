use crate::error::EncoderError;
use kokorin_gguf::metadata::GgufValue;
use kokorin_gguf::GgufMeta;
use std::collections::HashMap;

pub const DEFAULT_SYSTEM_PROMPT: &str = "Comprehend and analyze the provided prompt.";
pub const SYSTEM_PROMPT_DROP_TOKENS: usize = 14;

/// The exact 14 token IDs for:
/// `<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n`
pub const SYSTEM_PROMPT_TOKENS: [u32; 14] = [
    151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198,
];

/// Prefix tokens for user prompt: `<|im_start|>user\n`
pub const USER_PREFIX_TOKENS: [u32; 3] = [151644, 872, 198];

/// Suffix tokens for prompt: `<|im_end|>\n<|im_start|>assistant\n`
pub const ASSISTANT_SUFFIX_TOKENS: [u32; 5] = [151645, 198, 151644, 77091, 198];

/// Special token id for `<|vision_start|>` — read from the pinned checkpoint's
/// GGUF vocab (`tokenizer.ggml.tokens[151652]`); also the HF
/// `Qwen3VLConfig.vision_start_token_id` default.
pub const VISION_START_TOKEN_ID: u32 = 151652;

/// Special token id for `<|vision_end|>` — read from the pinned checkpoint's
/// GGUF vocab (`tokenizer.ggml.tokens[151653]`); also the HF
/// `Qwen3VLConfig.vision_end_token_id` default.
pub const VISION_END_TOKEN_ID: u32 = 151653;

/// GPT-2 / Qwen2 byte-to-unicode character mapping for all 256 bytes.
const BYTE_TO_UNICODE: [char; 256] = [
    'Ā', 'ā', 'Ă', 'ă', 'Ą', 'ą', 'Ć', 'ć', 'Ĉ', 'ĉ', 'Ċ', 'ċ', 'Č', 'č', 'Ď', 'ď', 'Đ', 'đ', 'Ē',
    'ē', 'Ĕ', 'ĕ', 'Ė', 'ė', 'Ę', 'ę', 'Ě', 'ě', 'Ĝ', 'ĝ', 'Ğ', 'ğ', 'Ġ', '!', '"', '#', '$', '%',
    '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8',
    '9', ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', ']', '^',
    '_', '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q',
    'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~', 'ġ', 'Ģ', 'ģ', 'Ĥ', 'ĥ', 'Ħ',
    'ħ', 'Ĩ', 'ĩ', 'Ī', 'ī', 'Ĭ', 'ĭ', 'Į', 'į', 'İ', 'ı', 'Ĳ', 'ĳ', 'Ĵ', 'ĵ', 'Ķ', 'ķ', 'ĸ', 'Ĺ',
    'ĺ', 'Ļ', 'ļ', 'Ľ', 'ľ', 'Ŀ', 'ŀ', 'Ł', 'ł', '¡', '¢', '£', '¤', '¥', '¦', '§', '¨', '©', 'ª',
    '«', '¬', 'Ń', '®', '¯', '°', '±', '²', '³', '´', 'µ', '¶', '·', '¸', '¹', 'º', '»', '¼', '½',
    '¾', '¿', 'À', 'Á', 'Â', 'Ã', 'Ä', 'Å', 'Æ', 'Ç', 'È', 'É', 'Ê', 'Ë', 'Ì', 'Í', 'Î', 'Ï', 'Ð',
    'Ñ', 'Ò', 'Ó', 'Ô', 'Õ', 'Ö', '×', 'Ø', 'Ù', 'Ú', 'Û', 'Ü', 'Ý', 'Þ', 'ß', 'à', 'á', 'â', 'ã',
    'ä', 'å', 'æ', 'ç', 'è', 'é', 'ê', 'ë', 'ì', 'í', 'î', 'ï', 'ð', 'ñ', 'ò', 'ó', 'ô', 'õ', 'ö',
    '÷', 'ø', 'ù', 'ú', 'û', 'ü', 'ý', 'þ', 'ÿ',
];

/// Tokenizer information and chat template extracted from GGUF metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufTokenizerInfo {
    pub chat_template: String,
    pub vocab: Vec<String>,
    pub vocab_map: HashMap<String, u32>,
}

impl GgufTokenizerInfo {
    /// Extracts tokenizer chat template and vocabulary from parsed GGUF metadata.
    pub fn from_gguf_meta(meta: &GgufMeta) -> Result<Self, EncoderError> {
        let chat_template = meta
            .metadata("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| EncoderError::MissingMetadata("tokenizer.chat_template".to_string()))?;

        let vocab: Vec<String> = match meta.metadata("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(items)) => items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect(),
            _ => {
                return Err(EncoderError::MissingMetadata(
                    "tokenizer.ggml.tokens".to_string(),
                ))
            }
        };

        let vocab_map: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();

        Ok(Self {
            chat_template,
            vocab,
            vocab_map,
        })
    }

    /// Maps a raw UTF-8 string into byte-encoded Unicode representation according to GPT-2/Qwen byte rules.
    pub fn byte_level_encode(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for &b in text.as_bytes() {
            out.push(BYTE_TO_UNICODE[b as usize]);
        }
        out
    }

    /// Tokenizes arbitrary raw user text using byte-level mapping and greedy prefix matching on vocab.
    pub fn tokenize_text(&self, text: &str, max_vocab: usize) -> Vec<u32> {
        let mapped = Self::byte_level_encode(text);
        let mut tokens = Vec::new();
        let mut remaining = mapped.as_str();

        while !remaining.is_empty() {
            let mut matched = false;
            let max_len = remaining.len().min(64);
            for len in (1..=max_len).rev() {
                if let Some(prefix) = remaining.get(..len) {
                    if let Some(&id) = self.vocab_map.get(prefix) {
                        if (id as usize) < max_vocab {
                            tokens.push(id);
                            remaining = &remaining[len..];
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if !matched {
                let next_char_len = remaining.chars().next().map_or(1, |c| c.len_utf8());
                remaining = &remaining[next_char_len..];
            }
        }
        tokens
    }

    /// Text-only prompt tokenization following the Qwen-Image-2.1 template:
    /// `<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
    ///
    /// Text-only by design: reference-image pads require the
    /// `<|vision_start|>`/`<|vision_end|>` vision units with per-reference
    /// pad counts — use [`Self::tokenize_prompt_multiref`].
    pub fn tokenize_prompt_with_system(&self, prompt: &str, max_vocab: usize) -> Vec<u32> {
        let user_tokens = self.tokenize_text(prompt, max_vocab);
        let mut tokens = Vec::with_capacity(SYSTEM_PROMPT_DROP_TOKENS + 3 + user_tokens.len() + 5);
        tokens.extend_from_slice(&SYSTEM_PROMPT_TOKENS);
        tokens.extend_from_slice(&USER_PREFIX_TOKENS);
        tokens.extend(user_tokens);
        tokens.extend_from_slice(&ASSISTANT_SUFFIX_TOKENS);
        tokens
    }

    /// Edit-prompt tokenization with the HF-processor vision unit per reference
    /// (mirroring the upstream diffusers Qwen-Image-2.1 pipeline and its
    /// Qwen3-VL HF processor):
    ///
    /// `<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n`
    /// `<image1>` `<|vision_start|>` pads_1 `<|vision_end|>`
    /// [` <image2>` `<|vision_start|>` pads_2 `<|vision_end|>`]...
    /// `{prompt}<|im_end|>\n<|im_start|>assistant\n`
    ///
    /// The `<imageN>` markers are NOT special tokens — the HF fast tokenizer
    /// keeps them as ordinary BPE pieces of the literal text. Each reference
    /// unit from the second on is ONE text segment `" <imageN>"` (diffusers
    /// builds `"<image1>…" + " <image2>…" + …`): the Qwen pretokenizer glues
    /// the leading space onto the punctuation run, so the real vocab yields
    /// `Ġ<`(366) + `image`(1805) + `2`(17) + `>`(29) — tokenizing the space
    /// separately would emit a bare `Ġ`(220) and shift every later text
    /// position. `<|image_pad|>` expands to `ref_pad_counts[i]` repeats; the
    /// pads stay the only vision slots, `vision_start`/`vision_end` are
    /// ordinary text tokens.
    pub fn tokenize_prompt_multiref(
        &self,
        prompt: &str,
        ref_pad_counts: &[usize],
        image_pad_token: u32,
        vision_start_token: u32,
        vision_end_token: u32,
        max_vocab: usize,
    ) -> Vec<u32> {
        let user_tokens = self.tokenize_text(prompt, max_vocab);
        let total_pads: usize = ref_pad_counts.iter().sum();
        let mut tokens = Vec::with_capacity(
            SYSTEM_PROMPT_DROP_TOKENS
                + 3
                + total_pads
                + 2 * ref_pad_counts.len()
                + user_tokens.len()
                + 5,
        );
        tokens.extend_from_slice(&SYSTEM_PROMPT_TOKENS);
        tokens.extend_from_slice(&USER_PREFIX_TOKENS);
        for (ref_idx, &count) in ref_pad_counts.iter().enumerate() {
            // Literal `<imageN>` marker: ordinary text pieces (HF keeps it out
            // of the special-token set). Refs 2..n carry the leading-space
            // separator INSIDE the same segment (see the doc comment).
            if ref_idx > 0 {
                tokens.extend(self.tokenize_text(&format!(" <image{}>", ref_idx + 1), max_vocab));
            } else {
                tokens.extend(self.tokenize_text(&format!("<image{}>", ref_idx + 1), max_vocab));
            }
            tokens.push(vision_start_token);
            tokens.extend(std::iter::repeat_n(image_pad_token, count));
            tokens.push(vision_end_token);
        }
        tokens.extend(user_tokens);
        tokens.extend_from_slice(&ASSISTANT_SUFFIX_TOKENS);
        tokens
    }

    /// Formats prompt following Qwen-Image-2.1 / Qwen3-VL chat template convention.
    ///
    /// Produces:
    /// `<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n`
    pub fn format_prompt(&self, system: Option<&str>, user: &str) -> String {
        let mut out = String::new();
        let sys = system.unwrap_or(DEFAULT_SYSTEM_PROMPT);
        out.push_str("<|im_start|>system\n");
        out.push_str(sys);
        out.push_str("<|im_end|>\n<|im_start|>user\n");
        out.push_str(user);
        out.push_str("<|im_end|>\n<|im_start|>assistant\n");
        out
    }

    /// Looks up a token string by ID.
    pub fn get_token(&self, id: usize) -> Option<&str> {
        self.vocab.get(id).map(String::as_str)
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}
