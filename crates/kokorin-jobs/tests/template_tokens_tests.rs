//! CPU-only unit tests for the per-reference template: per-reference
//! `<imageN><|vision_start|><|image_pad|>×N<|vision_end|>` vision units
//! (replicating the HF processor expansion of diffusers'
//! ti2i `prompt_template_ti2i`), the M-RoPE positions they
//! induce, and the unchanged 14-token system block.

use kokorin_encoder::{
    get_rope_index, GgufTokenizerInfo, MultimodalItem, ASSISTANT_SUFFIX_TOKENS, IMAGE_PAD_TOKEN_ID,
    SYSTEM_PROMPT_DROP_TOKENS, SYSTEM_PROMPT_TOKENS, USER_PREFIX_TOKENS, VISION_END_TOKEN_ID,
    VISION_START_TOKEN_ID,
};
use kokorin_jobs::media::{tokenize_multimodal_prompt, tokenize_prompt};

/// Vocab ids for the hand-built test vocabulary. It mirrors the real vocab's
/// segmentation of the ref-2 marker segment: HF pretokenizes `" <image2>"` as
/// ONE text segment with the leading space glued onto the punctuation run,
/// giving `Ġ<` + `image` + `2` + `>` (real ids 366 / 1805 / 17 / 29) — not a
/// bare `Ġ`(220) followed by separate `<`/`image` pieces.
const MARKER1: u32 = 1000;
const SPACE_LT: u32 = 1001;
const IMAGE: u32 = 1002;
const TWO: u32 = 1003;
const GT: u32 = 1004;
const HI: u32 = 1005;

/// Hand-built real-vocab-sized tokenizer (>= 1000 entries routes through the
/// real template path in `tokenize_multimodal_prompt`). Byte-encoded forms:
/// `<image1>`, `image`, `2`, `>`, `hi` are plain ASCII; a leading space
/// byte-maps to `Ġ` (GPT-2/Qwen byte-level scheme, 0x20 -> U+0120), so the
/// ref-2 segment ` <image2>` encodes as `Ġ<image2>` and must greedy-match
/// `Ġ<` + `image` + `2` + `>` exactly like the real vocab.
fn test_tokenizer() -> GgufTokenizerInfo {
    let mut vocab: Vec<String> = (0..1000).map(|i| format!("<f{i}>")).collect();
    vocab.push("<image1>".to_string());
    vocab.push("\u{0120}<".to_string()); // `Ġ<` — the merged separator piece
    vocab.push("image".to_string());
    vocab.push("2".to_string());
    vocab.push(">".to_string());
    vocab.push("hi".to_string());
    let vocab_map = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    GgufTokenizerInfo {
        chat_template: String::new(),
        vocab,
        vocab_map,
    }
}

/// Assembles the expected 1-ref id sequence by hand (diffusers template, one
/// reference of 2x2 merged grid = 4 pads):
/// `[system][user prefix]<image1><|vision_start|>pad×4<|vision_end|>hi[suffix]`
fn expected_1ref() -> Vec<u32> {
    let mut ids = Vec::new();
    ids.extend_from_slice(&SYSTEM_PROMPT_TOKENS);
    ids.extend_from_slice(&USER_PREFIX_TOKENS);
    ids.push(MARKER1);
    ids.push(VISION_START_TOKEN_ID);
    ids.extend(std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, 4));
    ids.push(VISION_END_TOKEN_ID);
    ids.push(HI);
    ids.extend_from_slice(&ASSISTANT_SUFFIX_TOKENS);
    ids
}

/// Expected 2-ref sequence (grids 2x2 = 4 pads, 1x2 = 2 pads; the ref-2
/// marker is ONE text segment `" <image2>"` tokenized as the merged pieces
/// `Ġ<`+`image`+`2`+`>` — the leading space is glued to the punctuation run).
fn expected_2ref() -> Vec<u32> {
    let mut ids = Vec::new();
    ids.extend_from_slice(&SYSTEM_PROMPT_TOKENS);
    ids.extend_from_slice(&USER_PREFIX_TOKENS);
    ids.push(MARKER1);
    ids.push(VISION_START_TOKEN_ID);
    ids.extend(std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, 4));
    ids.push(VISION_END_TOKEN_ID);
    ids.push(SPACE_LT);
    ids.push(IMAGE);
    ids.push(TWO);
    ids.push(GT);
    ids.push(VISION_START_TOKEN_ID);
    ids.extend(std::iter::repeat_n(IMAGE_PAD_TOKEN_ID, 2));
    ids.push(VISION_END_TOKEN_ID);
    ids.push(HI);
    ids.extend_from_slice(&ASSISTANT_SUFFIX_TOKENS);
    ids
}

#[test]
fn test_template_1ref_exact_ids() {
    let tok = test_tokenizer();
    let (ids, items) = tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2)], tok.vocab_size())
        .expect("1-ref tokenization");

    assert_eq!(ids, expected_1ref(), "exact 1-ref id sequence");
    assert_eq!(ids.len(), 30);

    // Vision unit placement: marker 17, vision_start 18, pads 19..22,
    // vision_end 23, prompt 24.
    assert_eq!(ids[17], MARKER1);
    assert_eq!(ids[18], VISION_START_TOKEN_ID);
    assert_eq!(&ids[19..23], &[IMAGE_PAD_TOKEN_ID; 4]);
    assert_eq!(ids[23], VISION_END_TOKEN_ID);
    assert_eq!(ids[24], HI);

    // The pads stay the ONLY vision slots: one Image item consuming exactly
    // the 4-pad run; vision_start/end fall into the text runs.
    assert_eq!(
        items,
        vec![
            MultimodalItem::Text { len: 19 },
            MultimodalItem::Image {
                grid_h: 2,
                grid_w: 2
            },
            MultimodalItem::Text { len: 7 },
        ]
    );
}

#[test]
fn test_template_2ref_exact_ids() {
    let tok = test_tokenizer();
    let (ids, items) =
        tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2), (1, 2)], tok.vocab_size())
            .expect("2-ref tokenization");

    assert_eq!(ids, expected_2ref(), "exact 2-ref id sequence");
    assert_eq!(ids.len(), 38);

    // Second vision unit: the marker segment `" <image2>"` is ONE text
    // segment at 24..27 (`Ġ<`, `image`, `2`, `>`), vision_start 28,
    // pads 29..30, vision_end 31, prompt 32.
    assert_eq!(ids[23], VISION_END_TOKEN_ID);
    assert_eq!(&ids[24..28], &[SPACE_LT, IMAGE, TWO, GT]);
    assert_eq!(ids[28], VISION_START_TOKEN_ID);
    assert_eq!(&ids[29..31], &[IMAGE_PAD_TOKEN_ID; 2]);
    assert_eq!(ids[31], VISION_END_TOKEN_ID);
    assert_eq!(ids[32], HI);

    assert_eq!(
        items,
        vec![
            MultimodalItem::Text { len: 19 },
            MultimodalItem::Image {
                grid_h: 2,
                grid_w: 2
            },
            MultimodalItem::Text { len: 6 },
            MultimodalItem::Image {
                grid_h: 1,
                grid_w: 2
            },
            MultimodalItem::Text { len: 7 },
        ]
    );
}

#[test]
fn test_template_mrope_positions_1ref() {
    // Hand-derived M-RoPE for the 1-ref sequence: text 0..18, image base 19
    // (grid 2x2), following text continues at 19 + max(2,2) = 21.
    let tok = test_tokenizer();
    let (ids, items) =
        tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2)], tok.vocab_size()).unwrap();

    let text_range = |start: usize, end: usize| -> Vec<usize> { (start..end).collect() };
    let expected_temporal: Vec<usize> = text_range(0, 19)
        .into_iter()
        .chain(std::iter::repeat_n(19, 4))
        .chain(text_range(21, 28))
        .collect();
    let expected_height: Vec<usize> = text_range(0, 19)
        .into_iter()
        .chain([19, 19, 20, 20])
        .chain(text_range(21, 28))
        .collect();
    let expected_width: Vec<usize> = text_range(0, 19)
        .into_iter()
        .chain([19, 20, 19, 20])
        .chain(text_range(21, 28))
        .collect();

    let (temporal, height, width) = get_rope_index(&items);
    assert_eq!(temporal.len(), ids.len());
    assert_eq!(temporal, expected_temporal, "1-ref temporal positions");
    assert_eq!(height, expected_height, "1-ref height positions");
    assert_eq!(width, expected_width, "1-ref width positions");

    // Spot checks in token terms: vision_start (18) is text at 18; the first
    // pad (19) sits at image (h=19, w=19); vision_end (23) continues text
    // at 21.
    assert_eq!((temporal[18], height[18], width[18]), (18, 18, 18));
    assert_eq!((temporal[19], height[19], width[19]), (19, 19, 19));
    assert_eq!((temporal[23], height[23], width[23]), (21, 21, 21));
}

#[test]
fn test_template_mrope_positions_2ref() {
    // Hand-derived M-RoPE for the 2-ref sequence: text 0..18, image1 (2x2)
    // base 19, marker text 21..26 (continues at 19 + max(2,2) = 21; six
    // tokens: vision_end + `Ġ<`+`image`+`2`+`>` + vision_start), image2 (1x2)
    // base 27, final text 29..35 (continues at 27 + max(1,2) = 29).
    let tok = test_tokenizer();
    let (ids, items) =
        tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2), (1, 2)], tok.vocab_size()).unwrap();

    let text_range = |start: usize, end: usize| -> Vec<usize> { (start..end).collect() };
    let expected_temporal: Vec<usize> = text_range(0, 19)
        .into_iter()
        .chain(std::iter::repeat_n(19, 4))
        .chain(text_range(21, 27))
        .chain(std::iter::repeat_n(27, 2))
        .chain(text_range(29, 36))
        .collect();
    let expected_height: Vec<usize> = text_range(0, 19)
        .into_iter()
        .chain([19, 19, 20, 20])
        .chain(text_range(21, 27))
        .chain(std::iter::repeat_n(27, 2))
        .chain(text_range(29, 36))
        .collect();
    let expected_width: Vec<usize> = text_range(0, 19)
        .into_iter()
        .chain([19, 20, 19, 20])
        .chain(text_range(21, 27))
        .chain([27, 28])
        .chain(text_range(29, 36))
        .collect();

    let (temporal, height, width) = get_rope_index(&items);
    assert_eq!(temporal.len(), ids.len());
    assert_eq!(temporal, expected_temporal, "2-ref temporal positions");
    assert_eq!(height, expected_height, "2-ref height positions");
    assert_eq!(width, expected_width, "2-ref width positions");

    // Spot checks: text2 runs 23..28 at positions 21..26, so the first merged
    // marker piece `Ġ<` (24) is text at 22; the second vision_start (28) is
    // the last text token at 26; the second ref's pads (29, 30) are image
    // positions (27, 27) and (27, 28).
    assert_eq!((temporal[24], height[24], width[24]), (22, 22, 22));
    assert_eq!((temporal[28], height[28], width[28]), (26, 26, 26));
    assert_eq!((temporal[29], height[29], width[29]), (27, 27, 27));
    assert_eq!((temporal[30], height[30], width[30]), (27, 27, 28));
}

#[test]
fn test_system_prompt_block_unchanged() {
    // The user segment changed; the system block the pipeline drops must not:
    // 14 tokens, exact ids, and every produced sequence starts with them.
    assert_eq!(SYSTEM_PROMPT_DROP_TOKENS, 14);
    assert_eq!(SYSTEM_PROMPT_TOKENS.len(), SYSTEM_PROMPT_DROP_TOKENS);

    let tok = test_tokenizer();
    let (ids, _) =
        tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2)], tok.vocab_size()).unwrap();
    assert_eq!(&ids[..14], &SYSTEM_PROMPT_TOKENS);

    let (ids2, _) =
        tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2), (1, 2)], tok.vocab_size()).unwrap();
    assert_eq!(&ids2[..14], &SYSTEM_PROMPT_TOKENS);
}

#[test]
fn test_tokenize_prompt_fails_loud_on_pads() {
    let tok = test_tokenizer();
    // Pads without per-reference counts are an API misuse since the template
    // needs the vision units — fail loud, never emit the old flat pad run.
    let err = tokenize_prompt(Some(&tok), "hi", 4, tok.vocab_size())
        .expect_err("pads via tokenize_prompt must fail loud");
    assert!(
        err.to_string().contains("tokenize_multimodal_prompt"),
        "{err}"
    );

    // Text-only still works and produces the full formatted sequence.
    let ids = tokenize_prompt(Some(&tok), "hi", 0, tok.vocab_size()).expect("text-only");
    let mut expected_text_only = Vec::new();
    expected_text_only.extend_from_slice(&SYSTEM_PROMPT_TOKENS);
    expected_text_only.extend_from_slice(&USER_PREFIX_TOKENS);
    expected_text_only.push(HI);
    expected_text_only.extend_from_slice(&ASSISTANT_SUFFIX_TOKENS);
    assert_eq!(ids, expected_text_only);
}

#[test]
fn test_small_synthetic_vocab_keeps_prepend_convention() {
    // Vocab < 1000 entries: no vision tokens exist in the vocab, so the small
    // synthetic-vocab convention (one contiguous pad run prepended) applies.
    let mut vocab: Vec<String> = (0..50).map(|i| format!("<f{i}>")).collect();
    vocab.push("hi".to_string()); // id 50
    let vocab_map = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    let tok = GgufTokenizerInfo {
        chat_template: String::new(),
        vocab,
        vocab_map,
    };
    let (ids, items) = tokenize_multimodal_prompt(Some(&tok), "hi", &[(2, 2)], tok.vocab_size())
        .expect("synthetic tokenization");
    assert_eq!(
        ids,
        vec![
            IMAGE_PAD_TOKEN_ID,
            IMAGE_PAD_TOKEN_ID,
            IMAGE_PAD_TOKEN_ID,
            IMAGE_PAD_TOKEN_ID,
            50
        ]
    );
    assert_eq!(
        items,
        vec![
            MultimodalItem::Image {
                grid_h: 2,
                grid_w: 2
            },
            MultimodalItem::Text { len: 1 },
        ]
    );
}

#[test]
fn test_real_vocab_vision_token_ids() {
    // Pins the special vision ids against the pinned checkpoint's GGUF vocab
    // (same skip pattern as `test_tokenizer_qwen_parity`).
    let candidates = [
        std::path::PathBuf::from("data/models/qwen3vl_8b_q8.gguf"),
        std::path::PathBuf::from("../../data/models/qwen3vl_8b_q8.gguf"),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/models/qwen3vl_8b_q8.gguf"),
    ];
    let lm_path = candidates.into_iter().find(|p| p.exists());
    let Some(lm_path) = lm_path else {
        eprintln!("Real model not found; skipping real vocab vision id check.");
        return;
    };
    let file = kokorin_gguf::GgufFile::open(&lm_path).expect("open real encoder gguf");
    let info = GgufTokenizerInfo::from_gguf_meta(file.meta()).expect("tokenizer info");
    assert_eq!(
        info.vocab_map.get("<|vision_start|>"),
        Some(&VISION_START_TOKEN_ID)
    );
    assert_eq!(
        info.vocab_map.get("<|vision_end|>"),
        Some(&VISION_END_TOKEN_ID)
    );
    assert_eq!(
        info.vocab_map.get("<|image_pad|>"),
        Some(&IMAGE_PAD_TOKEN_ID)
    );
    assert_eq!(VISION_START_TOKEN_ID, 151652);
    assert_eq!(VISION_END_TOKEN_ID, 151653);
    assert_eq!(IMAGE_PAD_TOKEN_ID, 151655);

    // Pin the merged ref-2 marker segment against the real vocab: after the
    // first vision_end the sequence must hold `Ġ<`(366) + `image`(1805) +
    // `2`(17) + `>`(29) + vision_start — the pretokenizer keeps the leading
    // space glued to the punctuation run (no bare `Ġ` 220 in between).
    let (ids2, _) =
        tokenize_multimodal_prompt(Some(&info), "hi", &[(2, 2), (1, 2)], info.vocab_size())
            .expect("real-vocab 2-ref tokenization");
    let ve1 = ids2
        .iter()
        .position(|&id| id == VISION_END_TOKEN_ID)
        .expect("first vision_end in 2-ref sequence");
    assert_eq!(
        &ids2[ve1..ve1 + 6],
        &[
            VISION_END_TOKEN_ID,
            366,
            1805,
            17,
            29,
            VISION_START_TOKEN_ID
        ],
        "ref-2 marker must tokenize as one segment `Ġ<`+`image`+`2`+`>`"
    );
    assert!(
        !ids2[..ve1 + 6].contains(&220),
        "bare `Ġ`(220) must not appear before the ref-2 vision_start"
    );
}
