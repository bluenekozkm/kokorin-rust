use crate::error::EncoderError;
use kokorin_gguf::GgufTensor;

/// Dequantizes only the rows requested by `token_ids` from the GGUF embedding tensor
/// before gathering them into the output embedding buffer.
///
/// In Qwen-Image-2.1 / Qwen3-VL:
/// - Gathering raw quantized weights is undefined and error-prone.
/// - Materializing the full ~150k vocab embedding table would cost GiBs of host memory.
/// - We dequantize strictly on-the-fly, one row per token.
pub fn dequant_and_gather_rows(
    embedding_tensor: &GgufTensor<'_>,
    token_ids: &[u32],
) -> Result<Vec<f32>, EncoderError> {
    let row_len = embedding_tensor.info.row_len_elements() as usize;
    let n_rows_total = embedding_tensor.info.n_rows();

    let mut out = Vec::with_capacity(token_ids.len() * row_len);

    for &tok_id in token_ids {
        if u64::from(tok_id) >= n_rows_total {
            return Err(EncoderError::InvalidTokenSequence(format!(
                "token_id {tok_id} out of bounds for vocab size {n_rows_total}"
            )));
        }

        // Dequantize strictly this single row without touching the rest of the table
        let row_f32 = embedding_tensor
            .dequant_rows_f32(u64::from(tok_id), 1)
            .map_err(EncoderError::GgufError)?;

        out.extend_from_slice(&row_f32);
    }

    Ok(out)
}
