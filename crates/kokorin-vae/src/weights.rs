use crate::error::VaeError;
use kokorin_gguf::safetensors::{
    SafeTensorsDtype, SafeTensorsFile, SafeTensorsMeta, SafeTensorsTensor,
};
use std::collections::HashMap;
use std::path::Path;

/// All 238 required BF16 keys for Qwen-Image-2.1 AutoencoderKL in Diffusers naming convention.
pub const VAE_KEYS_238: &[&str] = kokorin_gguf::testutil::VAE_KEYS_238;

/// 238 key mappings from original upstream VAE safetensors to Diffusers names.
pub const VAE_REMAP_PAIRS: &[(&str, &str)] = &[
    ("conv1.bias", "quant_conv.bias"),
    ("conv1.weight", "quant_conv.weight"),
    ("conv2.bias", "post_quant_conv.bias"),
    ("conv2.weight", "post_quant_conv.weight"),
    ("decoder.conv1.bias", "decoder.conv_in.bias"),
    ("decoder.conv1.weight", "decoder.conv_in.weight"),
    ("decoder.head.0.gamma", "decoder.norm_out.gamma"),
    ("decoder.head.2.bias", "decoder.conv_out.bias"),
    ("decoder.head.2.weight", "decoder.conv_out.weight"),
    (
        "decoder.middle.0.residual.0.gamma",
        "decoder.mid_block.resnets.0.norm1.gamma",
    ),
    (
        "decoder.middle.0.residual.2.bias",
        "decoder.mid_block.resnets.0.conv1.bias",
    ),
    (
        "decoder.middle.0.residual.2.weight",
        "decoder.mid_block.resnets.0.conv1.weight",
    ),
    (
        "decoder.middle.0.residual.3.gamma",
        "decoder.mid_block.resnets.0.norm2.gamma",
    ),
    (
        "decoder.middle.0.residual.6.bias",
        "decoder.mid_block.resnets.0.conv2.bias",
    ),
    (
        "decoder.middle.0.residual.6.weight",
        "decoder.mid_block.resnets.0.conv2.weight",
    ),
    (
        "decoder.middle.1.norm.gamma",
        "decoder.mid_block.attentions.0.norm.gamma",
    ),
    (
        "decoder.middle.1.proj.bias",
        "decoder.mid_block.attentions.0.proj.bias",
    ),
    (
        "decoder.middle.1.proj.weight",
        "decoder.mid_block.attentions.0.proj.weight",
    ),
    (
        "decoder.middle.1.to_qkv.bias",
        "decoder.mid_block.attentions.0.to_qkv.bias",
    ),
    (
        "decoder.middle.1.to_qkv.weight",
        "decoder.mid_block.attentions.0.to_qkv.weight",
    ),
    (
        "decoder.middle.2.residual.0.gamma",
        "decoder.mid_block.resnets.1.norm1.gamma",
    ),
    (
        "decoder.middle.2.residual.2.bias",
        "decoder.mid_block.resnets.1.conv1.bias",
    ),
    (
        "decoder.middle.2.residual.2.weight",
        "decoder.mid_block.resnets.1.conv1.weight",
    ),
    (
        "decoder.middle.2.residual.3.gamma",
        "decoder.mid_block.resnets.1.norm2.gamma",
    ),
    (
        "decoder.middle.2.residual.6.bias",
        "decoder.mid_block.resnets.1.conv2.bias",
    ),
    (
        "decoder.middle.2.residual.6.weight",
        "decoder.mid_block.resnets.1.conv2.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.0.residual.0.gamma",
        "decoder.up_blocks.0.resnets.0.norm1.gamma",
    ),
    (
        "decoder.upsamples.0.upsamples.0.residual.2.bias",
        "decoder.up_blocks.0.resnets.0.conv1.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.0.residual.2.weight",
        "decoder.up_blocks.0.resnets.0.conv1.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.0.residual.3.gamma",
        "decoder.up_blocks.0.resnets.0.norm2.gamma",
    ),
    (
        "decoder.upsamples.0.upsamples.0.residual.6.bias",
        "decoder.up_blocks.0.resnets.0.conv2.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.0.residual.6.weight",
        "decoder.up_blocks.0.resnets.0.conv2.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.1.residual.0.gamma",
        "decoder.up_blocks.0.resnets.1.norm1.gamma",
    ),
    (
        "decoder.upsamples.0.upsamples.1.residual.2.bias",
        "decoder.up_blocks.0.resnets.1.conv1.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.1.residual.2.weight",
        "decoder.up_blocks.0.resnets.1.conv1.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.1.residual.3.gamma",
        "decoder.up_blocks.0.resnets.1.norm2.gamma",
    ),
    (
        "decoder.upsamples.0.upsamples.1.residual.6.bias",
        "decoder.up_blocks.0.resnets.1.conv2.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.1.residual.6.weight",
        "decoder.up_blocks.0.resnets.1.conv2.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.2.residual.0.gamma",
        "decoder.up_blocks.0.resnets.2.norm1.gamma",
    ),
    (
        "decoder.upsamples.0.upsamples.2.residual.2.bias",
        "decoder.up_blocks.0.resnets.2.conv1.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.2.residual.2.weight",
        "decoder.up_blocks.0.resnets.2.conv1.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.2.residual.3.gamma",
        "decoder.up_blocks.0.resnets.2.norm2.gamma",
    ),
    (
        "decoder.upsamples.0.upsamples.2.residual.6.bias",
        "decoder.up_blocks.0.resnets.2.conv2.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.2.residual.6.weight",
        "decoder.up_blocks.0.resnets.2.conv2.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.3.resample.1.bias",
        "decoder.up_blocks.0.upsampler.resample.1.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.3.resample.1.weight",
        "decoder.up_blocks.0.upsampler.resample.1.weight",
    ),
    (
        "decoder.upsamples.0.upsamples.3.time_conv.bias",
        "decoder.up_blocks.0.upsampler.time_conv.bias",
    ),
    (
        "decoder.upsamples.0.upsamples.3.time_conv.weight",
        "decoder.up_blocks.0.upsampler.time_conv.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.0.residual.0.gamma",
        "decoder.up_blocks.1.resnets.0.norm1.gamma",
    ),
    (
        "decoder.upsamples.1.upsamples.0.residual.2.bias",
        "decoder.up_blocks.1.resnets.0.conv1.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.0.residual.2.weight",
        "decoder.up_blocks.1.resnets.0.conv1.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.0.residual.3.gamma",
        "decoder.up_blocks.1.resnets.0.norm2.gamma",
    ),
    (
        "decoder.upsamples.1.upsamples.0.residual.6.bias",
        "decoder.up_blocks.1.resnets.0.conv2.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.0.residual.6.weight",
        "decoder.up_blocks.1.resnets.0.conv2.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.1.residual.0.gamma",
        "decoder.up_blocks.1.resnets.1.norm1.gamma",
    ),
    (
        "decoder.upsamples.1.upsamples.1.residual.2.bias",
        "decoder.up_blocks.1.resnets.1.conv1.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.1.residual.2.weight",
        "decoder.up_blocks.1.resnets.1.conv1.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.1.residual.3.gamma",
        "decoder.up_blocks.1.resnets.1.norm2.gamma",
    ),
    (
        "decoder.upsamples.1.upsamples.1.residual.6.bias",
        "decoder.up_blocks.1.resnets.1.conv2.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.1.residual.6.weight",
        "decoder.up_blocks.1.resnets.1.conv2.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.2.residual.0.gamma",
        "decoder.up_blocks.1.resnets.2.norm1.gamma",
    ),
    (
        "decoder.upsamples.1.upsamples.2.residual.2.bias",
        "decoder.up_blocks.1.resnets.2.conv1.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.2.residual.2.weight",
        "decoder.up_blocks.1.resnets.2.conv1.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.2.residual.3.gamma",
        "decoder.up_blocks.1.resnets.2.norm2.gamma",
    ),
    (
        "decoder.upsamples.1.upsamples.2.residual.6.bias",
        "decoder.up_blocks.1.resnets.2.conv2.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.2.residual.6.weight",
        "decoder.up_blocks.1.resnets.2.conv2.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.3.resample.1.bias",
        "decoder.up_blocks.1.upsampler.resample.1.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.3.resample.1.weight",
        "decoder.up_blocks.1.upsampler.resample.1.weight",
    ),
    (
        "decoder.upsamples.1.upsamples.3.time_conv.bias",
        "decoder.up_blocks.1.upsampler.time_conv.bias",
    ),
    (
        "decoder.upsamples.1.upsamples.3.time_conv.weight",
        "decoder.up_blocks.1.upsampler.time_conv.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.0.residual.0.gamma",
        "decoder.up_blocks.2.resnets.0.norm1.gamma",
    ),
    (
        "decoder.upsamples.2.upsamples.0.residual.2.bias",
        "decoder.up_blocks.2.resnets.0.conv1.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.0.residual.2.weight",
        "decoder.up_blocks.2.resnets.0.conv1.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.0.residual.3.gamma",
        "decoder.up_blocks.2.resnets.0.norm2.gamma",
    ),
    (
        "decoder.upsamples.2.upsamples.0.residual.6.bias",
        "decoder.up_blocks.2.resnets.0.conv2.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.0.residual.6.weight",
        "decoder.up_blocks.2.resnets.0.conv2.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.0.shortcut.bias",
        "decoder.up_blocks.2.resnets.0.conv_shortcut.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.0.shortcut.weight",
        "decoder.up_blocks.2.resnets.0.conv_shortcut.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.1.residual.0.gamma",
        "decoder.up_blocks.2.resnets.1.norm1.gamma",
    ),
    (
        "decoder.upsamples.2.upsamples.1.residual.2.bias",
        "decoder.up_blocks.2.resnets.1.conv1.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.1.residual.2.weight",
        "decoder.up_blocks.2.resnets.1.conv1.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.1.residual.3.gamma",
        "decoder.up_blocks.2.resnets.1.norm2.gamma",
    ),
    (
        "decoder.upsamples.2.upsamples.1.residual.6.bias",
        "decoder.up_blocks.2.resnets.1.conv2.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.1.residual.6.weight",
        "decoder.up_blocks.2.resnets.1.conv2.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.2.residual.0.gamma",
        "decoder.up_blocks.2.resnets.2.norm1.gamma",
    ),
    (
        "decoder.upsamples.2.upsamples.2.residual.2.bias",
        "decoder.up_blocks.2.resnets.2.conv1.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.2.residual.2.weight",
        "decoder.up_blocks.2.resnets.2.conv1.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.2.residual.3.gamma",
        "decoder.up_blocks.2.resnets.2.norm2.gamma",
    ),
    (
        "decoder.upsamples.2.upsamples.2.residual.6.bias",
        "decoder.up_blocks.2.resnets.2.conv2.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.2.residual.6.weight",
        "decoder.up_blocks.2.resnets.2.conv2.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.3.resample.1.bias",
        "decoder.up_blocks.2.upsampler.resample.1.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.3.resample.1.weight",
        "decoder.up_blocks.2.upsampler.resample.1.weight",
    ),
    (
        "decoder.upsamples.2.upsamples.3.time_conv.bias",
        "decoder.up_blocks.2.upsampler.time_conv.bias",
    ),
    (
        "decoder.upsamples.2.upsamples.3.time_conv.weight",
        "decoder.up_blocks.2.upsampler.time_conv.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.0.residual.0.gamma",
        "decoder.up_blocks.3.resnets.0.norm1.gamma",
    ),
    (
        "decoder.upsamples.3.upsamples.0.residual.2.bias",
        "decoder.up_blocks.3.resnets.0.conv1.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.0.residual.2.weight",
        "decoder.up_blocks.3.resnets.0.conv1.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.0.residual.3.gamma",
        "decoder.up_blocks.3.resnets.0.norm2.gamma",
    ),
    (
        "decoder.upsamples.3.upsamples.0.residual.6.bias",
        "decoder.up_blocks.3.resnets.0.conv2.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.0.residual.6.weight",
        "decoder.up_blocks.3.resnets.0.conv2.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.0.shortcut.bias",
        "decoder.up_blocks.3.resnets.0.conv_shortcut.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.0.shortcut.weight",
        "decoder.up_blocks.3.resnets.0.conv_shortcut.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.1.residual.0.gamma",
        "decoder.up_blocks.3.resnets.1.norm1.gamma",
    ),
    (
        "decoder.upsamples.3.upsamples.1.residual.2.bias",
        "decoder.up_blocks.3.resnets.1.conv1.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.1.residual.2.weight",
        "decoder.up_blocks.3.resnets.1.conv1.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.1.residual.3.gamma",
        "decoder.up_blocks.3.resnets.1.norm2.gamma",
    ),
    (
        "decoder.upsamples.3.upsamples.1.residual.6.bias",
        "decoder.up_blocks.3.resnets.1.conv2.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.1.residual.6.weight",
        "decoder.up_blocks.3.resnets.1.conv2.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.2.residual.0.gamma",
        "decoder.up_blocks.3.resnets.2.norm1.gamma",
    ),
    (
        "decoder.upsamples.3.upsamples.2.residual.2.bias",
        "decoder.up_blocks.3.resnets.2.conv1.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.2.residual.2.weight",
        "decoder.up_blocks.3.resnets.2.conv1.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.2.residual.3.gamma",
        "decoder.up_blocks.3.resnets.2.norm2.gamma",
    ),
    (
        "decoder.upsamples.3.upsamples.2.residual.6.bias",
        "decoder.up_blocks.3.resnets.2.conv2.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.2.residual.6.weight",
        "decoder.up_blocks.3.resnets.2.conv2.weight",
    ),
    (
        "decoder.upsamples.3.upsamples.3.resample.1.bias",
        "decoder.up_blocks.3.upsampler.resample.1.bias",
    ),
    (
        "decoder.upsamples.3.upsamples.3.resample.1.weight",
        "decoder.up_blocks.3.upsampler.resample.1.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.0.residual.0.gamma",
        "decoder.up_blocks.4.resnets.0.norm1.gamma",
    ),
    (
        "decoder.upsamples.4.upsamples.0.residual.2.bias",
        "decoder.up_blocks.4.resnets.0.conv1.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.0.residual.2.weight",
        "decoder.up_blocks.4.resnets.0.conv1.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.0.residual.3.gamma",
        "decoder.up_blocks.4.resnets.0.norm2.gamma",
    ),
    (
        "decoder.upsamples.4.upsamples.0.residual.6.bias",
        "decoder.up_blocks.4.resnets.0.conv2.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.0.residual.6.weight",
        "decoder.up_blocks.4.resnets.0.conv2.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.0.shortcut.bias",
        "decoder.up_blocks.4.resnets.0.conv_shortcut.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.0.shortcut.weight",
        "decoder.up_blocks.4.resnets.0.conv_shortcut.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.1.residual.0.gamma",
        "decoder.up_blocks.4.resnets.1.norm1.gamma",
    ),
    (
        "decoder.upsamples.4.upsamples.1.residual.2.bias",
        "decoder.up_blocks.4.resnets.1.conv1.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.1.residual.2.weight",
        "decoder.up_blocks.4.resnets.1.conv1.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.1.residual.3.gamma",
        "decoder.up_blocks.4.resnets.1.norm2.gamma",
    ),
    (
        "decoder.upsamples.4.upsamples.1.residual.6.bias",
        "decoder.up_blocks.4.resnets.1.conv2.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.1.residual.6.weight",
        "decoder.up_blocks.4.resnets.1.conv2.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.2.residual.0.gamma",
        "decoder.up_blocks.4.resnets.2.norm1.gamma",
    ),
    (
        "decoder.upsamples.4.upsamples.2.residual.2.bias",
        "decoder.up_blocks.4.resnets.2.conv1.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.2.residual.2.weight",
        "decoder.up_blocks.4.resnets.2.conv1.weight",
    ),
    (
        "decoder.upsamples.4.upsamples.2.residual.3.gamma",
        "decoder.up_blocks.4.resnets.2.norm2.gamma",
    ),
    (
        "decoder.upsamples.4.upsamples.2.residual.6.bias",
        "decoder.up_blocks.4.resnets.2.conv2.bias",
    ),
    (
        "decoder.upsamples.4.upsamples.2.residual.6.weight",
        "decoder.up_blocks.4.resnets.2.conv2.weight",
    ),
    ("encoder.conv1.bias", "encoder.conv_in.bias"),
    ("encoder.conv1.weight", "encoder.conv_in.weight"),
    (
        "encoder.downsamples.0.downsamples.0.residual.0.gamma",
        "encoder.down_blocks.0.resnets.0.norm1.gamma",
    ),
    (
        "encoder.downsamples.0.downsamples.0.residual.2.bias",
        "encoder.down_blocks.0.resnets.0.conv1.bias",
    ),
    (
        "encoder.downsamples.0.downsamples.0.residual.2.weight",
        "encoder.down_blocks.0.resnets.0.conv1.weight",
    ),
    (
        "encoder.downsamples.0.downsamples.0.residual.3.gamma",
        "encoder.down_blocks.0.resnets.0.norm2.gamma",
    ),
    (
        "encoder.downsamples.0.downsamples.0.residual.6.bias",
        "encoder.down_blocks.0.resnets.0.conv2.bias",
    ),
    (
        "encoder.downsamples.0.downsamples.0.residual.6.weight",
        "encoder.down_blocks.0.resnets.0.conv2.weight",
    ),
    (
        "encoder.downsamples.0.downsamples.1.residual.0.gamma",
        "encoder.down_blocks.0.resnets.1.norm1.gamma",
    ),
    (
        "encoder.downsamples.0.downsamples.1.residual.2.bias",
        "encoder.down_blocks.0.resnets.1.conv1.bias",
    ),
    (
        "encoder.downsamples.0.downsamples.1.residual.2.weight",
        "encoder.down_blocks.0.resnets.1.conv1.weight",
    ),
    (
        "encoder.downsamples.0.downsamples.1.residual.3.gamma",
        "encoder.down_blocks.0.resnets.1.norm2.gamma",
    ),
    (
        "encoder.downsamples.0.downsamples.1.residual.6.bias",
        "encoder.down_blocks.0.resnets.1.conv2.bias",
    ),
    (
        "encoder.downsamples.0.downsamples.1.residual.6.weight",
        "encoder.down_blocks.0.resnets.1.conv2.weight",
    ),
    (
        "encoder.downsamples.0.downsamples.2.resample.1.bias",
        "encoder.down_blocks.0.downsampler.resample.1.bias",
    ),
    (
        "encoder.downsamples.0.downsamples.2.resample.1.weight",
        "encoder.down_blocks.0.downsampler.resample.1.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.0.residual.0.gamma",
        "encoder.down_blocks.1.resnets.0.norm1.gamma",
    ),
    (
        "encoder.downsamples.1.downsamples.0.residual.2.bias",
        "encoder.down_blocks.1.resnets.0.conv1.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.0.residual.2.weight",
        "encoder.down_blocks.1.resnets.0.conv1.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.0.residual.3.gamma",
        "encoder.down_blocks.1.resnets.0.norm2.gamma",
    ),
    (
        "encoder.downsamples.1.downsamples.0.residual.6.bias",
        "encoder.down_blocks.1.resnets.0.conv2.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.0.residual.6.weight",
        "encoder.down_blocks.1.resnets.0.conv2.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.0.shortcut.bias",
        "encoder.down_blocks.1.resnets.0.conv_shortcut.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.0.shortcut.weight",
        "encoder.down_blocks.1.resnets.0.conv_shortcut.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.1.residual.0.gamma",
        "encoder.down_blocks.1.resnets.1.norm1.gamma",
    ),
    (
        "encoder.downsamples.1.downsamples.1.residual.2.bias",
        "encoder.down_blocks.1.resnets.1.conv1.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.1.residual.2.weight",
        "encoder.down_blocks.1.resnets.1.conv1.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.1.residual.3.gamma",
        "encoder.down_blocks.1.resnets.1.norm2.gamma",
    ),
    (
        "encoder.downsamples.1.downsamples.1.residual.6.bias",
        "encoder.down_blocks.1.resnets.1.conv2.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.1.residual.6.weight",
        "encoder.down_blocks.1.resnets.1.conv2.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.2.resample.1.bias",
        "encoder.down_blocks.1.downsampler.resample.1.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.2.resample.1.weight",
        "encoder.down_blocks.1.downsampler.resample.1.weight",
    ),
    (
        "encoder.downsamples.1.downsamples.2.time_conv.bias",
        "encoder.down_blocks.1.downsampler.time_conv.bias",
    ),
    (
        "encoder.downsamples.1.downsamples.2.time_conv.weight",
        "encoder.down_blocks.1.downsampler.time_conv.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.0.residual.0.gamma",
        "encoder.down_blocks.2.resnets.0.norm1.gamma",
    ),
    (
        "encoder.downsamples.2.downsamples.0.residual.2.bias",
        "encoder.down_blocks.2.resnets.0.conv1.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.0.residual.2.weight",
        "encoder.down_blocks.2.resnets.0.conv1.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.0.residual.3.gamma",
        "encoder.down_blocks.2.resnets.0.norm2.gamma",
    ),
    (
        "encoder.downsamples.2.downsamples.0.residual.6.bias",
        "encoder.down_blocks.2.resnets.0.conv2.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.0.residual.6.weight",
        "encoder.down_blocks.2.resnets.0.conv2.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.0.shortcut.bias",
        "encoder.down_blocks.2.resnets.0.conv_shortcut.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.0.shortcut.weight",
        "encoder.down_blocks.2.resnets.0.conv_shortcut.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.1.residual.0.gamma",
        "encoder.down_blocks.2.resnets.1.norm1.gamma",
    ),
    (
        "encoder.downsamples.2.downsamples.1.residual.2.bias",
        "encoder.down_blocks.2.resnets.1.conv1.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.1.residual.2.weight",
        "encoder.down_blocks.2.resnets.1.conv1.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.1.residual.3.gamma",
        "encoder.down_blocks.2.resnets.1.norm2.gamma",
    ),
    (
        "encoder.downsamples.2.downsamples.1.residual.6.bias",
        "encoder.down_blocks.2.resnets.1.conv2.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.1.residual.6.weight",
        "encoder.down_blocks.2.resnets.1.conv2.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.2.resample.1.bias",
        "encoder.down_blocks.2.downsampler.resample.1.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.2.resample.1.weight",
        "encoder.down_blocks.2.downsampler.resample.1.weight",
    ),
    (
        "encoder.downsamples.2.downsamples.2.time_conv.bias",
        "encoder.down_blocks.2.downsampler.time_conv.bias",
    ),
    (
        "encoder.downsamples.2.downsamples.2.time_conv.weight",
        "encoder.down_blocks.2.downsampler.time_conv.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.0.residual.0.gamma",
        "encoder.down_blocks.3.resnets.0.norm1.gamma",
    ),
    (
        "encoder.downsamples.3.downsamples.0.residual.2.bias",
        "encoder.down_blocks.3.resnets.0.conv1.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.0.residual.2.weight",
        "encoder.down_blocks.3.resnets.0.conv1.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.0.residual.3.gamma",
        "encoder.down_blocks.3.resnets.0.norm2.gamma",
    ),
    (
        "encoder.downsamples.3.downsamples.0.residual.6.bias",
        "encoder.down_blocks.3.resnets.0.conv2.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.0.residual.6.weight",
        "encoder.down_blocks.3.resnets.0.conv2.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.0.shortcut.bias",
        "encoder.down_blocks.3.resnets.0.conv_shortcut.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.0.shortcut.weight",
        "encoder.down_blocks.3.resnets.0.conv_shortcut.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.1.residual.0.gamma",
        "encoder.down_blocks.3.resnets.1.norm1.gamma",
    ),
    (
        "encoder.downsamples.3.downsamples.1.residual.2.bias",
        "encoder.down_blocks.3.resnets.1.conv1.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.1.residual.2.weight",
        "encoder.down_blocks.3.resnets.1.conv1.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.1.residual.3.gamma",
        "encoder.down_blocks.3.resnets.1.norm2.gamma",
    ),
    (
        "encoder.downsamples.3.downsamples.1.residual.6.bias",
        "encoder.down_blocks.3.resnets.1.conv2.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.1.residual.6.weight",
        "encoder.down_blocks.3.resnets.1.conv2.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.2.resample.1.bias",
        "encoder.down_blocks.3.downsampler.resample.1.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.2.resample.1.weight",
        "encoder.down_blocks.3.downsampler.resample.1.weight",
    ),
    (
        "encoder.downsamples.3.downsamples.2.time_conv.bias",
        "encoder.down_blocks.3.downsampler.time_conv.bias",
    ),
    (
        "encoder.downsamples.3.downsamples.2.time_conv.weight",
        "encoder.down_blocks.3.downsampler.time_conv.weight",
    ),
    (
        "encoder.downsamples.4.downsamples.0.residual.0.gamma",
        "encoder.down_blocks.4.resnets.0.norm1.gamma",
    ),
    (
        "encoder.downsamples.4.downsamples.0.residual.2.bias",
        "encoder.down_blocks.4.resnets.0.conv1.bias",
    ),
    (
        "encoder.downsamples.4.downsamples.0.residual.2.weight",
        "encoder.down_blocks.4.resnets.0.conv1.weight",
    ),
    (
        "encoder.downsamples.4.downsamples.0.residual.3.gamma",
        "encoder.down_blocks.4.resnets.0.norm2.gamma",
    ),
    (
        "encoder.downsamples.4.downsamples.0.residual.6.bias",
        "encoder.down_blocks.4.resnets.0.conv2.bias",
    ),
    (
        "encoder.downsamples.4.downsamples.0.residual.6.weight",
        "encoder.down_blocks.4.resnets.0.conv2.weight",
    ),
    (
        "encoder.downsamples.4.downsamples.1.residual.0.gamma",
        "encoder.down_blocks.4.resnets.1.norm1.gamma",
    ),
    (
        "encoder.downsamples.4.downsamples.1.residual.2.bias",
        "encoder.down_blocks.4.resnets.1.conv1.bias",
    ),
    (
        "encoder.downsamples.4.downsamples.1.residual.2.weight",
        "encoder.down_blocks.4.resnets.1.conv1.weight",
    ),
    (
        "encoder.downsamples.4.downsamples.1.residual.3.gamma",
        "encoder.down_blocks.4.resnets.1.norm2.gamma",
    ),
    (
        "encoder.downsamples.4.downsamples.1.residual.6.bias",
        "encoder.down_blocks.4.resnets.1.conv2.bias",
    ),
    (
        "encoder.downsamples.4.downsamples.1.residual.6.weight",
        "encoder.down_blocks.4.resnets.1.conv2.weight",
    ),
    ("encoder.head.0.gamma", "encoder.norm_out.gamma"),
    ("encoder.head.2.bias", "encoder.conv_out.bias"),
    ("encoder.head.2.weight", "encoder.conv_out.weight"),
    (
        "encoder.middle.0.residual.0.gamma",
        "encoder.mid_block.resnets.0.norm1.gamma",
    ),
    (
        "encoder.middle.0.residual.2.bias",
        "encoder.mid_block.resnets.0.conv1.bias",
    ),
    (
        "encoder.middle.0.residual.2.weight",
        "encoder.mid_block.resnets.0.conv1.weight",
    ),
    (
        "encoder.middle.0.residual.3.gamma",
        "encoder.mid_block.resnets.0.norm2.gamma",
    ),
    (
        "encoder.middle.0.residual.6.bias",
        "encoder.mid_block.resnets.0.conv2.bias",
    ),
    (
        "encoder.middle.0.residual.6.weight",
        "encoder.mid_block.resnets.0.conv2.weight",
    ),
    (
        "encoder.middle.1.norm.gamma",
        "encoder.mid_block.attentions.0.norm.gamma",
    ),
    (
        "encoder.middle.1.proj.bias",
        "encoder.mid_block.attentions.0.proj.bias",
    ),
    (
        "encoder.middle.1.proj.weight",
        "encoder.mid_block.attentions.0.proj.weight",
    ),
    (
        "encoder.middle.1.to_qkv.bias",
        "encoder.mid_block.attentions.0.to_qkv.bias",
    ),
    (
        "encoder.middle.1.to_qkv.weight",
        "encoder.mid_block.attentions.0.to_qkv.weight",
    ),
    (
        "encoder.middle.2.residual.0.gamma",
        "encoder.mid_block.resnets.1.norm1.gamma",
    ),
    (
        "encoder.middle.2.residual.2.bias",
        "encoder.mid_block.resnets.1.conv1.bias",
    ),
    (
        "encoder.middle.2.residual.2.weight",
        "encoder.mid_block.resnets.1.conv1.weight",
    ),
    (
        "encoder.middle.2.residual.3.gamma",
        "encoder.mid_block.resnets.1.norm2.gamma",
    ),
    (
        "encoder.middle.2.residual.6.bias",
        "encoder.mid_block.resnets.1.conv2.bias",
    ),
    (
        "encoder.middle.2.residual.6.weight",
        "encoder.mid_block.resnets.1.conv2.weight",
    ),
];

/// Remaps an original upstream VAE tensor key to its canonical diffusers name.
/// If the key is already a diffusers name or unknown, returns `name` as-is.
pub fn remap_vae_key(name: &str) -> &str {
    if let Ok(idx) = VAE_REMAP_PAIRS.binary_search_by_key(&name, |&(orig, _)| orig) {
        VAE_REMAP_PAIRS[idx].1
    } else {
        name
    }
}

/// A loaded VAE tensor dequantized to fp32 with temporal squeeze applied.
#[derive(Clone, Debug)]
pub struct VaeTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl VaeTensor {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn n_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// In-memory repository of all 238 VAE weights.
#[derive(Clone, Debug)]
pub struct VaeWeights {
    tensors: HashMap<String, VaeTensor>,
}

impl VaeWeights {
    /// Loads weights from a safetensors file on disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, VaeError> {
        let file = SafeTensorsFile::open(path.as_ref())?;
        Self::from_safetensors(&file)
    }

    /// Loads weights from a memory-mapped SafeTensorsFile.
    ///
    /// Automatically remaps raw upstream keys to canonical diffusers names.
    pub fn from_safetensors(file: &SafeTensorsFile) -> Result<Self, VaeError> {
        let mut tensors = HashMap::with_capacity(file.meta().tensor_count());
        for name in file.meta().names() {
            let tensor = file.tensor(name)?;
            let canonical_name = remap_vae_key(name);
            let mut vae_tensor = Self::convert_tensor(&tensor)?;
            vae_tensor.name = canonical_name.to_string();
            tensors.insert(canonical_name.to_string(), vae_tensor);
        }

        for &key in VAE_KEYS_238 {
            if !tensors.contains_key(key) {
                return Err(VaeError::MissingKey(key.to_string()));
            }
        }

        Ok(Self { tensors })
    }

    /// Loads weights from a raw safetensors byte slice (e.g. from in-memory test generators).
    ///
    /// Automatically remaps raw upstream keys to canonical diffusers names.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VaeError> {
        let meta = SafeTensorsMeta::parse(bytes)?;
        let names: Vec<String> = meta.names().map(str::to_string).collect();
        let mut tensors = HashMap::with_capacity(meta.tensor_count());
        for name in names {
            let tensor = meta.tensor(bytes, &name)?;
            let canonical_name = remap_vae_key(&name);
            let mut vae_tensor = Self::convert_tensor(&tensor)?;
            vae_tensor.name = canonical_name.to_string();
            tensors.insert(canonical_name.to_string(), vae_tensor);
        }

        for &key in VAE_KEYS_238 {
            if !tensors.contains_key(key) {
                return Err(VaeError::MissingKey(key.to_string()));
            }
        }

        Ok(Self { tensors })
    }

    fn convert_tensor(tensor: &SafeTensorsTensor<'_>) -> Result<VaeTensor, VaeError> {
        // VAE weights policy: the VAE safetensors file is BF16-only,
        // checked per entry — the gguf reader accepts F16/F32 for LoRA
        // files, so the policy lives here.
        let dtype = tensor.dtype();
        if dtype != SafeTensorsDtype::Bf16 {
            return Err(VaeError::UnsupportedDtype {
                key: tensor.name().to_string(),
                found: format!("{dtype:?}"),
            });
        }
        let orig_shape = tensor.shape();
        // Temporal squeeze: 5D (out, in, 1, kh, kw) -> 4D (out, in, kh, kw)
        let shape: Vec<usize> = if orig_shape.len() == 5 && orig_shape[2] == 1 {
            vec![
                orig_shape[0] as usize,
                orig_shape[1] as usize,
                orig_shape[3] as usize,
                orig_shape[4] as usize,
            ]
        } else {
            orig_shape.iter().map(|&d| d as usize).collect()
        };

        let data = tensor.dequant_f32();
        let expected_elems: usize = shape.iter().product();
        if data.len() != expected_elems {
            return Err(VaeError::InvalidShape {
                key: tensor.name().to_string(),
                expected: format!("{expected_elems} elements"),
                actual: format!("{} elements", data.len()),
            });
        }

        Ok(VaeTensor {
            name: tensor.name().to_string(),
            shape,
            data,
        })
    }

    /// Returns a reference to a tensor by name, or `Err(VaeError::MissingKey)` if not found.
    pub fn get(&self, key: &str) -> Result<&VaeTensor, VaeError> {
        self.tensors
            .get(key)
            .ok_or_else(|| VaeError::MissingKey(key.to_string()))
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &VaeTensor)> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }
}
