//! Test-only GGUF and safetensors model generators.
//! Builds synthetic in-memory files so unit tests never need real weights —
//! golden model output stays out of the repo.

use half::f16;
use serde_json::json;

pub const VAE_KEYS_238: &[&str] = &[
    "decoder.conv_in.bias",
    "decoder.conv_in.weight",
    "decoder.conv_out.bias",
    "decoder.conv_out.weight",
    "decoder.mid_block.attentions.0.norm.gamma",
    "decoder.mid_block.attentions.0.proj.bias",
    "decoder.mid_block.attentions.0.proj.weight",
    "decoder.mid_block.attentions.0.to_qkv.bias",
    "decoder.mid_block.attentions.0.to_qkv.weight",
    "decoder.mid_block.resnets.0.conv1.bias",
    "decoder.mid_block.resnets.0.conv1.weight",
    "decoder.mid_block.resnets.0.conv2.bias",
    "decoder.mid_block.resnets.0.conv2.weight",
    "decoder.mid_block.resnets.0.norm1.gamma",
    "decoder.mid_block.resnets.0.norm2.gamma",
    "decoder.mid_block.resnets.1.conv1.bias",
    "decoder.mid_block.resnets.1.conv1.weight",
    "decoder.mid_block.resnets.1.conv2.bias",
    "decoder.mid_block.resnets.1.conv2.weight",
    "decoder.mid_block.resnets.1.norm1.gamma",
    "decoder.mid_block.resnets.1.norm2.gamma",
    "decoder.norm_out.gamma",
    "decoder.up_blocks.0.resnets.0.conv1.bias",
    "decoder.up_blocks.0.resnets.0.conv1.weight",
    "decoder.up_blocks.0.resnets.0.conv2.bias",
    "decoder.up_blocks.0.resnets.0.conv2.weight",
    "decoder.up_blocks.0.resnets.0.norm1.gamma",
    "decoder.up_blocks.0.resnets.0.norm2.gamma",
    "decoder.up_blocks.0.resnets.1.conv1.bias",
    "decoder.up_blocks.0.resnets.1.conv1.weight",
    "decoder.up_blocks.0.resnets.1.conv2.bias",
    "decoder.up_blocks.0.resnets.1.conv2.weight",
    "decoder.up_blocks.0.resnets.1.norm1.gamma",
    "decoder.up_blocks.0.resnets.1.norm2.gamma",
    "decoder.up_blocks.0.resnets.2.conv1.bias",
    "decoder.up_blocks.0.resnets.2.conv1.weight",
    "decoder.up_blocks.0.resnets.2.conv2.bias",
    "decoder.up_blocks.0.resnets.2.conv2.weight",
    "decoder.up_blocks.0.resnets.2.norm1.gamma",
    "decoder.up_blocks.0.resnets.2.norm2.gamma",
    "decoder.up_blocks.0.upsampler.resample.1.bias",
    "decoder.up_blocks.0.upsampler.resample.1.weight",
    "decoder.up_blocks.0.upsampler.time_conv.bias",
    "decoder.up_blocks.0.upsampler.time_conv.weight",
    "decoder.up_blocks.1.resnets.0.conv1.bias",
    "decoder.up_blocks.1.resnets.0.conv1.weight",
    "decoder.up_blocks.1.resnets.0.conv2.bias",
    "decoder.up_blocks.1.resnets.0.conv2.weight",
    "decoder.up_blocks.1.resnets.0.norm1.gamma",
    "decoder.up_blocks.1.resnets.0.norm2.gamma",
    "decoder.up_blocks.1.resnets.1.conv1.bias",
    "decoder.up_blocks.1.resnets.1.conv1.weight",
    "decoder.up_blocks.1.resnets.1.conv2.bias",
    "decoder.up_blocks.1.resnets.1.conv2.weight",
    "decoder.up_blocks.1.resnets.1.norm1.gamma",
    "decoder.up_blocks.1.resnets.1.norm2.gamma",
    "decoder.up_blocks.1.resnets.2.conv1.bias",
    "decoder.up_blocks.1.resnets.2.conv1.weight",
    "decoder.up_blocks.1.resnets.2.conv2.bias",
    "decoder.up_blocks.1.resnets.2.conv2.weight",
    "decoder.up_blocks.1.resnets.2.norm1.gamma",
    "decoder.up_blocks.1.resnets.2.norm2.gamma",
    "decoder.up_blocks.1.upsampler.resample.1.bias",
    "decoder.up_blocks.1.upsampler.resample.1.weight",
    "decoder.up_blocks.1.upsampler.time_conv.bias",
    "decoder.up_blocks.1.upsampler.time_conv.weight",
    "decoder.up_blocks.2.resnets.0.conv1.bias",
    "decoder.up_blocks.2.resnets.0.conv1.weight",
    "decoder.up_blocks.2.resnets.0.conv2.bias",
    "decoder.up_blocks.2.resnets.0.conv2.weight",
    "decoder.up_blocks.2.resnets.0.conv_shortcut.bias",
    "decoder.up_blocks.2.resnets.0.conv_shortcut.weight",
    "decoder.up_blocks.2.resnets.0.norm1.gamma",
    "decoder.up_blocks.2.resnets.0.norm2.gamma",
    "decoder.up_blocks.2.resnets.1.conv1.bias",
    "decoder.up_blocks.2.resnets.1.conv1.weight",
    "decoder.up_blocks.2.resnets.1.conv2.bias",
    "decoder.up_blocks.2.resnets.1.conv2.weight",
    "decoder.up_blocks.2.resnets.1.norm1.gamma",
    "decoder.up_blocks.2.resnets.1.norm2.gamma",
    "decoder.up_blocks.2.resnets.2.conv1.bias",
    "decoder.up_blocks.2.resnets.2.conv1.weight",
    "decoder.up_blocks.2.resnets.2.conv2.bias",
    "decoder.up_blocks.2.resnets.2.conv2.weight",
    "decoder.up_blocks.2.resnets.2.norm1.gamma",
    "decoder.up_blocks.2.resnets.2.norm2.gamma",
    "decoder.up_blocks.2.upsampler.resample.1.bias",
    "decoder.up_blocks.2.upsampler.resample.1.weight",
    "decoder.up_blocks.2.upsampler.time_conv.bias",
    "decoder.up_blocks.2.upsampler.time_conv.weight",
    "decoder.up_blocks.3.resnets.0.conv1.bias",
    "decoder.up_blocks.3.resnets.0.conv1.weight",
    "decoder.up_blocks.3.resnets.0.conv2.bias",
    "decoder.up_blocks.3.resnets.0.conv2.weight",
    "decoder.up_blocks.3.resnets.0.conv_shortcut.bias",
    "decoder.up_blocks.3.resnets.0.conv_shortcut.weight",
    "decoder.up_blocks.3.resnets.0.norm1.gamma",
    "decoder.up_blocks.3.resnets.0.norm2.gamma",
    "decoder.up_blocks.3.resnets.1.conv1.bias",
    "decoder.up_blocks.3.resnets.1.conv1.weight",
    "decoder.up_blocks.3.resnets.1.conv2.bias",
    "decoder.up_blocks.3.resnets.1.conv2.weight",
    "decoder.up_blocks.3.resnets.1.norm1.gamma",
    "decoder.up_blocks.3.resnets.1.norm2.gamma",
    "decoder.up_blocks.3.resnets.2.conv1.bias",
    "decoder.up_blocks.3.resnets.2.conv1.weight",
    "decoder.up_blocks.3.resnets.2.conv2.bias",
    "decoder.up_blocks.3.resnets.2.conv2.weight",
    "decoder.up_blocks.3.resnets.2.norm1.gamma",
    "decoder.up_blocks.3.resnets.2.norm2.gamma",
    "decoder.up_blocks.3.upsampler.resample.1.bias",
    "decoder.up_blocks.3.upsampler.resample.1.weight",
    "decoder.up_blocks.4.resnets.0.conv1.bias",
    "decoder.up_blocks.4.resnets.0.conv1.weight",
    "decoder.up_blocks.4.resnets.0.conv2.bias",
    "decoder.up_blocks.4.resnets.0.conv2.weight",
    "decoder.up_blocks.4.resnets.0.conv_shortcut.bias",
    "decoder.up_blocks.4.resnets.0.conv_shortcut.weight",
    "decoder.up_blocks.4.resnets.0.norm1.gamma",
    "decoder.up_blocks.4.resnets.0.norm2.gamma",
    "decoder.up_blocks.4.resnets.1.conv1.bias",
    "decoder.up_blocks.4.resnets.1.conv1.weight",
    "decoder.up_blocks.4.resnets.1.conv2.bias",
    "decoder.up_blocks.4.resnets.1.conv2.weight",
    "decoder.up_blocks.4.resnets.1.norm1.gamma",
    "decoder.up_blocks.4.resnets.1.norm2.gamma",
    "decoder.up_blocks.4.resnets.2.conv1.bias",
    "decoder.up_blocks.4.resnets.2.conv1.weight",
    "decoder.up_blocks.4.resnets.2.conv2.bias",
    "decoder.up_blocks.4.resnets.2.conv2.weight",
    "decoder.up_blocks.4.resnets.2.norm1.gamma",
    "decoder.up_blocks.4.resnets.2.norm2.gamma",
    "encoder.conv_in.bias",
    "encoder.conv_in.weight",
    "encoder.conv_out.bias",
    "encoder.conv_out.weight",
    "encoder.down_blocks.0.downsampler.resample.1.bias",
    "encoder.down_blocks.0.downsampler.resample.1.weight",
    "encoder.down_blocks.0.resnets.0.conv1.bias",
    "encoder.down_blocks.0.resnets.0.conv1.weight",
    "encoder.down_blocks.0.resnets.0.conv2.bias",
    "encoder.down_blocks.0.resnets.0.conv2.weight",
    "encoder.down_blocks.0.resnets.0.norm1.gamma",
    "encoder.down_blocks.0.resnets.0.norm2.gamma",
    "encoder.down_blocks.0.resnets.1.conv1.bias",
    "encoder.down_blocks.0.resnets.1.conv1.weight",
    "encoder.down_blocks.0.resnets.1.conv2.bias",
    "encoder.down_blocks.0.resnets.1.conv2.weight",
    "encoder.down_blocks.0.resnets.1.norm1.gamma",
    "encoder.down_blocks.0.resnets.1.norm2.gamma",
    "encoder.down_blocks.1.downsampler.resample.1.bias",
    "encoder.down_blocks.1.downsampler.resample.1.weight",
    "encoder.down_blocks.1.downsampler.time_conv.bias",
    "encoder.down_blocks.1.downsampler.time_conv.weight",
    "encoder.down_blocks.1.resnets.0.conv1.bias",
    "encoder.down_blocks.1.resnets.0.conv1.weight",
    "encoder.down_blocks.1.resnets.0.conv2.bias",
    "encoder.down_blocks.1.resnets.0.conv2.weight",
    "encoder.down_blocks.1.resnets.0.conv_shortcut.bias",
    "encoder.down_blocks.1.resnets.0.conv_shortcut.weight",
    "encoder.down_blocks.1.resnets.0.norm1.gamma",
    "encoder.down_blocks.1.resnets.0.norm2.gamma",
    "encoder.down_blocks.1.resnets.1.conv1.bias",
    "encoder.down_blocks.1.resnets.1.conv1.weight",
    "encoder.down_blocks.1.resnets.1.conv2.bias",
    "encoder.down_blocks.1.resnets.1.conv2.weight",
    "encoder.down_blocks.1.resnets.1.norm1.gamma",
    "encoder.down_blocks.1.resnets.1.norm2.gamma",
    "encoder.down_blocks.2.downsampler.resample.1.bias",
    "encoder.down_blocks.2.downsampler.resample.1.weight",
    "encoder.down_blocks.2.downsampler.time_conv.bias",
    "encoder.down_blocks.2.downsampler.time_conv.weight",
    "encoder.down_blocks.2.resnets.0.conv1.bias",
    "encoder.down_blocks.2.resnets.0.conv1.weight",
    "encoder.down_blocks.2.resnets.0.conv2.bias",
    "encoder.down_blocks.2.resnets.0.conv2.weight",
    "encoder.down_blocks.2.resnets.0.conv_shortcut.bias",
    "encoder.down_blocks.2.resnets.0.conv_shortcut.weight",
    "encoder.down_blocks.2.resnets.0.norm1.gamma",
    "encoder.down_blocks.2.resnets.0.norm2.gamma",
    "encoder.down_blocks.2.resnets.1.conv1.bias",
    "encoder.down_blocks.2.resnets.1.conv1.weight",
    "encoder.down_blocks.2.resnets.1.conv2.bias",
    "encoder.down_blocks.2.resnets.1.conv2.weight",
    "encoder.down_blocks.2.resnets.1.norm1.gamma",
    "encoder.down_blocks.2.resnets.1.norm2.gamma",
    "encoder.down_blocks.3.downsampler.resample.1.bias",
    "encoder.down_blocks.3.downsampler.resample.1.weight",
    "encoder.down_blocks.3.downsampler.time_conv.bias",
    "encoder.down_blocks.3.downsampler.time_conv.weight",
    "encoder.down_blocks.3.resnets.0.conv1.bias",
    "encoder.down_blocks.3.resnets.0.conv1.weight",
    "encoder.down_blocks.3.resnets.0.conv2.bias",
    "encoder.down_blocks.3.resnets.0.conv2.weight",
    "encoder.down_blocks.3.resnets.0.conv_shortcut.bias",
    "encoder.down_blocks.3.resnets.0.conv_shortcut.weight",
    "encoder.down_blocks.3.resnets.0.norm1.gamma",
    "encoder.down_blocks.3.resnets.0.norm2.gamma",
    "encoder.down_blocks.3.resnets.1.conv1.bias",
    "encoder.down_blocks.3.resnets.1.conv1.weight",
    "encoder.down_blocks.3.resnets.1.conv2.bias",
    "encoder.down_blocks.3.resnets.1.conv2.weight",
    "encoder.down_blocks.3.resnets.1.norm1.gamma",
    "encoder.down_blocks.3.resnets.1.norm2.gamma",
    "encoder.down_blocks.4.resnets.0.conv1.bias",
    "encoder.down_blocks.4.resnets.0.conv1.weight",
    "encoder.down_blocks.4.resnets.0.conv2.bias",
    "encoder.down_blocks.4.resnets.0.conv2.weight",
    "encoder.down_blocks.4.resnets.0.norm1.gamma",
    "encoder.down_blocks.4.resnets.0.norm2.gamma",
    "encoder.down_blocks.4.resnets.1.conv1.bias",
    "encoder.down_blocks.4.resnets.1.conv1.weight",
    "encoder.down_blocks.4.resnets.1.conv2.bias",
    "encoder.down_blocks.4.resnets.1.conv2.weight",
    "encoder.down_blocks.4.resnets.1.norm1.gamma",
    "encoder.down_blocks.4.resnets.1.norm2.gamma",
    "encoder.mid_block.attentions.0.norm.gamma",
    "encoder.mid_block.attentions.0.proj.bias",
    "encoder.mid_block.attentions.0.proj.weight",
    "encoder.mid_block.attentions.0.to_qkv.bias",
    "encoder.mid_block.attentions.0.to_qkv.weight",
    "encoder.mid_block.resnets.0.conv1.bias",
    "encoder.mid_block.resnets.0.conv1.weight",
    "encoder.mid_block.resnets.0.conv2.bias",
    "encoder.mid_block.resnets.0.conv2.weight",
    "encoder.mid_block.resnets.0.norm1.gamma",
    "encoder.mid_block.resnets.0.norm2.gamma",
    "encoder.mid_block.resnets.1.conv1.bias",
    "encoder.mid_block.resnets.1.conv1.weight",
    "encoder.mid_block.resnets.1.conv2.bias",
    "encoder.mid_block.resnets.1.conv2.weight",
    "encoder.mid_block.resnets.1.norm1.gamma",
    "encoder.mid_block.resnets.1.norm2.gamma",
    "encoder.norm_out.gamma",
    "post_quant_conv.bias",
    "post_quant_conv.weight",
    "quant_conv.bias",
    "quant_conv.weight",
];

pub const VAE_RAW_UPSTREAM_KEYS_238: &[&str] = &[
    "conv1.bias",
    "conv1.weight",
    "conv2.bias",
    "conv2.weight",
    "decoder.conv1.bias",
    "decoder.conv1.weight",
    "decoder.head.0.gamma",
    "decoder.head.2.bias",
    "decoder.head.2.weight",
    "decoder.middle.0.residual.0.gamma",
    "decoder.middle.0.residual.2.bias",
    "decoder.middle.0.residual.2.weight",
    "decoder.middle.0.residual.3.gamma",
    "decoder.middle.0.residual.6.bias",
    "decoder.middle.0.residual.6.weight",
    "decoder.middle.1.norm.gamma",
    "decoder.middle.1.proj.bias",
    "decoder.middle.1.proj.weight",
    "decoder.middle.1.to_qkv.bias",
    "decoder.middle.1.to_qkv.weight",
    "decoder.middle.2.residual.0.gamma",
    "decoder.middle.2.residual.2.bias",
    "decoder.middle.2.residual.2.weight",
    "decoder.middle.2.residual.3.gamma",
    "decoder.middle.2.residual.6.bias",
    "decoder.middle.2.residual.6.weight",
    "decoder.upsamples.0.upsamples.0.residual.0.gamma",
    "decoder.upsamples.0.upsamples.0.residual.2.bias",
    "decoder.upsamples.0.upsamples.0.residual.2.weight",
    "decoder.upsamples.0.upsamples.0.residual.3.gamma",
    "decoder.upsamples.0.upsamples.0.residual.6.bias",
    "decoder.upsamples.0.upsamples.0.residual.6.weight",
    "decoder.upsamples.0.upsamples.1.residual.0.gamma",
    "decoder.upsamples.0.upsamples.1.residual.2.bias",
    "decoder.upsamples.0.upsamples.1.residual.2.weight",
    "decoder.upsamples.0.upsamples.1.residual.3.gamma",
    "decoder.upsamples.0.upsamples.1.residual.6.bias",
    "decoder.upsamples.0.upsamples.1.residual.6.weight",
    "decoder.upsamples.0.upsamples.2.residual.0.gamma",
    "decoder.upsamples.0.upsamples.2.residual.2.bias",
    "decoder.upsamples.0.upsamples.2.residual.2.weight",
    "decoder.upsamples.0.upsamples.2.residual.3.gamma",
    "decoder.upsamples.0.upsamples.2.residual.6.bias",
    "decoder.upsamples.0.upsamples.2.residual.6.weight",
    "decoder.upsamples.0.upsamples.3.resample.1.bias",
    "decoder.upsamples.0.upsamples.3.resample.1.weight",
    "decoder.upsamples.0.upsamples.3.time_conv.bias",
    "decoder.upsamples.0.upsamples.3.time_conv.weight",
    "decoder.upsamples.1.upsamples.0.residual.0.gamma",
    "decoder.upsamples.1.upsamples.0.residual.2.bias",
    "decoder.upsamples.1.upsamples.0.residual.2.weight",
    "decoder.upsamples.1.upsamples.0.residual.3.gamma",
    "decoder.upsamples.1.upsamples.0.residual.6.bias",
    "decoder.upsamples.1.upsamples.0.residual.6.weight",
    "decoder.upsamples.1.upsamples.1.residual.0.gamma",
    "decoder.upsamples.1.upsamples.1.residual.2.bias",
    "decoder.upsamples.1.upsamples.1.residual.2.weight",
    "decoder.upsamples.1.upsamples.1.residual.3.gamma",
    "decoder.upsamples.1.upsamples.1.residual.6.bias",
    "decoder.upsamples.1.upsamples.1.residual.6.weight",
    "decoder.upsamples.1.upsamples.2.residual.0.gamma",
    "decoder.upsamples.1.upsamples.2.residual.2.bias",
    "decoder.upsamples.1.upsamples.2.residual.2.weight",
    "decoder.upsamples.1.upsamples.2.residual.3.gamma",
    "decoder.upsamples.1.upsamples.2.residual.6.bias",
    "decoder.upsamples.1.upsamples.2.residual.6.weight",
    "decoder.upsamples.1.upsamples.3.resample.1.bias",
    "decoder.upsamples.1.upsamples.3.resample.1.weight",
    "decoder.upsamples.1.upsamples.3.time_conv.bias",
    "decoder.upsamples.1.upsamples.3.time_conv.weight",
    "decoder.upsamples.2.upsamples.0.residual.0.gamma",
    "decoder.upsamples.2.upsamples.0.residual.2.bias",
    "decoder.upsamples.2.upsamples.0.residual.2.weight",
    "decoder.upsamples.2.upsamples.0.residual.3.gamma",
    "decoder.upsamples.2.upsamples.0.residual.6.bias",
    "decoder.upsamples.2.upsamples.0.residual.6.weight",
    "decoder.upsamples.2.upsamples.0.shortcut.bias",
    "decoder.upsamples.2.upsamples.0.shortcut.weight",
    "decoder.upsamples.2.upsamples.1.residual.0.gamma",
    "decoder.upsamples.2.upsamples.1.residual.2.bias",
    "decoder.upsamples.2.upsamples.1.residual.2.weight",
    "decoder.upsamples.2.upsamples.1.residual.3.gamma",
    "decoder.upsamples.2.upsamples.1.residual.6.bias",
    "decoder.upsamples.2.upsamples.1.residual.6.weight",
    "decoder.upsamples.2.upsamples.2.residual.0.gamma",
    "decoder.upsamples.2.upsamples.2.residual.2.bias",
    "decoder.upsamples.2.upsamples.2.residual.2.weight",
    "decoder.upsamples.2.upsamples.2.residual.3.gamma",
    "decoder.upsamples.2.upsamples.2.residual.6.bias",
    "decoder.upsamples.2.upsamples.2.residual.6.weight",
    "decoder.upsamples.2.upsamples.3.resample.1.bias",
    "decoder.upsamples.2.upsamples.3.resample.1.weight",
    "decoder.upsamples.2.upsamples.3.time_conv.bias",
    "decoder.upsamples.2.upsamples.3.time_conv.weight",
    "decoder.upsamples.3.upsamples.0.residual.0.gamma",
    "decoder.upsamples.3.upsamples.0.residual.2.bias",
    "decoder.upsamples.3.upsamples.0.residual.2.weight",
    "decoder.upsamples.3.upsamples.0.residual.3.gamma",
    "decoder.upsamples.3.upsamples.0.residual.6.bias",
    "decoder.upsamples.3.upsamples.0.residual.6.weight",
    "decoder.upsamples.3.upsamples.0.shortcut.bias",
    "decoder.upsamples.3.upsamples.0.shortcut.weight",
    "decoder.upsamples.3.upsamples.1.residual.0.gamma",
    "decoder.upsamples.3.upsamples.1.residual.2.bias",
    "decoder.upsamples.3.upsamples.1.residual.2.weight",
    "decoder.upsamples.3.upsamples.1.residual.3.gamma",
    "decoder.upsamples.3.upsamples.1.residual.6.bias",
    "decoder.upsamples.3.upsamples.1.residual.6.weight",
    "decoder.upsamples.3.upsamples.2.residual.0.gamma",
    "decoder.upsamples.3.upsamples.2.residual.2.bias",
    "decoder.upsamples.3.upsamples.2.residual.2.weight",
    "decoder.upsamples.3.upsamples.2.residual.3.gamma",
    "decoder.upsamples.3.upsamples.2.residual.6.bias",
    "decoder.upsamples.3.upsamples.2.residual.6.weight",
    "decoder.upsamples.3.upsamples.3.resample.1.bias",
    "decoder.upsamples.3.upsamples.3.resample.1.weight",
    "decoder.upsamples.4.upsamples.0.residual.0.gamma",
    "decoder.upsamples.4.upsamples.0.residual.2.bias",
    "decoder.upsamples.4.upsamples.0.residual.2.weight",
    "decoder.upsamples.4.upsamples.0.residual.3.gamma",
    "decoder.upsamples.4.upsamples.0.residual.6.bias",
    "decoder.upsamples.4.upsamples.0.residual.6.weight",
    "decoder.upsamples.4.upsamples.0.shortcut.bias",
    "decoder.upsamples.4.upsamples.0.shortcut.weight",
    "decoder.upsamples.4.upsamples.1.residual.0.gamma",
    "decoder.upsamples.4.upsamples.1.residual.2.bias",
    "decoder.upsamples.4.upsamples.1.residual.2.weight",
    "decoder.upsamples.4.upsamples.1.residual.3.gamma",
    "decoder.upsamples.4.upsamples.1.residual.6.bias",
    "decoder.upsamples.4.upsamples.1.residual.6.weight",
    "decoder.upsamples.4.upsamples.2.residual.0.gamma",
    "decoder.upsamples.4.upsamples.2.residual.2.bias",
    "decoder.upsamples.4.upsamples.2.residual.2.weight",
    "decoder.upsamples.4.upsamples.2.residual.3.gamma",
    "decoder.upsamples.4.upsamples.2.residual.6.bias",
    "decoder.upsamples.4.upsamples.2.residual.6.weight",
    "encoder.conv1.bias",
    "encoder.conv1.weight",
    "encoder.downsamples.0.downsamples.0.residual.0.gamma",
    "encoder.downsamples.0.downsamples.0.residual.2.bias",
    "encoder.downsamples.0.downsamples.0.residual.2.weight",
    "encoder.downsamples.0.downsamples.0.residual.3.gamma",
    "encoder.downsamples.0.downsamples.0.residual.6.bias",
    "encoder.downsamples.0.downsamples.0.residual.6.weight",
    "encoder.downsamples.0.downsamples.1.residual.0.gamma",
    "encoder.downsamples.0.downsamples.1.residual.2.bias",
    "encoder.downsamples.0.downsamples.1.residual.2.weight",
    "encoder.downsamples.0.downsamples.1.residual.3.gamma",
    "encoder.downsamples.0.downsamples.1.residual.6.bias",
    "encoder.downsamples.0.downsamples.1.residual.6.weight",
    "encoder.downsamples.0.downsamples.2.resample.1.bias",
    "encoder.downsamples.0.downsamples.2.resample.1.weight",
    "encoder.downsamples.1.downsamples.0.residual.0.gamma",
    "encoder.downsamples.1.downsamples.0.residual.2.bias",
    "encoder.downsamples.1.downsamples.0.residual.2.weight",
    "encoder.downsamples.1.downsamples.0.residual.3.gamma",
    "encoder.downsamples.1.downsamples.0.residual.6.bias",
    "encoder.downsamples.1.downsamples.0.residual.6.weight",
    "encoder.downsamples.1.downsamples.0.shortcut.bias",
    "encoder.downsamples.1.downsamples.0.shortcut.weight",
    "encoder.downsamples.1.downsamples.1.residual.0.gamma",
    "encoder.downsamples.1.downsamples.1.residual.2.bias",
    "encoder.downsamples.1.downsamples.1.residual.2.weight",
    "encoder.downsamples.1.downsamples.1.residual.3.gamma",
    "encoder.downsamples.1.downsamples.1.residual.6.bias",
    "encoder.downsamples.1.downsamples.1.residual.6.weight",
    "encoder.downsamples.1.downsamples.2.resample.1.bias",
    "encoder.downsamples.1.downsamples.2.resample.1.weight",
    "encoder.downsamples.1.downsamples.2.time_conv.bias",
    "encoder.downsamples.1.downsamples.2.time_conv.weight",
    "encoder.downsamples.2.downsamples.0.residual.0.gamma",
    "encoder.downsamples.2.downsamples.0.residual.2.bias",
    "encoder.downsamples.2.downsamples.0.residual.2.weight",
    "encoder.downsamples.2.downsamples.0.residual.3.gamma",
    "encoder.downsamples.2.downsamples.0.residual.6.bias",
    "encoder.downsamples.2.downsamples.0.residual.6.weight",
    "encoder.downsamples.2.downsamples.0.shortcut.bias",
    "encoder.downsamples.2.downsamples.0.shortcut.weight",
    "encoder.downsamples.2.downsamples.1.residual.0.gamma",
    "encoder.downsamples.2.downsamples.1.residual.2.bias",
    "encoder.downsamples.2.downsamples.1.residual.2.weight",
    "encoder.downsamples.2.downsamples.1.residual.3.gamma",
    "encoder.downsamples.2.downsamples.1.residual.6.bias",
    "encoder.downsamples.2.downsamples.1.residual.6.weight",
    "encoder.downsamples.2.downsamples.2.resample.1.bias",
    "encoder.downsamples.2.downsamples.2.resample.1.weight",
    "encoder.downsamples.2.downsamples.2.time_conv.bias",
    "encoder.downsamples.2.downsamples.2.time_conv.weight",
    "encoder.downsamples.3.downsamples.0.residual.0.gamma",
    "encoder.downsamples.3.downsamples.0.residual.2.bias",
    "encoder.downsamples.3.downsamples.0.residual.2.weight",
    "encoder.downsamples.3.downsamples.0.residual.3.gamma",
    "encoder.downsamples.3.downsamples.0.residual.6.bias",
    "encoder.downsamples.3.downsamples.0.residual.6.weight",
    "encoder.downsamples.3.downsamples.0.shortcut.bias",
    "encoder.downsamples.3.downsamples.0.shortcut.weight",
    "encoder.downsamples.3.downsamples.1.residual.0.gamma",
    "encoder.downsamples.3.downsamples.1.residual.2.bias",
    "encoder.downsamples.3.downsamples.1.residual.2.weight",
    "encoder.downsamples.3.downsamples.1.residual.3.gamma",
    "encoder.downsamples.3.downsamples.1.residual.6.bias",
    "encoder.downsamples.3.downsamples.1.residual.6.weight",
    "encoder.downsamples.3.downsamples.2.resample.1.bias",
    "encoder.downsamples.3.downsamples.2.resample.1.weight",
    "encoder.downsamples.3.downsamples.2.time_conv.bias",
    "encoder.downsamples.3.downsamples.2.time_conv.weight",
    "encoder.downsamples.4.downsamples.0.residual.0.gamma",
    "encoder.downsamples.4.downsamples.0.residual.2.bias",
    "encoder.downsamples.4.downsamples.0.residual.2.weight",
    "encoder.downsamples.4.downsamples.0.residual.3.gamma",
    "encoder.downsamples.4.downsamples.0.residual.6.bias",
    "encoder.downsamples.4.downsamples.0.residual.6.weight",
    "encoder.downsamples.4.downsamples.1.residual.0.gamma",
    "encoder.downsamples.4.downsamples.1.residual.2.bias",
    "encoder.downsamples.4.downsamples.1.residual.2.weight",
    "encoder.downsamples.4.downsamples.1.residual.3.gamma",
    "encoder.downsamples.4.downsamples.1.residual.6.bias",
    "encoder.downsamples.4.downsamples.1.residual.6.weight",
    "encoder.head.0.gamma",
    "encoder.head.2.bias",
    "encoder.head.2.weight",
    "encoder.middle.0.residual.0.gamma",
    "encoder.middle.0.residual.2.bias",
    "encoder.middle.0.residual.2.weight",
    "encoder.middle.0.residual.3.gamma",
    "encoder.middle.0.residual.6.bias",
    "encoder.middle.0.residual.6.weight",
    "encoder.middle.1.norm.gamma",
    "encoder.middle.1.proj.bias",
    "encoder.middle.1.proj.weight",
    "encoder.middle.1.to_qkv.bias",
    "encoder.middle.1.to_qkv.weight",
    "encoder.middle.2.residual.0.gamma",
    "encoder.middle.2.residual.2.bias",
    "encoder.middle.2.residual.2.weight",
    "encoder.middle.2.residual.3.gamma",
    "encoder.middle.2.residual.6.bias",
    "encoder.middle.2.residual.6.weight",
];

#[derive(Clone, Debug, PartialEq)]
pub enum GgufKvValue {
    U32(u32),
    F32(f32),
    String(String),
    ArrStr(Vec<String>),
    ArrU32(Vec<u32>),
}

#[derive(Clone, Debug)]
pub struct RawTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype_id: u32,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct GgufBuilder {
    kvs: Vec<(String, GgufKvValue)>,
    tensors: Vec<RawTensor>,
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn kv_u32(mut self, key: &str, value: u32) -> Self {
        self.kvs.push((key.to_owned(), GgufKvValue::U32(value)));
        self
    }

    pub fn kv_f32(mut self, key: &str, value: f32) -> Self {
        self.kvs.push((key.to_owned(), GgufKvValue::F32(value)));
        self
    }

    pub fn kv_str(mut self, key: &str, value: &str) -> Self {
        self.kvs
            .push((key.to_owned(), GgufKvValue::String(value.to_owned())));
        self
    }

    pub fn kv_arr_str<S: AsRef<str>>(mut self, key: &str, values: &[S]) -> Self {
        let strings: Vec<String> = values.iter().map(|s| s.as_ref().to_owned()).collect();
        self.kvs
            .push((key.to_owned(), GgufKvValue::ArrStr(strings)));
        self
    }

    pub fn kv_arr_u32(mut self, key: &str, values: &[u32]) -> Self {
        self.kvs
            .push((key.to_owned(), GgufKvValue::ArrU32(values.to_vec())));
        self
    }

    /// `dims` are GGUF-order (innermost-first), as stored in the file.
    pub fn tensor(mut self, name: &str, dims: &[u64], dtype_id: u32, data: Vec<u8>) -> Self {
        self.tensors.push(RawTensor {
            name: name.to_owned(),
            dims: dims.to_vec(),
            dtype_id,
            data,
        });
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let n_kv = self.kvs.len() as u64;
        let alignment: u64 = self
            .kvs
            .iter()
            .find(|(key, _)| key == "general.alignment")
            .and_then(|(_, val)| match val {
                GgufKvValue::U32(v) => Some(u64::from(*v)),
                _ => None,
            })
            .unwrap_or(32)
            .max(32);

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());

        for (key, val) in &self.kvs {
            write_string(&mut out, key);
            match val {
                GgufKvValue::U32(v) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                GgufKvValue::F32(v) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                GgufKvValue::String(v) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_string(&mut out, v);
                }
                GgufKvValue::ArrStr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        write_string(&mut out, s);
                    }
                }
                GgufKvValue::ArrU32(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }

        let mut offset: u64 = 0;
        for tensor in &self.tensors {
            write_string(&mut out, &tensor.name);
            out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dim in &tensor.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&tensor.dtype_id.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += tensor.data.len() as u64;
        }

        while !(out.len() as u64).is_multiple_of(alignment) {
            out.push(0);
        }
        for tensor in &self.tensors {
            out.extend_from_slice(&tensor.data);
        }
        out
    }
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// f16 bits of an f32-exact value, little-endian.
pub fn f16_bits(value: f32) -> [u8; 2] {
    f16::from_f32(value).to_le_bytes()
}

/// bf16 bits of an f32-exact value, little-endian.
pub fn bf16_bits(value: f32) -> [u8; 2] {
    ((value.to_bits() >> 16) as u16).to_le_bytes()
}

/// One Q8_0 superblock: f16 scale + 32 signed payload bytes.
pub fn q8_0_bytes(scale: f32, values: &[i8]) -> Vec<u8> {
    assert_eq!(values.len(), 32);
    let mut out = Vec::with_capacity(34);
    out.extend_from_slice(&f16_bits(scale));
    out.extend(values.iter().map(|v| *v as u8));
    out
}

/// One Q4_0 block (18 bytes, 32 elements): f16 scale + 16 packed nibble bytes.
/// `values` must contain 32 values in range `[-8, 7]`.
pub fn q4_0_bytes(scale: f32, values: &[i8]) -> Vec<u8> {
    assert_eq!(values.len(), 32);
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&f16_bits(scale));
    for j in 0..16 {
        let v0 = (values[j] + 8) as u8;
        let v1 = (values[j + 16] + 8) as u8;
        assert!(v0 < 16 && v1 < 16, "value out of range [-8, 7]");
        out.push(v0 | (v1 << 4));
    }
    out
}

/// Deterministic non-zero bf16 payload for a synthetic weight of `count`
/// elements (a zero-weight fixture makes parity
/// tests numerically vacuous). Values stay in `[-0.05, 0.045]` so a full
/// forward pass over synthetic weights cannot overflow bf16.
fn dit_linear_payload(name: &str, count: usize) -> Vec<u8> {
    let salt = name
        .bytes()
        .fold(7u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = ((i as u32).wrapping_add(salt) % 10) as f32 * 0.01 - 0.05;
        out.extend_from_slice(&bf16_bits(v));
    }
    out
}

/// Deterministic non-zero bf16 payload for a synthetic norm vector.
/// Values stay in `[1.0, 1.4]`: the zero-centered `text_norm` effective scale
/// (`weight + 1`) remains positive, and plain QK norms stay near 1.
fn dit_norm_payload(count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        out.extend_from_slice(&bf16_bits(1.0 + (i % 5) as f32 * 0.1));
    }
    out
}

/// Builds a deterministic, **non-zero** Qwen-Image-2.1 DiT GGUF file with the
/// full parity tensor inventory (`general.architecture = qwen21_image`):
/// every non-block projection and, per block, the `transformer_blocks.N.*`
/// set with 128-element
/// `attn.norm_q/norm_k` vectors.
///
/// All tensors are BF16 (id 30); GGUF stored dims are reversed relative to
/// torch `[out, in]`, matching real converted files. `head_dim` is
/// `hidden_dim / num_heads`.
pub fn create_dummy_dit_gguf(
    num_blocks: usize,
    hidden_dim: usize,
    num_heads: usize,
    intermediate_dim: usize,
    in_channels: usize,
) -> Vec<u8> {
    build_dummy_dit_gguf(
        num_blocks,
        hidden_dim,
        num_heads,
        intermediate_dim,
        in_channels,
        crate::GgmlDType::BF16,
    )
}

/// Same file with the 7 per-block GEMM matrices stored as Q8_0 (the two QK
/// norms stay bf16, like real converted files): the fixture for
/// Q8-resident loading (`memory.dit_weight_residency = "q8"`) and its
/// parity tests. Each 32-element superblock quantizes the same
/// deterministic payload the bf16 builder writes.
pub fn create_dummy_dit_gguf_q8_blocks(
    num_blocks: usize,
    hidden_dim: usize,
    num_heads: usize,
    intermediate_dim: usize,
    in_channels: usize,
) -> Vec<u8> {
    build_dummy_dit_gguf(
        num_blocks,
        hidden_dim,
        num_heads,
        intermediate_dim,
        in_channels,
        crate::GgmlDType::Q8_0,
    )
}

/// Q8_0 payload for `count` elements: per 32-element superblock an f16 scale
/// (`max|v| / 127`) plus the rounded i8 codes of the deterministic linear
/// payload — the lossy inverse of the CPU `dequant_q8_0` block format.
fn q8_0_quantized_payload(name: &str, count: usize) -> Vec<u8> {
    assert!(count.is_multiple_of(32), "Q8_0 payload must fill blocks");
    let salt = name
        .bytes()
        .fold(7u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
    let value = |i: usize| ((i as u32).wrapping_add(salt) % 10) as f32 * 0.01 - 0.05;
    let mut out = Vec::with_capacity(count / 32 * 34);
    for block in 0..count / 32 {
        let values: Vec<f32> = (0..32).map(|j| value(block * 32 + j)).collect();
        let max_abs = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        out.extend_from_slice(&f16_bits(scale));
        for v in values {
            let q = (v / scale).round().clamp(-127.0, 127.0);
            out.push(q as i8 as u8);
        }
    }
    out
}

fn build_dummy_dit_gguf(
    num_blocks: usize,
    hidden_dim: usize,
    num_heads: usize,
    intermediate_dim: usize,
    in_channels: usize,
    block_dtype: crate::GgmlDType,
) -> Vec<u8> {
    assert!(num_heads > 0 && hidden_dim.is_multiple_of(num_heads));
    let h = hidden_dim as u64;
    let c = in_channels as u64;
    let i = intermediate_dim as u64;
    let head_dim = hidden_dim / num_heads;
    let bf16 = 30u32;

    let linear = |name: &str, count: usize| dit_linear_payload(name, count);
    let block_linear = |name: &str, count: usize| {
        if block_dtype == crate::GgmlDType::Q8_0 {
            q8_0_quantized_payload(name, count)
        } else {
            dit_linear_payload(name, count)
        }
    };

    let mut builder = GgufBuilder::new()
        .kv_str("general.architecture", "qwen21_image")
        .kv_u32("qwen21_image.block_count", num_blocks as u32);

    // Non-block projections: torch [out, in] → GGUF stored dims [in, out].
    builder = builder
        .tensor(
            "img_in.weight",
            &[c, h],
            bf16,
            linear("img_in.weight", hidden_dim * in_channels),
        )
        .tensor(
            "txt_in.text_norm.weight",
            &[h],
            bf16,
            dit_norm_payload(hidden_dim),
        )
        .tensor(
            "txt_in.in_layer.weight",
            &[h, h],
            bf16,
            linear("txt_in.in_layer.weight", hidden_dim * hidden_dim),
        )
        .tensor(
            "txt_in.out_layer.weight",
            &[h, h],
            bf16,
            linear("txt_in.out_layer.weight", hidden_dim * hidden_dim),
        )
        .tensor(
            "time_text_embed.timestep_embedder.linear_1.weight",
            &[256, h],
            bf16,
            linear(
                "time_text_embed.timestep_embedder.linear_1.weight",
                hidden_dim * 256,
            ),
        )
        .tensor(
            "time_text_embed.timestep_embedder.linear_2.weight",
            &[h, h],
            bf16,
            linear(
                "time_text_embed.timestep_embedder.linear_2.weight",
                hidden_dim * hidden_dim,
            ),
        )
        .tensor(
            "modulation.1.weight",
            &[h, 4 * h],
            bf16,
            linear("modulation.1.weight", 4 * hidden_dim * hidden_dim),
        )
        .tensor(
            "norm_out.linear.weight",
            &[h, h],
            bf16,
            linear("norm_out.linear.weight", hidden_dim * hidden_dim),
        )
        .tensor(
            "proj_out.weight",
            &[h, c],
            bf16,
            linear("proj_out.weight", in_channels * hidden_dim),
        );

    for b in 0..num_blocks {
        let p = format!("transformer_blocks.{b}");
        let norm = dit_norm_payload(head_dim);
        builder = builder
            .tensor(
                &format!("{p}.attn.norm_q.weight"),
                &[head_dim as u64],
                bf16,
                norm.clone(),
            )
            .tensor(
                &format!("{p}.attn.norm_k.weight"),
                &[head_dim as u64],
                bf16,
                norm.clone(),
            )
            .tensor(
                &format!("{p}.attn.to_q.weight"),
                &[h, h],
                block_dtype.id(),
                block_linear(&format!("{p}.attn.to_q.weight"), hidden_dim * hidden_dim),
            )
            .tensor(
                &format!("{p}.attn.to_k.weight"),
                &[h, h],
                block_dtype.id(),
                block_linear(&format!("{p}.attn.to_k.weight"), hidden_dim * hidden_dim),
            )
            .tensor(
                &format!("{p}.attn.to_v.weight"),
                &[h, h],
                block_dtype.id(),
                block_linear(&format!("{p}.attn.to_v.weight"), hidden_dim * hidden_dim),
            )
            .tensor(
                &format!("{p}.attn.to_out.0.weight"),
                &[h, h],
                block_dtype.id(),
                block_linear(
                    &format!("{p}.attn.to_out.0.weight"),
                    hidden_dim * hidden_dim,
                ),
            )
            .tensor(
                &format!("{p}.img_mlp.gate_layer.weight"),
                &[h, i],
                block_dtype.id(),
                block_linear(
                    &format!("{p}.img_mlp.gate_layer.weight"),
                    intermediate_dim * hidden_dim,
                ),
            )
            .tensor(
                &format!("{p}.img_mlp.proj.weight"),
                &[h, i],
                block_dtype.id(),
                block_linear(
                    &format!("{p}.img_mlp.proj.weight"),
                    intermediate_dim * hidden_dim,
                ),
            )
            .tensor(
                &format!("{p}.img_mlp.out.weight"),
                &[i, h],
                block_dtype.id(),
                block_linear(
                    &format!("{p}.img_mlp.out.weight"),
                    hidden_dim * intermediate_dim,
                ),
            );
    }

    builder.build()
}

/// Builds a minimal Text Encoder GGUF file with tokenizer / chat template metadata,
/// `token_embd.weight`, and transformer block linears (strictly NO `output.weight` or `lm_head`).
pub fn create_dummy_encoder_gguf(
    vocab_size: usize,
    hidden_dim: usize,
    num_layers: usize,
) -> Vec<u8> {
    let tokens: Vec<String> = (0..vocab_size).map(|i| format!("<token_{i}>")).collect();
    let token_refs: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();

    let h = hidden_dim as u64;
    let v = vocab_size as u64;
    let head_dim = if h >= 128 && h.is_multiple_of(128) {
        128
    } else {
        h
    };
    let num_heads = (h / head_dim).max(1);

    let mut builder = GgufBuilder::new()
        .kv_str("general.architecture", "qwen2")
        .kv_u32("qwen2.block_count", num_layers as u32)
        .kv_u32("qwen2.embedding_length", hidden_dim as u32)
        .kv_u32("qwen2.attention.head_count", num_heads as u32)
        .kv_u32("qwen2.attention.head_count_kv", num_heads as u32)
        .kv_u32("qwen2.attention.key_length", head_dim as u32)
        .kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("qwen2.rope.freq_base", 5000000.0)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str(
            "tokenizer.chat_template",
            "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        )
        .kv_arr_str("tokenizer.ggml.tokens", &token_refs);

    let one_bf16 = bf16_bits(1.0);
    let embd_payload: Vec<u8> = (0..(h * v))
        .flat_map(|i| bf16_bits(((i % 7) as f32 + 1.0) * 0.1))
        .collect();
    let linear_payload = vec![0u8; (h * h * 2) as usize];
    let norm_payload: Vec<u8> = (0..h).flat_map(|_| one_bf16).collect();
    let qk_norm_payload: Vec<u8> = (0..head_dim).flat_map(|_| one_bf16).collect();

    builder = builder.tensor("token_embd.weight", &[h, v], 30, embd_payload);

    for i in 0..num_layers {
        builder = builder
            .tensor(
                &format!("blk.{i}.attn_norm.weight"),
                &[h],
                30,
                norm_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.attn_q.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.attn_k.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.attn_v.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.attn_out.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.attn_q_norm.weight"),
                &[head_dim],
                30,
                qk_norm_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.attn_k_norm.weight"),
                &[head_dim],
                30,
                qk_norm_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.ffn_norm.weight"),
                &[h],
                30,
                norm_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.ffn_gate.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.ffn_up.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            )
            .tensor(
                &format!("blk.{i}.ffn_down.weight"),
                &[h, h],
                30,
                linear_payload.clone(),
            );
    }

    builder = builder.tensor("output_norm.weight", &[h], 30, norm_payload);

    // Note: strictly NO `output.weight` or `lm_head.weight` in DiT files
    builder.build()
}

/// Builds a minimal mmproj GGUF file with `v.patch_embed.weight`, `v.deepstack.*`, and `v.merger.weight`.
pub fn create_dummy_mmproj_gguf(hidden_dim: usize) -> Vec<u8> {
    let h = hidden_dim as u64;
    let linear_payload = vec![0u8; (h * h * 2) as usize];

    GgufBuilder::new()
        .kv_str("general.architecture", "clip")
        .tensor("v.patch_embed.weight", &[h, h], 30, linear_payload.clone())
        .tensor("v.deepstack.0.weight", &[h, h], 30, linear_payload.clone())
        .tensor("v.deepstack.1.weight", &[h, h], 30, linear_payload.clone())
        .tensor("v.deepstack.2.weight", &[h, h], 30, linear_payload.clone())
        .tensor("v.merger.weight", &[h, h], 30, linear_payload)
        .build()
}

/// Builds a minimal LoRA GGUF file with `lora_a` and `lora_b` adapters.
pub fn create_dummy_lora_gguf() -> Vec<u8> {
    let in_dim = 16u64;
    let rank = 4u64;
    let a_payload = vec![0u8; (in_dim * rank * 2) as usize];
    let b_payload = vec![0u8; (rank * in_dim * 2) as usize];

    GgufBuilder::new()
        .kv_str("general.architecture", "lora")
        .kv_f32("lora.alpha", 16.0)
        .tensor(
            "blk.0.attn_q.weight.lora_a",
            &[in_dim, rank],
            30,
            a_payload.clone(),
        )
        .tensor(
            "blk.0.attn_q.weight.lora_b",
            &[rank, in_dim],
            30,
            b_payload.clone(),
        )
        .tensor("blk.0.attn_v.weight.lora_a", &[in_dim, rank], 30, a_payload)
        .tensor("blk.0.attn_v.weight.lora_b", &[rank, in_dim], 30, b_payload)
        .build()
}

/// Builds a minimal safetensors byte image containing exactly 238 BF16 keys of AutoencoderKLQwenImage21.
pub fn create_dummy_vae_safetensors() -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut payload = Vec::with_capacity(VAE_KEYS_238.len() * 4);
    for name in VAE_KEYS_238 {
        let start = payload.len();
        // 2 BF16 elements (0x3F80 is 1.0 in BF16)
        payload.extend_from_slice(&0x3F80u16.to_le_bytes());
        payload.extend_from_slice(&0x4000u16.to_le_bytes());
        let end = payload.len();

        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": "BF16",
                "shape": [2],
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_string(&header)
        .expect("serialize safetensors header")
        .into_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

/// Builds a minimal safetensors byte image containing exactly 238 BF16 raw upstream keys of AutoencoderKLQwenImage21.
pub fn create_dummy_raw_upstream_vae_safetensors() -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

    let mut payload = Vec::with_capacity(VAE_RAW_UPSTREAM_KEYS_238.len() * 4);
    for name in VAE_RAW_UPSTREAM_KEYS_238 {
        let start = payload.len();
        // 2 BF16 elements (0x3F80 is 1.0 in BF16, 0x4000 is 2.0 in BF16)
        payload.extend_from_slice(&0x3F80u16.to_le_bytes());
        payload.extend_from_slice(&0x4000u16.to_le_bytes());
        let end = payload.len();

        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": "BF16",
                "shape": [2],
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_string(&header)
        .expect("serialize safetensors header")
        .into_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::{GgufFile, GgufMeta};
    use crate::safetensors::{SafeTensorsFile, SafeTensorsMeta};
    use std::io::Write;

    #[test]
    fn test_dummy_dit_gguf() {
        let bytes = create_dummy_dit_gguf(2, 16, 2, 32, 4);
        let meta = GgufMeta::parse(&bytes).expect("parse DiT GGUF");
        assert_eq!(
            meta.metadata("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap(),
            "qwen21_image"
        );
        assert_eq!(
            meta.metadata("qwen21_image.block_count")
                .and_then(|v| v.as_u64())
                .unwrap(),
            2
        );
        // 9 non-block tensors + 2 * 9 block tensors = 27 tensors
        assert_eq!(meta.tensor_count(), 27);
        assert!(meta.find("img_in.weight").is_some());
        assert!(meta.find("txt_in.text_norm.weight").is_some());
        assert!(meta.find("txt_in.in_layer.weight").is_some());
        assert!(meta.find("txt_in.out_layer.weight").is_some());
        assert!(meta
            .find("time_text_embed.timestep_embedder.linear_1.weight")
            .is_some());
        assert!(meta
            .find("time_text_embed.timestep_embedder.linear_2.weight")
            .is_some());
        assert!(meta.find("modulation.1.weight").is_some());
        assert!(meta.find("norm_out.linear.weight").is_some());
        assert!(meta.find("proj_out.weight").is_some());
        assert!(meta
            .find("transformer_blocks.0.attn.norm_q.weight")
            .is_some());
        assert!(meta
            .find("transformer_blocks.1.attn.to_out.0.weight")
            .is_some());
        assert!(meta
            .find("transformer_blocks.1.img_mlp.out.weight")
            .is_some());

        // Test reading through GgufFile via NamedTempFile
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        let file = GgufFile::open(tmp.path()).expect("open GgufFile");
        assert_eq!(file.meta().tensor_count(), 27);
        let t = file.tensor("img_in.weight").expect("find tensor");
        assert_eq!(t.info.dims_gguf, vec![4, 16]);
        // Payloads are deterministic and non-zero.
        let deq = t.dequant_f32().expect("dequant img_in");
        assert!(deq.iter().any(|&v| v != 0.0), "weights must be non-zero");
        let q0 = file
            .tensor("transformer_blocks.0.attn.to_q.weight")
            .expect("find to_q")
            .dequant_f32()
            .expect("dequant to_q");
        let q1 = file
            .tensor("transformer_blocks.1.attn.to_q.weight")
            .expect("find to_q 1")
            .dequant_f32()
            .expect("dequant to_q 1");
        assert!(q0 != q1, "blocks must not share an identical payload");
    }

    #[test]
    fn test_dummy_encoder_gguf() {
        let bytes = create_dummy_encoder_gguf(100, 32, 2);
        let meta = GgufMeta::parse(&bytes).expect("parse Encoder GGUF");
        assert_eq!(
            meta.metadata("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap(),
            "qwen2"
        );
        assert_eq!(
            meta.metadata("qwen2.block_count")
                .and_then(|v| v.as_u64())
                .unwrap(),
            2
        );
        assert_eq!(
            meta.metadata("qwen2.embedding_length")
                .and_then(|v| v.as_u64())
                .unwrap(),
            32
        );
        assert!(meta.metadata("tokenizer.chat_template").is_some());
        assert!(meta.metadata("tokenizer.ggml.tokens").is_some());

        // 1 token_embd + 2 * 11 block tensors + 1 output_norm = 24 tensors
        assert_eq!(meta.tensor_count(), 24);
        assert!(meta.find("token_embd.weight").is_some());
        assert!(meta.find("blk.0.attn_q.weight").is_some());
        assert!(meta.find("blk.0.attn_q_norm.weight").is_some());
        assert!(meta.find("blk.0.attn_k_norm.weight").is_some());
        assert!(meta.find("blk.1.ffn_norm.weight").is_some());
        assert!(meta.find("output_norm.weight").is_some());

        // Strictly verify NO output.weight or lm_head.weight
        assert!(meta.find("output.weight").is_none());
        assert!(meta.find("lm_head.weight").is_none());
    }

    #[test]
    fn test_dummy_mmproj_gguf() {
        let bytes = create_dummy_mmproj_gguf(16);
        let meta = GgufMeta::parse(&bytes).expect("parse mmproj GGUF");
        assert_eq!(
            meta.metadata("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap(),
            "clip"
        );
        assert_eq!(meta.tensor_count(), 5);
        assert!(meta.find("v.patch_embed.weight").is_some());
        assert!(meta.find("v.deepstack.0.weight").is_some());
        assert!(meta.find("v.deepstack.1.weight").is_some());
        assert!(meta.find("v.deepstack.2.weight").is_some());
        assert!(meta.find("v.merger.weight").is_some());
    }

    #[test]
    fn test_dummy_lora_gguf() {
        let bytes = create_dummy_lora_gguf();
        let meta = GgufMeta::parse(&bytes).expect("parse LoRA GGUF");
        assert_eq!(
            meta.metadata("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap(),
            "lora"
        );
        assert_eq!(
            meta.metadata("lora.alpha")
                .and_then(|v| v.as_f64())
                .unwrap(),
            16.0
        );
        assert_eq!(meta.tensor_count(), 4);
        assert!(meta.find("blk.0.attn_q.weight.lora_a").is_some());
        assert!(meta.find("blk.0.attn_q.weight.lora_b").is_some());
        assert!(meta.find("blk.0.attn_v.weight.lora_a").is_some());
        assert!(meta.find("blk.0.attn_v.weight.lora_b").is_some());
    }

    #[test]
    fn test_dummy_vae_safetensors_has_238_bf16_keys() {
        let bytes = create_dummy_vae_safetensors();
        let meta = SafeTensorsMeta::parse(&bytes).expect("parse VAE safetensors");
        assert_eq!(meta.tensor_count(), 238);

        // Check that all 238 keys are present, in BF16, and accessible
        for name in VAE_KEYS_238 {
            let entry = meta
                .find(name)
                .unwrap_or_else(|| panic!("missing key {name}"));
            assert_eq!(entry.shape, vec![2]);
            let tensor = meta.tensor(&bytes, name).expect("load tensor");
            assert_eq!(tensor.n_elements(), 2);
            assert_eq!(tensor.shape(), &[2]);
            let f32_vals = tensor.dequant_f32();
            assert_eq!(f32_vals.len(), 2);
            assert_eq!(f32_vals[0], 1.0);
            assert_eq!(f32_vals[1], 2.0);
        }

        // Verify disk file opening via SafeTensorsFile
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        let file = SafeTensorsFile::open(tmp.path()).expect("open SafeTensorsFile");
        assert_eq!(file.meta().tensor_count(), 238);
        assert!(file.tensor("quant_conv.weight").is_ok());
        assert!(file.tensor("post_quant_conv.weight").is_ok());
    }
    #[test]
    fn test_dummy_raw_upstream_vae_safetensors_has_238_bf16_keys() {
        let bytes = create_dummy_raw_upstream_vae_safetensors();
        let meta = SafeTensorsMeta::parse(&bytes).expect("parse raw upstream VAE safetensors");
        assert_eq!(meta.tensor_count(), 238);
        assert!(meta.find("conv1.weight").is_some());
        assert!(meta.find("decoder.head.2.weight").is_some());
    }
}
