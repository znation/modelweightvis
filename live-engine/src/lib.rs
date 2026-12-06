//! The engine behind `modelweightvis --live`, shared by the native binary and
//! the browser build.
//!
//! Per token, a dense decoder (Llama / Mistral / Qwen2 / Qwen3) runs one
//! forward pass and one hand-derived backward pass on
//! `target = logit(chosen) − logit(runner-up)`, and sums every weight's
//! first-order importance `W_ij · x_j · δ_i` into display bins. [`gpu`] does
//! this in WebGPU compute shaders through wgpu, so the same kernels run on
//! Metal, Vulkan and DirectX 12 natively and on WebGPU in the browser
//! ([`web`]). The rest is target-independent: the config, the bin layout,
//! sampling, the tokenizer glue and the frame codec.

pub mod bins;
pub mod codec;
pub mod config;
pub mod gpu;
pub mod labels;
#[cfg(not(target_arch = "wasm32"))]
pub mod qwen4;
pub mod shapes;
pub mod step;
pub mod text;
#[cfg(target_arch = "wasm32")]
pub mod web;

#[cfg(test)]
mod stamp;
