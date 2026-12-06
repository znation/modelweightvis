//! The browser API (wasm-bindgen): what `web/live.js` drives. One
//! [`LiveEngine`] holds the WebGPU engine and the tokenizer; JavaScript
//! streams the checkpoint into it, then steps it token by token and hands each
//! [`Frame`] to the overlay.

use wasm_bindgen::prelude::*;

use crate::codec::encode_bins;
use crate::config::LiveConfig;
use crate::gpu::ctx::Gpu;
use crate::gpu::WgpuEngine;
use crate::step::{Choice, Rng};
use crate::text::{Detok, TextCodec};

fn js(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&format!("live engine panicked: {info}").into());
    }));
}

#[wasm_bindgen]
pub struct LiveEngine {
    engine: WgpuEngine,
    text: TextCodec,
    detok: Detok,
    rng: Rng,
    /// Bins per tensor, in step order (for the frame codec).
    sizes: Vec<usize>,
}

/// One step, encoded for the overlay as the server sends it (see `codec`).
#[wasm_bindgen]
pub struct Frame {
    next: u32,
    runner_up: u32,
    margin: f32,
    scales: Vec<f32>,
    codes: Vec<i8>,
}

#[wasm_bindgen]
impl Frame {
    #[wasm_bindgen(getter)]
    pub fn next(&self) -> u32 {
        self.next
    }

    #[wasm_bindgen(getter)]
    pub fn runner_up(&self) -> u32 {
        self.runner_up
    }

    #[wasm_bindgen(getter)]
    pub fn margin(&self) -> f32 {
        self.margin
    }

    /// Per-tensor scale of the codes.
    #[wasm_bindgen(getter)]
    pub fn scales(&self) -> Vec<f32> {
        self.scales.clone()
    }

    /// One log-coded byte per bin.
    #[wasm_bindgen(getter)]
    pub fn codes(&self) -> Vec<i8> {
        self.codes.clone()
    }
}

#[wasm_bindgen]
impl LiveEngine {
    /// An engine for a checkpoint's `config.json` and `tokenizer.json`, its
    /// bin grid given as JSON `[{name, rb, cb}, ...]` (the bundle's
    /// `live/meta.json` tensors), weights still to load.
    pub async fn create(
        config: &[u8],
        tokenizer: &[u8],
        tensors: &str,
    ) -> Result<LiveEngine, JsError> {
        let cfg = LiveConfig::from_bytes(config).map_err(js)?;
        let text = TextCodec::from_bytes(tokenizer).map_err(js)?;
        let grid: Vec<serde_json::Value> = serde_json::from_str(tensors)?;
        let grid: std::collections::HashMap<String, (usize, usize)> = grid
            .iter()
            .filter_map(|t| {
                Some((
                    t["name"].as_str()?.to_string(),
                    (t["rb"].as_u64()? as usize, t["cb"].as_u64()? as usize),
                ))
            })
            .collect();
        let mut missing = None;
        let gpu = Gpu::new().await.map_err(js)?;
        let engine = WgpuEngine::new(gpu, cfg, |name, _, _, _| {
            grid.get(name).copied().unwrap_or_else(|| {
                missing.get_or_insert_with(|| name.to_string());
                (1, 1)
            })
        })
        .map_err(js)?;
        if let Some(name) = missing {
            return Err(JsError::new(&format!(
                "the bundle's meta.json has no bins for {name}"
            )));
        }
        let sizes = engine.specs().iter().map(|s| s.len()).collect();
        Ok(Self {
            engine,
            text,
            detok: Detok::default(),
            rng: Rng::from_time(),
            sizes,
        })
    }

    /// The GPU, for the status line.
    pub fn adapter(&self) -> String {
        self.engine.adapter().to_string()
    }

    /// The tensors' bin grid as JSON `[{name, rows, cols, rb, cb}, ...]`, to
    /// check against the bundle's.
    pub fn specs_json(&self) -> String {
        let v: Vec<_> = self
            .engine
            .specs()
            .iter()
            .map(|s| serde_json::json!({"name": s.name, "rows": s.rows, "cols": s.cols, "rb": s.rb, "cb": s.cb}))
            .collect();
        serde_json::Value::Array(v).to_string()
    }

    /// The next bytes of safetensors file `file`, in order.
    pub fn feed(&mut self, file: usize, bytes: &[u8]) -> Result<(), JsError> {
        self.engine.feed(file, bytes).map_err(js)
    }

    pub fn finish_load(&mut self) -> Result<(), JsError> {
        self.engine.finish_load().map_err(js)
    }

    pub fn max_positions(&self) -> usize {
        self.engine.cfg().max_positions
    }

    /// Token ids of `text` as written.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsError> {
        self.text.encode(text).map_err(js)
    }

    /// Token ids of a single-turn chat prompt ending where the reply starts,
    /// with the model's thinking on or off.
    pub fn chat_prompt(&self, text: &str, thinking: bool) -> Result<Vec<u32>, JsError> {
        self.text.chat_prompt(text, thinking).map_err(js)
    }

    /// Whether prompts can turn the model's thinking on and off.
    pub fn has_thinking(&self) -> bool {
        self.text.has_thinking()
    }

    /// Ids that end a generated reply.
    pub fn stop_ids(&self) -> Vec<u32> {
        self.text.stop_ids(&self.engine.cfg().eos_ids)
    }

    pub fn is_marker(&self, id: u32) -> bool {
        self.text.is_marker(id)
    }

    pub fn token_text(&self, id: u32) -> String {
        self.text.token_text(id)
    }

    /// Record each step's phase times (see [`Self::phase_ms`]).
    pub fn set_profile(&mut self, on: bool) {
        self.engine.profile = on;
    }

    /// The last step's milliseconds: forward and readback of the logits,
    /// backward and readback of the bins, assembling the bins.
    pub fn phase_ms(&self) -> Vec<f64> {
        self.engine.phase_ms.to_vec()
    }

    /// Start a new text: forget the context and the detokenizer.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.detok = Detok::default();
    }

    /// The text `id` adds to the text so far.
    pub fn detok_push(&mut self, id: u32) -> String {
        self.detok.push(&self.text, id)
    }

    /// Feed `token`; the next token is `forced`, or sampled at `temp` (0:
    /// greedy) when `forced` is undefined.
    pub async fn step(
        &mut self,
        token: u32,
        forced: Option<u32>,
        temp: f32,
    ) -> Result<Frame, JsError> {
        let choice = match forced {
            Some(t) => Choice::Forced(t),
            None => Choice::Generate {
                temp,
                rng: &mut self.rng,
            },
        };
        let out = self.engine.step(token, choice).await.map_err(js)?;
        let (scales, codes) = encode_bins(&out.bins, &self.sizes);
        Ok(Frame {
            next: out.next,
            runner_up: out.runner_up,
            margin: out.margin,
            scales,
            codes,
        })
    }
}
