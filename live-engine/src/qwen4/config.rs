//! The slice of a Qwen4 (`qwen4_moe`) `config.json` the live engine needs:
//! its `text_config`, checked against every assumption the kernels make
//! (docs/qwen4-decode-spec.md, §1). Anything else is refused with the field
//! that differs, instead of computing something else.

use std::path::Path;

use anyhow::{bail, ensure, Context};
use serde_json::Value;

use crate::config::MAX_POSITIONS;

/// How the expert matrices (and the n-gram table) are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quant {
    /// bf16 throughout.
    None,
    /// FP8 (e4m3) experts with `[rows, cols]`-sized block scales, and an
    /// e4m3 n-gram table with one scale.
    Fp8 { block: (usize, usize) },
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub hidden: usize,
    pub n_layers: usize,
    /// Per layer: sparse attention (QSA) rather than Gated DeltaNet.
    pub qsa: Vec<bool>,
    pub vocab: usize,
    pub eps: f64,
    /// Hyper-connection streams and the mixer's bottleneck.
    pub hc: usize,
    pub hc_rank: usize,
    // QSA.
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Leading dims of each head that are rotated.
    pub rot_dim: usize,
    pub rope_theta: f64,
    pub idx_heads: usize,
    pub idx_dim: usize,
    /// Groups the indexer keeps (`indexer_budget / indexer_compress_ratio`).
    pub idx_groups: usize,
    /// Tokens per index group.
    pub idx_ratio: usize,
    // Gated DeltaNet.
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub conv_kernel: usize,
    // MoE.
    pub experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    // The n-gram embedding (PLE).
    /// 0-based layer the PLE is added before.
    pub ple_layer: Option<usize>,
    /// n-gram heads (bigram heads, then trigram heads) and rows per head.
    pub ngram_heads: usize,
    pub ngram_dim: usize,
    /// Taps of the PLE's dilated convolution (dilation = 3, the n-gram size).
    pub ple_kernel: usize,
    /// The id that resets the n-gram context (`text_config.eos_token_id`).
    pub ple_eos: u32,
    pub quant: Quant,
    pub max_positions: usize,
}

/// The value of `text_config[key]` (or the top level's, for keys that live there).
fn get<'a>(t: &'a Value, key: &str) -> Option<&'a Value> {
    t.get(key).filter(|v| !v.is_null())
}

impl Qwen4Config {
    /// Whether this `config.json` is a Qwen4 MoE checkpoint.
    pub fn detect(config_json: &[u8]) -> bool {
        serde_json::from_slice::<Value>(config_json).is_ok_and(|v| {
            v["model_type"] == "qwen4_moe"
                || v["model_type"] == "qwen4_moe_text"
                || v["text_config"]["model_type"] == "qwen4_moe_text"
        })
    }

    pub fn from_dir(dir: &Path) -> anyhow::Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let top: Value = serde_json::from_slice(bytes)?;
        let t = if top["text_config"].is_object() {
            &top["text_config"]
        } else {
            &top
        };
        let usize_of = |k: &str| -> anyhow::Result<usize> {
            get(t, k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .with_context(|| format!("config.json's text_config is missing {k}"))
        };
        let usize_or =
            |k: &str, d: usize| get(t, k).and_then(Value::as_u64).map_or(d, |v| v as usize);
        let str_or = |k: &str, d: &str| -> String {
            get(t, k).and_then(Value::as_str).unwrap_or(d).to_string()
        };
        let bool_or = |k: &str, d: bool| get(t, k).and_then(Value::as_bool).unwrap_or(d);
        let require = |ok: bool, what: String| -> anyhow::Result<()> {
            if ok {
                Ok(())
            } else {
                bail!("--live's Qwen4 engine does not support {what}")
            }
        };

        let hidden = usize_of("hidden_size")?;
        let n_layers = usize_of("num_hidden_layers")?;
        let qsa = match get(t, "layer_types").and_then(Value::as_array) {
            Some(types) => types
                .iter()
                .map(|v| match v.as_str() {
                    Some("full_attention" | "indexed_attention") => Ok(true),
                    Some("linear_attention") => Ok(false),
                    other => bail!("layer type {other:?}"),
                })
                .collect::<anyhow::Result<Vec<bool>>>()?,
            None => {
                let every = usize_or("full_attention_interval", 4);
                (0..n_layers).map(|i| (i + 1) % every == 0).collect()
            }
        };
        ensure!(
            qsa.len() == n_layers,
            "layer_types has {} entries for {n_layers} layers",
            qsa.len()
        );

        require(
            str_or("hidden_act", "silu") == "silu",
            "hidden_act other than silu".into(),
        )?;
        let gate = str_or("output_gate_type", &str_or("hidden_act", "silu"));
        require(
            gate == "sigmoid",
            format!("output_gate_type {gate:?} (only sigmoid)"),
        )?;
        require(
            bool_or("norm_topk_prob", true),
            "norm_topk_prob = false".into(),
        )?;
        require(!bool_or("attention_bias", false), "attention biases".into())?;
        require(
            !bool_or("tie_word_embeddings", false) && top["tie_word_embeddings"] != true,
            "tied embeddings".into(),
        )?;
        require(
            usize_or("indexer_kv_heads", 1) == 1,
            "more than one indexer key head".into(),
        )?;

        let rope = get(t, "rope_parameters").or_else(|| get(t, "rope_scaling"));
        let rope_type = rope
            .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
            .and_then(Value::as_str)
            .unwrap_or("default");
        require(rope_type == "default", format!("rope_type {rope_type:?}"))?;
        let rope_theta = rope
            .and_then(|r| r.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| get(t, "rope_theta").and_then(Value::as_f64))
            .unwrap_or(10_000.0);
        let partial = rope
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .or_else(|| get(t, "partial_rotary_factor").and_then(Value::as_f64))
            .unwrap_or(1.0);
        let head_dim = usize_of("head_dim")?;
        let rot_dim = (head_dim as f64 * partial) as usize;

        let idx_dim = usize_of("indexer_head_dim")?;
        let idx_ratio = usize_of("indexer_compress_ratio")?;
        let budget = usize_of("indexer_budget")?;
        ensure!(
            budget.is_multiple_of(idx_ratio),
            "indexer_budget is not a whole number of groups"
        );
        require(
            rot_dim <= idx_dim && rot_dim.is_multiple_of(2),
            "a rotary dim larger than the indexer head".into(),
        )?;

        let ple_layers: Vec<usize> = get(t, "ple_layer_ids")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        require(ple_layers.len() <= 1, "more than one PLE layer".into())?;
        let ple_layer = ple_layers.first().map(|&l| l - 1);
        if let Some(l) = ple_layer {
            require(
                l < n_layers && !qsa[l],
                "a PLE layer that is not a DeltaNet layer".into(),
            )?;
        }
        let ngram_size = usize_or("ngram_size", 3);
        require(ngram_size == 3, format!("ngram_size {ngram_size} (only 3)"))?;
        let ngram_heads = (ngram_size - 1) * usize_of("heads_per_ngram")?;
        let ple_dim = usize_or("ple_embed_dim", hidden);
        require(
            ple_dim == hidden,
            "a PLE width other than hidden_size".into(),
        )?;
        let ple_eos = match get(t, "eos_token_id") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
            Some(v) => v.as_u64(),
            None => None,
        }
        .context("config.json's text_config has no eos_token_id (the n-gram context needs it)")?;

        let quant = match top
            .get("quantization_config")
            .or_else(|| t.get("quantization_config"))
        {
            None | Some(Value::Null) => Quant::None,
            Some(q) => {
                let method = q["quant_method"].as_str().unwrap_or("?");
                require(
                    method == "fp8",
                    format!("quantization method {method:?} (only fp8)"),
                )?;
                let b = q["weight_block_size"]
                    .as_array()
                    .and_then(|b| {
                        Some((b.first()?.as_u64()? as usize, b.get(1)?.as_u64()? as usize))
                    })
                    .context("fp8 quantization without weight_block_size")?;
                Quant::Fp8 { block: b }
            }
        };

        let c = Self {
            hidden,
            n_layers,
            qsa,
            vocab: usize_of("vocab_size")?,
            eps: get(t, "rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-6),
            hc: usize_of("hc_count")?,
            hc_rank: usize_of("hc_lowrank")?,
            n_heads: usize_of("num_attention_heads")?,
            n_kv_heads: usize_of("num_key_value_heads")?,
            head_dim,
            rot_dim,
            rope_theta,
            idx_heads: usize_of("indexer_n_heads")?,
            idx_dim,
            idx_groups: budget / idx_ratio,
            idx_ratio,
            lin_k_heads: usize_of("linear_num_key_heads")?,
            lin_v_heads: usize_of("linear_num_value_heads")?,
            lin_k_dim: usize_of("linear_key_head_dim")?,
            lin_v_dim: usize_of("linear_value_head_dim")?,
            conv_kernel: usize_or("linear_conv_kernel_dim", 4),
            experts: usize_of("num_experts")?,
            top_k: usize_of("num_experts_per_tok")?,
            moe_inter: usize_of("moe_intermediate_size")?,
            shared_inter: usize_of("shared_expert_intermediate_size")?,
            ple_layer,
            ngram_heads,
            ngram_dim: ple_dim / ngram_heads,
            ple_kernel: usize_or("ple_conv_kernel_size", 4),
            ple_eos: ple_eos as u32,
            quant,
            max_positions: MAX_POSITIONS,
        };
        c.check_shapes()?;
        Ok(c)
    }

    /// Sizes the kernels assume: multiples of four for vector loads, whole
    /// query heads per KV head, and the head counts the kernels pair up.
    fn check_shapes(&self) -> anyhow::Result<()> {
        let fours = [
            self.hidden,
            self.head_dim,
            self.idx_dim,
            self.lin_k_dim,
            self.lin_v_dim,
            self.moe_inter,
            self.shared_inter,
            self.ngram_dim,
            self.hc_rank,
        ];
        ensure!(
            fours.iter().all(|n| n % 4 == 0 && *n > 0),
            "--live's Qwen4 engine needs hidden, head, expert and n-gram sizes divisible by 4"
        );
        ensure!(
            self.n_kv_heads > 0 && self.n_heads.is_multiple_of(self.n_kv_heads),
            "whole query heads per KV head"
        );
        ensure!(
            self.lin_k_heads > 0 && self.lin_v_heads.is_multiple_of(self.lin_k_heads),
            "whole DeltaNet value heads per key head"
        );
        ensure!(
            self.lin_k_dim <= 256 && self.lin_v_dim <= 256,
            "DeltaNet heads of at most 256"
        );
        ensure!(
            self.head_dim <= 256 && self.idx_dim <= 256,
            "attention heads of at most 256"
        );
        ensure!(
            self.top_k <= 16 && self.top_k <= self.experts,
            "at most 16 experts per token"
        );
        ensure!(self.experts <= 1024, "at most 1024 experts");
        ensure!(
            self.conv_kernel == 4 && self.ple_kernel == 4,
            "convolution kernels of 4"
        );
        Ok(())
    }

    /// RoPE inverse frequencies of the rotated pairs.
    pub fn inv_freqs(&self) -> Vec<f64> {
        let r = self.rot_dim;
        (0..r / 2)
            .map(|i| self.rope_theta.powf(-((2 * i) as f64) / r as f64))
            .collect()
    }

    /// DeltaNet's in_proj_qkv width: q and k (key heads), then v.
    pub fn lin_qkv(&self) -> usize {
        2 * self.lin_k_heads * self.lin_k_dim + self.lin_v_heads * self.lin_v_dim
    }

    pub fn lin_v(&self) -> usize {
        self.lin_v_heads * self.lin_v_dim
    }

    pub fn streams(&self) -> usize {
        self.hc * self.hidden
    }

    /// Hub layout: weights under `model.language_model.`.
    pub fn prefix() -> &'static str {
        "model.language_model."
    }

    pub fn n_qsa(&self) -> usize {
        self.qsa.iter().filter(|&&q| q).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(variant: &str) -> Qwen4Config {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/qwen4")
            .join(variant);
        Qwen4Config::from_dir(&dir).unwrap()
    }

    #[test]
    fn reads_the_fixture_configs() {
        let c = fixture("bf16");
        assert_eq!(
            c.qsa,
            [false, false, false, true, false, false, false, true]
        );
        assert_eq!((c.rot_dim, c.idx_groups, c.ple_layer), (8, 2, Some(1)));
        assert_eq!((c.ngram_heads, c.ngram_dim, c.ple_eos), (4, 16, 500));
        assert_eq!(c.quant, Quant::None);
        assert_eq!(fixture("fp8").quant, Quant::Fp8 { block: (16, 16) });
    }

    #[test]
    fn reads_the_real_checkpoint_config() {
        let real = br#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":4,
            "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
            "vocab_size":248320,"rms_norm_eps":1e-6,"hc_count":4,"hc_lowrank":256,"num_attention_heads":16,
            "num_key_value_heads":2,"head_dim":256,"rope_parameters":{"rope_type":"default","rope_theta":10000000,
            "partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true},
            "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,
            "indexer_compress_ratio":4,"linear_num_key_heads":16,"linear_num_value_heads":32,
            "linear_key_head_dim":128,"linear_value_head_dim":128,"num_experts":256,"num_experts_per_tok":8,
            "moe_intermediate_size":512,"shared_expert_intermediate_size":512,"ple_layer_ids":[2],
            "heads_per_ngram":8,"ngram_size":3,"output_gate_type":"sigmoid","hidden_act":"silu",
            "eos_token_id":248044}}"#;
        assert!(Qwen4Config::detect(real));
        let c = Qwen4Config::from_bytes(real).unwrap();
        assert_eq!(
            (c.rot_dim, c.idx_groups, c.ngram_heads, c.ngram_dim),
            (64, 512, 16, 128)
        );
        assert_eq!((c.lin_qkv(), c.ple_layer), (8192, Some(1)));
        let bad = String::from_utf8_lossy(real).replace("\"sigmoid\"", "\"silu\"");
        assert!(Qwen4Config::from_bytes(bad.as_bytes())
            .unwrap_err()
            .to_string()
            .contains("output_gate_type"));
    }
}
