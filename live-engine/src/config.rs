//! The slice of a HF `config.json` the live decoder needs.
//!
//! Kept apart from [`crate::layout::model_config::ModelConfig`] (which feeds
//! the static layout) because the decoder needs fields the layout never
//! reads (`tie_word_embeddings`, `attention_bias`, `rope_scaling`,
//! `eos_token_id`, …) and must fail loudly on a missing shape field, or on a
//! setting it does not implement, instead of computing something else.

use std::f64::consts::PI;
use std::path::Path;

use anyhow::{bail, Context};
use serde::Deserialize;

/// Positions the RoPE tables cover. Generation and reading stop before this.
pub const MAX_POSITIONS: usize = 16_384;

/// Dense decoder geometry. Covers the Llama / Mistral / Qwen2 / Qwen3 family,
/// which differ in which projections have biases, per-head Q/K RMSNorm
/// (Qwen3), RoPE scaling (Llama 3) and sliding-window attention.
#[derive(Debug, Clone)]
pub struct LiveConfig {
    pub architecture: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub tied: bool,
    /// Biases on q, k and v.
    pub attention_bias: bool,
    /// A bias on o (Llama and Qwen3 follow `attention_bias`; Qwen2 never).
    pub o_bias: bool,
    /// Biases on gate, up and down (Llama's `mlp_bias`).
    pub mlp_bias: bool,
    pub qk_norm: bool,
    pub rope_scaling: Option<RopeScaling>,
    /// Positions this decoder computes exactly: [`MAX_POSITIONS`], or less
    /// when sliding-window attention would start to differ from full
    /// attention.
    pub max_positions: usize,
    pub eos_ids: Vec<u32>,
}

/// How a checkpoint rescales its RoPE frequencies (`rope_scaling`).
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    /// Position interpolation: every frequency divided by `factor`.
    Linear { factor: f64 },
    /// Llama 3: frequencies whose wavelength exceeds `original_max /
    /// low_freq_factor` are divided by `factor`, those shorter than
    /// `original_max / high_freq_factor` kept, and a smooth blend between.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max: f64,
    },
}

impl LiveConfig {
    /// RoPE inverse frequencies for the `head_dim / 2` rotated pairs, after
    /// any scaling (as transformers' `ROPE_INIT_FUNCTIONS` compute them).
    pub fn inv_freqs(&self) -> Vec<f64> {
        let d = self.head_dim;
        (0..d / 2)
            .map(|i| {
                let f = self.rope_theta.powf(-((2 * i) as f64) / d as f64);
                match self.rope_scaling {
                    None => f,
                    Some(RopeScaling::Linear { factor }) => f / factor,
                    Some(RopeScaling::Llama3 {
                        factor,
                        low_freq_factor: lo,
                        high_freq_factor: hi,
                        original_max: old,
                    }) => {
                        let wavelen = 2.0 * PI / f;
                        if wavelen < old / hi {
                            f
                        } else if wavelen > old / lo {
                            f / factor
                        } else {
                            let smooth = (old / wavelen - lo) / (hi - lo);
                            (1.0 - smooth) * f / factor + smooth * f
                        }
                    }
                }
            })
            .collect()
    }
}

#[derive(Deserialize)]
struct Raw {
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    vocab_size: Option<usize>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    mlp_bias: Option<bool>,
    #[serde(default)]
    rope_scaling: serde_json::Value,
    sliding_window: Option<usize>,
    use_sliding_window: Option<bool>,
    eos_token_id: Option<serde_json::Value>,
    num_experts: Option<usize>,
    num_local_experts: Option<usize>,
}

/// How one supported architecture reads its config (as transformers does).
struct Family {
    arch: &'static str,
    /// `attention_bias` when the config leaves it out.
    default_bias: bool,
    qk_norm: bool,
    /// o_proj has a bias exactly when q, k and v do.
    o_follows_bias: bool,
    /// Reads `mlp_bias`.
    mlp_bias: bool,
    /// Sliding window: `Some(true)` applies `sliding_window` whenever set
    /// (Mistral), `Some(false)` only with `use_sliding_window` (Qwen),
    /// `None` never (Llama).
    window_always: Option<bool>,
}

/// Architectures whose checkpoints load with this decoder.
const SUPPORTED: &[Family] = &[
    Family {
        arch: "LlamaForCausalLM",
        default_bias: false,
        qk_norm: false,
        o_follows_bias: true,
        mlp_bias: true,
        window_always: None,
    },
    Family {
        arch: "MistralForCausalLM",
        default_bias: false,
        qk_norm: false,
        o_follows_bias: false,
        mlp_bias: false,
        window_always: Some(true),
    },
    Family {
        arch: "Qwen2ForCausalLM",
        default_bias: true,
        qk_norm: false,
        o_follows_bias: false,
        mlp_bias: false,
        window_always: Some(false),
    },
    Family {
        arch: "Qwen3ForCausalLM",
        default_bias: false,
        qk_norm: true,
        o_follows_bias: true,
        mlp_bias: false,
        window_always: Some(false),
    },
];

/// `rope_scaling` from config.json; types that change attention beyond the
/// frequencies (YaRN, dynamic NTK, LongRoPE) are refused.
fn rope_scaling(v: &serde_json::Value) -> anyhow::Result<Option<RopeScaling>> {
    if v.is_null() {
        return Ok(None);
    }
    let kind = v
        .get("rope_type")
        .or_else(|| v.get("type"))
        .and_then(|t| t.as_str())
        .unwrap_or("default");
    let num = |k: &str| {
        v.get(k)
            .and_then(|x| x.as_f64())
            .with_context(|| format!("rope_scaling ({kind}) is missing {k}"))
    };
    Ok(match kind {
        "default" => None,
        "linear" => Some(RopeScaling::Linear {
            factor: num("factor")?,
        }),
        "llama3" => Some(RopeScaling::Llama3 {
            factor: num("factor")?,
            low_freq_factor: num("low_freq_factor")?,
            high_freq_factor: num("high_freq_factor")?,
            original_max: num("original_max_position_embeddings")?,
        }),
        other => {
            bail!("--live does not support rope_scaling type {other:?} (supported: linear, llama3)")
        }
    })
}

impl LiveConfig {
    pub fn from_dir(dir: &Path) -> anyhow::Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let raw: Raw = serde_json::from_slice(bytes)?;
        let arch = raw.architectures.first().cloned().unwrap_or_default();
        if raw
            .num_experts
            .or(raw.num_local_experts)
            .is_some_and(|n| n > 1)
        {
            bail!("{arch} is a mixture-of-experts model; --live supports dense models only");
        }
        let Some(fam) = SUPPORTED.iter().find(|f| f.arch == arch) else {
            let names: Vec<_> = SUPPORTED.iter().map(|f| f.arch).collect();
            bail!(
                "--live does not support architecture {arch:?} (supported: {})",
                names.join(", ")
            );
        };
        let need = |v: Option<usize>, field: &str| {
            v.with_context(|| format!("config.json is missing {field}"))
        };
        let hidden = need(raw.hidden_size, "hidden_size")?;
        let n_heads = need(raw.num_attention_heads, "num_attention_heads")?;
        let head_dim = raw.head_dim.unwrap_or(hidden / n_heads.max(1));
        let eos_ids = match raw.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|v| vec![v as u32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as u32)
                .collect(),
            _ => Vec::new(),
        };
        let attention_bias = raw.attention_bias.unwrap_or(fam.default_bias);
        // Sliding-window attention equals full attention until a query has
        // more than `window` positions behind it, so stop there.
        let window = match fam.window_always {
            Some(true) => raw.sliding_window,
            Some(false) if raw.use_sliding_window == Some(true) => raw.sliding_window,
            _ => None,
        };
        Ok(Self {
            architecture: arch,
            hidden,
            intermediate: need(raw.intermediate_size, "intermediate_size")?,
            n_layers: need(raw.num_hidden_layers, "num_hidden_layers")?,
            n_heads,
            n_kv_heads: raw.num_key_value_heads.unwrap_or(n_heads),
            head_dim,
            vocab: need(raw.vocab_size, "vocab_size")?,
            rms_eps: raw.rms_norm_eps.unwrap_or(1e-6),
            rope_theta: raw.rope_theta.unwrap_or(10_000.0),
            tied: raw.tie_word_embeddings.unwrap_or(false),
            attention_bias,
            o_bias: fam.o_follows_bias && attention_bias,
            mlp_bias: fam.mlp_bias && raw.mlp_bias.unwrap_or(false),
            qk_norm: fam.qk_norm,
            rope_scaling: rope_scaling(&raw.rope_scaling)?,
            max_positions: window.map_or(MAX_POSITIONS, |w| w.clamp(1, MAX_POSITIONS)),
            eos_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen3_dense() {
        let c = LiveConfig::from_bytes(
            br#"{"architectures":["Qwen3ForCausalLM"],"hidden_size":1024,"intermediate_size":3072,
            "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
            "vocab_size":151936,"rms_norm_eps":1e-6,"rope_theta":1000000,"tie_word_embeddings":true,
            "attention_bias":false,"eos_token_id":151645}"#,
        )
        .unwrap();
        assert!(c.qk_norm && c.tied && !c.attention_bias);
        assert_eq!(
            (c.head_dim, c.n_kv_heads, c.eos_ids.clone()),
            (128, 8, vec![151645])
        );
    }

    #[test]
    fn qwen2_defaults_to_qkv_bias_and_head_dim_from_hidden() {
        let c = LiveConfig::from_bytes(
            br#"{"architectures":["Qwen2ForCausalLM"],"hidden_size":896,"intermediate_size":4864,
            "num_hidden_layers":24,"num_attention_heads":14,"num_key_value_heads":2,"vocab_size":151936,
            "eos_token_id":[151645,151643]}"#,
        )
        .unwrap();
        assert!(c.attention_bias && !c.qk_norm);
        assert_eq!((c.head_dim, c.eos_ids.len()), (64, 2));
    }

    #[test]
    fn llama3_rope_scaling_keeps_high_and_divides_low_frequencies() {
        let c = LiveConfig::from_bytes(
            br#"{"architectures":["LlamaForCausalLM"],"hidden_size":2048,"intermediate_size":8192,
            "num_hidden_layers":16,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,
            "rope_theta":500000.0,"rope_scaling":{"factor":32.0,"high_freq_factor":4.0,
            "low_freq_factor":1.0,"original_max_position_embeddings":8192,"rope_type":"llama3"}}"#,
        )
        .unwrap();
        assert!(matches!(c.rope_scaling, Some(RopeScaling::Llama3 { .. })));
        let plain = LiveConfig {
            rope_scaling: None,
            ..c.clone()
        }
        .inv_freqs();
        let scaled = c.inv_freqs();
        assert_eq!(scaled.len(), 32);
        for (f, s) in plain.iter().zip(&scaled) {
            let wavelen = 2.0 * PI / f;
            if wavelen < 8192.0 / 4.0 {
                assert_eq!(s, f, "short wavelengths are kept");
            } else if wavelen > 8192.0 {
                assert!((s - f / 32.0).abs() < 1e-15, "long wavelengths are divided");
            } else {
                assert!(*s < *f && *s > f / 32.0, "a blend in between");
            }
        }
        // Both regimes occur at Llama 3.2's geometry.
        assert!(plain.iter().zip(&scaled).any(|(f, s)| f == s));
        assert!(plain.iter().zip(&scaled).any(|(f, s)| s < f));
        let linear =
            br#"{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":64,
            "num_hidden_layers":1,"num_attention_heads":4,"vocab_size":10,
            "rope_scaling":{"type":"linear","factor":4.0}}"#;
        let c = LiveConfig::from_bytes(linear).unwrap();
        assert_eq!(c.rope_scaling, Some(RopeScaling::Linear { factor: 4.0 }));
        let yarn =
            br#"{"architectures":["Qwen2ForCausalLM"],"hidden_size":64,"intermediate_size":64,
            "num_hidden_layers":1,"num_attention_heads":4,"vocab_size":10,
            "rope_scaling":{"type":"yarn","factor":4.0}}"#;
        assert!(LiveConfig::from_bytes(yarn)
            .unwrap_err()
            .to_string()
            .contains("yarn"));
    }

    #[test]
    fn biases_and_sliding_windows_follow_each_family() {
        let cfg = |arch: &str, extra: &str| {
            LiveConfig::from_bytes(
                format!(
                    r#"{{"architectures":["{arch}"],"hidden_size":64,"intermediate_size":64,
                    "num_hidden_layers":1,"num_attention_heads":4,"vocab_size":10{extra}}}"#
                )
                .as_bytes(),
            )
            .unwrap()
        };
        let llama = cfg(
            "LlamaForCausalLM",
            r#","attention_bias":true,"mlp_bias":true"#,
        );
        assert!(llama.attention_bias && llama.o_bias && llama.mlp_bias);
        let qwen2 = cfg("Qwen2ForCausalLM", r#","mlp_bias":true"#);
        assert!(qwen2.attention_bias && !qwen2.o_bias && !qwen2.mlp_bias);
        let qwen3 = cfg("Qwen3ForCausalLM", r#","attention_bias":true"#);
        assert!(qwen3.o_bias);

        let window = r#","sliding_window":4096"#;
        assert_eq!(cfg("MistralForCausalLM", window).max_positions, 4096);
        assert_eq!(
            cfg("MistralForCausalLM", r#","sliding_window":null"#).max_positions,
            MAX_POSITIONS
        );
        assert_eq!(cfg("Qwen2ForCausalLM", window).max_positions, MAX_POSITIONS);
        let on = r#","sliding_window":4096,"use_sliding_window":true"#;
        assert_eq!(cfg("Qwen2ForCausalLM", on).max_positions, 4096);
        assert_eq!(cfg("LlamaForCausalLM", on).max_positions, MAX_POSITIONS);
    }

    #[test]
    fn rejects_moe_and_unknown_architectures() {
        let moe = br#"{"architectures":["Qwen3ForCausalLM"],"num_experts":128}"#;
        assert!(LiveConfig::from_bytes(moe)
            .unwrap_err()
            .to_string()
            .contains("mixture-of-experts"));
        let other = br#"{"architectures":["GPT2LMHeadModel"]}"#;
        assert!(LiveConfig::from_bytes(other)
            .unwrap_err()
            .to_string()
            .contains("does not support"));
    }
}
