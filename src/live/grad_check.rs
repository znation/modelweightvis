//! End-to-end checks of the importance bins against candle's own weight
//! gradients on tiny random models: every dense bin must equal
//! `Σ_block W ⊙ ∂target/∂W`, the definition the display promises.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor, Var};
use candle_nn::VarBuilder;

use super::bins::{largest_divisor_at_most, Kind};
use super::config::LiveConfig;
use super::fixed_matmul::PLAIN_MATMUL;
use super::model::{tap_shapes, DenseModel, KvCache};
use super::step::{Choice, Rng, Stepper};

pub(super) fn tiny_cfg(tied: bool, qk_norm: bool, attention_bias: bool) -> LiveConfig {
    LiveConfig {
        architecture: "test".into(),
        hidden: 16,
        intermediate: 24,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 8,
        vocab: 40,
        rms_eps: 1e-6,
        rope_theta: 10_000.0,
        tied,
        attention_bias,
        o_bias: attention_bias,
        mlp_bias: false,
        qk_norm,
        rope_scaling: None,
        max_positions: crate::live::model::MAX_POSITIONS,
        eos_ids: vec![],
    }
}

/// Random weights for every tensor the decoder loads, each wrapped in a `Var`
/// so the reference backward reports `∂target/∂W`.
pub(super) fn random_weights(cfg: &LiveConfig, dev: &Device) -> HashMap<String, Var> {
    let mut rng = Rng::seeded(42);
    let mut rand = |shape: &[usize], scale: f64, offset: f64| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| ((rng.next_f64() * 2.0 - 1.0) * scale + offset) as f32)
            .collect();
        Var::from_tensor(&Tensor::from_vec(v, shape, dev).unwrap()).unwrap()
    };
    let (h, d) = (cfg.hidden, cfg.head_dim);
    let mut m = HashMap::new();
    m.insert(
        "model.embed_tokens.weight".into(),
        rand(&[cfg.vocab, h], 1.0, 0.0),
    );
    m.insert("model.norm.weight".into(), rand(&[h], 0.2, 1.0));
    if !cfg.tied {
        m.insert("lm_head.weight".into(), rand(&[cfg.vocab, h], 0.5, 0.0));
    }
    for l in 0..cfg.n_layers {
        let p = format!("model.layers.{l}");
        for (name, out, inn, bias) in tap_shapes(cfg) {
            m.insert(format!("{p}.{name}.weight"), rand(&[out, inn], 0.5, 0.0));
            if bias {
                m.insert(format!("{p}.{name}.bias"), rand(&[out], 0.3, 0.0));
            }
        }
        m.insert(format!("{p}.input_layernorm.weight"), rand(&[h], 0.2, 1.0));
        m.insert(
            format!("{p}.post_attention_layernorm.weight"),
            rand(&[h], 0.2, 1.0),
        );
        if cfg.qk_norm {
            m.insert(format!("{p}.self_attn.q_norm.weight"), rand(&[d], 0.2, 1.0));
            m.insert(format!("{p}.self_attn.k_norm.weight"), rand(&[d], 0.2, 1.0));
        }
    }
    m
}

/// Build a stepper over Var-backed weights, run `history` tokens, then step
/// once more and compare that step's bins to `W ⊙ ∂target/∂W` from candle.
fn check(cfg: LiveConfig, history: &[u32], token: u32, forced: Option<u32>) {
    let dev = Device::Cpu;
    let vars = random_weights(&cfg, &dev);
    let tensors: HashMap<String, Tensor> = vars
        .iter()
        .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
        .collect();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
    let model = DenseModel::from_varbuilder(cfg.clone(), &vb).unwrap();
    let mut stepper = Stepper::new(model, |_, rows, cols, sparse| {
        let cb = largest_divisor_at_most(cols, 4);
        if sparse {
            (5, cb)
        } else {
            (largest_divisor_at_most(rows, 4), cb)
        }
    });
    let mut cache = KvCache::new(cfg.n_layers);
    if !history.is_empty() {
        stepper.model.forward(history, &mut cache).unwrap();
    }

    // Reference: same forward through candle's plain matmul, same target,
    // backward to the weights.
    let mut ref_cache = KvCache::new(cfg.n_layers);
    if !history.is_empty() {
        stepper.model.forward(history, &mut ref_cache).unwrap();
    }
    let mut rng = Rng::seeded(1);
    let choice = match forced {
        Some(t) => Choice::Forced(t),
        None => Choice::Generate {
            temp: 0.0,
            rng: &mut rng,
        },
    };
    let out = stepper.step(token, &mut cache, choice).unwrap();
    PLAIN_MATMUL.with(|p| p.set(true));
    let fwd = stepper.model.forward(&[token], &mut ref_cache).unwrap();
    PLAIN_MATMUL.with(|p| p.set(false));
    let logits = fwd.logits.to_vec1::<f32>().unwrap();
    let ru = super::step::argmax_excluding(&logits, out.next);
    // Independent of `step::target`: differentiate the full logits row, so the
    // unembedding weight gets its gradient through the matmul itself.
    let logits_full = fwd
        .final_hidden
        .matmul(&stepper.model.unembed().t().unwrap())
        .unwrap()
        .squeeze(0)
        .unwrap();
    let target = (logits_full.narrow(0, out.next as usize, 1).unwrap()
        - logits_full.narrow(0, ru as usize, 1).unwrap())
    .unwrap();
    let grads = target.backward().unwrap();
    let grad_of = |name: &str| -> (Vec<f32>, Vec<f32>, usize) {
        let w = vars[name].as_tensor();
        let g = grads.get(w).expect("weight is on the target's path");
        let cols = w.dims()[1];
        (
            w.flatten_all().unwrap().to_vec1().unwrap(),
            g.flatten_all().unwrap().to_vec1().unwrap(),
            cols,
        )
    };

    let mut off = 0;
    let mut sparse_total = 0f64;
    for spec in &stepper.specs {
        let got = &out.bins[off..off + spec.len()];
        off += spec.len();
        match spec.kind {
            Kind::Dense(_) => {
                let (w, g, cols) = grad_of(&spec.name);
                let mut want = vec![0f64; spec.len()];
                for (k, (wv, gv)) in w.iter().zip(&g).enumerate() {
                    let (i, j) = (k / cols, k % cols);
                    want[(i / (spec.rows / spec.rb)) * spec.cb + j / (cols / spec.cb)] +=
                        (*wv as f64) * (*gv as f64);
                }
                for (b, (g, w)) in got.iter().zip(&want).enumerate() {
                    let tol = 1e-4 * (1.0 + w.abs());
                    assert!(
                        (*g as f64 - w).abs() < tol,
                        "{} bin {b}: {g} vs {w}",
                        spec.name
                    );
                }
            }
            Kind::Embed | Kind::Unembed => {
                sparse_total += got.iter().map(|&v| v as f64).sum::<f64>()
            }
            Kind::Expert { .. } | Kind::Gathered(_) => unreachable!("dense models only"),
        }
    }
    // Embedding and unembedding: compare totals (tied checkpoints share one matrix).
    let mut want_sparse = 0f64;
    let mut names = vec!["model.embed_tokens.weight"];
    if !cfg.tied {
        names.push("lm_head.weight");
    }
    for name in names {
        let (w, g, _) = grad_of(name);
        want_sparse += w
            .iter()
            .zip(&g)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum::<f64>();
    }
    assert!(
        (sparse_total - want_sparse).abs() < 1e-4 * (1.0 + want_sparse.abs()),
        "{sparse_total} vs {want_sparse}"
    );
}

#[test]
fn bins_match_weight_gradients_qwen3_style_tied() {
    check(tiny_cfg(true, true, false), &[], 3, None);
}

#[test]
fn bins_match_weight_gradients_with_kv_history_and_forced_token() {
    check(tiny_cfg(false, false, true), &[5, 9, 1], 7, Some(11));
}

#[test]
fn bins_match_weight_gradients_with_every_bias_and_llama3_rope() {
    let mut cfg = tiny_cfg(false, false, true);
    cfg.mlp_bias = true;
    cfg.rope_scaling = Some(super::config::RopeScaling::Llama3 {
        factor: 4.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max: 16.0,
    });
    check(cfg, &[5, 9, 1], 7, Some(11));
}

#[test]
fn prefill_then_decode_matches_token_by_token() {
    let cfg = tiny_cfg(false, true, false);
    let dev = Device::Cpu;
    let tensors: HashMap<String, Tensor> = random_weights(&cfg, &dev)
        .into_iter()
        .map(|(k, v)| (k, v.as_tensor().detach()))
        .collect();
    let model = DenseModel::from_varbuilder(
        cfg.clone(),
        &VarBuilder::from_tensors(tensors, DType::F32, &dev),
    )
    .unwrap();
    let ids = [4u32, 8, 15, 16, 23];
    let mut a = KvCache::new(cfg.n_layers);
    let batched = model
        .forward(&ids, &mut a)
        .unwrap()
        .logits
        .to_vec1::<f32>()
        .unwrap();
    let mut b = KvCache::new(cfg.n_layers);
    let mut last = vec![];
    for &t in &ids {
        last = model
            .forward(&[t], &mut b)
            .unwrap()
            .logits
            .to_vec1::<f32>()
            .unwrap();
    }
    assert_eq!((a.pos, b.pos), (5, 5));
    for (x, y) in batched.iter().zip(&last) {
        assert!((x - y).abs() < 1e-4, "{x} vs {y}");
    }
}
