//! The Metal kernels against the candle stepper (itself checked against
//! candle's weight gradients in `grad_check`) on tiny random models.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use super::MetalEngine;
use crate::live::bins::largest_divisor_at_most;
use crate::live::config::LiveConfig;
use crate::live::grad_check::{random_weights, tiny_cfg};
use crate::live::model::{DenseModel, KvCache};
use crate::live::step::{Choice, Rng, Stepper};

/// Layer 1 gets one row bin per tensor, so a bin spans several backward
/// partials; everything else gets up to four. Column bins cover whole groups
/// of four columns, as the Metal engine requires, so both engines bin alike.
fn bins_for(name: &str, rows: usize, cols: usize, sparse: bool) -> (usize, usize) {
    let cb = largest_divisor_at_most(cols / 4, 4);
    if sparse {
        (5, cb)
    } else if name.contains("layers.1.") {
        (1, cb)
    } else {
        (largest_divisor_at_most(rows, 4), cb)
    }
}

/// Run `history` then step through `tokens` on both engines; generated
/// (greedy) unless `forced`, in which case each step is told the next token.
fn compare(cfg: LiveConfig, history: &[u32], tokens: &[u32], forced: bool) {
    let Ok(gpu) = Device::new_metal(0) else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let Device::Metal(md) = &gpu else {
        unreachable!()
    };
    let cpu = Device::Cpu;
    // bf16-exact weights, so both engines compute with the same values.
    let tensors: HashMap<String, Tensor> = random_weights(&cfg, &cpu)
        .into_iter()
        .map(|(k, v)| {
            let t = v.as_tensor().detach().to_dtype(DType::BF16).unwrap();
            (k, t.to_dtype(DType::F32).unwrap())
        })
        .collect();
    let vb = VarBuilder::from_tensors(tensors.clone(), DType::F32, &cpu);
    let mut stepper = Stepper::new(
        DenseModel::from_varbuilder(cfg.clone(), &vb).unwrap(),
        bins_for,
    );
    let vb = VarBuilder::from_tensors(tensors, DType::BF16, &gpu);
    // Room for two positions at first, so prefill and stepping both grow the cache.
    let mut metal = MetalEngine::new(cfg.clone(), &vb, md, bins_for, 2).unwrap();

    let layout = |specs: &[crate::live::bins::TensorBins]| {
        specs
            .iter()
            .map(|s| (s.name.clone(), s.rb, s.cb))
            .collect::<Vec<_>>()
    };
    assert_eq!(layout(metal.specs()), layout(&stepper.specs));

    let mut cache = KvCache::new(cfg.n_layers);
    if !history.is_empty() {
        stepper.model.forward(history, &mut cache).unwrap();
        metal.prefill(history).unwrap();
    }
    for (i, &token) in tokens.iter().enumerate() {
        let follow = tokens[(i + 1) % tokens.len()];
        let (mut r1, mut r2) = (Rng::seeded(1), Rng::seeded(1));
        let choice = |rng| match forced {
            true => Choice::Forced(follow),
            false => Choice::Generate { temp: 0.0, rng },
        };
        let want = stepper.step(token, &mut cache, choice(&mut r1)).unwrap();
        let got = metal.step(token, choice(&mut r2)).unwrap();
        assert_eq!(got.next, want.next, "step {i}: next token");
        let mut off = 0;
        for spec in &stepper.specs {
            let (g, w) = (
                &got.bins[off..off + spec.len()],
                &want.bins[off..off + spec.len()],
            );
            off += spec.len();
            let scale = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (b, (g, w)) in g.iter().zip(w).enumerate() {
                assert!(
                    (g - w).abs() <= 2e-4 * scale + 1e-6,
                    "step {i}, {} bin {b}: metal {g} vs candle {w} (max |bin| {scale})",
                    spec.name
                );
            }
        }
        assert_eq!(off, got.bins.len());
    }
}

#[test]
fn matches_candle_qwen3_style_tied_generating() {
    compare(tiny_cfg(true, true, false), &[], &[3, 17, 5, 30], false);
}

#[test]
fn matches_candle_with_bias_untied_prefill_and_forced_tokens() {
    compare(
        tiny_cfg(false, false, true),
        &[5, 9, 1],
        &[7, 11, 2, 39],
        true,
    );
}

#[test]
fn rejects_token_ids_outside_the_vocabulary() {
    let Ok(gpu) = Device::new_metal(0) else {
        return;
    };
    let Device::Metal(md) = &gpu else {
        unreachable!()
    };
    let cfg = tiny_cfg(true, true, false);
    let tensors: HashMap<String, Tensor> = random_weights(&cfg, &Device::Cpu)
        .into_iter()
        .map(|(k, v)| (k, v.as_tensor().detach()))
        .collect();
    let vb = VarBuilder::from_tensors(tensors, DType::BF16, &gpu);
    let mut metal = MetalEngine::new(cfg, &vb, md, bins_for, 2).unwrap();
    assert!(metal.prefill(&[1, 40]).is_err());
    assert!(metal.step(40, Choice::Forced(1)).is_err());
    assert!(metal.step(1, Choice::Forced(40)).is_err());
    assert!(metal.step(1, Choice::Forced(2)).is_ok());
}

#[test]
fn matches_candle_with_llama3_rope_scaling() {
    let mut cfg = tiny_cfg(false, false, true);
    cfg.rope_scaling = Some(crate::live::config::RopeScaling::Llama3 {
        factor: 4.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max: 16.0,
    });
    compare(cfg, &[5, 9, 1, 30, 22], &[7, 11, 2], true);
}

fn tiny_engine(cfg: LiveConfig) -> Option<anyhow::Result<MetalEngine>> {
    let gpu = Device::new_metal(0).ok()?;
    let Device::Metal(md) = &gpu else {
        unreachable!()
    };
    let tensors: HashMap<String, Tensor> = random_weights(&cfg, &Device::Cpu)
        .into_iter()
        .map(|(k, v)| (k, v.as_tensor().detach()))
        .collect();
    let vb = VarBuilder::from_tensors(tensors, DType::BF16, &gpu);
    Some(MetalEngine::new(cfg, &vb, md, bins_for, 2))
}

#[test]
fn refuses_mlp_biases_and_stops_at_the_position_limit() {
    let mut cfg = tiny_cfg(true, true, false);
    cfg.mlp_bias = true;
    let Some(refused) = tiny_engine(cfg.clone()) else {
        return;
    };
    assert!(
        refused.is_err(),
        "no MLP-bias kernels: must fall back to candle"
    );
    cfg.mlp_bias = false;
    cfg.max_positions = 3;
    let mut metal = tiny_engine(cfg).unwrap().unwrap();
    metal.prefill(&[1, 2]).unwrap();
    assert!(metal.step(3, Choice::Forced(4)).is_ok());
    assert!(metal.step(4, Choice::Forced(5)).is_err());
}

#[test]
fn matches_candle_past_one_attention_chunk() {
    // More positions than `MIX_CHUNK`, so attention sums run in chunks.
    let history: Vec<u32> = (0..super::MIX_CHUNK as u32 + 20)
        .map(|i| (i * 7) % 40)
        .collect();
    compare(tiny_cfg(true, true, false), &history, &[3, 17], true);
}

/// The two engines on a real checkpoint (candle in f32 on the GPU), compared
/// per tensor by relative L2 error. Not run by default:
/// `LIVE_MODEL_DIR=/path/to/Qwen3-0.6B cargo test --release live::metal -- --ignored --nocapture`
#[test]
#[ignore]
fn matches_candle_on_a_checkpoint() {
    use crate::live::bins::choose_bins;
    use crate::live::engine::{CandleEngine, Engine};

    let dir = std::env::var("LIVE_MODEL_DIR").expect("set LIVE_MODEL_DIR to a dense HF checkpoint");
    let dir = std::path::Path::new(&dir);
    let gpu = Device::new_metal(0).unwrap();
    let Device::Metal(md) = &gpu else {
        unreachable!()
    };
    let bins_for = |_: &str, r, c, sparse| choose_bins(r, c, None, 32, sparse);
    let mut metal = MetalEngine::load(dir, md, bins_for).unwrap();
    let mut candle =
        CandleEngine::new(Stepper::new(DenseModel::load(dir, &gpu).unwrap(), bins_for));
    let ids: Vec<u32> = (0..41u32).map(|i| 1000 + (i * 37) % 5000).collect();
    let mut worst = (0f64, String::new());
    for (i, w) in ids.windows(2).enumerate() {
        let got = Engine::step(&mut metal, w[0], Choice::Forced(w[1])).unwrap();
        let want = candle.step(w[0], Choice::Forced(w[1])).unwrap();
        let mut off = 0;
        for spec in Engine::specs(&metal) {
            let (g, r) = (
                &got.bins[off..off + spec.len()],
                &want.bins[off..off + spec.len()],
            );
            off += spec.len();
            let err: f64 = g.iter().zip(r).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let norm: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum();
            let rel = (err / norm.max(1e-30)).sqrt();
            if rel > worst.0 {
                worst = (rel, format!("step {i} {}", spec.name));
            }
        }
    }
    println!("worst relative L2 error: {:.2e} at {}", worst.0, worst.1);
    assert!(worst.0 < 1e-3, "{worst:?}");
}
