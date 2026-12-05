//! The wgpu engine ([`live_engine::gpu`]) against the candle stepper (itself
//! checked against candle's weight gradients in `grad_check`) on tiny random
//! models: the same kernels the browser runs.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use live_engine::gpu::{Dtype, WgpuEngine};

use super::bins::{largest_divisor_at_most, TensorBins};
use super::config::LiveConfig;
use super::grad_check::{random_weights, tiny_cfg};
use super::model::{DenseModel, KvCache};
use super::step::{Choice, Rng, Stepper};

/// Layer 1 gets one row bin per tensor, so a bin spans several backward
/// partials; everything else gets up to four. Column bins cover whole groups
/// of four columns, as the GPU engine requires, so both engines bin alike.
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

/// Random weights rounded to bf16, so both engines compute with the same values.
fn weights(cfg: &LiveConfig) -> HashMap<String, Tensor> {
    random_weights(cfg, &Device::Cpu)
        .into_iter()
        .map(|(k, v)| {
            let t = v.as_tensor().detach().to_dtype(DType::BF16).unwrap();
            (k, t.to_dtype(DType::F32).unwrap())
        })
        .collect()
}

/// A wgpu engine holding `tensors`, its KV cache sized for `positions` at
/// first; `None` without a GPU adapter.
fn gpu_engine(
    cfg: &LiveConfig,
    tensors: &HashMap<String, Tensor>,
    positions: usize,
) -> Option<anyhow::Result<WgpuEngine>> {
    let gpu = match WgpuEngine::default_gpu() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no GPU ({e:#}); skipping");
            return None;
        }
    };
    Some((|| {
        let mut e = WgpuEngine::with_room(gpu, cfg.clone(), bins_for, positions)?;
        for (name, t) in tensors {
            let v = t.flatten_all()?.to_vec1::<f32>()?;
            e.put(name, Dtype::F32, bytemuck_f32(&v))?;
        }
        e.finish_load()?;
        Ok(e)
    })())
}

fn bytemuck_f32(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and u8 has alignment 1.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Run `history` then step through `tokens` on both engines; generated
/// (greedy) unless `forced`, in which case each step is told the next token.
fn compare(cfg: LiveConfig, history: &[u32], tokens: &[u32], forced: bool) {
    let tensors = weights(&cfg);
    // Room for two positions at first, so prefill and stepping both grow the cache.
    let Some(gpu) = gpu_engine(&cfg, &tensors, 2) else {
        return;
    };
    let mut gpu = gpu.unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let mut stepper = Stepper::new(
        DenseModel::from_varbuilder(cfg.clone(), &vb).unwrap(),
        bins_for,
    );
    let layout = |specs: &[TensorBins]| {
        specs
            .iter()
            .map(|s| (s.name.clone(), s.rb, s.cb))
            .collect::<Vec<_>>()
    };
    assert_eq!(layout(gpu.specs()), layout(&stepper.specs));

    let mut cache = KvCache::new(cfg.n_layers);
    if !history.is_empty() {
        stepper.model.forward(history, &mut cache).unwrap();
        gpu.prefill_sync(history).unwrap();
    }
    for (i, &token) in tokens.iter().enumerate() {
        let follow = tokens[(i + 1) % tokens.len()];
        let (mut r1, mut r2) = (Rng::seeded(1), Rng::seeded(1));
        let choice = |rng| match forced {
            true => Choice::Forced(follow),
            false => Choice::Generate { temp: 0.0, rng },
        };
        let want = stepper.step(token, &mut cache, choice(&mut r1)).unwrap();
        let got = gpu.step_sync(token, choice(&mut r2)).unwrap();
        assert_eq!(got.next, want.next, "step {i}: next token");
        assert_eq!(got.runner_up, want.runner_up, "step {i}: runner-up");
        assert!((got.margin - want.margin).abs() < 1e-3, "step {i}: margin");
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
                    "step {i}, {} bin {b}: wgpu {g} vs candle {w} (max |bin| {scale})",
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
fn matches_candle_with_llama3_rope_scaling() {
    let mut cfg = tiny_cfg(false, false, true);
    cfg.rope_scaling = Some(super::config::RopeScaling::Llama3 {
        factor: 4.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max: 16.0,
    });
    compare(cfg, &[5, 9, 1, 30, 22], &[7, 11, 2], true);
}

#[test]
fn matches_candle_past_one_attention_chunk() {
    // More positions than one attention chunk (128), so sums run in chunks.
    let history: Vec<u32> = (0..148u32).map(|i| (i * 7) % 40).collect();
    compare(tiny_cfg(true, true, false), &history, &[3, 17], true);
}

#[test]
fn rejects_bad_tokens_unloaded_weights_and_the_position_limit() {
    let mut cfg = tiny_cfg(true, true, false);
    cfg.max_positions = 3;
    let tensors = weights(&cfg);
    let Some(e) = gpu_engine(&cfg, &tensors, 2) else {
        return;
    };
    let mut e = e.unwrap();
    assert!(
        e.prefill_sync(&[1, 40]).is_err(),
        "token outside the vocabulary"
    );
    assert!(e.step_sync(40, Choice::Forced(1)).is_err());
    assert!(e.step_sync(1, Choice::Forced(40)).is_err());
    e.prefill_sync(&[1, 2]).unwrap();
    assert!(e.step_sync(3, Choice::Forced(4)).is_ok());
    assert!(
        e.step_sync(4, Choice::Forced(5)).is_err(),
        "past max_positions"
    );

    let gpu = WgpuEngine::default_gpu().unwrap();
    let mut unloaded = WgpuEngine::new(gpu, cfg.clone(), bins_for).unwrap();
    assert!(unloaded.step_sync(1, Choice::Forced(2)).is_err());
    assert!(unloaded.finish_load().is_err(), "every tensor is required");
    cfg.mlp_bias = true;
    let gpu = WgpuEngine::default_gpu().unwrap();
    assert!(
        WgpuEngine::new(gpu, cfg, bins_for).is_err(),
        "no MLP biases"
    );
}

/// Streaming a safetensors file in uneven chunks loads the same weights as
/// putting each tensor whole.
#[test]
fn streamed_safetensors_match_whole_tensors() {
    let cfg = tiny_cfg(false, true, true);
    let tensors = weights(&cfg);
    let Some(whole) = gpu_engine(&cfg, &tensors, 8) else {
        return;
    };
    let mut whole = whole.unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    // bf16 on disk, as checkpoints ship.
    let bf: HashMap<String, Tensor> = tensors
        .iter()
        .map(|(k, v)| (k.clone(), v.to_dtype(DType::BF16).unwrap()))
        .collect();
    candle_core::safetensors::save(&bf, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let gpu = WgpuEngine::default_gpu().unwrap();
    let mut streamed = WgpuEngine::with_room(gpu, cfg.clone(), bins_for, 8).unwrap();
    let mut at = 0;
    for n in (1..).map(|i| (i * 37) % 101 + 1) {
        let end = (at + n).min(bytes.len());
        streamed.feed(0, &bytes[at..end]).unwrap();
        at = end;
        if at == bytes.len() {
            break;
        }
    }
    streamed.finish_load().unwrap();
    for (t, next) in [(3, 9), (9, 4), (4, 30)] {
        let a = whole.step_sync(t, Choice::Forced(next)).unwrap();
        let b = streamed.step_sync(t, Choice::Forced(next)).unwrap();
        assert_eq!(a.bins, b.bins);
    }
}

/// The wgpu engine against candle on a real checkpoint, per tensor by
/// relative L2 error. Not run by default:
/// `LIVE_MODEL_DIR=/path/to/Qwen3-0.6B cargo test --release live::gpu_tests -- --ignored --nocapture`
#[test]
#[ignore]
fn matches_candle_on_a_checkpoint() {
    use super::bins::choose_bins;
    use super::engine::{CandleEngine, Engine};

    let dir = std::env::var("LIVE_MODEL_DIR").expect("set LIVE_MODEL_DIR to a dense HF checkpoint");
    let dir = std::path::Path::new(&dir);
    let bins_for = |_: &str, r, c, sparse| choose_bins(r, c, None, 32, sparse);
    let mut gpu = WgpuEngine::load_dir(dir, bins_for).unwrap();
    #[cfg(target_os = "macos")]
    let dev = Device::new_metal(0).unwrap();
    #[cfg(not(target_os = "macos"))]
    let dev = Device::Cpu;
    let mut candle =
        CandleEngine::new(Stepper::new(DenseModel::load(dir, &dev).unwrap(), bins_for));
    let ids: Vec<u32> = (0..41u32).map(|i| 1000 + (i * 37) % 5000).collect();
    let mut worst = (0f64, String::new());
    for (i, w) in ids.windows(2).enumerate() {
        let got = gpu.step_sync(w[0], Choice::Forced(w[1])).unwrap();
        let want = candle.step(w[0], Choice::Forced(w[1])).unwrap();
        let mut off = 0;
        for spec in gpu.specs() {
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
