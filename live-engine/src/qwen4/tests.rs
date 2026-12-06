//! The engine against the reference: a tiny random Qwen4 run through
//! Transformers (`tests/qwen4/make_fixtures.py`), decoding token by token in
//! f32. Every step's logits must match, and the last step's bins must equal
//! `W ⊙ ∂(logit(chosen) − logit(runner-up))/∂W` pooled the same way.

use std::path::{Path, PathBuf};

use super::ckpt::Checkpoint;
use super::config::Qwen4Config;
use super::Qwen4Engine;
use crate::bins::Kind;
use crate::gpu::ctx::Gpu;
use crate::step::Choice;

fn fixtures(variant: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/qwen4")
        .join(variant)
}

/// The engine at full resolution: a bin per row and four columns (a bin per
/// weight for rows read on the host). `None` without a GPU.
fn engine(dir: &Path) -> Option<Qwen4Engine> {
    let gpu = match pollster::block_on(Gpu::new()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no GPU ({e:#}); skipping");
            return None;
        }
    };
    let cfg = Qwen4Config::from_dir(dir).unwrap();
    let ck = Checkpoint::open(dir).unwrap();
    let bins_for = |_: &str, rows: usize, cols: usize, sparse: bool| {
        if sparse {
            (rows, cols)
        } else {
            (rows, cols / 4)
        }
    };
    Some(Qwen4Engine::new(gpu, cfg, ck, bins_for, &mut |_, _| {}, 64).unwrap())
}

struct Expected(Checkpoint);

impl Expected {
    fn open(dir: &Path) -> Self {
        Self(Checkpoint::open_files(dir, &["expected.safetensors".into()]).unwrap())
    }

    fn f(&self, k: &str) -> Vec<f32> {
        self.0.f32s(k).unwrap()
    }

    fn i(&self, k: &str) -> Vec<i64> {
        self.0.i64s(k).unwrap()
    }

    fn shape(&self, k: &str) -> Vec<usize> {
        self.0.get(k).unwrap().shape.clone()
    }
}

/// `None` if `got` is within `tol · max|want|` of `want` everywhere.
fn mismatch(got: &[f32], want: &[f32], tol: f32) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{} values, expected {}", got.len(), want.len()));
    }
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let (i, err) = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .enumerate()
        .fold(
            (0, 0f32),
            |a, (i, e)| if e > a.1 || e.is_nan() { (i, e) } else { a },
        );
    (err > tol * scale || err.is_nan()).then(|| {
        format!(
            "[{i}] = {} vs {}, error {err:.3e} of scale {scale:.3e}",
            got[i], want[i]
        )
    })
}

/// `[rows, cols]` pooled into `rb × cb` bins.
fn pool(imp: &[f32], rows: usize, cols: usize, rb: usize, cb: usize) -> Vec<f32> {
    let mut out = vec![0f32; rb * cb];
    for r in 0..rows {
        for c in 0..cols {
            out[r / (rows / rb) * cb + c / (cols / cb)] += imp[r * cols + c];
        }
    }
    out
}

/// Rows `[first, first + n)` of every slice of a sparse expectation
/// `[touched, rows, cols]` (with `.rows`), as a dense `[total, n, cols]`'s
/// slice `index`, or zeros if `index` was untouched.
fn touched_slice(ex: &Expected, key: &str, index: usize, first: usize, n: usize) -> Vec<f32> {
    let shape = ex.shape(key);
    let (rows, cols) = (shape[1], shape[2]);
    let all = ex.f(key);
    match ex
        .i(&format!("{key}.rows"))
        .iter()
        .position(|&r| r as usize == index)
    {
        Some(k) => all[(k * rows + first) * cols..(k * rows + first + n) * cols].to_vec(),
        None => vec![0.0; n * cols],
    }
}

/// A sparse 2-D expectation (touched rows of a `[n_rows, cols]` table, with
/// `.rows` global ids) as full-resolution bins of rows `[lo, lo + n_rows)`.
fn sparse_rows(ex: &Expected, key: &str, lo: usize, n_rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; n_rows * cols];
    let vals = ex.f(key);
    for (k, &r) in ex.i(&format!("{key}.rows")).iter().enumerate() {
        let r = r as usize;
        if (lo..lo + n_rows).contains(&r) {
            for c in 0..cols {
                out[(r - lo) * cols + c] += vals[k * cols + c];
            }
        }
    }
    out
}

/// The expected bins of every spec, from the case's importances.
fn expected_bins(e: &Qwen4Engine, ex: &Expected, case: &str) -> Vec<(String, Vec<f32>)> {
    let p = Qwen4Config::prefix();
    let imp = |name: &str| format!("{case}.imp.{}", name.strip_prefix(p).unwrap_or(name));
    let (i, d) = (e.cfg.moe_inter, e.cfg.hidden);
    e.specs
        .iter()
        .map(|s| {
            let want = match s.kind {
                Kind::Dense(_) => pool(&ex.f(&imp(&s.name)), s.rows, s.cols, s.rb, s.cb),
                Kind::Expert { layer, expert } => {
                    let base = format!("{case}.imp.layers.{layer}.mlp.experts");
                    let part = s.name.rsplit('.').find(|w| w.ends_with("proj")).unwrap();
                    let gu = format!("{base}.gate_up_proj");
                    let raw = match part {
                        "gate_up_proj" => touched_slice(ex, &gu, expert, 0, 2 * i),
                        "gate_proj" => touched_slice(ex, &gu, expert, 0, i),
                        "up_proj" => touched_slice(ex, &gu, expert, i, i),
                        "down_proj" => {
                            touched_slice(ex, &format!("{base}.down_proj"), expert, 0, d)
                        }
                        other => panic!("{other}"),
                    };
                    pool(&raw, s.rows, s.cols, s.rb, s.cb)
                }
                Kind::Gathered(k) => {
                    let base = s.name.split(".ngram_embedding.").next().unwrap();
                    let key = format!("{}.ngram_embedding.weight", imp(base));
                    sparse_rows(ex, &key, k * s.rows, s.rows, s.cols)
                }
                Kind::Embed | Kind::Unembed => sparse_rows(ex, &imp(&s.name), 0, s.rows, s.cols),
            };
            (s.name.clone(), want)
        })
        .collect()
}

/// Decode `case` token by token, checking the logits at every step and the
/// last step's chosen token, runner-up and bins.
fn check_case(e: &mut Qwen4Engine, ex: &Expected, case: &str) -> Vec<String> {
    let ids = ex.i(&format!("{case}.ids"));
    let logits = ex.f(&format!("{case}.logits"));
    let chosen = ex.i(&format!("{case}.chosen"));
    let vocab = e.cfg.vocab;
    let mut bad = Vec::new();
    e.reset();
    let mut last = None;
    for (t, &id) in ids.iter().enumerate() {
        let next = ids.get(t + 1).copied().unwrap_or(chosen[0]) as u32;
        let out = e.step_sync(id as u32, Choice::Forced(next)).unwrap();
        if let Some(m) = mismatch(&e.logits, &logits[t * vocab..(t + 1) * vocab], 1e-3) {
            bad.push(format!("{case}: logits at step {t}: {m}"));
        }
        last = Some(out);
    }
    let out = last.unwrap();
    if out.runner_up as i64 != chosen[1] {
        bad.push(format!(
            "{case}: runner-up {} instead of {}",
            out.runner_up, chosen[1]
        ));
        return bad;
    }
    let mut at = 0;
    for (name, want) in expected_bins(e, ex, case) {
        let got = &out.bins[at..at + want.len()];
        at += want.len();
        if let Some(m) = mismatch(got, &want, 2e-3) {
            bad.push(format!("{case}: bins of {name}: {m}"));
        }
    }
    bad
}

fn check(variant: &str, cases: &[&str]) {
    let dir = fixtures(variant);
    let Some(mut e) = engine(&dir) else {
        return;
    };
    let ex = Expected::open(&dir);
    let bad: Vec<String> = cases
        .iter()
        .flat_map(|c| check_case(&mut e, &ex, c))
        .collect();
    assert!(
        bad.is_empty(),
        "{} mismatches:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn bf16_matches_transformers() {
    // long: the indexer drops groups; aligned: the current token completes a
    // group; short: fewer tokens than the n-gram context and the conv kernel.
    check("bf16", &["long", "aligned", "short"]);
}

#[test]
fn fp8_matches_transformers() {
    check("fp8", &["long"]);
}

/// The real checkpoint, greedily: load time, the reply to a fixed prompt,
/// and step times. Not run by default:
/// `LIVE_MODEL_DIR=…/Qwen4-35B-A3B cargo test --release -p live-engine real_weights -- --ignored --nocapture`
#[test]
#[ignore]
fn real_weights() {
    use crate::text::{Detok, TextCodec};
    use std::time::Instant;
    let dir = PathBuf::from(std::env::var("LIVE_MODEL_DIR").expect("set LIVE_MODEL_DIR"));
    let t0 = Instant::now();
    let mut last = 0;
    let mut e = Qwen4Engine::load_dir(
        &dir,
        |_, r, c, sparse| crate::bins::choose_bins(r, c, None, 32, sparse),
        &mut |sent, total| {
            let pct = sent * 100 / total.max(1);
            if pct >= last + 10 {
                last = pct;
                eprintln!("  {pct}% ({:.1}s)", t0.elapsed().as_secs_f64());
            }
        },
    )
    .unwrap();
    let bins: usize = e.specs().iter().map(|s| s.len()).sum();
    let t = Instant::now();
    e.prefill_sync(&[]).unwrap();
    e.gpu.wait().unwrap();
    println!("drained in {:.1}s", t.elapsed().as_secs_f64());
    println!(
        "load: {:.1}s on {}; {} tensors, {bins} bins",
        t0.elapsed().as_secs_f64(),
        e.adapter(),
        e.specs().len()
    );
    let text = TextCodec::load(&dir).unwrap();
    let thinking = std::env::var("LIVE_THINKING").is_ok();
    let prompt = std::env::var("LIVE_PROMPT")
        .unwrap_or("What is the capital of France? Answer in one sentence.".into());
    let ids = text.chat_prompt(&prompt, thinking).unwrap();
    println!("prompt ids: {ids:?}");
    e.profile = true;
    let (mut times, mut phases) = (vec![], vec![]);
    let mut detok = Detok::default();
    let mut reply = String::new();
    let stop = [248044u32, 248046];
    let mut token = ids[0];
    let mut rng = crate::step::Rng::seeded(0);
    let n: usize = std::env::var("LIVE_TOKENS").map_or(40, |v| v.parse().unwrap());
    for t in 0..ids.len() + n {
        let choice = match ids.get(t + 1) {
            Some(&next) => Choice::Forced(next),
            None => Choice::Generate {
                temp: 0.0,
                rng: &mut rng,
            },
        };
        let s = Instant::now();
        let out = e.step_sync(token, choice).unwrap();
        times.push(s.elapsed().as_secs_f64() * 1e3);
        phases.push(e.phase_ms);
        eprintln!(
            "  step {t}: {:.0} ms (forward {:.0}, backward {:.0}, bins {:.0}) -> {} {:?}",
            times[t],
            e.phase_ms[0],
            e.phase_ms[1],
            e.phase_ms[2],
            out.next,
            text.token_text(out.next)
        );
        assert!(
            out.bins.iter().all(|v| v.is_finite()),
            "non-finite bins at step {t}"
        );
        if t + 1 >= ids.len() {
            reply.push_str(&detok.push(&text, out.next));
            if stop.contains(&out.next) {
                break;
            }
        }
        token = out.next;
    }
    println!("reply: {reply:?}");
    let k = times.len().min(5);
    let mut steady = times[k..].to_vec();
    steady.sort_by(f64::total_cmp);
    let avg = |i: usize| phases[k..].iter().map(|p| p[i]).sum::<f64>() / (phases.len() - k) as f64;
    println!(
        "steps: first {:.0} ms, median {:.0} ms, p90 {:.0} ms; forward {:.0}, backward {:.0}, bins {:.0} ms",
        times[0],
        steady[steady.len() / 2],
        steady[steady.len() * 9 / 10],
        avg(0),
        avg(1),
        avg(2)
    );
}
