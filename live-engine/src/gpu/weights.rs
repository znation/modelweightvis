//! The checkpoint on the GPU as the kernels read it, and a streaming loader
//! that fills it from safetensors bytes.
//!
//! Matrices are bf16 (the dtype most checkpoints ship; others are converted
//! on the way in), packed two to a `u32`. The linear layers that read the same
//! input are stacked by rows into one array per layer, q|k|v and gate|up, so
//! one dispatch covers each group and no kernel binds more than WebGPU's
//! default eight storage arrays. Norm weights and biases are f32.
//!
//! The loader takes each safetensors file as a byte stream, in order, and
//! writes every tensor it needs into place as its bytes arrive, so neither
//! side ever holds a whole checkpoint in memory: the browser feeds it chunks
//! of a `fetch` body.

use std::collections::HashMap;

use anyhow::{bail, ensure, Context};

use super::ctx::{Buf, Gpu};
use crate::config::LiveConfig;
use crate::shapes::tap_shapes;

pub struct LayerWeights {
    /// `[q; k; v]` and `[gate; up]`, stacked by rows; o; down.
    pub qkv: Buf,
    pub o: Buf,
    pub gu: Buf,
    pub down: Buf,
    pub qkv_bias: Option<Buf>,
    pub o_bias: Option<Buf>,
    pub input_norm: Buf,
    pub post_norm: Buf,
    /// Per-head Q/K RMSNorm weights (Qwen3).
    pub qk_norm: Option<(Buf, Buf)>,
}

pub struct Weights {
    pub layers: Vec<LayerWeights>,
    pub embed: Buf,
    /// The embedding again when tied.
    pub unembed: Buf,
    pub final_norm: Buf,
}

/// Element type of a destination array.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum To {
    Bf16,
    F32,
}

/// Where one checkpoint tensor goes: `elems` elements at element `at` of `buf`.
#[derive(Clone)]
struct Dest {
    buf: Buf,
    at: usize,
    elems: usize,
    to: To,
}

/// A source element type the loader converts from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
}

impl Dtype {
    fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "BF16" => Self::Bf16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            other => bail!("--live reads BF16, F16 or F32 weights, not {other} (quantized checkpoints are not supported)"),
        })
    }

    fn size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

impl Weights {
    /// Allocate every array and a [`Loader`] that fills them.
    pub fn alloc(gpu: &Gpu, cfg: &LiveConfig) -> anyhow::Result<(Self, Loader)> {
        let mut dests: HashMap<String, Dest> = HashMap::new();
        let mut add = |name: String, buf: &Buf, at: usize, elems: usize, to: To| {
            dests.insert(
                name,
                Dest {
                    buf: buf.clone(),
                    at,
                    elems,
                    to,
                },
            );
        };
        // bf16 arrays hold two elements per 4-byte word.
        let mat = |rows: usize, cols: usize| gpu.zeros((rows * cols).div_ceil(2));
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let taps = tap_shapes(cfg);
        let mut layers = Vec::new();
        for l in 0..cfg.n_layers {
            let p = format!("model.layers.{l}");
            let rows_of = |i: usize| taps[i].1;
            let qkv_rows = rows_of(0) + rows_of(1) + rows_of(2);
            let qkv = mat(qkv_rows, h)?;
            let o = mat(rows_of(3), taps[3].2)?;
            let gu = mat(rows_of(4) + rows_of(5), h)?;
            let down = mat(rows_of(6), taps[6].2)?;
            let qkv_bias = if taps[0].3 {
                Some(gpu.zeros(qkv_rows)?)
            } else {
                None
            };
            let o_bias = if taps[3].3 { Some(gpu.zeros(h)?) } else { None };
            let mut row = 0;
            for (i, (name, out, inn, bias)) in taps.iter().enumerate() {
                let (buf, at) = match i {
                    0..=2 => (&qkv, row),
                    3 => (&o, 0),
                    4 | 5 => (&gu, if i == 4 { 0 } else { rows_of(4) }),
                    _ => (&down, 0),
                };
                add(
                    format!("{p}.{name}.weight"),
                    buf,
                    at * inn,
                    out * inn,
                    To::Bf16,
                );
                if *bias {
                    let (bb, bat) = match i {
                        0..=2 => (qkv_bias.as_ref(), row),
                        3 => (o_bias.as_ref(), 0),
                        _ => bail!("--live's GPU engine has no MLP biases (mlp_bias)"),
                    };
                    let bb = bb.context("bias array")?;
                    add(format!("{p}.{name}.bias"), bb, bat, *out, To::F32);
                }
                if i <= 2 {
                    row += out;
                }
            }
            let input_norm = gpu.zeros(h)?;
            let post_norm = gpu.zeros(h)?;
            add(
                format!("{p}.input_layernorm.weight"),
                &input_norm,
                0,
                h,
                To::F32,
            );
            add(
                format!("{p}.post_attention_layernorm.weight"),
                &post_norm,
                0,
                h,
                To::F32,
            );
            let qk_norm = if cfg.qk_norm {
                let (qn, kn) = (gpu.zeros(d)?, gpu.zeros(d)?);
                add(format!("{p}.self_attn.q_norm.weight"), &qn, 0, d, To::F32);
                add(format!("{p}.self_attn.k_norm.weight"), &kn, 0, d, To::F32);
                Some((qn, kn))
            } else {
                None
            };
            layers.push(LayerWeights {
                qkv,
                o,
                gu,
                down,
                qkv_bias,
                o_bias,
                input_norm,
                post_norm,
                qk_norm,
            });
        }
        let embed = mat(cfg.vocab, h)?;
        add(
            "model.embed_tokens.weight".into(),
            &embed,
            0,
            cfg.vocab * h,
            To::Bf16,
        );
        let unembed = if cfg.tied {
            embed.clone()
        } else {
            let u = mat(cfg.vocab, h)?;
            add("lm_head.weight".into(), &u, 0, cfg.vocab * h, To::Bf16);
            u
        };
        let final_norm = gpu.zeros(h)?;
        add("model.norm.weight".into(), &final_norm, 0, h, To::F32);
        let weights = Self {
            layers,
            embed,
            unembed,
            final_norm,
        };
        Ok((
            weights,
            Loader {
                dests,
                done: HashMap::new(),
                files: HashMap::new(),
            },
        ))
    }
}

/// One tensor being written as its bytes arrive.
struct Writer {
    dest: Dest,
    from: Dtype,
    /// Source bytes received so far, and those held back until a whole
    /// write unit (see [`Writer::unit`]) is in.
    seen: usize,
    carry: Vec<u8>,
    /// Destination bytes written so far.
    written: u64,
}

impl Writer {
    /// Source bytes per write: two elements into bf16 (one 4-byte word), one into f32.
    fn unit(&self) -> usize {
        self.from.size() * if self.dest.to == To::Bf16 { 2 } else { 1 }
    }

    fn push(&mut self, gpu: &Gpu, mut bytes: &[u8]) {
        self.seen += bytes.len();
        let unit = self.unit();
        if !self.carry.is_empty() {
            let take = (unit - self.carry.len()).min(bytes.len());
            self.carry.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.carry.len() < unit {
                return;
            }
            let carry = std::mem::take(&mut self.carry);
            self.emit(gpu, &carry);
        }
        let whole = bytes.len() / unit * unit;
        if whole > 0 {
            self.emit(gpu, &bytes[..whole]);
        }
        self.carry.extend_from_slice(&bytes[whole..]);
    }

    fn emit(&mut self, gpu: &Gpu, src: &[u8]) {
        let out = convert(src, self.from, self.dest.to);
        let at = self.dest.at as u64 * if self.dest.to == To::Bf16 { 2 } else { 4 };
        gpu.write(&self.dest.buf, at + self.written, &out);
        self.written += out.len() as u64;
    }
}

/// Per safetensors file: the header being read, then the tensors it holds.
#[derive(Default)]
struct FileState {
    /// Bytes received so far.
    pos: usize,
    head: Vec<u8>,
    /// Byte offset where tensor data starts, once the header is parsed.
    data_at: Option<usize>,
    /// Tensors this engine needs: (start, end) in the data section, name.
    wanted: Vec<(usize, usize, String)>,
    writers: HashMap<String, Writer>,
}

pub struct Loader {
    dests: HashMap<String, Dest>,
    /// Tensors fully written.
    done: HashMap<String, ()>,
    files: HashMap<usize, FileState>,
}

impl Loader {
    /// The next `bytes` of safetensors file `file` (files may interleave;
    /// each file's bytes must arrive in order).
    pub fn feed(&mut self, gpu: &Gpu, file: usize, mut bytes: &[u8]) -> anyhow::Result<()> {
        let st = self.files.entry(file).or_default();
        if st.data_at.is_none() {
            let need = if st.head.len() < 8 {
                8 - st.head.len()
            } else {
                8 + u64::from_le_bytes(st.head[..8].try_into()?) as usize - st.head.len()
            };
            let take = need.min(bytes.len());
            st.head.extend_from_slice(&bytes[..take]);
            st.pos += take;
            bytes = &bytes[take..];
            if st.head.len() == 8 {
                let n = u64::from_le_bytes(st.head[..8].try_into()?);
                ensure!(
                    n < 100 << 20,
                    "file {file}: implausible safetensors header ({n} bytes)"
                );
                return self.feed(gpu, file, bytes);
            }
            if st.head.len() < 8 || take < need {
                return Ok(());
            }
            let header: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&st.head[8..]).context("parsing a safetensors header")?;
            st.data_at = Some(st.head.len());
            for (name, info) in header {
                let Some(dest) = self.dests.get(&name) else {
                    continue;
                };
                let dtype = Dtype::parse(info["dtype"].as_str().unwrap_or("?"))
                    .with_context(|| name.clone())?;
                let shape: Vec<usize> = info["shape"]
                    .as_array()
                    .context("shape")?
                    .iter()
                    .filter_map(|v| v.as_u64().map(|v| v as usize))
                    .collect();
                let elems: usize = shape.iter().product();
                ensure!(
                    elems == dest.elems,
                    "{name} has shape {shape:?}, but config.json implies {} elements",
                    dest.elems
                );
                let off = info["data_offsets"].as_array().context("data_offsets")?;
                let (a, b) = (
                    off[0].as_u64().context("offset")? as usize,
                    off[1].as_u64().context("offset")? as usize,
                );
                ensure!(
                    b - a == elems * dtype.size(),
                    "{name}: byte range does not match its shape"
                );
                st.writers.insert(
                    name.clone(),
                    Writer {
                        dest: dest.clone(),
                        from: dtype,
                        seen: 0,
                        carry: Vec::new(),
                        written: 0,
                    },
                );
                st.wanted.push((a, b, name));
            }
            st.wanted.sort();
        }
        let data_at = st.data_at.unwrap_or(0);
        let (lo, hi) = (st.pos - data_at, st.pos - data_at + bytes.len());
        st.pos += bytes.len();
        // Tensors overlapping [lo, hi) of the data section.
        let first = st.wanted.partition_point(|(_, end, _)| *end <= lo);
        for (a, b, name) in &st.wanted[first..] {
            if *a >= hi {
                break;
            }
            let (s, e) = ((*a).max(lo), (*b).min(hi));
            let w = st.writers.get_mut(name).context("writer")?;
            w.push(gpu, &bytes[s - lo..e - lo]);
            if w.seen == b - a {
                ensure!(w.carry.is_empty(), "{name}: odd element count for bf16");
                self.done.insert(name.clone(), ());
            }
        }
        Ok(())
    }

    /// Write a whole tensor at once (tests, or callers that hold it already).
    pub fn put(&mut self, gpu: &Gpu, name: &str, dtype: Dtype, bytes: &[u8]) -> anyhow::Result<()> {
        let dest = self
            .dests
            .get(name)
            .with_context(|| format!("no tensor {name} here"))?;
        ensure!(
            bytes.len() == dest.elems * dtype.size(),
            "{name}: wrong size"
        );
        let mut w = Writer {
            dest: dest.clone(),
            from: dtype,
            seen: 0,
            carry: Vec::new(),
            written: 0,
        };
        w.push(gpu, bytes);
        ensure!(w.carry.is_empty(), "{name}: odd element count for bf16");
        self.done.insert(name.to_string(), ());
        Ok(())
    }

    /// Names of the tensors still missing.
    pub fn missing(&self) -> Vec<String> {
        let mut m: Vec<String> = self
            .dests
            .keys()
            .filter(|n| !self.done.contains_key(*n))
            .cloned()
            .collect();
        m.sort();
        m
    }

    pub fn finish(&self) -> anyhow::Result<()> {
        let m = self.missing();
        ensure!(
            m.is_empty(),
            "{} tensors were not in the checkpoint (first: {})",
            m.len(),
            m.first().map_or("", String::as_str)
        );
        Ok(())
    }
}

/// `src` (whole elements of `from`) as the bytes of `to`.
fn convert(src: &[u8], from: Dtype, to: To) -> Vec<u8> {
    match (from, to) {
        (Dtype::Bf16, To::Bf16) => src.to_vec(),
        (_, To::Bf16) => src
            .chunks_exact(from.size())
            .flat_map(|c| f32_to_bf16(read_f32(c, from)).to_le_bytes())
            .collect(),
        (_, To::F32) => src
            .chunks_exact(from.size())
            .flat_map(|c| read_f32(c, from).to_le_bytes())
            .collect(),
    }
}

fn read_f32(c: &[u8], from: Dtype) -> f32 {
    match from {
        Dtype::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
        Dtype::Bf16 => f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16),
        Dtype::F16 => f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
    }
}

/// Round to nearest even, as `half::bf16::from_f32` (and so candle) does.
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise the mantissa.
            let shift = man.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((man << shift) & 0x3ff) << 13
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, _) => sign | 0x7fc0_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_conversions_match_reference_values() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x7bff, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x0200, 3.051_757_8e-5),
            (0x0000, 0.0),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#06x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        // Ties round to even: 1 + 2^-8 sits halfway between two bf16 values.
        assert_eq!(f32_to_bf16(1.0 + 1.0 / 256.0), 0x3f80);
        assert_eq!(f32_to_bf16(1.0 + 3.0 / 256.0), 0x3f82);
        assert!(f32::from_bits((f32_to_bf16(f32::NAN) as u32) << 16).is_nan());
    }
}
