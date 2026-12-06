//! A safetensors checkpoint read in place: every file memory-mapped, and an
//! index of where each tensor's bytes are. Qwen4's weights are uploaded to
//! the GPU from here, and its embedding and n-gram tables are read from here
//! row by row, so they never take GPU memory.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, ensure, Context};
use memmap2::Mmap;

/// A tensor element type in a safetensors header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dt {
    Bf16,
    F16,
    F32,
    F8E4M3,
    I64,
}

impl Dt {
    fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "BF16" => Self::Bf16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F8_E4M3" => Self::F8E4M3,
            "I64" => Self::I64,
            other => bail!("unsupported tensor dtype {other}"),
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F8E4M3 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub file: usize,
    pub dt: Dt,
    pub shape: Vec<usize>,
    /// Byte range within the file.
    pub start: usize,
    pub end: usize,
}

impl TensorRef {
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct Checkpoint {
    maps: Vec<Mmap>,
    pub tensors: HashMap<String, TensorRef>,
}

impl Checkpoint {
    /// Map `model.safetensors`, or every file `model.safetensors.index.json` names.
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let files = if index.exists() {
            crate::shapes::shard_names(&std::fs::read(&index)?)?
        } else {
            vec!["model.safetensors".to_string()]
        };
        Self::open_files(dir, &files)
    }

    /// Map the safetensors `files` in `dir`.
    pub fn open_files(dir: &Path, files: &[String]) -> anyhow::Result<Self> {
        let mut maps = Vec::new();
        let mut tensors = HashMap::new();
        for (i, name) in files.iter().enumerate() {
            let path = dir.join(name);
            let f = std::fs::File::open(&path)
                .with_context(|| format!("opening {}", path.display()))?;
            // SAFETY: the checkpoint is read-only input; nothing here writes it.
            let map =
                unsafe { Mmap::map(&f) }.with_context(|| format!("mapping {}", path.display()))?;
            ensure!(
                map.len() >= 8,
                "{} is not a safetensors file",
                path.display()
            );
            let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
            ensure!(
                n < 100 << 20 && 8 + n <= map.len(),
                "{}: bad safetensors header",
                path.display()
            );
            let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&map[8..8 + n])
                .with_context(|| format!("parsing {}", path.display()))?;
            for (tname, info) in header {
                if tname == "__metadata__" {
                    continue;
                }
                let dt = Dt::parse(info["dtype"].as_str().unwrap_or("?"))
                    .with_context(|| tname.clone())?;
                let shape: Vec<usize> = info["shape"]
                    .as_array()
                    .context("shape")?
                    .iter()
                    .filter_map(|v| v.as_u64().map(|v| v as usize))
                    .collect();
                let off = info["data_offsets"].as_array().context("data_offsets")?;
                let a = off[0].as_u64().context("offset")? as usize + 8 + n;
                let b = off[1].as_u64().context("offset")? as usize + 8 + n;
                ensure!(
                    b <= map.len() && b - a == shape.iter().product::<usize>() * dt.size(),
                    "{tname}: byte range does not match its shape"
                );
                tensors.insert(
                    tname,
                    TensorRef {
                        file: i,
                        dt,
                        shape,
                        start: a,
                        end: b,
                    },
                );
            }
            maps.push(map);
        }
        Ok(Self { maps, tensors })
    }

    pub fn get(&self, name: &str) -> anyhow::Result<&TensorRef> {
        self.tensors
            .get(name)
            .with_context(|| format!("the checkpoint has no tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The bytes of tensor `t`.
    pub fn bytes(&self, t: &TensorRef) -> &[u8] {
        &self.maps[t.file][t.start..t.end]
    }

    /// A small tensor as f32 values (bf16, f16 or f32).
    pub fn f32s(&self, name: &str) -> anyhow::Result<Vec<f32>> {
        let t = self.get(name)?;
        let b = self.bytes(t);
        Ok(match t.dt {
            Dt::F32 => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            Dt::Bf16 => b
                .chunks_exact(2)
                .map(|c| bf16(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            Dt::F16 => b
                .chunks_exact(2)
                .map(|c| crate::gpu::weights::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => bail!("{name} is {other:?}, not a float tensor"),
        })
    }

    pub fn i64s(&self, name: &str) -> anyhow::Result<Vec<i64>> {
        let t = self.get(name)?;
        ensure!(t.dt == Dt::I64, "{name} is {:?}, not I64", t.dt);
        Ok(self
            .bytes(t)
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Row `r` of a 2-D bf16, f16, f32 or e4m3 tensor (e4m3 scaled by `scale`).
    pub fn row(&self, t: &TensorRef, r: usize, scale: f32, out: &mut [f32]) {
        let cols = t.shape[1];
        let sz = t.dt.size();
        let b = &self.maps[t.file][t.start + r * cols * sz..t.start + (r + 1) * cols * sz];
        match t.dt {
            Dt::Bf16 => {
                for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
                    *o = bf16(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            Dt::F16 => {
                for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
                    *o = crate::gpu::weights::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            Dt::F32 => {
                for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            Dt::F8E4M3 => {
                for (o, &c) in out.iter_mut().zip(b) {
                    *o = e4m3(c) * scale;
                }
            }
            Dt::I64 => out.fill(0.0),
        }
    }
}

pub fn bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// An FP8 e4m3 (fn) byte as f32.
pub fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let ex = (b >> 3) & 15;
    let m = (b & 7) as f32;
    if ex == 0 {
        sign * m * 2f32.powi(-9)
    } else if ex == 15 && b & 7 == 7 {
        f32::NAN
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(ex as i32 - 7)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_matches_reference_values() {
        // torch.tensor([...]).to(torch.float8_e4m3fn).view(torch.uint8)
        for (b, f) in [
            (0x00u8, 0.0f32),
            (0x38, 1.0),
            (0xb8, -1.0),
            (0x7e, 448.0),
            (0x01, 0.001953125),
            (0x08, 0.015625),
            (0x3c, 1.5),
        ] {
            assert_eq!(e4m3(b), f, "{b:#04x}");
        }
        assert!(e4m3(0x7f).is_nan());
    }
}
