//! A thin layer over candle's Metal device for the fused kernels: the compiled
//! library, CPU-visible arrays, and an encoder wrapper that records a whole
//! phase of dispatches into one compute encoder.

use candle_core::{MetalDevice, Result, Storage, Tensor};
use candle_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, MTLResourceOptions,
};
use objc2_metal::MTLSize;

const SOURCE: &str = include_str!("kernels.metal");

macro_rules! kernels {
    ($($variant:ident => $name:literal),* $(,)?) => {
        /// The kernels of `kernels.metal`.
        #[derive(Clone, Copy)]
        pub enum K { $($variant),* }
        const NAMES: &[&str] = &[$($name),*];
    };
}

kernels! {
    EmbedRow => "embed_row",
    RmsNorm => "rms_norm",
    Gemv => "gemv",
    GemvGlu => "gemv_glu",
    QkRope => "qk_rope",
    AttnScores => "attn_scores",
    AttnSoftmax => "attn_softmax",
    AttnMix => "attn_mix",
    AttnMixReduce => "attn_mix_reduce",
    UnembedDiff => "unembed_diff",
    RmsNormBwd => "rms_norm_bwd",
    LinBwdPartial => "lin_bwd_partial",
    LinBwdReduce => "lin_bwd_reduce",
    AttnBwdScores => "attn_bwd_scores",
    AttnBwdKv => "attn_bwd_kv",
    QkRopeBwd => "qk_rope_bwd",
    PoolRows => "pool_rows",
}

pub fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("live metal: {e}"))
}

/// A kernel argument: a buffer and a byte offset into it.
pub type Arg<'a> = (&'a Buffer, usize);

/// An array on the GPU: `len` elements starting `offset` bytes into `buffer`.
#[derive(Clone)]
pub struct Buf {
    buffer: Buffer,
    offset: usize,
    len: usize,
}

impl Buf {
    /// The storage behind a contiguous candle tensor on the Metal device. The
    /// caller keeps the tensor alive for as long as the `Buf` is used.
    pub fn of_tensor(t: &Tensor) -> Result<Self> {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Metal(ms) = &*storage else {
            return Err(err("tensor is not on the Metal device"));
        };
        if !layout.is_contiguous() {
            return Err(err("tensor is not contiguous"));
        }
        Ok(Self {
            buffer: ms.buffer().clone(),
            offset: layout.start_offset() * t.dtype().size_in_bytes(),
            len: t.elem_count(),
        })
    }

    pub fn arg(&self) -> Arg<'_> {
        (&self.buffer, self.offset)
    }

    /// The f32 array starting `floats` elements in.
    pub fn at(&self, floats: usize) -> Arg<'_> {
        (&self.buffer, self.offset + 4 * floats)
    }

    /// The contents as f32. Callers read only after [`Gpu::wait`], when no
    /// queued work can still write the buffer.
    pub fn read(&self) -> &[f32] {
        // SAFETY: `Gpu::zeros` buffers are CPU-visible (shared storage) and
        // hold `len` f32s from `offset`; the GPU is idle between phases.
        unsafe {
            std::slice::from_raw_parts(self.buffer.contents().add(self.offset).cast(), self.len)
        }
    }

    /// Copy `data` into the start of the array (same idle-GPU rule as [`Self::read`]).
    pub fn write(&self, data: &[f32]) {
        assert!(data.len() <= self.len, "write past the end of a GPU array");
        // SAFETY: as in `read`; `data` fits.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.buffer.contents().add(self.offset).cast(),
                data.len(),
            )
        }
    }
}

pub struct Gpu {
    dev: MetalDevice,
    pipes: Vec<ComputePipeline>,
}

impl Gpu {
    pub fn new(dev: &MetalDevice) -> Result<Self> {
        let raw = dev.metal_device();
        let lib = raw.new_library_with_source(SOURCE, None).map_err(err)?;
        let pipes = NAMES
            .iter()
            .map(|name| {
                let f = lib.get_function(name, None).map_err(err)?;
                raw.new_compute_pipeline_state_with_function(&f)
                    .map_err(err)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            dev: dev.clone(),
            pipes,
        })
    }

    /// A zeroed, CPU-visible array of `len` f32s.
    pub fn zeros(&self, len: usize) -> Result<Buf> {
        let bytes = (4 * len).max(16);
        let buffer = self
            .dev
            .metal_device()
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared)
            .map_err(err)?;
        // SAFETY: a fresh shared buffer of `bytes` bytes.
        unsafe { std::ptr::write_bytes(buffer.contents(), 0, bytes) };
        Ok(Buf {
            buffer,
            offset: 0,
            len,
        })
    }

    pub fn upload(&self, data: &[f32]) -> Result<Buf> {
        let b = self.zeros(data.len())?;
        b.write(data);
        Ok(b)
    }

    /// Start recording a phase. Dispatches run in order (a serial encoder);
    /// dropping the [`Enc`] ends the encoder and [`Self::wait`] runs it.
    pub fn encoder(&self) -> Result<Enc<'_>> {
        Ok(Enc {
            pipes: &self.pipes,
            enc: self.dev.command_encoder()?,
        })
    }

    /// Commit everything recorded and block until the GPU is done.
    pub fn wait(&self) -> Result<()> {
        self.dev.wait_until_completed()
    }
}

pub struct Enc<'a> {
    pipes: &'a [ComputePipeline],
    enc: ComputeCommandEncoder,
}

fn size(w: usize, h: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: 1,
    }
}

impl Enc<'_> {
    fn bind(&self, k: K, args: &[Arg], params: &[u32]) {
        self.enc.set_compute_pipeline_state(&self.pipes[k as usize]);
        for (i, (b, off)) in args.iter().enumerate() {
            self.enc.set_buffer(i, Some(b), *off);
        }
        self.enc
            .set_bytes_directly(args.len(), 4 * params.len(), params.as_ptr().cast());
    }

    /// `grid` threads (x, y), in threadgroups `group` wide.
    pub fn threads(&self, k: K, args: &[Arg], params: &[u32], grid: (usize, usize), group: usize) {
        self.bind(k, args, params);
        self.enc
            .dispatch_threads(size(grid.0, grid.1), size(group.min(grid.0).max(1), 1));
    }

    /// A (x, y) grid of threadgroups of `group` threads.
    pub fn groups2(
        &self,
        k: K,
        args: &[Arg],
        params: &[u32],
        groups: (usize, usize),
        group: usize,
    ) {
        self.bind(k, args, params);
        self.enc
            .dispatch_thread_groups(size(groups.0, groups.1), size(group, 1));
    }

    /// `groups` threadgroups of `group` threads.
    pub fn groups(&self, k: K, args: &[Arg], params: &[u32], groups: usize, group: usize) {
        self.bind(k, args, params);
        self.enc
            .dispatch_thread_groups(size(groups, 1), size(group, 1));
    }
}
