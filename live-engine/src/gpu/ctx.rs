//! The wgpu side of the engine: the device, one compute pipeline per kernel,
//! GPU arrays, and recording a phase (a list of dispatches) into one compute
//! pass, optionally reading one array back.
//!
//! Each kernel binds its arrays in group 0 and its scalar parameters in group
//! 1: a 256-byte slot of one shared uniform buffer, chosen by dynamic offset,
//! so a phase writes every dispatch's parameters in one upload. Bind groups
//! are created once per (kernel, arrays) and reused across steps.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use anyhow::{anyhow, bail, Context};

/// Bytes per dispatch's parameter slot (WebGPU's uniform offset alignment).
const SLOT: u64 = 256;
/// `u32` parameters per slot that kernels read (`Params` in common.wgsl).
pub const MAX_PARAMS: usize = 32;

const COMMON: &str = include_str!("kernels/common.wgsl");
const REDUCE: &str = include_str!("kernels/reduce.wgsl");

macro_rules! kernels {
    ($($variant:ident => $file:literal, $bindings:literal, $reduce:literal;)*) => {
        /// The kernels in `kernels/`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum K { $($variant),* }
        /// Per kernel: label, WGSL source, binding access (`r` read-only
        /// storage, `w` read-write), and whether it uses `reduce.wgsl`.
        const KERNELS: &[(&str, &str, &str, bool)] = &[
            $(($file, include_str!(concat!("kernels/", $file, ".wgsl")), $bindings, $reduce)),*
        ];
    };
}

kernels! {
    EmbedRow => "embed_row", "rw", false;
    RmsNorm => "rms_norm", "rrw", true;
    Gemv => "gemv", "rrrrw", false;
    GemvGlu => "gemv_glu", "rrww", false;
    QkRope => "qk_rope", "rrrrwww", true;
    AttnScores => "attn_scores", "rrw", false;
    AttnSoftmax => "attn_softmax", "w", true;
    AttnMix => "attn_mix", "rrw", false;
    AttnMixReduce => "attn_mix_reduce", "rw", false;
    UnembedDiff => "unembed_diff", "rw", false;
    RmsNormBwd => "rms_norm_bwd", "rrrw", true;
    LinBwdPartial => "lin_bwd_partial", "rrrww", false;
    LinBwdReduce => "lin_bwd_reduce", "rrwwr", false;
    AttnBwdScores => "attn_bwd_scores", "rrrrw", false;
    AttnBwdKv => "attn_bwd_kv", "rrrrww", false;
    QkRopeBwd => "qk_rope_bwd", "rrrrrrw", true;
    PoolRows => "pool_rows", "rrw", false;
    LinBwdPartialF8 => "lin_bwd_partial_f8", "rrrrww", false;
    Q4MoeGemv => "q4_moe_gemv", "rrrw", false;
    Q4MoeGemvF8 => "q4_moe_gemv_f8", "rrrrw", false;
    Q4Route => "q4_route", "rw", false;
    Q4Glu => "q4_glu", "rw", false;
    Q4MoeCombine => "q4_moe_combine", "rrrrw", false;
    Q4HcAct => "q4_hc_act", "rw", false;
    Q4HcMix => "q4_hc_mix", "rrww", false;
    Q4HcInject => "q4_hc_inject", "rrrw", false;
    Q4DnConv => "q4_dn_conv", "rrww", false;
    Q4DnStep => "q4_dn_step", "rrrrww", false;
    Q4DnNorm => "q4_dn_norm", "rrrw", true;
    Q4QsaQk => "q4_qsa_qk", "rrrwww", true;
    Q4IdxQk => "q4_idx_qk", "rrrww", true;
    Q4IdxCompress => "q4_idx_compress", "rrrw", true;
    Q4IdxScores => "q4_idx_scores", "rrw", false;
    Q4IdxSelect => "q4_idx_select", "rw", true;
    Q4AttnMask => "q4_attn_mask", "rw", false;
    Q4QsaGate => "q4_qsa_gate", "rrw", false;
    Q4PleGate => "q4_ple_gate", "rrrww", true;
    Q4PleConv => "q4_ple_conv", "rrrwrww", false;
    Q4HcInjectBwd => "q4_hc_inject_bwd", "rrrww", true;
    Q4HcBwd1 => "q4_hc_bwd1", "rrrrrwww", false;
    Q4HcBwd2 => "q4_hc_bwd2", "rrw", false;
    Q4DnNormBwd => "q4_dn_norm_bwd", "rrrrww", true;
    Q4DnBwdCore => "q4_dn_bwd_core", "rrrrww", true;
    Q4DnBwdQk => "q4_dn_bwd_qk", "rrrrrww", true;
    Q4DnConvBwd => "q4_dn_conv_bwd", "rrrw", false;
    Q4QsaGateBwd => "q4_qsa_gate_bwd", "rrrww", false;
    Q4QsaQkBwd => "q4_qsa_qk_bwd", "rrrrrw", true;
    Q4MoeBwdCombine => "q4_moe_bwd_combine", "rrrrrwww", true;
    Q4PleConvBwd => "q4_ple_conv_bwd", "rrrww", false;
    Q4PleGateBwd => "q4_ple_gate_bwd", "rrrrrwww", true;
    Q4StreamSum => "q4_stream_sum", "rw", false;
    Q4Copy => "q4_copy", "rw", false;
}

/// Most workgroups along one grid dimension (WebGPU's default limit).
pub const MAX_GROUPS: u32 = 65_535;

/// An array on the GPU of `len` 4-byte elements (f32, or two packed bf16).
#[derive(Clone)]
pub struct Buf {
    buf: wgpu::Buffer,
    id: u64,
    len: usize,
}

impl Buf {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn raw(&self) -> &wgpu::Buffer {
        &self.buf
    }
}

/// One recorded dispatch.
struct Dispatch {
    k: K,
    bufs: Vec<u64>,
    group: wgpu::BindGroup,
    params: [u32; MAX_PARAMS],
    groups: (u32, u32),
}

/// A phase being recorded: dispatches run in order, each seeing the writes
/// of those before it.
#[derive(Default)]
pub struct Enc {
    list: Vec<Dispatch>,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Compiled on first use: most kernels serve one model family.
    pipes: RefCell<Vec<Option<wgpu::ComputePipeline>>>,
    layouts: Vec<wgpu::BindGroupLayout>,
    params_layout: wgpu::BindGroupLayout,
    /// The parameter buffer and its bind group, grown as phases need.
    params: RefCell<(wgpu::Buffer, wgpu::BindGroup, u64)>,
    groups: RefCell<HashMap<(K, Vec<u64>), wgpu::BindGroup>>,
    /// Mappable copies of arrays that are read back, by array id.
    staging: RefCell<HashMap<u64, wgpu::Buffer>>,
    next_id: Cell<u64>,
    /// Bytes queued by [`Self::write`] since the last submit.
    unsent: Cell<u64>,
    pub limits: wgpu::Limits,
    pub adapter: String,
}

impl Gpu {
    /// The high-performance adapter, with the largest buffers it allows.
    pub async fn new() -> anyhow::Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| anyhow!("no GPU adapter: {e}"))?;
        let a = adapter.limits();
        let limits = wgpu::Limits {
            max_buffer_size: a.max_buffer_size,
            max_storage_buffer_binding_size: a.max_storage_buffer_binding_size,
            ..wgpu::Limits::default()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("live"),
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .context("requesting a GPU device")?;
        let info = adapter.get_info();
        let mut gpu = Self::with_device(device, queue, limits);
        let backend = match info.backend {
            wgpu::Backend::BrowserWebGpu => "WebGPU".to_string(),
            b => format!("{b:?}"),
        };
        // Browsers may hide the GPU's name.
        gpu.adapter = match [&info.name, &info.driver_info]
            .into_iter()
            .find(|n| !n.is_empty())
        {
            Some(name) => format!("{name} ({backend})"),
            None => backend,
        };
        Ok(gpu)
    }

    fn with_device(device: wgpu::Device, queue: wgpu::Queue, limits: wgpu::Limits) -> Self {
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(4 * MAX_PARAMS as u64),
                },
                count: None,
            }],
        });
        let layouts: Vec<_> = KERNELS
            .iter()
            .map(|(name, _, bindings, _)| {
                let entries: Vec<_> = bindings
                    .bytes()
                    .enumerate()
                    .map(|(i, a)| wgpu::BindGroupLayoutEntry {
                        binding: i as u32,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: a == b'r',
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    })
                    .collect();
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(name),
                    entries: &entries,
                })
            })
            .collect();
        let params = Self::params_buffer(&device, &params_layout, 512);
        Self {
            device,
            queue,
            pipes: RefCell::new(vec![None; KERNELS.len()]),
            layouts,
            params_layout,
            params: RefCell::new(params),
            groups: RefCell::new(HashMap::new()),
            staging: RefCell::new(HashMap::new()),
            next_id: Cell::new(1),
            unsent: Cell::new(0),
            limits,
            adapter: String::new(),
        }
    }

    /// Kernel `k`'s pipeline, compiled the first time it is needed.
    fn pipeline(&self, k: K) -> wgpu::ComputePipeline {
        if let Some(p) = &self.pipes.borrow()[k as usize] {
            return p.clone();
        }
        let (name, src, _, reduce) = KERNELS[k as usize];
        let code = if reduce {
            format!("{COMMON}\n{REDUCE}\n{src}")
        } else {
            format!("{COMMON}\n{src}")
        };
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
        let pl = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&self.layouts[k as usize]), Some(&self.params_layout)],
                immediate_size: 0,
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        self.pipes.borrow_mut()[k as usize] = Some(pipe.clone());
        pipe
    }

    fn params_buffer(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        slots: u64,
    ) -> (wgpu::Buffer, wgpu::BindGroup, u64) {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: slots * SLOT,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("params"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(4 * MAX_PARAMS as u64),
                }),
            }],
        });
        (buf, group, slots)
    }

    /// A zeroed array of `len` 4-byte elements.
    pub fn zeros(&self, len: usize) -> anyhow::Result<Buf> {
        // Whole vec4s, so every kernel's view of the array is in bounds.
        let size = (4 * len as u64).next_multiple_of(16).max(16);
        if size > self.limits.max_storage_buffer_binding_size {
            bail!(
                "an array of {} MB is over this GPU's {} MB storage-buffer limit",
                size >> 20,
                self.limits.max_storage_buffer_binding_size >> 20
            );
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let id = self.next_id.get();
        self.next_id.set(id + 1);
        Ok(Buf { buf, id, len })
    }

    pub fn upload(&self, data: &[f32]) -> anyhow::Result<Buf> {
        let b = self.zeros(data.len())?;
        self.write(&b, 0, bytemuck::cast_slice(data));
        Ok(b)
    }

    /// Queue `bytes` into `b` at byte `offset` (both multiples of 4). Writes
    /// are staged until the next submit, so long uploads submit as they go
    /// to bound that staging; natively they also wait for each submit, since
    /// wgpu frees staging memory only when the device is polled (uploading
    /// 70 GB of weights otherwise holds 70 GB of staging copies as well).
    pub fn write(&self, b: &Buf, offset: u64, bytes: &[u8]) {
        self.queue.write_buffer(&b.buf, offset, bytes);
        let unsent = self.unsent.get() + bytes.len() as u64;
        if unsent >= 64 << 20 {
            self.queue.submit(std::iter::empty());
            self.unsent.set(0);
            #[cfg(not(target_arch = "wasm32"))]
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        } else {
            self.unsent.set(unsent);
        }
    }

    /// Copy the first `len` elements of `src` into `dst` (on the GPU).
    pub fn copy(&self, src: &Buf, dst: &Buf, len: usize) {
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&src.buf, 0, &dst.buf, 0, 4 * len as u64);
        self.queue.submit([e.finish()]);
    }

    /// Zero all of `b` (on the GPU, in order with later phases).
    pub fn clear(&self, b: &Buf) {
        let mut e = self.device.create_command_encoder(&Default::default());
        e.clear_buffer(&b.buf, 0, None);
        self.queue.submit([e.finish()]);
    }

    /// Forget cached bind groups (after arrays they name were replaced).
    pub fn forget_groups(&self) {
        self.groups.borrow_mut().clear();
    }

    /// Record kernel `k` over `bufs` (in binding order) with `params`, as a
    /// grid of `groups` workgroups.
    pub fn dispatch(&self, e: &mut Enc, k: K, bufs: &[&Buf], params: &[u32], groups: (u32, u32)) {
        assert!(params.len() <= MAX_PARAMS, "{k:?}: too many parameters");
        assert_eq!(bufs.len(), KERNELS[k as usize].2.len(), "{k:?}: bindings");
        let ids: Vec<u64> = bufs.iter().map(|b| b.id).collect();
        let group = self
            .groups
            .borrow_mut()
            .entry((k, ids.clone()))
            .or_insert_with(|| {
                let entries: Vec<_> = bufs
                    .iter()
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.buf.as_entire_binding(),
                    })
                    .collect();
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(KERNELS[k as usize].0),
                    layout: &self.layouts[k as usize],
                    entries: &entries,
                })
            })
            .clone();
        let mut p = [0u32; MAX_PARAMS];
        p[..params.len()].copy_from_slice(params);
        e.list.push(Dispatch {
            k,
            bufs: ids,
            group,
            params: p,
            groups: (groups.0.max(1), groups.1.max(1)),
        });
    }

    /// `n` workgroups as a grid no wider than [`MAX_GROUPS`].
    pub fn grid(n: usize) -> (u32, u32) {
        let x = n.clamp(1, MAX_GROUPS as usize);
        (x as u32, n.div_ceil(x) as u32)
    }

    /// Run a recorded phase and, with `read`, return the first `len`
    /// elements of that array afterwards.
    pub async fn run(&self, e: Enc, read: Option<(&Buf, usize)>) -> anyhow::Result<Vec<f32>> {
        let Some((staging, bytes)) = self.submit(e, read) else {
            return Ok(Vec::new());
        };
        self.read_mapped(&staging, bytes).await
    }

    /// Record and submit `e`, copying `read` to a mappable buffer; returns
    /// that buffer and the byte count when there is one to read.
    fn submit(&self, e: Enc, read: Option<(&Buf, usize)>) -> Option<(wgpu::Buffer, u64)> {
        let slots = e.list.len() as u64;
        if slots > self.params.borrow().2 {
            let grown = Self::params_buffer(&self.device, &self.params_layout, slots.max(1) * 2);
            *self.params.borrow_mut() = grown;
        }
        let params = self.params.borrow();
        let mut bytes = vec![0u8; (slots * SLOT) as usize];
        for (i, d) in e.list.iter().enumerate() {
            let at = i * SLOT as usize;
            bytes[at..at + 4 * MAX_PARAMS].copy_from_slice(bytemuck::cast_slice(&d.params));
        }
        if !bytes.is_empty() {
            self.queue.write_buffer(&params.0, 0, &bytes);
        }
        let pipes: Vec<wgpu::ComputePipeline> = e.list.iter().map(|d| self.pipeline(d.k)).collect();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (i, d) in e.list.iter().enumerate() {
                debug_assert!(!d.bufs.is_empty());
                pass.set_pipeline(&pipes[i]);
                pass.set_bind_group(0, &d.group, &[]);
                pass.set_bind_group(1, &params.1, &[(i as u64 * SLOT) as u32]);
                pass.dispatch_workgroups(d.groups.0, d.groups.1, 1);
            }
        }
        let Some((src, len)) = read else {
            self.queue.submit([enc.finish()]);
            self.unsent.set(0);
            return None;
        };
        let bytes = 4 * len as u64;
        let staging = self
            .staging
            .borrow_mut()
            .entry(src.id)
            .or_insert_with(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback"),
                    size: (4 * src.len as u64).max(4),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .clone();
        enc.copy_buffer_to_buffer(&src.buf, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        self.unsent.set(0);
        Some((staging, bytes))
    }

    async fn read_mapped(&self, staging: &wgpu::Buffer, bytes: u64) -> anyhow::Result<Vec<f32>> {
        let slice = staging.slice(..bytes);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for the GPU: {e}"))?;
        rx.await
            .map_err(|_| anyhow!("the GPU dropped a readback"))?
            .map_err(|e| anyhow!("reading back from the GPU: {e}"))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("reading back from the GPU: {e:?}"))?;
        let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    /// Block until queued work is done (native only; the browser has no wait).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(&self) -> anyhow::Result<()> {
        self.queue.submit(std::iter::empty());
        self.unsent.set(0);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for the GPU: {e}"))?;
        Ok(())
    }
}
