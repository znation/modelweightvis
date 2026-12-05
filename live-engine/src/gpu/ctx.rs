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
pub const MAX_PARAMS: usize = 20;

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
    pipes: Vec<wgpu::ComputePipeline>,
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
        let mut pipes = Vec::new();
        let mut layouts = Vec::new();
        for (name, src, bindings, reduce) in KERNELS {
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
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &entries,
            });
            let code = if *reduce {
                format!("{COMMON}\n{REDUCE}\n{src}")
            } else {
                format!("{COMMON}\n{src}")
            };
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&layout), Some(&params_layout)],
                immediate_size: 0,
            });
            pipes.push(
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                }),
            );
            layouts.push(layout);
        }
        let params = Self::params_buffer(&device, &params_layout, 512);
        Self {
            device,
            queue,
            pipes,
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
    /// to bound that staging.
    pub fn write(&self, b: &Buf, offset: u64, bytes: &[u8]) {
        self.queue.write_buffer(&b.buf, offset, bytes);
        let unsent = self.unsent.get() + bytes.len() as u64;
        if unsent >= 64 << 20 {
            self.queue.submit(std::iter::empty());
            self.unsent.set(0);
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
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (i, d) in e.list.iter().enumerate() {
                debug_assert!(!d.bufs.is_empty());
                pass.set_pipeline(&self.pipes[d.k as usize]);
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
