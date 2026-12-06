# Plan: the live view for Qwen4-35B-A3B, in 2D and 3D, locally and hosted

Status: proposed. Written 2026-12-06 and revised after review the same day.

The model's math, for one decode step, is in [qwen4-decode-spec.md](qwen4-decode-spec.md): equations, shapes, dtypes and checkpoint tensor names, with line references into Transformers.

## Goal

**Locally**, on this machine (Apple M5 Max, 128 GB):

```bash
modelweightvis --live Qwen/Qwen4-35B-A3B            # 2D
modelweightvis --live Qwen/Qwen4-35B-A3B --3d       # 3D
```

**Hosted:** a GPU Space (80 GB GPU, FP8 weights) runs the same live view for anyone with the link. Everyone watches one shared stream, and visitors' prompts queue.

**Done means:**

- *Generate* and *Read as text* work in both viewers, and every token lights the weights that mattered for it, at a calibrated contrast.
- A HUD toggle turns Qwen4's thinking on or off. It is off by default.
- Every weight matrix of the text model is binned and drawn. Each expert is its own rectangle in 2D and its own box in 3D, so routing is visible.
- The forward pass matches a reference implementation, and the bins match reference gradients (see [Testing](#testing)).
- Local speed with the viewer open is at least **5 tok/s**; aim for 10 or more.
- The hosted Space serves the 2D and 3D views to many viewers at once without the GPU server falling behind.
- The README documents all of it, and `cargo test` covers it.

**Out of scope:**

- **A no-server browser bundle for this model** (`--live-out`). Visitors would have to download 60–114 GB and hold at least 38 GB in a browser tab. `--live-out` refuses this model, and the hosted mode replaces it.
- **Image and video input.** The vision tower is never run.
- **The MTP head.** It is only used for speculative decoding.
- **Qwen4 in the hand-written Metal engine or the candle path.** Those stay dense-only.

## The checkpoints

Measured from the safetensors headers on the Hub (`main`, 2026-12-06):

| Part | Parameters | `Qwen4-35B-A3B` (bf16) | `Qwen4-35B-A3B-FP8` | Lives in |
|---|---|---|---|---|
| Experts | 32.21B | fused per layer: `gate_up_proj [256, 1024, 2048]`, `down_proj [256, 2048, 512]` | per expert: `experts.E.{gate,up,down}_proj`, F8_E4M3 with 128×128 block scales (`weight_scale_inv`, f32) | GPU |
| N-gram table (layer 1) | 20.48B | 128 shards `[1250028, 128]`, bf16 | the same shards in F8_E4M3, one bf16 `weight_scale [1]` | CPU, memory-mapped |
| Rest of the text model | 2.83B | bf16 | bf16 (in `modules_to_not_convert`) | GPU |
| MTP head | 0.86B | | | not loaded |
| Vision tower | 0.45B | | | not loaded |
| **Total on disk** | 56.8B | **113.6 GB** | **60.2 GB** | |
| **On the GPU** | | ~70 GB | ~38 GB | |

**Per token**, a decode step reads:

- 8 of 256 experts per layer, plus the shared expert.
- Every attention, DeltaNet and hyper-connection weight.
- All of `lm_head` (248,320 × 2,048; 1 GB in bf16).
- 17 embedding rows: one token row and 16 n-gram rows of 128.

That is about 3.3B parameters, 6.6 GB in bf16 (about 5.6 GB with FP8 experts). The backward reads about as much again, except that the unembedding contributes only two rows.

On the M5 Max that puts a bandwidth floor near 20 ms per token. Our kernels are latency-bound, so several times that is realistic.

## The model in one page

Details and line references are in the spec. In brief:

- **40 layers**, in 10 groups of three **Gated DeltaNet** layers (linear attention) and one **sparse-attention (QSA)** layer, at L = 3, 7, …, 39. Every layer has an **MoE** block.
- **Hyper-connections replace the usual residual stream.**
  - The stream is 4 × 2,048 values: the token embedding copied 4 times.
  - Before each attention and MoE block, a hyper-connection forms the block's input:
    - it normalises each stream (`hc_norm`, weight `1+w`);
    - it mixes the streams through a rank-256 bottleneck (`input_mix_weight_down/up`) into sigmoid weights;
    - it averages the 4 weighted streams.
  - It adds the block's output back into each stream, scaled by `2·σ(W_inj·x̂/4)`.
  - There is no other layer norm and no final norm. A last mixer feeds `lm_head` directly.
- **N-gram embedding** (PLE) at layer 1.
  - The previous two token ids are hashed into 16 rows of a 160M-row table: 8 bigram heads and 8 trigram heads, by int64 multiply-XOR modulo per-head primes.
  - The rows are gated by the stream, pass through a dilated depthwise convolution (taps at t−9, t−6, t−3, t), and are added into all 4 streams.
- **Gated DeltaNet:**
  - A causal convolution (kernel 4) on `in_proj_qkv`'s output.
  - The decay `α = exp(−exp(A_log)·softplus(a + dt_bias))` and the write strength `β = σ(b)`.
  - L2-normalised q and k, with 16 QK heads shared by 32 V heads.
  - A 128 × 128 f32 state per V head, updated by the delta rule.
  - A gated RMSNorm (plain `w`, sigmoid gate on `in_proj_z`), then `out_proj`.
- **QSA:**
  - Queries interleave with a per-head sigmoid output gate in `q_proj`. Q and K get RMSNorm. 64 of 256 dims are rotated (θ = 1e7; mrope reduces to plain RoPE for text). There are 2 KV heads.
  - An **indexer** picks the top 512 groups of 4 tokens, plus the newest incomplete group.
  - **Up to 2,051 tokens this is exactly dense causal attention.** Beyond that, even the current token may not be attended.
- **MoE:** a softmax router, top 8 renormalised, a SiLU-GLU in each expert (the gate is the first 512 rows of `gate_up_proj`), plus a shared expert scaled by `σ(shared_expert_gate·m)`.
- **Numerics:** Transformers keeps activations in bf16 and runs norms, softmaxes, the router, the DeltaNet kernel and the gates in f32. We compute in f32 throughout and match to bf16 tolerance.
- **Tokenizer:**
  - `tokenizer-compat/tokenizer.json` gives the reference ids for plain text (to be verified).
  - Control tokens are built by hand. The reference never parses control-token text inside a message, so content is encoded with special-token matching off.
  - The chat prompt with thinking off is spelled out in the spec, §14. Thinking on uses `Reasoning effort is set to high.` and ends at `<think>`.
  - Generation stops at 248046 (`<|im_end|>`) or 248044.

## How the current code meets this model

- **The live engines are dense-only.**
  - `live-engine` (wgpu) and `src/live/metal` implement the Llama family.
  - `LiveConfig` refuses MoE at parse time, and `shapes::tap_shapes` hard-codes seven taps per layer.
- **Expert tensors are invisible in the arch layout (`src/layout/arch.rs`).**
  - A fused `[E, R, C]` tensor flattens to `E × (R·C)`. `pick_scale` caps its long side at 2,048 px, so it draws as a 2,048 × 1 px sliver, about 8 px per expert.
  - At 32 px per bin, all 80 expert tensors would get 5,120 bins together.
  - Split per-expert tensors, as in the FP8 repo, draw as a wall of separate slots instead.
  - The 3D volume (`arch_volume.rs`) projects the 2D layout, so it inherits both problems.
- **The n-gram table is 128 separate shard tensors** under `layers.1.ple…`. Each draws as a 2,048 × 1 px sliver, and every layer reserves slots for them, because canonical slots are the union of all layers' sub-paths.
- **Name classification already copes.** `name_tree::classify` keeps the dominant `…layers.N` stack, so `mtp.layers.0.*` and `model.visual.blocks.N.*` become top-level tensors instead of colliding with layers 0–26.
- **Bin counts scale with the number of tensors, not with parameters,** because every tensor's drawing is capped.
  - Simulated with the layout rules: dense matrices ≈ 404k bins, and n-gram rows ≈ 262k (sparse).
  - Experts in a 16 × 16 grid per layer: ≈ 123k bins capped at 2,048 px, ≈ 490k at 4,096 px, ≈ 2.0M at 8,192 px.
  - Qwen3-0.6B has 516k bins today.
- **The live server** answers only `127.0.0.1` and `localhost`, by design. It already fans frames out to every connected viewer and drops bins for a viewer that falls behind.

## Decisions

1. **One implementation: `live-engine`'s wgpu kernels.**
   - They run on Metal locally and on Vulkan on the hosted NVIDIA GPU.
   - If Vulkan on the Space turns out unusable or far slower than it should be, a CUDA port of the same kernels is allowed for the hosted mode. Phase 0's spike decides this early.
2. **Same importance as the dense engine.**
   - Bins are `W ⊙ ∂target/∂W` for one token, with `target = logit(chosen) − logit(runner-up)`.
   - **Constants:** everything from earlier tokens:
     - the KV cache and the indexer's compressed keys;
     - the DeltaNet recurrent and convolution states;
     - the PLE convolution history and the n-gram ids.
   - **Also constant:** the discrete choices, which are the router's top 8 and the indexer's top-k.
   - Gradients still reach the router through the chosen experts' weights.
   - The indexer gets no gradient, so it is **never lit**. The README says why (agreed in review).
3. **Each expert is its own tensor everywhere: an expert grid in all renders, static and live** (agreed in review).
   - The arch layout turns each expert into its own placed tensor, `<name>.<e>` (for example `model.language_model.layers.7.mlp.experts.gate_up_proj.31`).
   - This covers three source forms:
     - fused `[E, R, C]` (HF bf16): expert e is the contiguous slice at `start + e·stride`;
     - split per-expert tensors (the FP8 repo and older HF exports): a role key groups gate/up/down;
     - GGUF `ffn_*_exps`, which `src/format/moe.rs` already parses.
   - The experts are laid out as a grid in their layer's slot.
   - labels.json, the 3D manifest, the engine's bin specs, frames and the overlay then treat experts like any other tensor, with no special cases downstream.
4. **The n-gram table stays on the CPU, memory-mapped.** Each token hashes 16 row ids on the host (64-bit integer arithmetic), gathers 16 × 128 values and uploads them. Its importance lands on those 16 rows only.
5. **Sparse frames.** Per token, 8 of each layer's 256 experts and 16 n-gram rows have nonzero bins. Frames carry the dense tensors in full, plus a list of the experts and n-gram row bins present.
6. **Each expert's baseline is calibrated only over the tokens routed to it.**
   - 1,000 calibration tokens route about 31 tokens to each expert per layer.
   - The baseline for a bin position is pooled across the layer's experts, then refined per expert where an expert saw enough tokens.
   - The default calibration length is set per model family: 1,000 for Qwen4.
7. **FP8 weights are dequantized in the kernels:** e4m3 × the 128 × 128 block scale for experts, and × the table scale for n-grams. Importance uses the dequantized values, the weights the model actually computes with. Locally, bf16 is the default; FP8 also runs locally and opens 64 GB machines.
8. **Thinking is a HUD toggle, off by default** (agreed in review).
   - It changes the chat prompt's system line and ending, as in spec §14.
   - For dense models it maps to today's empty think block (off) or an open think block (on), when the tokenizer has those tokens.
   - The toggle is hidden for models without thinking.
9. **Hosted: one shared stream** (agreed in review).
   - The Space runs one session, which every visitor watches.
   - Visitors' prompts queue with limits, and the server runs at full speed.
   - Speed, *Pause* and *Step* act on each viewer's own display: a visitor pausing freezes their own view, not the shared run.

## Phases

```
0 ground truth ──┬─> 1 layout ─────────────────────────────┐
                 ├─> 2 config, tokenizer, loading ─┬─> 3 forward ─> 4 backward ─> 5 engine ─> 6 frames/overlay ─> 7 speed ─> 9 docs
                 └─> 0.5 Vulkan spike ─────────────┴──────────────────────────────────────────> 8 hosted mode ──┘
```

1 and 2 can run in parallel. Phase 8's server and deploy work can start after 0.5. It needs 5 and 6 to ship.

### Phase 0: Ground truth and measurements

1. **Download** both checkpoints into the Hugging Face cache: 113.6 GB and 60.2 GB.
2. **Render today's static viewers**, 2D and `--3d`, from both checkpoints.
   - Record render time and output size, and how experts and the n-gram table look.
   - Check that F8_E4M3 tensors with their block scales decode and colour correctly.
   - This decides whether the 2D pyramid needs a detail-depth cap (Phase 1.4).
3. **Reference fixtures** (`live-engine/tests/qwen4/make_fixtures.py`).
   - Run with `uv` against Transformers commit `cff9901b`, the one the spec was read from.
   - Build tiny random `qwen4_moe` configs:
     - 4–8 layers covering both layer types, with PLE at layer 1;
     - 8 experts with top-2;
     - a small n-gram vocabulary;
     - `hc_count` 4;
     - an indexer budget below the context length, so selection really drops groups.
   - Run a prefix under `no_grad`, then one token with gradients. That applies Decision 2's constants by construction.
   - Save to safetensors:
     - the weights and the token ids;
     - every intermediate: stream states per layer, DeltaNet states, routing and indexer selections;
     - the logits;
     - `W ⊙ ∂target/∂W` for every weight.
   - Include an FP8 variant: weights quantized with the same block scheme.
   - Commit the fixtures (under 10 MB) and the script that makes them.
4. **Real-weights reference.**
   - Run the real text model with MLX on a few fixed prompts and save the last position's top-50 logits.
   - Transformers can't fit the bf16 model alongside our engine on this machine; MLX can run it alone.
5. **Vulkan spike** (0.5 in the diagram).
   - Run today's dense wgpu engine (Qwen3-0.6B, `LIVE_ENGINE=wgpu`) in a Docker Space on the target 80 GB GPU.
   - Measure ms per token, and check that the container sees a Vulkan device: it needs the NVIDIA ICD and `NVIDIA_DRIVER_CAPABILITIES` including graphics.
   - If there's no Vulkan, or it is several times slower than expected for the GPU's bandwidth, plan the CUDA port now, not after Phase 7.

### Phase 1: The viewer layout (modelweightvis, all renders)

1. **Expert grid** (Decision 3).
   - Detect experts in `ArchLayout::try_build` in all three source forms. Expand them into per-expert `PlacedTensor`s.
   - Lay them out as a ⌈√E⌉-wide grid: 16 × 16 for 256.
   - Scale the grid as one unit, its long side capped by a new `CAP_EXPERTS`. Start at 4,096 px, about 24 bins per expert per matrix.
   - Label experts in the viewer: hovering shows `layer 7 · expert 31 · gate_up`.
   - This changes the static renders of every MoE checkpoint. Update the existing arch and `--moe` tests and the README's description.
   - Tests:
     - every expert is placed exactly once;
     - byte ranges tile a fused tensor exactly;
     - split and fused forms give the same layout;
     - the 2D and 3D layouts agree.
2. **The n-gram table as one panel.**
   - Place the 128 shards side by side, in numeric order (spec §4.2), as one input-side top-level panel next to `embed_tokens`.
   - A `ple.*` sub-path that occurs in one layer only becomes top-level, so other layers stop reserving its slots.
3. **Layer-type-aware slots** (optional, cosmetic): DeltaNet and QSA layers currently reserve each other's slots. Decide after Phase 0's render.
4. **Detail-depth cap for 2D tiles,** if Phase 0 shows the full-depth pyramid of 57B parameters is too slow or too big. For example, cap expert and n-gram tensors' extra levels.
5. **A tensor filter for live renders** that drops `mtp.*` and `*.visual.*`. They never light, so they shouldn't take canvas or volume space.
6. **3D checks:** 40 slabs plus the n-gram panel read clearly. Each expert gets at least 2 × 2 glow texels; if not, raise `GLOW_MAX` for this model (`live-engine/src/labels.rs` and `overlay.js` together).

### Phase 2: Config, tokenizer and loading (`live-engine`)

1. **A model-family enum.**
   - `ModelConfig::{Dense(LiveConfig), Qwen4(Qwen4Config)}` replaces `LiveConfig` at the engine boundary.
   - `Qwen4Config` reads `text_config` and the quantization config, and checks every value the engine relies on against spec §1. Anything else is refused with a message, as `rope_scaling` is today.
2. **Tokenizer.**
   - Load `tokenizer-compat/tokenizer.json`.
   - Build control-token scaffolding by hand, and encode content with special-token matching off.
   - Build both prompt forms, thinking off and on.
   - Test against ids from the reference tokenizer (`tokenization_qwen4.py` with tiktoken, run in the fixture script), including content starting with a newline and content containing `<think>`.
3. **Loading.**
   - Memory-map the safetensors files and upload each tensor to its GPU buffer, with progress.
   - Experts: one buffer per layer and matrix, for both source forms. Fused bf16 is already contiguous per layer. The split FP8 tensors are packed in expert order, with their scales in a parallel buffer.
   - Check every buffer against `max_storage_buffer_binding_size`, and split by expert ranges where a device is smaller.
4. **Memory.**
   - Log the GPU's working-set limit (Metal's `recommendedMaxWorkingSetSize`; on the Space, device memory).
   - Refuse with a clear message when the weights won't fit, rather than swapping. bf16 is about 70 GB, under macOS's default limit of about 96 GB on this machine.
5. **CLI.**
   - `--live` accepts `qwen4_moe`.
   - `--live-out` and `--live-cpu` refuse it, with the reason.
   - `--live-dtype {auto,bf16,fp8}` picks among local checkpoints; `auto` takes whatever the checkpoint ships.

### Phase 3: Forward kernels (WGSL)

One block at a time, each matched against the fixtures' intermediates before the next starts. The kernels follow the spec section by section:

1. **Hyper-connections** (§5): initial expansion, per-stream RMSNorm, low-rank mix, mean, inject; the final mixer.
2. **N-gram embedding** (§4): host-side hashing and row gather; `key_proj`/`value_proj`, grouped norms, signed-sqrt gate, the dilated convolution with its 9-step history, the add into the stream.
3. **Gated DeltaNet** (§6): projections, the causal convolution with its state, the gates, the per-head delta-rule update in f32, the gated norm, `out_proj`.
4. **QSA** (§7):
   - The gated q projection, norms, partial RoPE and the KV cache.
   - Dense attention first, which is exact up to 2,051 tokens.
   - Then the indexer: grouping and compressing keys every 4 tokens, scores, top-512 selection on the GPU, and gathered attention over the selection plus the tail.
5. **MoE** (§8): router GEMV, softmax and top-8 on the GPU, with expert indices kept in a buffer; expert GEMVs that read through it; the shared expert and its gate. bf16 and FP8 variants of the expert GEMV.
6. **`lm_head`** and sampling, as today.

Positions: keep the 16,384 cap at first. Above 2,051 the indexer is what keeps attention cost flat.

### Phase 4: Backward kernels and bins

Hand-derived per spec §12, single-token, with Decision 2's constants. Each block produces its input gradient and the bins of every matrix it reads, and is checked against the fixtures' `W ⊙ grad`, summed into the same bins.

1. **`lm_head`:** the chosen and runner-up rows.
2. **Final mixer and hyper-connections:** through injection, mix and per-stream norm. Bins for `input_mix_weight_down/up` and `block_inject_weight`.
3. **MoE:**
   - Routed experts: down, the GLU, then gate/up, with bins only for the routed experts.
   - The router through the renormalised weights of the chosen 8.
   - The shared expert and its gate.
4. **QSA:**
   - Softmax attention over the selected positions, the output gate, norms and RoPE.
   - The indexer's bins stay zero, by Decision 2.
5. **Gated DeltaNet:** the delta-rule backward with the previous state constant, through the L2 norms, gates and conv tap 3, then `in_proj_*`.
6. **N-gram embedding:** through the conv's current tap, the gate and the norms, to `key_proj`, `value_proj` and the 16 gathered rows.
7. **Embedding:** one row.

`bins::Kind` gains `Expert { layer, expert, part }` and `Gathered { table }`, and `build_specs` reads the layout's per-expert and n-gram names.

### Phase 5: Engine integration (modelweightvis)

1. A `Qwen4Engine` (wgpu) behind `src/live/engine.rs`'s `Engine` trait. `engine::fastest` dispatches on the model family.
2. `session.rs`: preparation, calibration with conditional baselines, prompts and pacing. Report load progress for a load of about a minute.
3. Reset clears every per-sequence state of spec §11: DeltaNet and PLE convolutions, recurrent states, KV and indexer caches, n-gram ids and positions.
4. The thinking toggle: `POST /live/prompt` gains `thinking: bool`, and `text.rs` builds the matching chat prompt for each family.

### Phase 6: Frames, calibration and overlay

1. **Sparse frames.**
   - The codec gains a presence list: the routed experts' tensors, and the n-gram row bins touched.
   - Absent tensors decode as zero and keep easing toward it.
   - Server, overlay and the browser bundle's decoder change together. Dense bundles keep working.
2. **Calibration:** dense baselines per bin as today. Expert baselines per Decision 6, with each expert's routed-token count in `meta.json`.
3. **The overlay.**
   - An active set: only tensors with nonzero targets or values still easing are eased and painted, so 20,480 idle expert tensors cost nothing.
   - 2D canvases are created lazily. The 3D glow splats only active tensors.
4. **The HUD.**
   - The thinking toggle.
   - Routing as text: the hovered layer's 8 experts and their router weights, and how often each fired in the smoothing window.

### Phase 7: Performance (local)

1. Profile per phase (`LIVE_PROFILE=1`) on the real model.
2. Likely costs, in order:
   - Dispatch latency: 40 layers × ~30 dispatches, forward and backward.
   - The expert GEMVs.
   - `lm_head`.
   - The DeltaNet update.
3. Remedies:
   - One dispatch for all 8 experts per matrix, indexed through the routing buffer.
   - Fused per-block kernels where the data stays in registers.
   - Keep bins on the GPU until a single readback per step, with GPU-side sparse encoding if the readback shows up.
4. Floor: 5 tok/s with the viewer open. Aim: 10+.

### Phase 8: Hosted mode (GPU Space)

1. **Server: a public mode** (`--live-public`).
   - Bind `0.0.0.0` and accept the Space's host. POSTs keep the same-origin check: `Origin` must match `Host`.
   - Prompts go into a server-side FIFO, with limits:
     - one queued prompt per visitor (keyed by the proxy's client address);
     - a length cap and a token cap per prompt;
     - a queue cap.
   - The HUD shows the queue: "your prompt is 3rd".
   - Pacing runs at full speed. *Pause*/*Step*/speed act per viewer (Decision 9).
   - Idle: after the queue empties, the stream stays on the last frame. Optionally, replay a built-in text.
2. **Bandwidth.**
   - A dense frame is about 0.5 MB at one byte per bin. At 10 tok/s, that is 5 MB/s per viewer.
   - Gzip the SSE stream; bins compress well.
   - Cap each remote viewer at about 4 frames/s. The server merges skipped frames by maximum rather than dropping them, so brief activity isn't lost.
   - Target: under 1 MB/s per viewer.
   - The server's own speed must not depend on viewer count. Each viewer's queue is bounded, and slow viewers lose frames, as they already do.
3. **Space packaging** (`--live-host-space owner/name`).
   - Write and push a Docker Space:
     - `Dockerfile`: the modelweightvis binary, the Vulkan runtime and NVIDIA ICD (or CUDA, per Phase 0.5);
     - a start script that downloads the FP8 checkpoint into persistent storage on first boot (60 GB);
     - the start script also renders the 2D and 3D viewers there once, then runs `modelweightvis --live … --live-public` serving both (`/` for 2D, `/3d/` for 3D);
     - the README card with hardware (80 GB GPU) and a sleep timeout.
   - First boot takes on the order of 15–30 minutes. Later boots load from persistent storage.
   - The viewer shows "waking up" with progress while the Space starts, as the loading banner does today.
4. **Cost and abuse.**
   - The Space bills per hour while awake, so the sleep timeout matters.
   - Every visitor's prompt is visible to everyone. Add the length and rate limits above, and an owner-only option (`--live-public-prompts owner`, with an HF OAuth login) to fall back to if open prompting is abused.

### Phase 9: Documentation and tests

- **README:**
  - The Qwen4 section: what lights and why the indexer never does; memory and speed, locally and hosted; the thinking toggle.
  - The expert grid for MoE checkpoints in general.
  - The hosted mode and its costs.
- **Tests:**
  - Fixture tests for every forward and backward block, in bf16 and FP8.
  - Layout tests for the expert grid and the n-gram panel.
  - Codec tests for sparse frames; calibration tests for conditional baselines; tokenizer id tests; server tests for the public mode (origin rules, queue limits).
  - An ignored real-weights test (`LIVE_MODEL_DIR=… cargo test --release -- --ignored`): top-50 logits against MLX, and timed decode steps.

## Testing

- **Kernel fixtures** (Phase 0.3) are the oracle for both directions.
  - The forward matches each intermediate to bf16 tolerance.
  - The bins match `W ⊙ grad` summed into bins, within a relative tolerance like today's candle comparisons.
  - Since the oracle runs the prefix under `no_grad`, it applies exactly Decision 2's constants.
- **Real weights:** top-1 agreement and logit correlation against MLX, for both checkpoints.
- **End to end:**
  - `--live` and `--live --3d` in the browser pane: every tensor maps (no "tensors with no box" warning), thinking toggles, and tok/s is measured.
  - The Space with several simultaneous viewers: server tok/s with 1 and with 10 viewers, and per-viewer bandwidth.

## Risks

- **Vulkan on Spaces.** If the container gets no Vulkan device, the hosted mode needs a CUDA port: a second implementation of every kernel, and the largest single item in this plan. Phase 0.5 finds out first.
- **Speed.** Per-token traffic is about 5× Qwen3-0.6B's and dispatches about 4×. The 5 tok/s floor should hold, but 10+ depends on Phase 7's fusion.
- **Transformers is a dev version** (`5.26.0.dev0`), and its Qwen4 code may change. The fixtures pin commit `cff9901b`.
- **Unverified tokenizer equivalence.** The `tokenizers` crate is assumed to match tiktoken on plain text. Phase 2's tests confirm or refute it.
- **The 2D render of a 113.6 GB checkpoint** may be slow or large. Phase 0 measures it, and Phase 1.4 is the remedy.
- **Memory headroom locally.** 70 GB of GPU buffers plus the OS, the n-gram page cache and the browser is close to 128 GB. The n-gram pages are evictable, and FP8 halves the GPU share if needed.
- **Expert visibility in 3D.** 256 experts share a layer's glow plane, so Phase 1.6 may need bigger planes for this model.
- **Open prompting on a public Space.** Rate limits and the owner-only fallback cover this, but moderation is not part of this plan.
