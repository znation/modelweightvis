# modelweightvis

Tensor-format-aware visualization for ML model weights, built on [arbvis](https://github.com/znation/arbvis). Renders `.safetensors` / `.gguf` / PyTorch `.bin` / `.pth` / `.pt` checkpoints at each tensor's natural element shape — 1 px = 1 element — and stacks transformer blocks vertically so corresponding sub-tensors (`q_proj`, `gate_proj`, etc.) line up across every layer. Block-to-block changes — quantization steps, finetune deltas, dead heads — appear as horizontal bands.

**For non-tensor files** (binaries, JSON, anything else), use [**arbvis**](https://github.com/znation/arbvis) directly. modelweightvis is a thin crate that adds tensor awareness on top of arbvis: it registers `FormatPlugin` / `LayoutPlugin` / `DiffSourceBuilder` impls and CLI dispatch hooks against arbvis's registry, then hands the actual rendering, Hub I/O, tile pyramid, and Space deploy off to arbvis. The `modelweightvis` binary inherits arbvis's full CLI surface — `--out`, `--space`, `--3d`, `--stream`, `--show-xet-xorbs`, etc. — so you don't need to use both. See [Relationship to arbvis](#relationship-to-arbvis) below for the architectural picture.

## Quick start

```sh
modelweightvis hf://meta-llama/Llama-3.2-1B --out ./out
# then open out/index.html in a browser
```

`hf://` inputs are fetched directly — no manual download. The output is a [Leaflet.js](https://leafletjs.com/) tile pyramid you can zoom across; at maximum zoom, one pixel is one tensor element.

## What modelweightvis adds

### Architectural layout

When every input is safetensors with transformer-style tensor names, modelweightvis renders each tensor at its 2D element shape and stacks transformer blocks vertically. Corresponding sub-tensors (e.g. `q_proj` across every layer) are pixel-aligned, so block-to-block changes line up as horizontal bands.

In a mixture-of-experts checkpoint each expert is its own tensor: whether the experts are fused (`mlp.experts.gate_up_proj` of shape `[E, R, C]`, sliced per expert) or stored one tensor each, a layer's experts are drawn as a ⌈√E⌉-wide grid (16 × 16 for 256), scaled as one unit, and each is labelled `….experts.gate_up_proj.31` (fused) or by its own name. A table sharded into `….shard_{k}.…` tensors (Qwen4's n-gram embedding) is one panel, its shards side by side in numeric order.

Override with `--layout arch|hilbert`:
- `arch` (default) — force architectural, and **abort if it can't be built**. A model file that matched a format plugin but couldn't be parsed (e.g. an IQ-quant GGUF candle can't decode) has no tensor metadata, so the run errors out instead of silently degrading to a byte view — modelweightvis is for tensor files; use [arbvis](https://github.com/znation/arbvis) directly for arbitrary binaries. Non-tensor siblings (`config.json`, `tokenizer.json`, README) are ignored, so a full repo still renders. Applies to the 2D render, the `--3d` arch volume, and `--diff`; `--moe` renders its own scene layouts.
- `hilbert` — force the byte-only Hilbert layout (1 px = 1 byte) for regression checks against arbvis output.

### Tensor format parsing

- **safetensors** (`.safetensors`) — single file or sharded index. Header is range-fetched for `hf://` inputs.
- **GGUF** (`.gguf`) — quantized weights are dequantized for diffing.
- **PyTorch pickle** (`.bin` / `.pth` / `.pt`) — parsed without invoking `__reduce__` / `find_class`, so loading untrusted headers is safe. Remote pickle isn't supported (the zip end-of-central-directory lives at the file tail and can't be prefix-fetched).

Diffs match tensors by canonical name across formats, so a GGUF checkpoint diffs cleanly against the corresponding safetensors release.

### Dtype-aware element coloring

Tensor elements (not just raw bytes) are colored according to dtype:
- Float values are mapped through a perceptually-uniform brightness scale honoring sign and magnitude.
- Integer-quant elements (GGUF `Q4_K`, `Q8_0`, etc.) are dequantized first, then colored on the float scale.
- Padding regions and unused shard slots render as a recognizable non-pure-black so they're distinguishable from real zero-valued elements.

This applies in both the normal arch render and the `--show-xet-xorbs` xet-coloring path inherited from arbvis (hue from xorb ID, intensity from element value instead of raw byte).

## Comparing two models: `--diff`

```sh
modelweightvis --diff hf://meta-llama/Llama-3.2-1B hf://meta-llama/Llama-3.2-1B-Instruct --out ./out
```

Per-tensor element-wise diff between two checkpoints (local files, directories, or `hf://` URLs). Each pixel encodes a signed delta: **black** for identical, **green** for values that grew, **red** for values that shrank, **white** for non-finite results.

### Diff metric (`--diff-metric`)

- `rms` (default) — per-tensor RMS-normalized signed delta. Stable across tensors of wildly different scale.
- `abs-log` — absolute delta on a log brightness scale. Honest about raw magnitudes.
- `exact` — ternary: identical bytes → black; any change → full saturation.

### Finetune mode (`--finetune` / `--no-finetune`)

When both arguments are `hf://` model URLs, modelweightvis auto-detects whether the second is declared as a finetune of the first via the HF model card (`base_model` + `base_model_relation`). In finetune mode, tensors present only on the base side render as grey crosshatch (informational); anything new on the finetune side or with a mismatched shape aborts the run. Pass `--finetune` to force the relation on, `--no-finetune` to force it off.

Non-tensor files in a `--diff` between repos or directories (READMEs, tokenizer configs, etc.) fall back to arbvis's plain-byte / JSON-aware diff path.

## MoE viewer: `--moe`

```sh
modelweightvis --moe hf://Qwen/Qwen1.5-MoE-A2.7B --out ./out
# then open out/index.html — toggle the Summary / CKA tabs (top-right)
```

`--moe` loads the model **once** and renders two complementary lenses as separate, tab-switchable scenes in the viewer (the tab switcher is the Leaflet base-layer control top-right). It renders the 2D tabbed viewer (`--out` or `--space`); it's incompatible with `--3d`, whose volume bundle can't host the tabs.

### Summary scene

One heatmap panel per FFN weight (`gate_proj`, `up_proj`, `down_proj`) plus the router gate, side by side. Each panel is a `layers × experts` grid with one colored cell per expert, so dead experts, per-layer magnitude trends, and outliers pop out at a glance. The scalar shown per cell is chosen by `--summary-stat`:

- `rms` (default) — √(mean(x²)), comparable across tensors of different scale.
- `frobenius` — √(sum(x²)), honest about total magnitude.
- `mean-abs` — mean(|x|), stable and dominated by typical entries.
- `sparsity` — fraction of near-zero entries, surfacing dead / near-dead experts.

Each panel is normalized independently (a quiet panel isn't crushed by a noisy one); how the per-cell scalars map onto the heatmap range within a panel is chosen by `--moe-norm`:

- `percentile` (default) — robust min-max: clip to the 2nd/98th percentiles, then stretch. Reveals the bulk spread while ignoring a lone outlier expert.
- `max` — linear `0 → panel-max`. Keeps an absolute-zero anchor (a dead expert reads as the colormap's low end) but crushes contrast when values cluster near the max — the original behaviour.
- `min-max` — linear `panel-min → panel-max`. Stretches the actual range to reveal per-expert spread; drops the zero anchor.

Supports HF per-expert safetensors (Qwen-MoE, OLMoE, DeepSeek routed experts), the classic Mixtral `block_sparse_moe` layout, and the newer fused `transformers` export (batched `mlp.experts.gate_up_proj` / `down_proj`). GGUF fused-expert tensors are not yet supported.

### CKA scene

One `n_experts × n_experts` linear-CKA similarity heatmap per `(layer, weight)`: the diagonal is 1.0 (every expert is self-identical) and bright off-diagonal blocks reveal redundant expert clusters. Uses Gaussian random projection on the input axis (`--cka-sample`, default 128) to keep a 60-expert × 24-layer model tractable. The CKA scene needs **per-expert** tensors — on a fused-layout checkpoint it's skipped (with a warning) and only the Summary scene renders.

### Routing probe: `--probe`

```sh
modelweightvis --moe /path/to/Qwen1.5-MoE --probe --out ./out
```

Adds one behavioral panel to **each** scene from a routing-faithful forward pass over a probe input — the one signal that reflects which experts the router actually fires on real tokens, not just static weights:

- **Summary** gets a per-`(layer, expert)` **routing-frequency** panel.
- **CKA** gets a per-layer `n_experts × n_experts` **co-activation** grid: cell `(i, j)` is the fraction of probe tokens whose router top-k fired **both** expert `i` and `j` (diagonal `(i, i)` = expert `i`'s own frequency). CKA asks "which experts have similar *weights*"; co-activation asks "which experts actually *fire together*." Each layer's panel is per-panel normalized.

Override the bundled probe text with `--probe-text "…"`, `--probe-file <path>`, or `--probe-url <https|hf://…>`. The probe input must be a local directory (resolve `hf://` repos with `hf download …` first). Supported architectures: `Qwen2MoeForCausalLM`, `MixtralForCausalLM`. Probe failures are non-fatal — the static scenes still render.

## Live importance view: `--live` (experimental)

`--live MODEL` runs a local model (dense, or Qwen4's mixture of experts) token by token and lights up a rendered viewer by how much each block of weights mattered for the token the model just chose.

```sh
modelweightvis --live Qwen/Qwen3-0.6B
# the viewer opens at http://127.0.0.1:8765/; type a prompt
```

MODEL is a checkpoint directory, or `org/name` (or `hf://org/name`) that is already in the local Hugging Face cache; nothing is downloaded. Supported: `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM` with unquantized safetensors, and Qwen4 MoE (`qwen4_moe`, bf16 or FP8; see below). The viewer is the usual browser viewer, rendered from MODEL into the system temp dir on first use (about a minute and 0.8 GB for Qwen3-0.6B) and reused while the checkpoint's files and the binary are unchanged; a new render of a checkpoint replaces its old one. To use a viewer you rendered yourself, pass `--live-viewer DIR` (a `modelweightvis MODEL --out DIR` render of the same checkpoint: the overlay finds each tensor's rectangle in `labels.json` by name, or in a `--3d` render its box in `meta.json`). `--live-no-open` skips opening the browser.

**What lights up.** For every token, one backward pass gives each weight's first-order importance `W_ij · x_j · δ_i`: its input `x_j`, times the sensitivity `δ_i = ∂target/∂output_i`, with `target = logit(chosen) − logit(runner-up)`. That is the predicted change in the target if the weight were zeroed. Nothing is trained and the generated text is unchanged. Each tensor is summed into display bins (about 32 canvas pixels per bin, `--live-bin-px`), so a bin's value is the net effect of zeroing that block.

- **Brightness:** the bin's smoothed |importance| relative to its own baseline, on a log scale. The baseline is the mean over a calibration text (the bundled probe text by default; `--live-calibration <file>`, or `--live-no-calibration` to let the viewer learn a running baseline instead). Importance is heavy-tailed, so contrast is automatic: the bins furthest above their baselines (4% by default) glow, and a bin never glows below its own baseline. Total brightness stays steady while the pattern moves with the text.
- **Color:** green where the bin pushed toward the chosen token, red where it pushed against.
- **Text:** the HUD shows the whole text as tokens: the text being read, or the prompt (chat markup muted) followed by the reply as it is generated. Each frame scores one choice: having read the text up to a token, choosing the next one over the runner-up. The token of the latest frame on the map is outlined, and every scored token glows with the share its frame still has in the map's smoothed picture, eased and faded on the same clock as the map, so the glowing tokens are the ones mixed into what the map shows (set *smooth* to 1 for one token per picture). A new text restarts the smoothing. A token that ends partway through a character shows on the token that completes it. Above the text, the decision line names the chosen token (green) and the runner-up (red) with the logit margin between them; a dotted underline marks tokens the model did not rank first. Hover a token for its decision.
- **HUD controls:** *Generate* (chat-style generation, up to `--live-max-tokens` at `--live-temp`; the prompt is scored token by token first) or *Read as text* (scores each next token of pasted text); a new prompt replaces the one running. *speed* paces the model from 1 to 32 tokens per second, or as fast as it runs (*max*); *Pause* holds the current picture and *Step* advances one token (a prompt sent while paused waits for a step). *smooth*, in tokens (topics show up after roughly 8); *lit*, the share of bins that glow; and *map*, the brightness of the weight tiles underneath (dimmed to 35% so the glow stands out). Frames arrive per token and the overlay eases between them at display rate. When a tensor is drawn smaller than its bin grid, bins are max-pooled, so lit bins stay visible when zoomed out.

Different topics light up different weights. Reading two recipes and two code snippets, the top 4% of bins at the end of each text overlap 0.25 and 0.15 (Jaccard) within a topic and 0.02–0.03 across topics; recipes light up attention in layers 26–27 of Qwen3-0.6B, code lights up `o_proj` in layers 17–21.

**Qwen4-35B-A3B.** `--live Qwen/Qwen4-35B-A3B` (or `Qwen/Qwen4-35B-A3B-FP8`) runs Qwen4's hybrid decoder: Gated DeltaNet and sparse-attention (QSA) layers, 256 routed experts and a shared one per layer, hyper-connections and the per-layer n-gram embedding. It runs only on the WebGPU kernels (`live-engine/src/qwen4/`), so it needs a GPU (`--live-cpu`, `--live-out` and `--live-space` refuse it). Every matrix the model runs is binned, every expert included; the viewer draws each layer's experts as a 16 × 16 grid, the n-gram table's 128 shards as one panel, and leaves out the multi-token-prediction head and the vision tower, which never run (`--live-text-only` renders a `--live-viewer` the same way). What is held constant is as for dense models, plus the discrete choices: the router's top 8 experts and the sparse-attention indexer's top-k blocks. Gradients still reach the router through the chosen experts' weights, but the indexer gets none, so **the indexer never lights**. FP8 weights are dequantized in the kernels (e4m3 × their 128 × 128 block scales), and importance uses the dequantized weights the model computes with.
- **Experts:** per token, 8 of each layer's 256 experts and a few n-gram rows have nonzero bins. Frames list only nonzero tensors, and the overlay eases and paints only the tensors lit recently, so the 20,000 idle experts cost nothing. An expert's baseline is its mean over the calibration tokens routed to it (1,000 tokens for a mixture-of-experts model, so about 31 per expert), shrunk toward its layer's pooled baseline for rarely routed experts. When an expert is routed it shows that token's importance at once, then fades over the *smooth* window while it is not routed.
- **HUD:** *layer* shows that layer's routed experts on the latest token, with their router weights and how many of the last *smooth* tokens each was routed (in 2D the layer follows the pointer). *think* turns the model's thinking on for *Generate* (off by default; the prompt then says `Reasoning effort is set to high.` and leaves the think block open). The toggle shows for any model whose chat template has a think block.
- **Memory and speed**, on an M5 Max with 128 GB: bf16 puts 69 GB of weights on the GPU (a Mac whose memory cannot hold a checkpoint's weights is refused up front; the FP8 checkpoint needs about half). Loading takes 20–40 s from a warm page cache, and calibrating on 1,000 tokens about 2 minutes. A step takes about 77 ms (forward 24 ms, backward 52 ms): 13 tok/s for the engine alone, 8–9 tok/s with the viewer open. The FP8 checkpoint gives the same replies at about 83 ms a step. The first step also compiles the kernels (about 7 s). A frame is about 1.1 million display bins, sent as about 550 KB.
- **The render:** the 2D viewer takes about 7 minutes and 7.4 GB on disk. Experts and the n-gram table get at most 2 detail levels past the overview (at full depth they made the render 87 GB). The 3D viewer renders in about 15 s (400 MB). Its glow planes are 256 texels across, so an expert gets about 1 × 8 texels and a layer's experts blur together there; the 2D view shows each expert on its own.

**Hosted, on a GPU Space.** `--live-public` serves one shared run to many viewers: it binds every interface (use `--live-port 7860` on a Space), prompts join a queue instead of replacing the one running (one waiting prompt per visitor, by the proxy's forwarded address; at most 4,000 characters; at most 16 waiting), and the HUD shows each visitor their place in line. *Pause*, *Step* and *speed* act on each viewer's own view, over the frames it buffers. Each viewer gets at most 4 frames per second (the steps in between are merged by their largest bins, so nothing brief is lost), gzipped. POSTs must come from the page's own origin. Every visitor's prompt is visible to everyone. `deploy/live-space/` is a Docker Space for Qwen4-35B-A3B-FP8 on an 80 GB NVIDIA GPU (Vulkan through wgpu): on first boot it downloads the checkpoint (about 56 GB) and renders the viewer into persistent storage, then serves. The Space bills per hour while it is awake, so give it a sleep time.

**In the browser, on a Space.** `--live-out DIR` writes a live view that needs no server: the model runs in the page on WebGPU (recent Chrome, Edge or Safari). `--live-space owner/name` deploys it to a Hugging Face Space, from `--live-out` or a temporary directory.

```bash
modelweightvis --live Qwen/Qwen3-0.6B --live-out qwen-live            # then serve qwen-live/ over HTTP
modelweightvis --live Qwen/Qwen3-0.6B --live-space you/qwen-live      # build and deploy
```

The directory is the rendered viewer plus `live-<hash>/`: the engine compiled to WebAssembly, the in-page session (`live-engine/web/live.js`), the overlay, and `meta.json` (the bin grid and the calibration baseline, both measured when the bundle is written). The folder is named for a hash of its contents, so browsers holding an old copy in their cache get the new files after a redeploy. Until the model is ready, the page shows what it is loading, with a progress bar. The page streams the weights from the Hub, so MODEL must be a public `org/name` from the local Hugging Face cache. Its revision is pinned to the cached snapshot, and the viewer names the checkpoint `hf://org/name@revision` instead of the local path. The first visit downloads the checkpoint (1.5 GB for Qwen3-0.6B, about a minute) into the site's private browser storage. Later visits load it in about a second. Each visitor's GPU runs their own session. Measured with Qwen3-0.6B in Chrome on an M5 Max: about 37 ms per token with the overlay idle, and about 60 ms while it animates, because its canvas drawing shares Chrome's GPU process with the engine. Natively the same kernels take 9 ms. Add `?profile` to the page URL to log per-prompt step phases to the console.

**In 3D.** Add `--3d` to light the volume viewer instead, in either mode: `--live Qwen/Qwen3-0.6B --3d` serves it locally, and `--live-out` or `--live-space` with `--3d` writes or deploys it. Each tensor in the 3D arch layout is its 2D face extruded through its layer's slab, so the bins glow through that slab, green and red as in 2D. The glow is a stack of planes, one per slab, at most 256 texels a side across the volume; a tensor's bins match its share of a plane, one bin per texel, so `--live-bin-px` does not apply. *map* darkens the volume's weights. The page renders the volume at a device pixel ratio of 1 and updates the glow at most every 33 ms, so the GPU has time for the engine: in Chrome on an M5 Max, a browser session of Qwen3-0.6B ran at about 20 tok/s once the volume's bricks had streamed in (about 6 at the viewer's default ratio of 2, where its brick streaming never settled), and served locally at about 35 tok/s. The glow needs the 3D viewer's glow API (`window.arbvisVolume`, from arbvis); a viewer rendered before it does not light up.

**How it works** (`src/live/`). The engine shared with the browser is the `live-engine` crate: the same forward pass and hand-derived backward as WGSL compute shaders behind [wgpu](https://wgpu.rs) (`live-engine/src/gpu/`), natively on Metal, Vulkan or DirectX 12 and in the browser on WebGPU. `live-engine/build-web.sh` rebuilds the committed WebAssembly in `live-engine/web/pkg` (it needs rustup's `wasm32-unknown-unknown` target and `wasm-bindgen-cli` at the version in `Cargo.lock`), and a test fails while that build is older than the crate's sources. On Apple GPUs each step runs in hand-written Metal kernels (`src/live/metal/`), recorded as one compute encoder for the forward pass and one for the backward. The forward runs the token through the decoder, keeping each layer's inputs and attention probabilities. The backward is derived by hand: for each linear layer, one read of the weight gives both its input gradient `Wᵀδ` and its importance bins `Σ δ_i W_ij x_j`, so a step reads the weights twice in all. Elsewhere, or with `--live-cpu`, the decoder runs on [candle](https://github.com/huggingface/candle) on the CPU: every linear layer and the embedding adds a zero-valued variable to its output; candle keeps gradients only for variables, so the gradient of that zero is exactly `δ`. Linear layers use a custom matmul whose backward returns only the input gradient (candle's built-in one also computes a weight-sized gradient on every token), and attention, RoPE, RMSNorm and softmax are built from ops that have a backward. The Metal kernels are tested against this candle path. A standard-library HTTP server on 127.0.0.1 serves the viewer directory with the overlay script (compiled into the binary) injected into `index.html`, and streams each step as two Server-Sent Events: its token and decision, which every viewer receives, and its bins (one byte per bin, log-coded), which a viewer that falls behind skips. The server answers only requests addressed to `127.0.0.1` or `localhost` from its own pages, and POSTs must be JSON, so other sites open in the browser cannot drive it. A tied unembedding is drawn on `lm_head.weight`, or on the embedding when the checkpoint has no separate `lm_head`.

**Limits.** Dense models unquantized only; of mixture-of-experts models, Qwen4 only. Llama 3 (`rope_type: llama3`) and linear RoPE scaling are applied; other scaling types (yarn, dynamic, longrope) are refused. Attention biases, and Llama's `mlp_bias`, are read when the config sets them; MLP biases run only on the candle path, which `--live` falls back to for them. A text can use at most 16,384 positions, or the model's sliding attention window when it has one (below that, windowed attention is full attention). The Metal kernels read weights as bf16, the dtype most checkpoints ship (others are converted at load); the candle path loads f32. Speed, measured with Qwen3-0.6B on an M5 Max: about 16 ms per token with a short context (forward ≈ 7 ms, backward ≈ 8.5 ms), 21 ms after 400 tokens and 24 ms after 4,000; about 50 tok/s with the viewer open; calibrating on 400 tokens takes about 9 s at startup. (The same model through candle's Metal backend took about 100 ms per token, mostly per-op overhead.) What remains is mostly latency, not memory bandwidth: each layer is a chain of about 24 dependent kernel launches on small matrices. Gradients cover only the current token's computation; cached keys and values from earlier tokens are treated as constants. Generation wraps prompts in ChatML when the tokenizer has its special tokens (with an empty think block for Qwen3) and uses the raw prompt otherwise. Tests run with `cargo test`; among them, the importance bins are checked against candle's own weight gradients on small random models, and the Metal kernels against the candle path. With a checkpoint, `LIVE_MODEL_DIR=<checkpoint> cargo test --release live::metal -- --ignored --nocapture` compares the two on real weights, and `LIVE_MODEL_DIR=<checkpoint> cargo test --release live::speed -- --ignored --nocapture` times decode steps (`LIVE_PROFILE=1` for a per-phase breakdown, `LIVE_CONTEXT=<n>` to start after `n` tokens, `LIVE_ENGINE=candle` for the candle path, `LIVE_ENGINE=wgpu` for the WebGPU kernels). The WebGPU kernels are tested against the candle path the same way.

## Inherited from arbvis

modelweightvis inherits arbvis's full CLI surface. The output destinations, Hub I/O, and viewer-side flags work the same on tensor-aware renders:

- `--out DIR` — write the viewer bundle here: a zoomable Leaflet tile pyramid (2D), or the Three.js volume bundle under `--3d`. Accepts a local dir or an `hf://` URL.
- `--3d` (with `--grid N`) — emit a Three.js volume viewer instead of the 2D pyramid, rendering the structure-aware arch layout as a voxel cube (transformer blocks stacked along Z, per-tensor magnitude baked to RGB). Above a small coarse cap the structured volume **streams by default** — a compact coarse grid ships in `volume.bin` while full detail is served on demand from range-fetched bricks — so large-model bundles stay small instead of shipping a dense multi-GB volume.
- `--volume-res N` (with `--3d`) — build the sparse brick volume at a higher virtual resolution than `--grid` (power of two, 8–2048). Only occupied bricks are stored and the viewer ray-guides them into a bounded GPU cache on demand, so VRAM tracks the visible working set rather than the data's total size — letting the volume far exceed the dense grid for sparse model weights. The same streaming applies to the default structured path above the coarse cap, not just when `--volume-res` is set.
- `--space OWNER/REPO` — deploy a Docker Space serving the viewer (works for both 2D and `--3d`).
- `--stream` — keep `hf://` inputs remote and push tiles to the Hub as they're produced.
- `--show-xet-xorbs` — color regions by xorb ID for xet-backed inputs (hue per xorb).
- `--tile-format avif|png`, `--regen-html DIR`, `--title TEXT`, `-l/--file-list FILE`.

See the [arbvis README](https://github.com/znation/arbvis#readme) for the full reference on all of these.

## Relationship to arbvis

[arbvis](https://github.com/znation/arbvis) is the byte-only foundation: Hilbert layout, byte coloring, JSON-aware diff, Hub I/O, tile pyramid, Space deploy, xet xorb path, streaming. It has no knowledge of tensors or model formats — `.safetensors` and `.gguf` get the same byte-Hilbert treatment as any other binary.

modelweightvis extends arbvis through its plugin / hook surface — no fork, no patch:

- `FormatPlugin` impls (`SafetensorsFormatPlugin`, `GgufFormatPlugin`, `PickleFormatPlugin`) parse each format's header and stuff a `ModelInfo` (tensors + dtype color ranges) into the source's `extensions` map.
- `LayoutPlugin` impls (`ArchLayoutPlugin`, `MoeSummaryLayoutPlugin`, `MoeCkaLayoutPlugin`) register the architectural canvas and the MoE summary / CKA panel layouts; arbvis's plugin-iteration `select_layout` picks them by priority.
- `LeafLoader` + `LeafRenderer` pair (`ArchRegionsLoader`, `ArchRegionsRenderer`) drive per-tensor tile rendering at element granularity.
- `DiffSourceBuilder` (`TensorDiffBuilder`) handles tensor-aware file-pair `--diff` at priority above arbvis's JSON / plain-byte fallbacks.
- `SourceProvider` impls (`MoeSceneProvider`, `RepoDiffProvider`, `TensorDiffProvider`) turn an invocation into render sources — `--moe`, a repo-level `hf://` `--diff`, and a directory `--diff` — each registered above arbvis's byte-diff / normal-bytes built-ins. Finetune detection (HF model card) is resolved inside the diff providers.
- `PrepareSourcesExtension` (`SourceMetaSidecarHook`) fetches `config.json` / index sidecars after the sources are built, enriching each with transformer hyperparameters the arch layout reads back.

The `modelweightvis` binary itself is tiny — it builds an `arbvis::Registry::with_defaults()`, calls `modelweightvis::register_all(&mut registry, &args)` (which also wires the parsed CLI flags into the providers and the registry's layout mode), and hands off to `arbvis::run`. Same renderer, same Hub I/O, same tile pyramid; the tensor awareness comes entirely through the registered plugins.

**Which to use:**
- **modelweightvis** — for `.safetensors` / `.gguf` / `.bin` model checkpoints, architectural transformer layout, `--moe` (tabbed summary + CKA scenes) / `--probe`, `--diff-metric`, `--finetune` / `--no-finetune`, `--layout`, dtype-aware coloring. Inherits arbvis's full CLI surface.
- **arbvis** — for non-model binaries (any file format), JSON/JSONL diffs, plain-byte diffs, the xet xorb path on arbitrary content. Smaller dependency footprint (no `candle-core` / `regex` / `zip` / `half`).

## Building

Requires Rust (stable).

```sh
cargo build --release
./target/release/modelweightvis <model.safetensors> --out ./output
```

Or install into your `PATH`:

```sh
cargo install --path .
```

`Cargo.toml` pins arbvis to a specific commit on [znation/arbvis](https://github.com/znation/arbvis) via `arbvis = { git = "…", rev = "…" }`. Cargo fetches and builds it on first build; no sibling checkout needed. Bump the `rev` to pick up new arbvis changes.

### Local arbvis co-development

If you're editing arbvis and want modelweightvis to build against your local checkout instead of the pinned git rev, create a gitignored `.cargo/config.toml` next to this repo's `Cargo.toml`:

```toml
# .cargo/config.toml — not committed; per-developer override.
[patch."https://github.com/znation/arbvis"]
arbvis = { path = "../arbvis" }
```

Layout:

```
~/your-code/
├── arbvis/            # https://github.com/znation/arbvis
└── modelweightvis/    # this repo (with .cargo/config.toml above)
```

`cargo build` will now resolve arbvis from `../arbvis` instead of GitHub. Remove the file (or the `[patch]` block) to switch back to the pinned rev.

## Credits

Built on [arbvis](https://github.com/znation/arbvis) for everything not tensor-aware. Tensor parsing leans on [candle-core](https://crates.io/crates/candle-core) (GGUF dequantization, pickle reading), [half](https://crates.io/crates/half) (FP16 / BF16), [zip](https://crates.io/crates/zip) (PyTorch `.bin` zip-entry resolution), and [regex](https://crates.io/crates/regex) (transformer-style tensor-name classification).
