# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers @ https://github.com/huggingface/transformers/archive/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9.tar.gz",
#   "torch",
#   "safetensors",
#   "numpy",
# ]
# ///
"""Reference fixtures for the Qwen4 (`qwen4_moe`) live engine.

Builds a tiny random `qwen4_moe` checkpoint with every part of the real model
(Gated DeltaNet and QSA layers, the n-gram embedding at layer 1,
hyper-connections, routed and shared experts) and runs it with Transformers at
the commit docs/qwen4-decode-spec.md was read from. For each case, the tokens
are decoded one at a time with the cache, the prefix under `no_grad` and the
last token with gradients, so the cached state is constant for the gradient
exactly as in the live engine. Saved per case:

- the logits after every token;
- for the last token, the intermediates of every block (hooks), the routing
  and indexer selections, the logits, the chosen and runner-up tokens, and
  `W ⊙ ∂(logit(chosen) − logit(runner-up))/∂W` for every weight.

The model runs in f32 on bf16-representable weights, so the reference is the
exact math the engine implements in f32.

Two checkpoints share the same weights:

- `bf16/`: the HF layout (fused experts, n-gram table in 128-way style shards);
- `fp8/`: the FP8 repo's layout (per-expert F8_E4M3 matrices with block scales,
  the n-gram shards in F8_E4M3 with one scale). Its expectations come from
  running the model on the dequantized weights.

Run from the repo root:

    uv run live-engine/tests/qwen4/make_fixtures.py
"""

import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

OUT = Path(__file__).resolve().parent
PREFIX = "model.language_model."
SHARDS = 4
BLOCK = 16  # the fixture's FP8 block size (128 in the real checkpoint)
EOS = 500

TEXT = dict(
    vocab_size=512,
    hidden_size=64,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    hidden_act="silu",
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
        "mrope_interleaved": True,
    },
    partial_rotary_factor=0.25,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    num_experts=8,
    num_experts_per_tok=2,
    norm_topk_prob=True,
    hc_count=4,
    hc_lowrank=16,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    ple_conv_kernel_size=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=1000,
    make_ngram_vocab_size_divisible_by=64,
    split_ngram_parts=SHARDS,
    # Enough heads that a group's relu score is rarely exactly 0: ties at the
    # top-k boundary are broken arbitrarily by torch.topk (see guard_ties).
    indexer_n_heads=8,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    eos_token_id=EOS,
    bos_token_id=EOS,
)

# Each case is decoded from scratch; the last token is the one with gradients.
# `long` has 6 complete index groups at its last token, of which the budget
# keeps 2, plus a 3-token tail; `aligned` ends on a group boundary (n % 4 == 0),
# where the current token is selectable only through its own group; both cross
# an EOS, which resets the n-gram context.
CASES = {
    "long": [3, 17, 250, 9, 41, EOS, 77, 12, 300, 5, 5, 5, 61, 410, 2, 99, 128, 7, 255, 33, 404, 18, 90, 6, 71, 200, 13],
    "aligned": [8, 400, 21, EOS, 3, 3, 180, 64, 222, 11, 47, 330, 9, 150, 16, 2],
    "short": [42, 7, 311],
}


def init_weights(model: torch.nn.Module, gen: torch.Generator) -> None:
    """Random weights at scales that keep activations O(1), rounded to bf16."""

    def randn(shape, std, mean=0.0):
        return torch.randn(shape, generator=gen) * std + mean

    with torch.no_grad():
        for name, p in model.named_parameters():
            shape = p.shape
            if name.endswith("A_log"):
                v = torch.log(torch.rand(shape, generator=gen) * 15 + 1)
            elif name.endswith("dt_bias"):
                v = randn(shape, 0.5, 1.0)
            elif name.endswith("linear_attn.norm.weight"):
                v = randn(shape, 0.1, 1.0)  # RMSGated: plain w
            elif "norm" in name.split(".")[-2] and name.endswith("weight"):
                v = randn(shape, 0.2)  # RMS1p: zero-centred
            elif "conv1d" in name:
                v = randn(shape, 0.5)
            elif name.endswith("embed_tokens.weight") or "ngram_embedding" in name:
                v = randn(shape, 1.0)
            elif name.endswith("mlp.gate.weight"):
                v = randn(shape, 2.0 / math.sqrt(shape[-1]))
            else:
                v = randn(shape, 1.0 / math.sqrt(shape[-1]))
            p.copy_(v.to(torch.bfloat16).float())


def checkpoint_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The model's state as the HF bf16 checkpoint names and shapes it."""
    out = {}
    for name, t in model.state_dict().items():
        name = PREFIX + name.removeprefix("model.") if name.startswith("model.") else name
        if name.endswith("ngram_embedding.weight"):
            base = name.removesuffix(".weight")
            for k, shard in enumerate(t.chunk(SHARDS, dim=0)):
                out[f"{base}.shard_{k}.weight"] = shard.contiguous()
            continue
        out[name] = t.contiguous()
    return {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in out.items()}


def quantize_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """F8_E4M3 values and per-block f32 dequant scales (`weight_scale_inv`)."""
    rows, cols = w.shape
    rb, cb = math.ceil(rows / BLOCK), math.ceil(cols / BLOCK)
    scale = torch.zeros(rb, cb)
    q = torch.zeros(rows, cols)
    for i in range(rb):
        for j in range(cb):
            blk = w[i * BLOCK : (i + 1) * BLOCK, j * BLOCK : (j + 1) * BLOCK]
            s = blk.abs().max().clamp_min(1e-12) / 448.0
            scale[i, j] = s
            q[i * BLOCK : (i + 1) * BLOCK, j * BLOCK : (j + 1) * BLOCK] = blk / s
    return q.to(torch.float8_e4m3fn), scale


def fp8_checkpoint(model: torch.nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The FP8 repo's layout, and the dequantized weights to load back into the model."""
    tensors = checkpoint_tensors(model)
    out, deq = {}, {}
    for name, t in tensors.items():
        if name.endswith("mlp.experts.gate_up_proj") or name.endswith("mlp.experts.down_proj"):
            base = name.rsplit(".", 1)[0]
            parts = []
            for e in range(t.shape[0]):
                mats = (
                    [("gate_proj", t[e, : t.shape[1] // 2]), ("up_proj", t[e, t.shape[1] // 2 :])]
                    if name.endswith("gate_up_proj")
                    else [("down_proj", t[e])]
                )
                dq = []
                for role, w in mats:
                    q, s = quantize_blocks(w.float())
                    out[f"{base}.{e}.{role}.weight"] = q
                    out[f"{base}.{e}.{role}.weight_scale_inv"] = s
                    up = s.repeat_interleave(BLOCK, 0)[: w.shape[0]].repeat_interleave(BLOCK, 1)[:, : w.shape[1]]
                    dq.append(q.float() * up)
                parts.append(torch.cat(dq, 0))
            deq[name] = torch.stack(parts)
        elif ".ngram_embedding.shard_" in name:
            out[name] = t  # quantized below, with one scale for all shards
        else:
            out[name] = t
    shards = sorted(
        (k for k in out if ".ngram_embedding.shard_" in k),
        key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]),
    )
    table = torch.cat([out[k].float() for k in shards])
    s = (table.abs().max() / 448.0).to(torch.bfloat16)
    base = shards[0].split(".shard_")[0]
    out[f"{base}.weight_scale"] = s.reshape(1)
    deq_table = []
    for k in shards:
        q = (out[k].float() / s.float()).to(torch.float8_e4m3fn)
        out[k] = q
        deq_table.append(q.float() * s.float())
    deq[base + ".weight"] = torch.cat(deq_table)
    return out, deq


def load_dequantized(model: torch.nn.Module, deq: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, t in deq.items():
            key = "model." + name.removeprefix(PREFIX)
            params[key].copy_(t)


class Recorder:
    """Forward hooks that keep each module's last output."""

    def __init__(self, model: torch.nn.Module):
        self.saved: dict[str, torch.Tensor] = {}
        self.on = False
        for name, mod in model.named_modules():
            short = name.removeprefix("model.")
            if not short:
                continue
            parts = short.split(".")
            keep = (
                (len(parts) == 2 and parts[0] == "layers")
                or (len(parts) == 3 and parts[2] in ("attn_hyper_connection", "mlp_hyper_connection", "linear_attn", "self_attn", "mlp", "ple"))
                or short in ("hyper_connection_mixer", "embed_tokens")
                or short.endswith("mlp.gate")
                or short.endswith("self_attn.indexer")
                or short.endswith("ple.ple_embedding")
            )
            if keep:
                mod.register_forward_hook(self.hook(short))

    def hook(self, name: str):
        def f(_mod, _inp, out):
            if not self.on:
                return
            if isinstance(out, tuple):
                if name.endswith("mlp.gate"):
                    logits, scores, idx = out
                    self.saved[name + ".logits"] = logits
                    self.saved[name + ".weights"] = scores
                    self.saved[name + ".experts"] = idx
                elif name.endswith("self_attn"):
                    self.saved[name] = out[0]
                    if out[1] is not None:
                        self.saved[name + ".probs"] = out[1]
                else:  # hyper-connection: (m, hyper_input, λ)
                    self.saved[name + ".m"] = out[0]
                    self.saved[name + ".lambda"] = out[2]
            elif name.endswith("hyper_connection_mixer"):
                self.saved[name + ".m"] = out
            else:
                self.saved[name] = out

        return f


def rebind_cache_updates(cache) -> None:
    """Make the cache rebind its states instead of copying into them.

    The cache updates the DeltaNet and convolution states in place, which
    autograd rejects when the step being differentiated read them. Only the
    graded (last) step needs this.
    """
    import types

    def recurrent(self, states, state_idx=0, **_):
        self.recurrent_states[state_idx] = states
        return states

    def conv(self, states, state_idx=0, conv_kernel_size=None, **_):
        full = torch.cat([self.conv_states[state_idx], states], dim=-1)
        self.conv_states[state_idx] = full[..., -self.conv_kernel_size[state_idx] :]
        return full

    for layer in cache.layers:
        if hasattr(layer, "update_recurrent_state"):
            layer.update_recurrent_state = types.MethodType(recurrent, layer)
            layer.update_conv_state = types.MethodType(conv, layer)
        # States written under no_grad are views autograd won't let this step
        # write into: give the step its own copies.
        for attr in ("compression_tails", "compressed_states"):
            held = getattr(layer, attr, None)
            if held:
                for k in list(held):
                    held[k] = held[k].clone()


def run_case(model, ids: list[int]) -> dict[str, torch.Tensor]:
    rec = model._recorder
    cache = DynamicCache(config=model.config)
    logits_all = []
    with torch.no_grad():
        for tok in ids[:-1]:
            out = model(input_ids=torch.tensor([[tok]]), cache=cache, use_cache=True)
            logits_all.append(out.logits[0, -1].clone())
    model.zero_grad(set_to_none=True)
    rebind_cache_updates(cache)
    rec.saved.clear()
    rec.on = True
    out = model(input_ids=torch.tensor([[ids[-1]]]), cache=cache, use_cache=True)
    rec.on = False
    logits = out.logits[0, -1]
    logits_all.append(logits.detach().clone())
    chosen = int(logits.argmax())
    masked = logits.detach().clone()
    masked[chosen] = -float("inf")
    runner = int(masked.argmax())
    (logits[chosen] - logits[runner]).backward()
    res = {
        "ids": torch.tensor(ids, dtype=torch.int64),
        "logits": torch.stack(logits_all).float(),
        "chosen": torch.tensor([chosen, runner], dtype=torch.int64),
    }
    for k, v in rec.saved.items():
        v = v.detach()
        res["act." + k] = v.reshape(-1).to(torch.int64 if not v.is_floating_point() else torch.float32)
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        key = "imp." + name.removeprefix("model.")
        imp = (p.detach() * p.grad).float()
        # Experts and table rows are mostly untouched: keep the touched slices
        # (experts of a fused tensor, rows of a 2-D table) and their indices.
        if imp.dim() == 3 or (imp.dim() == 2 and imp.shape[0] >= 512):
            touched = imp.reshape(imp.shape[0], -1).abs().amax(dim=1).nonzero().flatten()
            res[key + ".rows"] = touched.to(torch.int64)
            imp = imp[touched]
        res[key] = imp.contiguous()
    return res


def guard_ties() -> None:
    """Refuse fixtures whose indexer top-k has a (near-)tie at its boundary.

    torch.topk breaks ties in no fixed order, so such a step has no single
    right answer for the engine to match.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    select = M.select_compression_indices

    def checked(scores, attention_mask, budget, group_size, include_tail=True):
        n = int(torch.atleast_2d(attention_mask)[0, -1])
        k, complete = budget // group_size, n // group_size
        if complete > k:
            valid = scores[0, -1, :complete].sort(descending=True).values
            gap = (valid[k - 1] - valid[k]).detach().item()
            assert gap > 1e-3, f"indexer tie at the top-{k} boundary after {n} tokens: {valid.tolist()}"
        return select(scores, attention_mask, budget, group_size, include_tail)

    M.select_compression_indices = checked


def write_checkpoint(dirname: str, tensors: dict[str, torch.Tensor], quant: dict | None) -> None:
    d = OUT / dirname
    d.mkdir(exist_ok=True)
    save_file(tensors, str(d / "model.safetensors"), metadata={"format": "pt"})
    text = dict(TEXT)
    text["model_type"] = "qwen4_moe_text"
    text["layer_types"] = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(TEXT["num_hidden_layers"])
    ]
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": text,
    }
    if quant:
        cfg["quantization_config"] = quant
    (d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def main() -> None:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1234)
    cfg = Qwen4MoeTextConfig(**TEXT)
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM(cfg).float().eval()
    init_weights(model, gen)
    model._recorder = Recorder(model)
    guard_ties()

    bf16 = checkpoint_tensors(model)
    write_checkpoint("bf16", bf16, None)
    fp8, deq = fp8_checkpoint(model)
    write_checkpoint(
        "fp8",
        fp8,
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
            "modules_to_not_convert": ["lm_head"],
        },
    )

    for variant in ("bf16", "fp8"):
        if variant == "fp8":
            load_dequantized(model, deq)
        expected = {}
        for case, ids in CASES.items():
            if variant == "fp8" and case != "long":
                continue  # the dequantizing kernels need one case
            for k, v in run_case(model, ids).items():
                expected[f"{case}.{k}"] = v
        save_file(expected, str(OUT / variant / "expected.safetensors"))
        sizes = sum(os.path.getsize(OUT / variant / f) for f in os.listdir(OUT / variant))
        print(f"{variant}: {len(expected)} arrays, {sizes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
