# Qwen4-35B-A3B (`qwen4_moe`) text decoder: single-token decode spec

Companion to [live-qwen4-plan.md](live-qwen4-plan.md). Nothing here has been checked numerically yet: the fixtures of the plan's Phase 0 do that.

Scope: the math to run ONE new token at absolute position `t` (0-indexed; `n = t+1` tokens including it), given cached state from tokens `0..t-1`, plus notes for a hand-written backward. Text only.

## 0. Sources and citation keys

Read on 2026-12-06 from Transformers at commit `cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9` (the latest to touch `models/qwen4_moe/modeling_qwen4_moe.py`; `src/transformers/models/qwen4_moe/` unless noted) and the HF repo `Qwen/Qwen4-35B-A3B` at `main`. Line numbers refer to those files.

| key | file |
|---|---|
| M | `modeling_qwen4_moe.py` (2779 lines; auto-generated from the modular file, self-contained) |
| MOD | `modular_qwen4_moe.py` (only subclasses `qwen4_exp`; adds the QSA defaults and `_keys_to_ignore_on_load_unexpected=[r"^mtp\."]`) |
| C | `configuration_qwen4_moe.py` |
| J | `config.json` (checkpoint) |
| MU | `masking_utils.py` |
| CU | `cache_utils.py` |
| CM | `conversion_mapping.py` |
| CML | `core_model_loading.py` |
| IM | `integrations_moe.py` (`integrations/moe.py`) |
| T | `tokenization_qwen4.py` (HF repo) |
| E | `encoding_qwen4.py` (HF repo, imported by T) |
| TJ | `tokenizer-compat_tokenizer.json`, TC = `tokenizer-compat_tokenizer_config.json`, TT = `tokenizer-compat_chat_template.jinja` |
| G | `generation_config.json` |
| H | the checkpoint's safetensors headers (tensor names and shapes) |

Weight prefix: `P = model.language_model`. Layer index `L` is 0-based. All checkpoint tensors are BF16, except three I64 buffers listed in §2.

## 1. Effective hyperparameters

From J, with class defaults from C where J is silent.

| name | value | note |
|---|---|---|
| hidden_size `D` | 2048 | |
| num_hidden_layers | 40 | |
| layer types | `L % 4 == 3` → QSA ("full_attention" in J, renamed to `indexed_attention`, C:197-201): L = 3,7,…,39 (10 layers). All others are Gated DeltaNet (30 layers) | |
| vocab | 248320 | |
| hc_count | 4 | residual stream is 4 × 2048 = 8192 |
| hc_lowrank | 256 | (class default 320 is overridden) |
| rms_norm_eps | 1e-6 | every norm |
| attention: heads / kv heads / head_dim | 16 / 2 / 256 | |
| partial_rotary_factor | 0.25 | rotary dim 64 |
| rope_theta | 1e7 | `rope_type=default`, `mrope_section=[11,11,10]`, `mrope_interleaved=true` |
| indexer: n_heads / kv_heads / head_dim | 4 / 1 / **128** | J overrides the class default of 256 |
| indexer_budget / compress_ratio | 2048 / 4 | → 512 groups |
| linear attn: K heads / V heads / head dims / conv kernel | 16 / 32 / 128 / 4 | |
| output_gate_type | `"sigmoid"` | gate activation of the DeltaNet gated norm |
| hidden_act | silu | |
| experts / top-k / expert inter / shared inter | 256 / 8 / 512 / 512 | |
| norm_topk_prob | **True** | not in J; class default at C:164 |
| ple_layer_ids | [2] | 1-indexed, so this is **layer L=1** (M:1531) |
| ple_embed_dim / ple_conv_kernel / ngram_size / heads_per_ngram | 2048 / 4 / 3 / 8 | 16 n-gram heads × 128 dims |
| ngram_vocab_size_base / divisor / split_ngram_parts / seed | 1e7 / 512 / 128 / 1234 | seed from C:156 |
| eos_token_id (text_config) | 248044 `<|endoftext|>` | used by the PLE n-gram reset |
| tie_word_embeddings | false | |
| attention_bias / dropout | false / 0 | |

## 2. Numeric conventions

- `⟦·⟧` means "round to bf16". In PyTorch, an elementwise op on bf16 inputs computes in f32 and rounds the result to bf16. A matmul accumulates in f32 and rounds its output to bf16. The residual stream and every activation between ops is bf16. There is no f32 residual.
- These parts run in f32:
  - RMSNorm internals
  - router softmax, top-k renormalisation
  - DeltaNet `g`
  - the whole delta-rule kernel, including the q/k L2 norms. The recurrent state is f32.
  - the gated-norm normalisation and gate product
  - indexer scores
  - RoPE angles (cos/sin are then **rounded to bf16** before use, M:1090)
  - attention softmax
- Two RMSNorm flavours:
  - **RMS1p** (`Qwen4MoeTextRMSNorm`, M:76-99). With x in f32: `y = ⟦ x · (mean(x²)+eps)^(-1/2) · (1 + w) ⟧`. The weight is stored zero-centred: init zeros (M:1019-1021), and checkpoint values are near 0. Spot check: `layers.3.self_attn.q_norm` has mean 0.30, `hc_norm` has mean -0.07.
    - With `group_size=2048` over 8192 features (used by `hc_norm` and the PLE norms), each 2048-wide stream is normalised independently. The weight stays 8192-long, so it is per stream.
  - **RMSGated** (`Qwen4MoeTextRMSNormGated`, M:103-120), used only in DeltaNet. It multiplies by plain **w** (init ones; checkpoint mean 0.95), not 1+w. It is followed by the gate.

## 3. Top-level per-token dataflow

```
e      = embed_tokens[id_t]                                  # 2048
X      = [e, e, e, e]                                        # 4×2048 hyper-connection streams (M:1662)
for L in 0..39:
    if L == 1:  X = X + PLE(X, ids)                          # M:1547-1550
    (m, λ) = HC_attn_L(X)                                    # M:1552
    y      = DeltaNet_L(m)  if L%4 != 3  else  QSA_L(m)      # M:1553-1562
    X_i    = X_i + λ_i · y          (i = 0..3)               # M:1564-1565
    (m, λ) = HC_mlp_L(X)                                     # M:1567
    y      = MoE_L(m)                                        # M:1568
    X_i    = X_i + λ_i · y                                   # M:1570-1571
h      = HC_mixer(X)        # no injection weights; returns m only (M:1592, 1675)
logits = lm_head · h                                         # M:2697
```

There is **no** `input_layernorm`, no `post_attention_layernorm` and no final `model.norm` (none in H). The `hc_norm` inside each hyper-connection is the only pre-norm. The final mixer's `hc_norm` is the last normalisation; its weights have mean ≈ 3.3, so the effective scale is ≈ 4.3.

## 4. Embedding and the PLE n-gram embedding

### 4.1 Token embedding

`e = P.embed_tokens.weight[id_t]`, with shape [248320, 2048]. There is no √D scale (M:1619-1620).

Initial streams: `X_i = e` for i = 0..3. The flat layout is `X[i*2048 + d]` (`repeat(1,1,4)`, M:1662).

### 4.2 N-gram ids (`Qwen4MoeTextNGramEmbedding`, M:796-908)

**Cached context.** `c = (c₋₂, c₋₁)` are the int64 ids of tokens t-2 and t-1. It lives in cache conv-state slot 2 of layer 1 (M:861, 877-879).

- With no history, `c = (248044, 248044)` (M:866).
- After prefill, `c` holds the last 2 prompt ids, left-padded with 248044 if the prompt is shorter than 2 (M:873-876).
- In a padded batch, padded ids are replaced by 248044 (M:1655-1658).
- After this step, `c ← (c₋₁, id_t)`.

**EOS segmentation** (M:830-852). Context tokens at or before the most recent `eos = 248044` that lies strictly before t are replaced by `eos`. With a 2-token window this reduces to:

```
x0 = id_t
x1 = c₋₁
x2 = (c₋₁ == 248044) ? 248044 : c₋₂
```

`<|im_end|>` (248046) does **not** reset the context. Whether the current token is itself an eos does not matter.

**Hash** (M:887-902):

- `m = layer_multipliers = [23703573157769, 20109073645365, 8052911324071]`.
- `h2 = (x0·m0) XOR (x1·m1)` (bigram)
- `h3 = h2 XOR (x2·m2)` (trigram)
- All products are below 2^63 (checked: the largest has bit length 63), so the arithmetic is non-negative int64 with no wraparound.
- Only n = 2 and 3 are hashed; there is no unigram head (`range(2, ngram_size+1)`).
- Your shaders will need 64-bit integer arithmetic for this. Computing these 16 integers on the host per token is the simple route.

**Heads.**

- Heads j = 0..7 use h2; heads j = 8..15 use h3.
- `r_j = (h mod Pr_j) + Off_j` (`torch.remainder`; all values positive).
- `Pr` (`ngram_heads_vocab_sizes`) = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]. These are the 1st..16th primes after 9,999,999 (M:776-819).
- `Off` (`ngram_heads_offsets`) = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747].
- Total 160003086 rows, padded up to a multiple of 512: 160003584 = 128 × 1250028 (M:826-828). Rows ≥ 160003086 are never read.
- These three I64 buffers are stored in the checkpoint as `P.layers.1.ple.ple_embedding.{layer_multipliers [3], ngram_heads_offsets [16], ngram_heads_vocab_sizes [16]}` in `model-00033-of-00033.safetensors`. **I read them by HTTP range request and they equal the values derived from the code above.**

**Shards.** The runtime table is `T = cat(shard_0, shard_1, …, shard_127, dim=0)`, with names `P.layers.1.ple.ple_embedding.ngram_embedding.shard_k.weight`, each [1250028, 128].

- The conversion is `Concatenate(dim=0)` (CM:2579-2589). Shards are ordered **numerically**, because `dot_natural_key` sorts `shard_2` before `shard_11` (CML:1498-1516).
- Global row r is at `shard[r // 1250028][r % 1250028]`.
- `E_ng = concat_j T[r_j]`, a bf16 vector of 2048 = 16 heads × 128, head-major (M:908 `flatten(-2)`).
- Table size: 20.48 B params ≈ 41 GB bf16. The code comment says "~95 GiB", but that figure belongs to a different config.

**Embedding rows read per token: 17.** That is one `embed_tokens` row (2048) plus 16 n-gram rows (128 each).

### 4.3 PLE layer (`Qwen4MoeTextPLELayer`, M:911-990)

Applied at layer 1 only, to the full 8192-wide stream, **before** that layer's attn hyper-connection. All weights are under `P.layers.1.ple.`.

```
Kp  = key_proj.weight [8192,2048] · E_ng                      # bf16 8192
K   = RMS1p_grouped(Kp; norm_key.weight [8192])  → [4,2048]
V   = value_proj.weight [2048,2048] · E_ng                    # 2048
Q   = RMS1p_grouped(X;  norm_query.weight [8192]) → [4,2048]
s_i = ⟦Σ_d K_i,d·Q_i,d⟧ / √2048                               # bf16 ops (M:981)
ŝ_i = sign(s_i) · sqrt(max(|s_i|, 1e-6))                      # M:982 (sign(0)=0)
G_i = σ(ŝ_i) · V                                             # [4,2048]
Ĝ   = RMS1p_grouped(vec G; norm_conv.weight [8192])           # M:984
cv  = silu( W[:,0,0]⊙Ĝ_{t-9} + W[:,0,1]⊙Ĝ_{t-6} + W[:,0,2]⊙Ĝ_{t-3} + W[:,0,3]⊙Ĝ_t )
      # conv1d.weight W [8192,1,4], depthwise, dilation=ngram_size=3, no bias
X  ← X + (vec G + cv)                                         # stream i gets G_i + cv_i
```

- **Conv state** (cache conv slot 1 of layer 1): the previous 9 vectors `Ĝ_{t-9..t-1}`, bf16 [8192, 9] (`(k-1)·dilation = 9`, M:930). It is zero for positions before the sequence start, because prefill left-pads with zeros (CU:1476-1482). Decode concatenates 9+1 and keeps the last 9 (M:954-964; CU:1454-1496). I derived the taps from `F.conv1d(padding=9, dilation=3)[:, :, :10][-1]`.
- The residual add uses `vec G` (pre-norm), while the conv input is `Ĝ` (normed) (M:985-989).

## 5. Hyper-connections (`Qwen4MoeTextGatedResidual`, M:1491-1519)

There are three instances per layer path: `P.layers.L.attn_hyper_connection`, `P.layers.L.mlp_hyper_connection`, and the final `P.hyper_connection_mixer`. Each has:

- `hc_norm.weight` [8192]
- `input_mix_weight_down.weight` [256, 8192]
- `input_mix_weight_up.weight` [8192, 256]
- `block_inject_weight.weight` [4, 8192] (absent in the mixer)

With X ∈ bf16^{4×2048}:

```
x̂   = RMS1p_grouped(X; hc_norm.weight)            # per-stream norm, f32 inside, → bf16
a   = ⟦W_down · vec x̂⟧ / 4 ;  s = silu(a)          # 256       (M:1510; "/ hc_count")
U   = σ(W_up · s)  → [4,2048]                      # M:1511-1512
m   = mean_i (U_i ⊙ x̂_i)                           # 2048: the block input (M:1513-1515)
λ   = 2·σ( (W_inj · vec x̂) / 4 )                   # 4 scalars (M:1518)
```

After the block computes `y = F(m)`: `X_i ← X_i + λ_i · y`. The residual add uses the **un-normalised** `X` (`hyper_input`) (M:1564-1565, 1570-1571).

The final mixer returns only `m` (M:1516-1517). That `m` is the input to `lm_head`.

## 6. Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`, M:452-648)

Applies to L ∉ {3,7,…,39}. Weights are under `P.layers.L.linear_attn.`. The input is m (2048, bf16).

### Projections

- `x_t = in_proj_qkv.weight [8192,2048] · m`. Channel layout: [0,2048) = q (16×128), [2048,4096) = k (16×128), [4096,8192) = v (32×128). This is a plain split, not head-interleaved (M:545-557).
- `Z = in_proj_z.weight [4096,2048] · m` → [32,128]
- `b = in_proj_b.weight [32,2048] · m`
- `a = in_proj_a.weight [32,2048] · m`

### Causal conv (M:135-152, 214-221)

The state holds the last 4 **pre-conv** inputs, bf16 [8192, 4]. At step start it holds `x_{t-4..t-1}`; only the last 3 are used.

```
c = silu( Σ_{j=0..3} conv1d.weight[ch,0,j] · x_{t-3+j}[ch] )
```

conv1d.weight is [8192,1,4], with no bias. Then the state shifts and appends `x_t`. Split `c` into q [16,128], k [16,128], v [32,128].

### Gates (M:559-561)

- `β = ⟦σ(b)⟧`, in bf16.
- `g = −exp(f32(A_log)) · softplus(f32(a) + dt_bias)`, in f32. `A_log` [32] and `dt_bias` [32] are bf16 in the checkpoint. softplus uses β=1 and threshold 20. `α = exp(g) ∈ (0,1]`.

### Delta rule (`torch_recurrent_gated_delta_rule`, M:384-449; all f32)

For V-head h = 0..31, the QK head is `κ = ⌊h/2⌋`. `repeat_interleave(2)` means V heads 2κ and 2κ+1 share QK head κ (M:404-407).

```
q̃ = q_κ · (Σ q_κ² + 1e-6)^(-1/2) · 128^(-1/2)
k̃ = k_κ · (Σ k_κ² + 1e-6)^(-1/2)
S ← α_h · S                       # S_h ∈ f32^{128(k) × 128(v)}, cached
p = Sᵀ k̃                          # p_j = Σ_i S_ij k̃_i
δ = β_h (v_h − p)
S ← S + k̃ δᵀ
o_h = Sᵀ q̃   → cast to bf16
```

Closed form (useful for the backward):

```
o_h = α Sᵀq̃ + β(k̃·q̃)(v − α Sᵀk̃)     (with the pre-step S)
```

### Gated norm (M:641-645, 103-120)

Per head:

```
n = ⟦ o_h · (mean o_h² + 1e-6)^(-1/2) ⟧
y = ⟦ norm.weight[128] ⊙ n ⟧          # plain w
r = ⟦ y · σ(f32(Z_h)) ⟧               # sigmoid gate, because output_gate_type="sigmoid"
```

### Output

`out_proj.weight [2048,4096] · vec r`, head-major.

## 7. QSA sparse attention (`Qwen4MoeTextAttention`, M:1399-1488)

Applies to L ∈ {3,7,…,39}. Weights are under `P.layers.L.self_attn.`. Every projection reads the same block input m.

### Projections

- `q_proj.weight` [8192, 2048] packs a query and an output gate per head. For head h (0..15), rows [512h, 512h+256) are the query and rows [512h+256, 512h+512) are the **output gate** (`view(...,16,512).chunk(2)`, M:1439-1442).
- `Q_h = RMS1p(query_h; q_norm.weight [256])`
- `K_g = RMS1p(k_proj.weight[512,2048]·m |_g; k_norm.weight [256])` for g = 0,1
- `V_g = v_proj.weight [512,2048]·m |_g`

### RoPE

The inverse frequencies are `inv_freq_i = 1/(1e7^(2i/64))` for i = 0..31, in f32 (M:1069-1077). The angle is `θ_i = f32(t)·inv_freq_i` (f32). cos and sin are rounded to bf16 (M:1084-1090), and `attention_scaling = 1`.

- **mrope.** With interleaving, frequency indices 1,4,…,31 take the H position, 2,5,…,29 take the W position, and the rest take T (M:1092-1101). For text-only input all three position ids equal t, so this reduces to plain 1-D RoPE at position t. The text position is the absolute token index (`rope_deltas = 0` without images, M:2760-2763). Position-id row 0 is dropped (M:1636-1639).
- **Rotation** is the NeoX half-split, on the first 64 dims only (M:1247-1289). For i < 32:
  - `x'[i] = x[i]cos θ_i − x[i+32] sin θ_i`
  - `x'[i+32] = x[i+32]cos θ_i + x[i] sin θ_i`
  - `x'[64:256] = x[64:256]`
- It is applied to Q and K **after** q_norm/k_norm (M:1444-1449).

### KV cache

Append `K'_g` (post-norm, post-RoPE) and `V_g`, both bf16 [2, n, 256] (M:1451-1452; CU:104-136).

### Indexer (`Qwen4MoeTextQSAIndexer`, M:1292-1359)

`index_qk_proj.weight` [640, 2048] splits into rows [0,512) = q_idx (4 heads × 128) and rows [512,640) = k_idx (1 × 128) (M:1326-1329).

```
qi_h = rope64_t( RMS1p(q_idx_h; indexer.q_layernorm.weight [128]) )   # RoPE on dims 0..63 of 128, same θ
kraw_t = k_idx                                                         # NOT normed, NOT roped
```

**Compression into groups of 4.** Token τ belongs to group γ = ⌊τ/4⌋. The cache keeps a tail buffer of 4 slots of `[kraw | cos | sin]`, bf16 [4, 128+64+64], plus a list of compressed keys.

At each step:

1. Write `kraw_t` into slot `t mod 4`.
2. Recompute the current group's entry. Empty slots are 0, but the mean always divides by 4.
   ```
   kc_γ = rope64_{pos=4γ}( RMS1p( ⟦mean_{s=0..3} f32(slot_s)⟧ ; indexer.k_layernorm.weight [128] ) )
   ```
   The RoPE uses the cos/sin of the group's **first** token, position 4γ (M:1337-1348).
3. Store it at `compressed[γ]`. An incomplete entry is overwritten each step until the group completes (CU:346-390). The tail is cleared when the group completes (M:1116-1179).

Equivalent and simpler: compute `kc_γ` only when `(t+1) % 4 == 0`, from the 4 raw keys of tokens 4γ..4γ+3. An incomplete group is never selectable, so its entry is never used.

**Scores** (f32, M:1356-1357), for complete groups γ < C = ⌊n/4⌋:

```
score_γ = (1/√128) Σ_{h=0..3} relu(qi_h · kc_γ)
```

There are no per-head weights.

**Selection** (M:1104-1113, 1182-1244; mask counts from MU:1643-1690):

- `topk(min(512, #entries))` over the scores, with γ ≥ C set to −inf. Selected groups expand to tokens 4γ..4γ+3.
- **Plus** the "tail" tokens 4C..t (0 to 3 tokens), always included and outside the budget.
- Index → KV position is the identity for an unpadded sequence.

Consequences:

- If C ≤ 512 (n ≤ 2051), every position 0..t is attended. That is exact dense causal attention.
- Otherwise, attention covers the 2048 tokens of the top-512 complete groups plus up to 3 newest tokens.
- **The current token is not guaranteed to be attended.** If n % 4 == 0, it sits in the just-completed group C−1, which must win the top-k to be attended.
- A group completed by this very token is already a candidate at this step.

### Attention (`eager` M:1374-1396; SDPA uses a boolean mask, MU:1554-1605)

Head h uses KV group `⌊h/8⌋` (repeat_kv, M:1362-1371).

```
ℓ_τ = (Q'_h·K'_{⌊h/8⌋,τ}) / 16       # for τ ∈ Sel; scale = 256^-0.5
p   = softmax_f32(ℓ)                  # cast to bf16 in eager
a_h = Σ p_τ V_{⌊h/8⌋,τ}
```

There is no soft-capping, no sink, no ALiBi and no bias.

### Output gate (M:1485-1487)

```
o   = vec(a) ⊙ σ(gate)          # 4096, bf16, head-major, matching gate order
out = o_proj.weight [2048,4096] · o
```

## 8. MoE (every layer, `Qwen4MoeTextSparseMoeBlock`, M:651-747)

Weights are under `P.layers.L.mlp.`. There are no dense-MLP layers, no expert bias and no routing bias.

### Router (M:707-725)

```
l = gate.weight [256,2048] · m        # bf16
p = softmax_f32(l)                    # softmax, not sigmoid
T = top8(p)
w_k = p_k / Σ_{j∈T} p_j               # f32, then cast to bf16
```

`w` equals a softmax over the 8 selected logits.

### Experts (M:676-702)

```
gu = experts.gate_up_proj[e] [1024,2048] · m
gate = gu[0:512]                      # first half is the gate
up   = gu[512:1024]
y_e  = experts.down_proj[e] [2048,512] · (silu(gate) ⊙ up)
```

### Combination

```
routed = Σ_{k∈T} w_k · y_k
shared = shared_expert.down_proj.weight [2048,512] · (silu(gate_proj.weight [512,2048]·m) ⊙ up_proj.weight [512,2048]·m)
out    = routed + σ(shared_expert_gate.weight [1,2048] · m) · shared      # M:743-745
```

Summation precision depends on the implementation:

- The eager loop does a bf16 `index_add_` in ascending expert-id order, each product rounded to bf16 (M:686-702).
- `use_experts_implementation` may swap in batched or grouped kernels that sum the 8 in f32 (IM:122-150).

## 9. Final mixer and lm_head

```
h      = HC_mixer(X)                                  # §5, returns m
logits = lm_head.weight [248320, 2048] · h           # bf16
```

`lm_head.weight` is a separate checkpoint tensor (untied; J `tie_word_embeddings: false`). There is no final norm, no logit scale and no soft-cap (M:2694-2697).

## 10. Other constants and casts on the decode path

- Scales:
  - attention: 1/16
  - DeltaNet q: 128^-1/2
  - indexer score: 128^-1/2
  - PLE gate: 2048^-1/2
  - hyper-connection: `/4` before the silu and before the inject sigmoid, and the `2·` on λ
  - mixing: a mean over the 4 streams
  - There are no others: no embedding scale, no layer-scale, no residual multipliers.
- Dropout is 0. Biases are absent everywhere.
- Single-token decode passes `conv_mask = None` (MU:1521-1549). Padding masking does not apply.
- Hub-kernel substitution can change rounding versus the torch reference. This covers `@use_kernel_forward_from_hub("RMSNormGated")` and the FLA `fused_recurrent_gated_delta_rule` (M:103, 384). The math is the same.

## 11. Per-sequence decode state

| layer | state | shape and dtype |
|---|---|---|
| DeltaNet L (30) | conv slot 0: last 4 pre-conv `x` | bf16 [8192, 4] |
| | recurrent `S` | **f32** [32, 128, 128] (CU:1444-1450 `zeros_like` of the f32 kernel output) |
| L=1 only | conv slot 1: PLE `Ĝ` history | bf16 [8192, 9] |
| | conv slot 2: n-gram context ids | int64 [2] |
| QSA L (10) | K', V | bf16 [2, n, 256] each (20 KB/token over all 10 layers) |
| | indexer compressed keys | bf16 [⌊t/4⌋+1, 128] |
| | indexer tail | bf16 [4, 256] (raw k, cos, sin) |

The position counter is the length of layer 0's linear cache, `cumulative_length_linear` (M:1630, CU:1401-1411).

## 12. Backward notes

The gradient of the current token's output, with cached state treated as constant.

- **RMS1p.** With `r = (mean x² + ε)^-½`, `ĝ = g⊙(1+w)` and length N:
  - `∂x = r ĝ − x r³ (x·ĝ)/N`
  - `∂w = g ⊙ x r`
  - For the grouped form, apply this per 2048-group.
  - For RMSGated, replace `(1+w)` by `w·σ(z)`, and add `∂z = g ⊙ y ⊙ σ'(z)` where y is the pre-gate value.
- **Hyper-connection.** Given `gX'_i`:
  - `gX_i = gX'_i` (direct path)
  - `gy = Σ_i λ_i gX'_i`
  - `gλ_i = ⟨gX'_i, y⟩`
  - `gc = gλ ⊙ σ(c')(1−σ(c'))/2`, where `c' = W_inj x̂ / 4`
  - `gU_i = gm⊙x̂_i/4`, and `gx̂_i += gm⊙U_i/4`
  - `gz_up = gU⊙U(1−U)`, `gs = W_upᵀ gz_up`, `ga = gs ⊙ silu'(a)`
  - `gx̂ += W_downᵀ(ga/4) + W_injᵀ gc`
  - Then back through `hc_norm`, and add the result to gX.
- **PLE signed sqrt.** `dŝ/ds = 1/(2√|s|)` when |s| > 1e-6, and 0 otherwise. The torch clamp gives zero gradient below the clamp, and `sign` has zero gradient.
- **Delta rule** (one head, pre-step S, `u = v − αSᵀk̃`, `γ = k̃·q̃`), given `go`:
  - `gv = βγ go`
  - `gβ = γ⟨go,u⟩`
  - `gα = ⟨go, Sᵀq̃⟩ − βγ⟨go, Sᵀk̃⟩`
  - `gq̃ = αS go + β⟨go,u⟩ k̃`
  - `gk̃ = β⟨go,u⟩ q̃ − αβγ S go`
  - Then `gg = gα·α`, `g(A_log) = gg·g`, `g(a+dt_bias) = −gg·exp(A_log)·σ(a+dt_bias)`, `gb = gβ·β(1−β)`.
  - The two V heads sharing a QK head sum their q/k grads.
  - L2 norm, with `n = (Σx²+ε)^-½`: `gx = n·gy − n³ x⟨x,gy⟩`. Include the 1/√128 on q.
  - Conv: only tap 3 touches the current `x_t`, so `gx_t = g_pre ⊙ W[:,0,3]`, `gW[:,0,j] = g_pre ⊙ x_{t−3+j}`, with `g_pre = gc ⊙ silu'`.
- **QSA.** Standard softmax attention over Sel. The output gate contributes `σ'`. RoPE backward is the transposed rotation, i.e. the same formula with sin negated. The current token's own K/V receive gradient only if t ∈ Sel.
- **Non-differentiable parts.**
  - Router top-8: the selection is fixed. Gradient flows to the selected logits as `gl_k = w_k(gw_k − Σ_j w_j gw_j)` with `gw_k = ⟨g_out, y_k⟩`. Unselected logits get 0.
  - Indexer top-k and the relu scoring: these only produce indices, so `index_qk_proj`, `q_layernorm` and `k_layernorm` receive **no** gradient from the LM output.
  - The n-gram hashing is integer-only.

## 13. MTP head and vision tower

Both can be skipped for text-only decode.

- **MTP.** The checkpoint has `mtp.*`: `fc_embedding`, `fc_hidden` [2048,2048], `pre_fc_norm_embedding` [2048], `pre_fc_norm_hidden` [8192], a hyper-connection mixer, and one QSA+MoE layer `mtp.layers.0.*` (J: `mtp_num_hidden_layers: 1`).
  - Transformers never instantiates it. `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` (M:1001; MOD), and the CausalLM version also ignores `^model.visual.*` (M:2488).
  - It is a speculative-decoding draft head and is not needed.
- **Vision.** `model.visual.*` has 333 tensors: 27 blocks, width 1152, output 2048.
  - It runs only when `pixel_values` or videos are passed. Its outputs are `masked_scatter`ed into `inputs_embeds` at `<|image_pad|>` 248056 and `<|video_pad|>` 248057 positions (M:2354-2381).
  - `deepstack_visual_indexes: []`, so nothing is injected into decoder layers.
  - Text-only decode never touches it.

## 14. Tokenizer

### Plain text

`tokenizer-compat/tokenizer.json` matches the reference on the pieces that matter:

- **Pre-tokenizer regex:** identical to T's `pat_str` (T:32-40 vs TJ `pre_tokenizer.Split`).
- **Encoding:** ByteLevel, no normalizer, BPE with `ignore_merges: true`. That mirrors tiktoken's whole-piece lookup before merging.
- **Vocab:** 248044 base tokens.
- **Spot check:** `Ġhigh` = 1496, `Reason`+`ing` = 24342/286, `Ġoff` = 974, matching the README's tiktoken output.

So the `tokenizers` crate should give the **same ids for plain text**. I could not run it to confirm: neither `tokenizers` nor `tiktoken` is installed here. A residual risk is Unicode-table differences between onig and fancy-regex on rare code points.

### Control tokens

These differ:

- **Added-token matching.** TJ registers 33 added tokens, ids 248044–248076. 27 are `special:true`; the 6 fim/repo/file_sep tokens (248060–248065) are `special:false`.
  - The crate matches added tokens **anywhere in the input text**.
  - The reference tokenizes message content with `allow_special=False` (E:361-367, T:170-174). So `<think>` typed by the user becomes `' <','think','>'` = 361, 26003, 29 in the reference, but 248068 with the crate.
  - The README's `sanitize_control_tokens` path gives yet another split: 220, 13314, 741, 29.
  - Fix: build the scaffolding ids yourself, and encode only content with the crate's `encode_special_tokens = true`. I have not verified whether that flag also stops matching the 6 non-special added tokens; I believe it does not.
- **Segment boundaries.** The reference tokenizes each segment separately (E:324-329), so a regex piece never spans a boundary. Rendering one string then tokenizing differs when content starts with a newline. For example, `"user\n"+"\nHi"` gives `\n`,`\n` in the reference but `\n\n` from the crate.
- **Reserved ids.** 248077–248319 exist only in tiktoken (`<|reserved_token_N|>`, T:30, 63-67), not in TJ.

### Single-turn prompt with `reasoning_effort="off"` (E:118-150, 255-318; TT:120-125, 221-226)

The reference inserts a system turn even for "off".

Text: `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think></think>`

There is no BOS (`add_bos_token False`) and no newline after `</think>`. The ids are:

```
248045, 8678, 198,                                  <|im_start|> system \n
24342, 286, 4879, 369, 716, 310, 974, 13,           Reasoning effort is set to off.
248046, 198,                                        <|im_end|> \n
248045, 846, 198,                                   <|im_start|> user \n
<content ids>,
248046, 198,                                        <|im_end|> \n
248045, 74455, 198,                                 <|im_start|> assistant \n
248068, 248069                                      <think> </think>
```

Example: content "What is the capital of France?" → 3710, 369, 279, 6511, 314, 9338, 30 (each piece is a whole vocab entry).

For other efforts, the system text uses `high`/`low`/`xhigh` and the prompt ends at 248068.

### Ending generation

G gives `eos_token_id = [248046 <|im_end|>, 248044 <|endoftext|>]`. The tokenizer eos is `<|im_end|>` and pad is 248044. Defaults are `temperature 1.0`, `top_k 20`, `top_p 0.95`, sampling on.

## 15. Ambiguities and caveats

1. **Indexer edge cases.** The current token can be excluded when n % 4 == 0 and n > 2051 (§7). The incomplete-group key is computed with zero-padded slots but never selected. `topk` tie order is unspecified.
2. **EOS used by PLE.** The n-gram reset uses `text_config.eos_token_id = 248044`, while chat turns end with 248046. This is as coded and looks intentional.
3. **Expert-sum precision.** It depends on the selected experts implementation (§8).
4. **`Qwen4MoeModel.compute_3d_position_ids`.** The `attention_mask` branch (M:2304-2307) builds positions over the whole mask without slicing to the new tokens. `generate` normally supplies `position_ids`, so I did not trace this further. For text-only, use position = t.
5. **Not fully verified.** `qwen4_exp` (the modular parent) was not fetched. The generated M is the full implementation that transformers runs. The n-gram buffer values and a few norm-weight statistics were checked against the checkpoint; nothing was executed numerically end-to-end.
6. **Config doc mismatch.** `split_ngram_parts` defaults to 512 in C, but J says 128, which matches H.
