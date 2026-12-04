// Fused kernels for one live decode step: a single-token forward that keeps
// what the backward needs, a hand-derived backward, and importance binning.
//
// Conventions: matrices are row-major bf16 stored as ushort (`[out, in]`, as
// on disk); everything else is f32. Scalar arguments arrive as one `uint`
// array (floats bit-cast) in the buffer slot after the last array.

#include <metal_stdlib>
using namespace metal;

inline float bf(ushort w) { return as_type<float>(uint(w) << 16); }
inline float4 bf4(ushort4 w) { return as_type<float4>(uint4(w) << 16); }
inline float pf(uint bits) { return as_type<float>(bits); }

inline float tg_sum(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = simd_sum(lane < nsg ? sh[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline float tg_max(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {
    v = simd_max(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = simd_max(lane < nsg ? sh[lane] : -FLT_MAX);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// One threadgroup per row (or head).
#define ROW_ARGS                                                                 \
    uint row [[threadgroup_position_in_grid]],                                   \
    uint tid [[thread_index_in_threadgroup]],                                    \
    uint tgs [[threads_per_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                  \
    uint nsg [[simdgroups_per_threadgroup]]

// ---------------------------------------------------------------- forward

// out = E[tok]
kernel void embed_row(device const ushort* E [[buffer(0)]], device float* out [[buffer(1)]],
                      constant uint* P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint n = P[0];
    if (i < n) out[i] = bf(E[ulong(P[1]) * n + i]);
}

// Each row of length n: y = x / sqrt(mean(x^2) + eps) * w (w shared by rows).
kernel void rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device float* y [[buffer(2)]], constant uint* P [[buffer(3)]], ROW_ARGS) {
    threadgroup float sh[32];
    uint n = P[0];
    device const float* xr = x + row * n;
    device float* yr = y + row * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += tgs) ss += xr[i] * xr[i];
    float r = rsqrt(tg_sum(ss, sh, lane, sg, nsg) / n + pf(P[1]));
    for (uint i = tid; i < n; i += tgs) yr[i] = xr[i] * r * w[i];
}

// W[r] . x for one simdgroup, four loads in flight per lane.
inline float row_dot(device const ushort4* wr, device const float4* x4, uint n4, uint lane) {
    float4 a4 = 0.0f;
    uint j = lane;
    for (; j + 96 < n4; j += 128) {
        ushort4 w0 = wr[j], w1 = wr[j + 32], w2 = wr[j + 64], w3 = wr[j + 96];
        a4 += bf4(w0) * x4[j] + bf4(w1) * x4[j + 32] + bf4(w2) * x4[j + 64] + bf4(w3) * x4[j + 96];
    }
    for (; j < n4; j += 32) a4 += bf4(wr[j]) * x4[j];
    return simd_sum(a4.x + a4.y + a4.z + a4.w);
}

// Up to three matrices that read the same x, stacked by rows: rows [0, P[2])
// of W0, [P[2], P[3]) of W1, the rest of W2, each with its own bias and
// output: y_s[r] = W_s[r] . x (+ b_s[r] if P[4] & 1) (+ res[r] if P[4] & 2).
// One simdgroup per row.
kernel void gemv(device const ushort* W0 [[buffer(0)]], device const ushort* W1 [[buffer(1)]],
                 device const ushort* W2 [[buffer(2)]], device const float* x [[buffer(3)]],
                 device const float* b0 [[buffer(4)]], device const float* b1 [[buffer(5)]],
                 device const float* b2 [[buffer(6)]], device const float* res [[buffer(7)]],
                 device float* y0 [[buffer(8)]], device float* y1 [[buffer(9)]],
                 device float* y2 [[buffer(10)]], constant uint* P [[buffer(11)]],
                 uint tg [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint nsg [[simdgroups_per_threadgroup]]) {
    uint rows = P[0], n4 = P[1] / 4, r1 = P[2], r2 = P[3], flags = P[4];
    uint r = tg * nsg + sg;
    if (r >= rows) return;
    device const ushort* W = W0;
    device const float* b = b0;
    device float* y = y0;
    if (r >= r2) {
        W = W2; b = b2; y = y2; r -= r2;
    } else if (r >= r1) {
        W = W1; b = b1; y = y1; r -= r1;
    }
    float acc = row_dot((device const ushort4*)W + ulong(r) * n4, (device const float4*)x, n4, lane);
    if (lane == 0) {
        if (flags & 1) acc += b[r];
        if (flags & 2) acc += res[r];
        y[r] = acc;
    }
}

// The MLP's first half: gate = Wg x, up = Wu x, act = silu(gate) * up, one
// simdgroup per row of both matrices.
kernel void gemv_glu(device const ushort* Wg [[buffer(0)]], device const ushort* Wu [[buffer(1)]],
                     device const float* x [[buffer(2)]], device float* gate [[buffer(3)]],
                     device float* up [[buffer(4)]], device float* act [[buffer(5)]],
                     constant uint* P [[buffer(6)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]]) {
    uint rows = P[0], n4 = P[1] / 4;
    uint r = tg * nsg + sg;
    if (r >= rows) return;
    device const float4* x4 = (device const float4*)x;
    float g = row_dot((device const ushort4*)Wg + ulong(r) * n4, x4, n4, lane);
    float u = row_dot((device const ushort4*)Wu + ulong(r) * n4, x4, n4, lane);
    if (lane == 0) {
        gate[r] = g;
        up[r] = u;
        act[r] = g / (1.0f + exp(-g)) * u;
    }
}

// Per head (one threadgroup each; heads [0, P[0]) are queries, the next P[1]
// keys): optionally RMS-norm the head (P[5], weights qw / kw), then apply
// rotate-half RoPE at position P[3] from the table row (cos, then sin).
// Queries go to q_out, keys to k_out.
kernel void qk_rope(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                    device const float* qw [[buffer(2)]], device const float* kw [[buffer(3)]],
                    device const float* table [[buffer(4)]], device float* q_out [[buffer(5)]],
                    device float* k_out [[buffer(6)]], constant uint* P [[buffer(7)]], ROW_ARGS) {
    threadgroup float sh[32];
    uint nh = P[0], d = P[2], h2 = d / 2;
    bool isq = row < nh;
    uint o = (isq ? row : row - nh) * d;
    device const float* x = (isq ? q : k) + o;
    device const float* w = isq ? qw : kw;
    device float* y = (isq ? q_out : k_out) + o;
    device const float* cs = table + ulong(P[3]) * d;
    float r = 1.0f;
    if (P[5]) {
        float ss = 0.0f;
        for (uint i = tid; i < d; i += tgs) ss += x[i] * x[i];
        r = rsqrt(tg_sum(ss, sh, lane, sg, nsg) / d + pf(P[4]));
    }
    for (uint i = tid; i < h2; i += tgs) {
        float a = x[i] * r, b = x[i + h2] * r;
        if (P[5]) {
            a *= w[i];
            b *= w[i + h2];
        }
        float c = cs[i], s = cs[h2 + i];
        y[i] = a * c - b * s;
        y[i + h2] = a * s + b * c;
    }
}

// Backward of qk_rope per head: undo the rotation of the incoming gradient
// (gq / gk, with respect to the rotated vectors), then, with the norm, apply
// the RMS-norm backward against the pre-norm q / k. Writes gradients with
// respect to the projections' outputs.
kernel void qk_rope_bwd(device const float* gq [[buffer(0)]], device const float* gk [[buffer(1)]],
                        device const float* q [[buffer(2)]], device const float* k [[buffer(3)]],
                        device const float* qw [[buffer(4)]], device const float* kw [[buffer(5)]],
                        device const float* table [[buffer(6)]], device float* q_out [[buffer(7)]],
                        device float* k_out [[buffer(8)]], constant uint* P [[buffer(9)]], ROW_ARGS) {
    threadgroup float sh[32];
    uint nh = P[0], d = P[2], h2 = d / 2;
    bool isq = row < nh, norm = P[5] != 0;
    uint o = (isq ? row : row - nh) * d;
    device const float* g = (isq ? gq : gk) + o;
    device const float* x = (isq ? q : k) + o;
    device const float* w = isq ? qw : kw;
    device float* y = (isq ? q_out : k_out) + o;
    device const float* cs = table + ulong(P[3]) * d;
    float r = 1.0f, c3 = 0.0f;
    if (norm) {
        float ss = 0.0f, dt = 0.0f;
        for (uint i = tid; i < h2; i += tgs) {
            float c = cs[i], s = cs[h2 + i];
            float ga = g[i] * c + g[i + h2] * s, gb = g[i + h2] * c - g[i] * s;
            ss += x[i] * x[i] + x[i + h2] * x[i + h2];
            dt += w[i] * ga * x[i] + w[i + h2] * gb * x[i + h2];
        }
        ss = tg_sum(ss, sh, lane, sg, nsg);
        dt = tg_sum(dt, sh, lane, sg, nsg);
        r = rsqrt(ss / d + pf(P[4]));
        c3 = r * r * r / d * dt;
    }
    for (uint i = tid; i < h2; i += tgs) {
        float c = cs[i], s = cs[h2 + i];
        float ga = g[i] * c + g[i + h2] * s, gb = g[i + h2] * c - g[i] * s;
        if (norm) {
            ga = r * w[i] * ga - c3 * x[i];
            gb = r * w[i + h2] * gb - c3 * x[i + h2];
        }
        y[i] = ga;
        y[i + h2] = gb;
    }
}

// s[h, t] = scale * q_h . K[t, h / rep] for t < T. Grid (T, heads).
kernel void attn_scores(device const float* q [[buffer(0)]], device const float* K [[buffer(1)]],
                        device float* s [[buffer(2)]], constant uint* P [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint T = P[0], d = P[1], rep = P[2], kvd = P[3], stride = P[4];
    uint t = gid.x, h = gid.y;
    if (t >= T) return;
    device const float4* qh = (device const float4*)(q + h * d);
    device const float4* kt = (device const float4*)(K + ulong(t) * kvd + (h / rep) * d);
    float acc = 0.0f;
    for (uint i = 0; i < d / 4; i++) acc += dot(qh[i], kt[i]);
    s[h * stride + t] = acc * pf(P[5]);
}

// In-place softmax over each head's first T scores.
kernel void attn_softmax(device float* s [[buffer(0)]], constant uint* P [[buffer(1)]], ROW_ARGS) {
    threadgroup float sh[32];
    uint T = P[0];
    device float* r = s + row * P[1];
    float m = -FLT_MAX;
    for (uint t = tid; t < T; t += tgs) m = max(m, r[t]);
    m = tg_max(m, sh, lane, sg, nsg);
    float sum = 0.0f;
    for (uint t = tid; t < T; t += tgs) {
        float e = exp(r[t] - m);
        r[t] = e;
        sum += e;
    }
    sum = tg_sum(sum, sh, lane, sg, nsg);
    for (uint t = tid; t < T; t += tgs) r[t] = r[t] / sum;
}

// Attention's weighted sum over positions, split into chunks of P[6]
// positions so long contexts spread over many threadgroups:
// out[c, h, i] = scale * sum_{t in chunk c} A[h, t] M[t, h / rep, i]
// (A: probabilities or score gradients, rows P[4] apart; M: cached values or
// keys). With one chunk this is the result; otherwise attn_mix_reduce sums
// the chunks. Threadgroups (chunks, heads) of d threads.
kernel void attn_mix(device const float* A [[buffer(0)]], device const float* M [[buffer(1)]],
                     device float* out [[buffer(2)]], constant uint* P [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint i [[thread_index_in_threadgroup]]) {
    uint T = P[0], d = P[1], rep = P[2], kvd = P[3], C = P[6], nh = P[7];
    uint c = tg.x, h = tg.y;
    if (i >= d) return;
    device const float* ar = A + h * P[4];
    device const float* mc = M + (h / rep) * d + i;
    float acc = 0.0f;
    for (uint t = c * C; t < min(T, (c + 1) * C); t++) acc += ar[t] * mc[ulong(t) * kvd];
    out[(c * nh + h) * d + i] = acc * pf(P[5]);
}

// out[j] = sum over P[1] chunks of part[c, j], for j < P[0].
kernel void attn_mix_reduce(device const float* part [[buffer(0)]], device float* out [[buffer(1)]],
                            constant uint* P [[buffer(2)]], uint j [[thread_position_in_grid]]) {
    uint n = P[0];
    if (j >= n) return;
    float acc = 0.0f;
    for (uint c = 0; c < P[1]; c++) acc += part[c * n + j];
    out[j] = acc;
}

// --------------------------------------------------------------- backward

// g = U[P[1]] - U[P[2]]: the gradient of xu . (U[a] - U[b]) with respect to xu.
kernel void unembed_diff(device const ushort* U [[buffer(0)]], device float* g [[buffer(1)]],
                         constant uint* P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint n = P[0];
    if (i < n) g[i] = bf(U[ulong(P[1]) * n + i]) - bf(U[ulong(P[2]) * n + i]);
}

// Backward of rms_norm per row (w shared by rows):
// gx = r w gy - x r^3 / n * sum(w gy x)  (+ gacc if P[2]). gx may alias gacc.
kernel void rms_norm_bwd(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         device const float* gy [[buffer(2)]], device const float* gacc [[buffer(3)]],
                         device float* gx [[buffer(4)]], constant uint* P [[buffer(5)]], ROW_ARGS) {
    threadgroup float sh[32];
    uint n = P[0], o = row * n;
    float ss = 0.0f, dt = 0.0f;
    for (uint i = tid; i < n; i += tgs) {
        float xi = x[o + i];
        ss += xi * xi;
        dt += w[i] * gy[o + i] * xi;
    }
    ss = tg_sum(ss, sh, lane, sg, nsg);
    dt = tg_sum(dt, sh, lane, sg, nsg);
    float r = rsqrt(ss / n + pf(P[1]));
    float c = r * r * r / n * dt;
    for (uint i = tid; i < n; i += tgs) {
        float v = r * w[i] * gy[o + i] - c * x[o + i];
        gx[o + i] = P[2] ? gacc[o + i] + v : v;
    }
}

// The one pass over a group of linear layers' weights in the backward (up to
// three that read the same input, stacked by rows: chunks [0, P[3]) from W0,
// [P[3], P[4]) from W1, the rest from W2; delta covers all their rows). A
// threadgroup is eight simdgroups on a tile of 8R rows x 128 columns:
// simdgroup s sums chunk k = 8 * tile + s (R rows, all in one bin row), each
// lane four columns,
//   acc[j] = sum_{i in chunk k} delta_i W[i, j].
// Writes the input-gradient partial gpart[tile, j] = sum of the tile's eight
// acc[j], and the bin partial bq[k, j / 4] = sum over the lane's four columns
// of x_j acc[j]. Threadgroups (ceil(in / 128), ceil(chunks / 8)) of 256.
kernel void lin_bwd_partial(device const ushort* W0 [[buffer(0)]], device const ushort* W1 [[buffer(1)]],
                            device const ushort* W2 [[buffer(2)]], device const float* delta [[buffer(3)]],
                            device const float* x [[buffer(4)]], device float* gpart [[buffer(5)]],
                            device float* bq [[buffer(6)]], constant uint* P [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float4 sh[8][32];
    uint n4 = P[0] / 4, R = P[1], nk = P[2], e1 = P[3], e2 = P[4];
    uint j = tg.x * 32 + lane, k = tg.y * nsg + sg;
    float4 acc = 0.0f;
    if (j < n4 && k < nk) {
        device const ushort* W = k < e1 ? W0 : (k < e2 ? W1 : W2);
        uint k0 = k < e1 ? 0 : (k < e2 ? e1 : e2);
        device const ushort4* w = (device const ushort4*)W + ulong(k - k0) * R * n4 + j;
        device const float* dl = delta + k * R;
        #pragma unroll(4)
        for (uint i = 0; i < R; i++) acc += dl[i] * bf4(w[ulong(i) * n4]);
        bq[ulong(k) * n4 + j] = dot(acc, ((device const float4*)x)[j]);
    }
    sh[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && j < n4) {
        float4 s = 0.0f;
        for (uint t = 0; t < nsg; t++) s += sh[t][lane];
        ((device float4*)gpart)[ulong(tg.y) * n4 + j] = s;
    }
}

// Finish a group's backward. P: in, tiles, glu, segments, then per segment
// (first chunk, chunks per bin row, rb, cb).
// Threads [0, in / 4) sum the tiles' gpart into the input gradient W^T delta,
// four columns each, and write it to g; with glu, it is the gradient of
// act = silu(gate) * up, and they write the gradients with respect to gate
// (g[0, in)) and up (g[in, 2 in)) instead.
// Threads [in / 4, in / 4 + total bins) write each segment's bins in turn:
// bins[r, c] = the sum of bq over bin row r's chunks and bin column c's
// quads = sum_{i in r, j in c} delta_i W_ij x_j.
kernel void lin_bwd_reduce(device const float* gpart [[buffer(0)]], device const float* bq [[buffer(1)]],
                           device float* g [[buffer(2)]], device float* bins [[buffer(3)]],
                           device const float* gate [[buffer(4)]], device const float* up [[buffer(5)]],
                           constant uint* P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    uint n4 = P[0] / 4, nb = P[1];
    if (gid < n4) {
        device const float4* gp = (device const float4*)gpart + gid;
        float4 s = 0.0f;
        for (uint b = 0; b < nb; b++) s += gp[ulong(b) * n4];
        device float4* g4 = (device float4*)g;
        if (P[2]) {
            float4 x = ((device const float4*)gate)[gid], u = ((device const float4*)up)[gid];
            float4 sg = 1.0f / (1.0f + exp(-x));
            g4[gid] = s * u * sg * (1.0f + x * (1.0f - sg));
            g4[n4 + gid] = s * x * sg;
        } else {
            g4[gid] = s;
        }
        return;
    }
    uint b = gid - n4;
    for (uint t = 0; t < P[3]; t++) {
        constant uint* q = P + 4 + 4 * t;
        uint kpr = q[1], cb = q[3], count = q[2] * cb;
        if (b < count) {
            uint r = b / cb, wq = n4 / cb, q0 = (b % cb) * wq;
            float s = 0.0f;
            for (uint k = q[0] + r * kpr; k < q[0] + (r + 1) * kpr; k++) {
                device const float* row = bq + ulong(k) * n4 + q0;
                for (uint c = 0; c < wq; c++) s += row[c];
            }
            bins[gid - n4] = s;
            return;
        }
        b -= count;
    }
}

// gs[h, t] = p[h, t] (g_o . V_t - sum_t' p[h, t'] g_o . V_t'), the gradient
// with respect to the (scaled) scores. The sum is g_o . o_h, with o_h the
// head's attention output, so each (t, h) is independent. Grid (T, heads).
kernel void attn_bwd_scores(device const float* go [[buffer(0)]], device const float* V [[buffer(1)]],
                            device const float* p [[buffer(2)]], device const float* o [[buffer(3)]],
                            device float* gs [[buffer(4)]], constant uint* P [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint T = P[0], d = P[1], rep = P[2], kvd = P[3], stride = P[4];
    uint t = gid.x, h = gid.y;
    if (t >= T) return;
    device const float4* g4 = (device const float4*)(go + h * d);
    device const float4* o4 = (device const float4*)(o + h * d);
    device const float4* v4 = (device const float4*)(V + ulong(t) * kvd + (h / rep) * d);
    float acc = 0.0f;
    for (uint i = 0; i < d / 4; i++) acc += dot(g4[i], v4[i] - o4[i]);
    gs[h * stride + t] = p[h * stride + t] * acc;
}

// Gradients of the current token's key and value (earlier cache entries are
// constants): g_k[g, i] = scale * sum_{h in g} gs[h, T-1] q[h, i] and
// g_v[g, i] = sum_{h in g} p[h, T-1] g_o[h, i]. Grid (d, kv heads).
kernel void attn_bwd_kv(device const float* gs [[buffer(0)]], device const float* p [[buffer(1)]],
                        device const float* q [[buffer(2)]], device const float* go [[buffer(3)]],
                        device float* gk [[buffer(4)]], device float* gv [[buffer(5)]],
                        constant uint* P [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    uint last = P[0] - 1, d = P[1], rep = P[2], stride = P[3];
    uint i = gid.x, g = gid.y;
    if (i >= d) return;
    float ak = 0.0f, av = 0.0f;
    for (uint h = g * rep; h < (g + 1) * rep; h++) {
        ak += gs[h * stride + last] * q[h * d + i];
        av += p[h * stride + last] * go[h * d + i];
    }
    gk[g * d + i] = ak * pf(P[4]);
    gv[g * d + i] = av;
}

// out[k, c] = sum_{j in column bin c} W[P[2 + k], j] v[j]. Grid (cb, rows).
kernel void pool_rows(device const ushort* W [[buffer(0)]], device const float* v [[buffer(1)]],
                      device float* out [[buffer(2)]], constant uint* P [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint n = P[0], cb = P[1];
    uint c = gid.x, k = gid.y;
    if (c >= cb) return;
    uint w = n / cb;
    device const ushort* wr = W + ulong(P[2 + k]) * n + c * w;
    float s = 0.0f;
    for (uint j = 0; j < w; j++) s += bf(wr[j]) * v[c * w + j];
    out[k * cb + c] = s;
}
