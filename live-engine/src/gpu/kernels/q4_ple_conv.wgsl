// The n-gram embedding's dilated depthwise convolution and residual add,
// per channel: pre = W0 Ĝ_{t-9} + W1 Ĝ_{t-6} + W2 Ĝ_{t-3} + W3 Ĝ_t with the
// history ring hist[slot] (9 slots of n; slots s9, s6, s3 for t - 9, t - 6,
// t - 3; zeros before the sequence), then Xout = Xin + G + silu(pre), pre saved, and
// Ĝ_t stored in slot s9 (= t mod 9, read first). P: n, s9, s6, s3.
// Threads: n.

@group(0) @binding(0) var<storage, read> gh: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> hist: array<f32>;
@group(0) @binding(4) var<storage, read> Xin: array<f32>;
@group(0) @binding(5) var<storage, read_write> Xout: array<f32>;
@group(0) @binding(6) var<storage, read_write> pre: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p(0u);
    let ch = g.x;
    if (ch >= n) {
        return;
    }
    let w = 4u * ch;
    let cur = gh[ch];
    let v = W[w] * hist[p(1u) * n + ch] + W[w + 1u] * hist[p(2u) * n + ch]
        + W[w + 2u] * hist[p(3u) * n + ch] + W[w + 3u] * cur;
    pre[ch] = v;
    Xout[ch] = Xin[ch] + G[ch] + silu(v);
    hist[p(1u) * n + ch] = cur;
}
