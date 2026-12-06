// Backward of q4_ple_conv from gX (the gradient after the add): the residual
// path gives gG = gX, and the current tap gives gĜ = gX silu'(pre) W[4 ch + 3].
// P: n. Threads: n.

@group(0) @binding(0) var<storage, read> gX: array<f32>;
@group(0) @binding(1) var<storage, read> pre: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> gG: array<f32>;
@group(0) @binding(4) var<storage, read_write> gGh: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let ch = g.x;
    if (ch >= p(0u)) {
        return;
    }
    gG[ch] = gX[ch];
    gGh[ch] = gX[ch] * silu_d(pre[ch]) * W[4u * ch + 3u];
}
