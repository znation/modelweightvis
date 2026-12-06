// Backward of q4_dn_conv into in_proj_qkv's rows of the stacked delta: only
// tap 3 reads the current input, so dst[ch] = gc[ch] silu'(pre) W[4 ch + 3],
// with pre = c[C + ch]. P: C. Threads: C.

@group(0) @binding(0) var<storage, read> gc: array<f32>;
@group(0) @binding(1) var<storage, read> c: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let C = p(0u);
    let ch = g.x;
    if (ch >= C) {
        return;
    }
    dst[ch] = gc[ch] * silu_d(c[C + ch]) * W[4u * ch + 3u];
}
