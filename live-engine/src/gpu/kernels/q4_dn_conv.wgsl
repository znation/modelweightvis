// DeltaNet's causal convolution (kernel 4) on in_proj_qkv's output x = proj[0, C):
// pre = sum_j W[4 ch + j] x_{t-3+j}[ch], with the three previous inputs in
// state[j C + ch] (oldest first); c[ch] = silu(pre) and c[C + ch] = pre (for
// the backward). Then the state shifts in x_t. P: C. Threads: C.

@group(0) @binding(0) var<storage, read> proj: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let C = p(0u);
    let ch = g.x;
    if (ch >= C) {
        return;
    }
    let x0 = state[ch];
    let x1 = state[C + ch];
    let x2 = state[2u * C + ch];
    let x3 = proj[ch];
    let w = 4u * ch;
    let pre = W[w] * x0 + W[w + 1u] * x1 + W[w + 2u] * x2 + W[w + 3u] * x3;
    c[ch] = silu(pre);
    c[C + ch] = pre;
    state[ch] = x1;
    state[C + ch] = x2;
    state[2u * C + ch] = x3;
}
