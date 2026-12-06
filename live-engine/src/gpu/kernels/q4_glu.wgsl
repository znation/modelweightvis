// h[ho + k I + i] = silu(gu[go + 2 k I + i]) * gu[go + 2 k I + I + i]: the
// gated activation of each of count [gate; up] blocks. P: I, count, go, ho.
// Threads: I count.

@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> h: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let I = p(0u);
    let n = g.x;
    if (n >= I * p(1u)) {
        return;
    }
    let k = n / I;
    let i = n % I;
    let at = p(2u) + 2u * k * I + i;
    h[p(3u) + n] = silu(gu[at]) * gu[at + I];
}
