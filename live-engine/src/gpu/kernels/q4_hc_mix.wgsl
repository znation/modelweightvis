// A hyper-connection's block input: u = sigmoid(z) (saved for the backward)
// and m[d] = mean_i u[i D + d] x̂[i D + d]. P: D, hc. Threads: D.

@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read> xh: array<f32>;
@group(0) @binding(2) var<storage, read_write> u: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let D = p(0u);
    let hc = p(1u);
    let d = g.x;
    if (d >= D) {
        return;
    }
    var acc = 0.0;
    for (var i = 0u; i < hc; i++) {
        let at = i * D + d;
        let s = sigmoid(z[at]);
        u[at] = s;
        acc += s * xh[at];
    }
    m[d] = acc / f32(hc);
}
