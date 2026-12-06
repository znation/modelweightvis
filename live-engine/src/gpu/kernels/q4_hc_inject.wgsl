// Add a block's output into every stream: Xout[i D + d] = Xin[i D + d] +
// sl[lo + i] y[d]. P: D, hc, lo. Threads: hc D.

@group(0) @binding(0) var<storage, read> sl: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> Xin: array<f32>;
@group(0) @binding(3) var<storage, read_write> Xout: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let D = p(0u);
    let n = g.x;
    if (n >= D * p(1u)) {
        return;
    }
    Xout[n] = Xin[n] + sl[p(2u) + n / D] * y[n % D];
}
