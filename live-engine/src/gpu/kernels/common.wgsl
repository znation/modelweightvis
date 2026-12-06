// Prepended to every kernel. Conventions: matrices are row-major bf16, packed
// two to a u32 (element 2k in the low half), as on disk; everything else is
// f32. Scalar arguments arrive in `P` (floats bit-cast), one 256-byte slot per
// dispatch in a shared uniform buffer.

struct Params {
    v: array<vec4<u32>, 8>,
}

@group(1) @binding(0) var<uniform> P: Params;

fn p(i: u32) -> u32 {
    return P.v[i / 4u][i % 4u];
}

fn pf(i: u32) -> f32 {
    return bitcast<f32>(p(i));
}

fn bf_lo(w: u32) -> f32 {
    return bitcast<f32>(w << 16u);
}

fn bf_hi(w: u32) -> f32 {
    return bitcast<f32>(w & 0xffff0000u);
}

// Four consecutive bf16 values.
fn bf4(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
}

// Element `i` of a packed bf16 array, given the word that holds it.
fn bf_at(w: u32, i: u32) -> f32 {
    return select(bf_lo(w), bf_hi(w), (i & 1u) == 1u);
}

// An FP8 e4m3 byte (the low 8 bits of b) as f32: sign, 4-bit exponent with
// bias 7, 3-bit mantissa; exponent 0 is subnormal (m / 8 · 2^-6).
fn e4m3(b: u32) -> f32 {
    let m = b & 7u;
    let ex = (b >> 3u) & 15u;
    let sign = (b & 0x80u) << 24u;
    let normal = bitcast<f32>(sign | ((ex + 120u) << 23u) | (m << 20u));
    let sub = bitcast<f32>(sign | bitcast<u32>(f32(m) * 0.001953125));
    return select(normal, sub, ex == 0u);
}

// Four e4m3 bytes packed in a word, lowest byte first.
fn e4m3x4(w: u32) -> vec4<f32> {
    return vec4<f32>(e4m3(w), e4m3(w >> 8u), e4m3(w >> 16u), e4m3(w >> 24u));
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn silu(x: f32) -> f32 {
    return x * sigmoid(x);
}

// d silu(x) / dx.
fn silu_d(x: f32) -> f32 {
    let s = sigmoid(x);
    return s * (1.0 + x * (1.0 - s));
}
