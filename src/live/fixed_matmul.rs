//! `x @ Wᵀ` for a weight that never needs a gradient.
//!
//! candle's built-in `Matmul` backward always computes both operand gradients,
//! so a plain `x.matmul(&w.t())` writes a weight-sized outer product (and a
//! weight-sized zero buffer to accumulate it into) on every backward pass, even
//! when `w` is a constant. For the live view that is the whole model, every
//! token. This op runs the same backend GEMM forward and returns only the
//! input gradient `grad @ W`.

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp2, Layout, MetalStorage, Result, Shape, Tensor};

struct FixedMatmul;

/// `(m, n, k)` for `x: [m, k]` times `w: [n, k]` transposed, plus `wᵀ`'s layout.
fn dims(l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize, Layout)> {
    let (m, k) = l1.shape().dims2()?;
    let (n, k2) = l2.shape().dims2()?;
    if k != k2 {
        candle_core::bail!("fixed matmul: x is [{m}, {k}] but w is [{n}, {k2}]");
    }
    Ok((m, n, k, l2.transpose(0, 1)?))
}

impl CustomOp2 for FixedMatmul {
    fn name(&self) -> &'static str {
        "fixed-matmul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (m, n, k, wt) = dims(l1, l2)?;
        Ok((s1.matmul(s2, (1, m, n, k), l1, &wt)?, Shape::from((m, n))))
    }

    fn metal_fwd(
        &self,
        s1: &MetalStorage,
        l1: &Layout,
        s2: &MetalStorage,
        l2: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (m, n, k, wt) = dims(l1, l2)?;
        Ok((s1.matmul(s2, (1, m, n, k), l1, &wt)?, Shape::from((m, n))))
    }

    fn bwd(
        &self,
        _x: &Tensor,
        w: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        Ok((Some(grad.matmul(w)?), None))
    }
}

/// `x: [m, k]`, `w: [n, k]` → `[m, n]`; differentiable in `x` only.
pub fn fixed_matmul(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    #[cfg(test)]
    if PLAIN_MATMUL.with(std::cell::Cell::get) {
        return x.matmul(&w.t()?);
    }
    x.contiguous()?.apply_op2(w, FixedMatmul)
}

#[cfg(test)]
thread_local! {
    /// Tests set this to run a reference forward through candle's own matmul,
    /// which also yields weight gradients.
    pub static PLAIN_MATMUL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Var};

    use super::*;

    #[test]
    fn matches_matmul_and_its_input_gradient() {
        let dev = Device::Cpu;
        let x =
            Var::from_tensor(&Tensor::new(&[[1f32, 2.0, 3.0], [-1.0, 0.5, 2.0]], &dev).unwrap())
                .unwrap();
        let w = Tensor::new(
            &[
                [0.5f32, -1.0, 2.0],
                [1.0, 1.0, 1.0],
                [0.0, 3.0, -2.0],
                [2.0, 0.0, 1.0],
            ],
            &dev,
        )
        .unwrap();
        let y = fixed_matmul(x.as_tensor(), &w).unwrap();
        let want = x.as_tensor().matmul(&w.t().unwrap()).unwrap();
        assert_eq!(y.to_vec2::<f32>().unwrap(), want.to_vec2::<f32>().unwrap());
        let gw = Tensor::new(&[[1f32, -2.0, 0.5, 3.0], [0.0, 1.0, 1.0, -1.0]], &dev).unwrap();
        let g = (y * &gw).unwrap().sum_all().unwrap().backward().unwrap();
        let g_ref = (want * &gw).unwrap().sum_all().unwrap().backward().unwrap();
        let (a, b) = (
            g.get(x.as_tensor()).unwrap(),
            g_ref.get(x.as_tensor()).unwrap(),
        );
        assert_eq!(a.to_vec2::<f32>().unwrap(), b.to_vec2::<f32>().unwrap());
    }
}
