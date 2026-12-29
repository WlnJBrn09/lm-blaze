//! Frozen decoder primitives. Only activation gradients are needed.
#[cfg(feature = "openblas")]
#[link(name = "openblas")]
extern "C" {
    fn cblas_sgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub fn product(x: &[f32], weights: &[f32], k: usize, n: usize, transpose: bool) -> Vec<f32> {
    let m = x.len() / k;
    assert_eq!(x.len(), m * k);
    assert_eq!(weights.len(), k.checked_mul(n).unwrap());
    let mut out = vec![0.; m.checked_mul(n).unwrap()];
    #[cfg(not(feature = "openblas"))]
    let (row, col) = if transpose {
        (1, k as isize)
    } else {
        (n as isize, 1)
    };
    // SAFETY: X and out are distinct contiguous row-major matrices. W contains
    // k*n elements, indexing either i*n+j or j*k+i. Dimensions are checked above.
    unsafe {
        #[cfg(feature = "openblas")]
        {
            let (m, k, n) = (
                i32::try_from(m).unwrap(),
                i32::try_from(k).unwrap(),
                i32::try_from(n).unwrap(),
            );
            cblas_sgemm(
                101,
                111,
                if transpose { 112 } else { 111 },
                m,
                n,
                k,
                1.,
                x.as_ptr(),
                k,
                weights.as_ptr(),
                if transpose { k } else { n },
                0.,
                out.as_mut_ptr(),
                n,
            );
        }
        #[cfg(not(feature = "openblas"))]
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.,
            x.as_ptr(),
            k as isize,
            1,
            weights.as_ptr(),
            row,
            col,
            0.,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    out
}

pub fn add(mut a: Vec<f32>, b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct Norm {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl Norm {
    fn inverse(&self, row: &[f32]) -> f32 {
        (dot(row, row) / row.len() as f32 + self.eps).sqrt().recip()
    }
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut result = Vec::with_capacity(x.len());
        for row in x.chunks_exact(self.weight.len()) {
            let inv = self.inverse(row);
            result.extend(row.iter().zip(&self.weight).map(|(x, w)| x * inv * w));
        }
        result
    }
    pub fn backward(&self, x: &[f32], mut dy: Vec<f32>) -> Vec<f32> {
        let width = self.weight.len();
        for (row, g) in x.chunks_exact(width).zip(dy.chunks_exact_mut(width)) {
            let inv = self.inverse(row);
            for (v, w) in g.iter_mut().zip(&self.weight) {
                *v *= w;
            }
            let shift = dot(row, g) / width as f32 * inv * inv;
            for (v, t) in g.iter_mut().zip(row) {
                *v = inv * (*v - t * shift);
            }
        }
        dy
    }
}

pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&v, &u)| v / (1. + (-v).exp()) * u)
        .collect()
}

pub fn swiglu_backward(gate: &mut [f32], up: &mut [f32], dy: &[f32]) {
    for ((v, u), g) in gate.iter_mut().zip(up).zip(dy) {
        let s = (1. + (-*v).exp()).recip();
        let dv = g * *u * s * (1. + *v * (1. - s));
        *u = g * (*v * s);
        *v = dv;
    }
}

pub struct Attention {
    pub heads: usize,
    pub kv: usize,
    pub dim: usize,
    pub theta: f32,
    pub window: usize,
}

// Q,K,V are row-major [time, heads, dim] with fewer K/V heads for GQA.
pub struct Qkv {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl Attention {
    pub fn rotate(&self, a: &mut Qkv, inverse: bool) {
        let n = a.q.len() / (self.heads * self.dim);
        let half = self.dim / 2;
        for j in 0..half {
            let freq = self.theta.powf(-(j as f32) / half as f32);
            for t in 0..n {
                let angle = t as f32 * freq;
                let (sin, cos) = (if inverse { -angle } else { angle }).sin_cos();
                for (tensor, heads) in [(&mut a.q, self.heads), (&mut a.k, self.kv)] {
                    for h in 0..heads {
                        let i = (t * heads + h) * self.dim + j;
                        let (x, y) = (tensor[i], tensor[i + half]);
                        tensor[i] = x * cos - y * sin;
                        tensor[i + half] = x * sin + y * cos;
                    }
                }
            }
        }
    }

    // Recompute the probability row on backward. O(context) temporary memory.
    fn rows(&self, a: &Qkv, mut apply: impl FnMut(usize, usize, f32)) {
        let n = a.q.len() / (self.heads * self.dim);
        let mut p = vec![0.; n.min(self.window)];
        let scale = (self.dim as f32).sqrt().recip();
        for t in 0..n {
            let first = (t + 1).saturating_sub(self.window);
            let p = &mut p[..t + 1 - first];
            for h in 0..self.heads {
                let qi = (t * self.heads + h) * self.dim;
                let key_index =
                    |j: usize| ((j + first) * self.kv + h / (self.heads / self.kv)) * self.dim;
                let mut max = f32::NEG_INFINITY;
                for (j, x) in p.iter_mut().enumerate() {
                    let ki = key_index(j);
                    *x = dot(&a.q[qi..qi + self.dim], &a.k[ki..ki + self.dim]) * scale;
                    max = max.max(*x);
                }
                let mut sum = 0.;
                for x in p.iter_mut() {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                for (j, &x) in p.iter().enumerate() {
                    apply(qi, key_index(j), x / sum);
                }
            }
        }
    }
    pub fn forward(&self, a: &Qkv) -> Vec<f32> {
        let mut out = vec![0.; a.q.len()];
        self.rows(a, |q, k, p| {
            for j in 0..self.dim {
                out[q + j] += p * a.v[k + j];
            }
        });
        out
    }
    pub fn backward(&self, a: &Qkv, context: &[f32], dy: &[f32]) -> Qkv {
        let mut grad = Qkv {
            q: vec![0.; a.q.len()],
            k: vec![0.; a.k.len()],
            v: vec![0.; a.v.len()],
        };
        let scale = (self.dim as f32).sqrt().recip();
        let offsets: Vec<_> = context
            .chunks_exact(self.dim)
            .zip(dy.chunks_exact(self.dim))
            .map(|(c, g)| dot(c, g))
            .collect();
        self.rows(a, |q, k, p| {
            let dscore = p
                * scale
                * (dot(&dy[q..q + self.dim], &a.v[k..k + self.dim]) - offsets[q / self.dim]);
            for j in 0..self.dim {
                grad.v[k + j] += p * dy[q + j];
                grad.q[q + j] += dscore * a.k[k + j];
                grad.k[k + j] += dscore * a.q[q + j];
            }
        });
        self.rotate(&mut grad, true);
        grad
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xs(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 13 % 31) as f32 - 12.) / 20.).collect()
    }

    #[test]
    fn norm_backward_matches_finite_differences() {
        let norm = Norm {
            weight: xs(7).iter().map(|v| v + 1.5).collect(),
            eps: 1e-5,
        };
        let x = xs(3 * 7);
        let dy = xs(3 * 7);
        let mut expected = norm.backward(&x, dy.clone());
        let dx = std::mem::take(&mut expected);
        for i in 0..x.len() {
            let mut plus = x.clone();
            plus[i] += 1e-3;
            let mut minus = x.clone();
            minus[i] -= 1e-3;
            let plus = norm.apply(&plus);
            let minus = norm.apply(&minus);
            let numeric = dy
                .iter()
                .zip(plus.iter().zip(minus.iter()))
                .map(|(&g, (&p, &m))| g * (p - m) / 2e-3)
                .sum::<f32>();
            assert!(
                (dx[i] - numeric).abs() < 2e-3,
                "index {i}: {} vs {numeric}",
                dx[i]
            );
        }
    }

    #[test]
    fn swiglu_backward_matches_finite_differences() {
        let gate = xs(11);
        let up = xs(11).iter().map(|v| v + 0.7).collect::<Vec<_>>();
        let dy = xs(11);
        let mut dgate = gate.clone();
        let mut dup = up.clone();
        swiglu_backward(&mut dgate, &mut dup, &dy);
        for i in 0..gate.len() {
            let eval = |g: &[f32], u: &[f32]| {
                swiglu(g, u)
                    .iter()
                    .zip(&dy)
                    .map(|(v, g)| v * g)
                    .sum::<f32>()
            };
            let mut plus = gate.clone();
            plus[i] += 1e-3;
            let mut minus = gate.clone();
            minus[i] -= 1e-3;
            let numeric = (eval(&plus, &up) - eval(&minus, &up)) / 2e-3;
            assert!((dgate[i] - numeric).abs() < 2e-3, "gate {i}");
            let mut plus = up.clone();
            plus[i] += 1e-3;
            let mut minus = up.clone();
            minus[i] -= 1e-3;
            let numeric = (eval(&gate, &plus) - eval(&gate, &minus)) / 2e-3;
            assert!((dup[i] - numeric).abs() < 2e-3, "up {i}");
        }
    }

    #[test]
    fn sliding_grouped_attention_including_rope_matches_finite_differences() {
        let att = Attention {
            heads: 4,
            kv: 2,
            dim: 4,
            window: 3,
            theta: 10000.,
        };
        let mut x = xs(5 * (4 + 2 + 2) * 4);
        let g = xs(5 * 4 * 4);
        let eval = |x: &[f32]| {
            let mut a = Qkv {
                q: x[..80].to_vec(),
                k: x[80..120].to_vec(),
                v: x[120..].to_vec(),
            };
            att.rotate(&mut a, false);
            let y = att.forward(&a);
            let grad = att.backward(&a, &y, &g);
            (dot(&y, &g), [grad.q, grad.k, grad.v].concat())
        };
        let (_, dx) = eval(&x);
        for i in 0..x.len() {
            let old = x[i];
            x[i] = old + 0.002;
            let plus = eval(&x).0;
            x[i] = old - 0.002;
            let minus = eval(&x).0;
            x[i] = old;
            assert!((dx[i] - (plus - minus) / 0.004).abs() < 0.001, "index {i}");
        }
    }
}
