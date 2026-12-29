//! CPU and CUDA token losses for native hosts. Each row contains pre-shifted logits for one
//! supervised token or sampled action. The caller handles padding and sequence masks.
use anyhow::{ensure, Result};

pub struct Policy<'a> {
    pub old_logp: &'a [f32],
    pub advantages: &'a [f32],
    pub clip: f32,
}

/// Mean cross entropy (SFT) or negative clipped importance-weighted policy
/// objective (RL). Writes the derivative with respect to logits into `grad`.
pub fn tokens(
    logits: &[f32],
    labels: &[usize],
    policy: Option<Policy<'_>>,
    grad: &mut [f32],
) -> Result<f32> {
    scaled(logits, labels, policy, grad, 1.0 / labels.len() as f32)
}

fn scaled(
    logits: &[f32],
    labels: &[usize],
    policy: Option<Policy<'_>>,
    grad: &mut [f32],
    weight: f32,
) -> Result<f32> {
    let n = labels.len();
    ensure!(
        n > 0 && logits.len() == grad.len() && logits.len().is_multiple_of(n),
        "invalid logits"
    );
    let width = logits.len() / n;
    ensure!(
        labels.iter().all(|&v| v < width) && logits.iter().all(|v| v.is_finite()),
        "invalid label or nonfinite logits"
    );
    if let Some(p) = &policy {
        ensure!(
            p.old_logp.len() == n
                && p.advantages.len() == n
                && (0.0..1.).contains(&p.clip)
                && p.old_logp.iter().all(|v| v.is_finite() && *v <= 0.)
                && p.advantages.iter().all(|v| v.is_finite()),
            "invalid policy data"
        );
    }
    let mut total = 0.;
    for (i, (row, g)) in logits
        .chunks_exact(width)
        .zip(grad.chunks_exact_mut(width))
        .enumerate()
    {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // With a peaked distribution and a large vocabulary, an FP32
        // running sum can lose thousands of tail probabilities.
        let mut sum = 0_f64;
        for (a, &x) in g.iter_mut().zip(row) {
            *a = (x - max).exp();
            sum += f64::from(*a);
        }
        let sum = sum as f32;
        let action = labels[i];
        let logp = (row[action] - max) - sum.ln();
        let mut factor = 1.;
        if let Some(p) = &policy {
            let ratio = (logp - p.old_logp[i]).exp();
            ensure!(!ratio.is_nan(), "invalid importance ratio");
            let adv = p.advantages[i];
            let lower = 1. - p.clip;
            let upper = 1. + p.clip;
            // Compare in probability space so an overflowing ratio still lands on the
            // clipped branch instead of dropping a finite loss or producing NaN*0.
            if adv > 0. {
                if ratio > upper {
                    total -= upper * adv;
                    factor = 0.;
                } else {
                    let raw = ratio * adv;
                    ensure!(raw.is_finite(), "weighted importance ratio overflow");
                    total -= raw;
                    factor = raw;
                }
            } else if adv < 0. {
                if ratio < lower {
                    total -= lower * adv;
                    factor = 0.;
                } else {
                    let raw = ratio * adv;
                    ensure!(raw.is_finite(), "weighted importance ratio overflow");
                    total -= raw;
                    factor = raw;
                }
            } else {
                factor = 0.;
            }
        } else {
            total -= logp;
        }
        ensure!(
            (factor * weight).is_finite(),
            "nonfinite loss gradient scale"
        );
        for v in g.iter_mut() {
            *v = (*v / sum) * factor * weight;
        }
        g[action] -= factor * weight;
    }
    ensure!((total * weight).is_finite(), "nonfinite loss");
    Ok(total * weight)
}

/// Pointer layout shared with BlazeTokens in include/lm_blaze.h.
#[repr(C)]
pub struct TokenBatch {
    pub rows: usize,
    pub vocab: usize,
    pub logits: *const std::ffi::c_void,
    pub labels: *const i64,
    pub old_logp: *const f32,
    pub advantages: *const f32,
    pub clip: f32,
    pub weight: f32,
    pub loss: *mut f32,
    pub grad: *mut std::ffi::c_void,
}

impl crate::Engine {
    /// Write an SFT or clipped policy loss and its logit gradient.
    /// # Safety
    /// All pointers must be aligned and match the configured device. Logits
    /// and grad cover rows * vocab elements in the activation dtype. Labels
    /// and both optional policy vectors contain rows entries. Loss points to
    /// one f32. No output may alias any other buffer. CUDA callers must keep
    /// the storage live through stream completion.
    pub unsafe fn token_loss_raw(&self, b: &TokenBatch) -> Result<()> {
        use std::slice::{from_raw_parts, from_raw_parts_mut};
        let rl = self.config.objective == crate::Objective::Rl;
        ensure!(!self.failed, "engine failed, reload a checkpoint");
        ensure!(
            b.rows > 0 && b.vocab > 0 && b.rows <= i32::MAX as usize / b.vocab,
            "invalid token dimensions"
        );
        ensure!(
            b.weight.is_finite()
                && b.weight > 0.
                && !b.logits.is_null()
                && !b.labels.is_null()
                && !b.loss.is_null()
                && !b.grad.is_null(),
            "invalid loss buffers or weight"
        );
        ensure!(
            b.old_logp.is_null() != rl
                && b.advantages.is_null() != rl
                && (!rl || (0.0..1.).contains(&b.clip)),
            "policy buffers or clip do not match objective"
        );
        if self.config.device != crate::Device::Cpu {
            return self.native.loss(b);
        }
        let policy = rl.then(|| Policy {
            old_logp: from_raw_parts(b.old_logp, b.rows),
            advantages: from_raw_parts(b.advantages, b.rows),
            clip: b.clip,
        });
        // All supported hosts are 64-bit. Negative IDs become out-of-range
        // unsigned indices and are rejected by the same checked CPU routine.
        const {
            assert!(size_of::<usize>() == size_of::<i64>());
        }
        *b.loss = scaled(
            from_raw_parts(b.logits.cast(), b.rows * b.vocab),
            from_raw_parts(b.labels.cast::<usize>(), b.rows),
            policy,
            from_raw_parts_mut(b.grad.cast(), b.rows * b.vocab),
            b.weight,
        )?;
        Ok(())
    }
}
