use lm_blaze::{
    loss::{tokens, Policy, TokenBatch},
    Config, Device, Engine, Objective, Site,
};
use std::ptr;

fn engine(objective: Objective) -> Engine {
    Engine::new(Config {
        task: "test".into(),
        objective,
        device: Device::Cpu,
        sites: vec![Site::new("s", 2, 2)],
        ..Config::default()
    })
    .unwrap()
}

fn batch<'a>(
    logits: &'a [f32],
    labels: &'a [i64],
    grad: &'a mut [f32],
    loss: &'a mut f32,
    rows: usize,
    vocab: usize,
    weight: f32,
    clip: f32,
    old_logp: *const f32,
    advantages: *const f32,
) -> TokenBatch {
    TokenBatch {
        rows,
        vocab,
        logits: logits.as_ptr().cast(),
        labels: labels.as_ptr(),
        old_logp,
        advantages,
        clip,
        weight,
        loss: loss as *mut f32,
        grad: grad.as_mut_ptr().cast(),
    }
}

#[test]
fn c_abi_scales_row_sum_by_weight() {
    let logits = [0.2f32, -0.5, 0.7, 0.1, 0.3, -0.2, 0.4, 0.5];
    let labels = [0i64, 1, 0, 1];
    let labels_usize = [0usize, 1, 0, 1];
    let e = engine(Objective::Sft);
    let mut mean_grad = [0f32; 8];
    let mean = tokens(&logits, &labels_usize, None, &mut mean_grad).unwrap();
    let mut loss = 0f32;
    let mut grad = [0f32; 8];
    let b = batch(
        &logits,
        &labels,
        &mut grad,
        &mut loss,
        4,
        2,
        1.0,
        0.0,
        ptr::null(),
        ptr::null(),
    );
    unsafe { e.token_loss_raw(&b).unwrap() };
    assert!((loss - mean * 4.0).abs() < 1e-5);
    for (a, r) in grad.iter().zip(mean_grad) {
        assert!((a - r * 4.0).abs() < 1e-5);
    }
    for weight in [0.25f32, 2.5] {
        loss = 0.;
        grad = [0.; 8];
        let b = batch(
            &logits,
            &labels,
            &mut grad,
            &mut loss,
            4,
            2,
            weight,
            0.0,
            ptr::null(),
            ptr::null(),
        );
        unsafe { e.token_loss_raw(&b).unwrap() };
        assert!((loss - mean * 4.0 * weight).abs() < 1e-5);
        for (a, r) in grad.iter().zip(mean_grad) {
            assert!((a - r * 4.0 * weight).abs() < 1e-5);
        }
    }
    // One row: weight 1 and the default mean agree.
    loss = 0.;
    grad = [0.; 8];
    let one = batch(
        &logits[..2],
        &labels[..1],
        &mut grad[..2],
        &mut loss,
        1,
        2,
        1.0,
        0.0,
        ptr::null(),
        ptr::null(),
    );
    unsafe { e.token_loss_raw(&one).unwrap() };
    let mut one_grad = [0f32; 2];
    let one_loss = tokens(&logits[..2], &labels_usize[..1], None, &mut one_grad).unwrap();
    assert!((loss - one_loss).abs() < 1e-6);
    assert_eq!(&grad[..2], &one_grad);
    // Single row scales with an explicit weight.
    loss = 0.;
    grad = [0.; 8];
    let weighted = batch(
        &logits[..2],
        &labels[..1],
        &mut grad[..2],
        &mut loss,
        1,
        2,
        0.5,
        0.0,
        ptr::null(),
        ptr::null(),
    );
    unsafe { e.token_loss_raw(&weighted).unwrap() };
    assert!((loss - 0.5 * one_loss).abs() < 1e-6);
    for (a, r) in grad[..2].iter().zip(one_grad) {
        assert!((a - 0.5 * r).abs() < 1e-6);
    }
}

#[test]
fn c_abi_rejects_invalid_loss_inputs_without_panicking() {
    let e = engine(Objective::Sft);
    let rl = engine(Objective::Rl);
    let logits = [0.2f32, -0.5];
    let labels = [0i64];
    let bad_label = [-1i64];
    let nan_logits = [f32::NAN, 0.];
    let mut grad = [0f32; 2];
    let mut loss = 0f32;
    let old = [-1.0f32];
    let adv = [1.0f32];
    let nan = [f32::NAN];
    let mut valid = || {
        batch(
            &logits,
            &labels,
            &mut grad,
            &mut loss,
            1,
            2,
            1.0,
            0.2,
            ptr::null(),
            ptr::null(),
        )
    };
    unsafe {
        // rows and vocab bounds
        let mut b = valid();
        b.rows = 0;
        assert!(e.token_loss_raw(&b).is_err());
        let mut b = valid();
        b.vocab = 0;
        assert!(e.token_loss_raw(&b).is_err());
        // pointers and weight
        for change in 0..7 {
            let mut b = valid();
            match change {
                0 => b.logits = ptr::null(),
                1 => b.labels = ptr::null(),
                2 => b.loss = ptr::null_mut(),
                3 => b.grad = ptr::null_mut(),
                4 => b.weight = 0.,
                5 => b.weight = f32::NAN,
                _ => b.weight = f32::INFINITY,
            }
            assert!(e.token_loss_raw(&b).is_err());
        }
        // label bounds and nonfinite logits
        let mut b = batch(
            &logits,
            &bad_label,
            &mut grad,
            &mut loss,
            1,
            2,
            1.0,
            0.0,
            ptr::null(),
            ptr::null(),
        );
        assert!(e.token_loss_raw(&b).is_err());
        b = batch(
            &nan_logits,
            &labels,
            &mut grad,
            &mut loss,
            1,
            2,
            1.0,
            0.0,
            ptr::null(),
            ptr::null(),
        );
        assert!(e.token_loss_raw(&b).is_err());
        // SFT rejects policy buffers; RL requires them and a valid clip.
        let mut b = batch(
            &logits,
            &labels,
            &mut grad,
            &mut loss,
            1,
            2,
            1.0,
            0.2,
            old.as_ptr(),
            adv.as_ptr(),
        );
        assert!(e.token_loss_raw(&b).is_err());
        b = batch(
            &logits,
            &labels,
            &mut grad,
            &mut loss,
            1,
            2,
            1.0,
            0.2,
            ptr::null(),
            adv.as_ptr(),
        );
        assert!(rl.token_loss_raw(&b).is_err());
        b = batch(
            &logits,
            &labels,
            &mut grad,
            &mut loss,
            1,
            2,
            1.0,
            1.0,
            old.as_ptr(),
            adv.as_ptr(),
        );
        assert!(rl.token_loss_raw(&b).is_err());
        b.clip = 0.2;
        b.old_logp = nan.as_ptr();
        assert!(rl.token_loss_raw(&b).is_err());
        b.old_logp = old.as_ptr();
        b.advantages = nan.as_ptr();
        assert!(rl.token_loss_raw(&b).is_err());
    }
}

#[test]
fn clipped_branches_saturate_when_the_ratio_overflows() {
    let logits = [0f32; 2];
    let labels = [0usize];
    let mut grad = [0f32; 2];
    // exp(logp - old_logp) overflows to +inf for old_logp = -1000.
    for (adv, expected) in [(1.0f32, -(1.2f32)), (2.0, -2.4), (0.0, 0.0)] {
        let p = Policy {
            old_logp: &[-1000.0],
            advantages: &[adv],
            clip: 0.2,
        };
        let loss = tokens(&logits, &labels, Some(p), &mut grad).unwrap();
        assert!((loss - expected).abs() < 1e-6, "{adv}: {loss}");
        assert_eq!(grad, [0., 0.]);
    }
    // A negative advantage has an unbounded objective when the ratio overflows.
    let p = Policy {
        old_logp: &[-1000.0],
        advantages: &[-1.0],
        clip: 0.2,
    };
    assert!(tokens(&logits, &labels, Some(p), &mut grad).is_err());
    // Also cover a finite but huge ratio whose raw product overflows f32:
    // ratio = exp(88.5) is finite, raw = ratio * 2 is not, but clipping applies.
    let old = [-(std::f32::consts::LN_2) - 88.5];
    let adv = [2.0f32];
    let p = Policy {
        old_logp: &old,
        advantages: &adv,
        clip: 0.2,
    };
    let loss = tokens(&logits, &labels, Some(p), &mut grad).unwrap();
    assert!((loss + 2.4).abs() < 1e-4, "{loss}");
    assert_eq!(grad, [0., 0.]);
    let adv = [-2.0f32];
    let p = Policy {
        old_logp: &old,
        advantages: &adv,
        clip: 0.2,
    };
    assert!(tokens(&logits, &labels, Some(p), &mut grad).is_err());
}

#[test]
fn rl_gradients_match_reference_in_every_quadrant() {
    let labels = [0usize];
    let logits = [0.0f32, 1.0];
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps = [(logits[0] - max).exp(), (logits[1] - max).exp()];
    let sum = exps[0] + exps[1];
    let probs = [exps[0] / sum, exps[1] / sum];
    let logp = (logits[0] - max) - sum.ln();
    for ratio in [0.5f32, 0.9, 1.0, 1.1, 1.5] {
        for adv in [0.7f32, -0.7, 0.0] {
            let old = [logp - ratio.ln()];
            let p = Policy {
                old_logp: &old,
                advantages: &[adv],
                clip: 0.2,
            };
            let mut grad = [0f32; 2];
            let loss = tokens(&logits, &labels, Some(p), &mut grad).unwrap();
            let r = (logp - old[0]).exp();
            let raw = r * adv;
            let clipped = r.clamp(0.8, 1.2) * adv;
            let expected = -raw.min(clipped);
            let factor = if raw > clipped { 0. } else { raw };
            let ref_grad = [factor * (probs[0] - 1.), factor * probs[1]];
            assert!(
                (loss - expected).abs() < 1e-6,
                "{ratio} {adv}: {loss} {expected}"
            );
            assert!(
                (grad[0] - ref_grad[0]).abs() < 1e-6,
                "{ratio} {adv}: {grad:?} {ref_grad:?}"
            );
            assert!(
                (grad[1] - ref_grad[1]).abs() < 1e-6,
                "{ratio} {adv}: {grad:?} {ref_grad:?}"
            );
            assert!((grad[0] + grad[1]).abs() < 1e-6);
        }
    }
    // One numerical derivative check with a smooth, unclipped row.
    let old = [logp + 0.3f32];
    let advantages = [-1.0f32];
    let mut grad = [0f32; 2];
    tokens(
        &logits,
        &labels,
        Some(Policy {
            old_logp: &old,
            advantages: &advantages,
            clip: 0.2,
        }),
        &mut grad,
    )
    .unwrap();
    let eval = |row: [f32; 2]| {
        let mut g = [0f32; 2];
        tokens(
            &row,
            &labels,
            Some(Policy {
                old_logp: &old,
                advantages: &advantages,
                clip: 0.2,
            }),
            &mut g,
        )
        .unwrap()
    };
    let eps = 1e-3;
    for k in 0..2 {
        let mut hi = logits;
        let mut lo = logits;
        hi[k] += eps;
        lo[k] -= eps;
        let fd = (eval(hi) - eval(lo)) / (2. * eps);
        assert!((grad[k] - fd).abs() < 2e-3, "{k}: {} {fd}", grad[k]);
    }
}
