use lm_blaze::{
    loss::{tokens, Policy},
    Config, Device, Engine, Objective, Site,
};
use tempfile::tempdir;

fn spec() -> Config {
    Config {
        task: "SFT for C++ programming".into(),
        sites: vec![Site::new("opaque.0", 4, 3), Site::new("opaque.1", 3, 5)],
        initial_rank: 3,
        alpha: 3.,
        max_sites: Some(2),
        steps: 12,
        warmup: 2,
        interval: 2,
        final_steps: 2,
        lr: 0.015,
        budget: Some(2),
        ..Config::default()
    }
}

fn calibrated(cfg: Config) -> Engine {
    let mut e = Engine::new(cfg).unwrap();
    e.observe(0, "cpp", &[1., 0., -1., 1.], &[1., 0., 2.])
        .unwrap();
    e.observe(0, "browser", &[0., 0., 1., 0.], &[0., 0., 1.])
        .unwrap();
    e.observe(1, "browser", &[1., 1., 1.], &[3.; 5]).unwrap();
    e.observe(1, "cpp", &[1., 1., 1.], &[1.; 5]).unwrap();
    e.select().unwrap();
    e
}

#[test]
fn description_and_probes_change_opaque_targets() {
    let cpp = calibrated(Config {
        max_sites: Some(1),
        ..spec()
    });
    let rl = calibrated(Config {
        task: "Computer Use".into(),
        objective: Objective::Rl,
        max_sites: Some(1),
        ..spec()
    });
    assert_eq!((cpp.rank(0).unwrap(), cpp.rank(1).unwrap()), (3, 0));
    assert_eq!((rl.rank(0).unwrap(), rl.rank(1).unwrap()), (0, 3));
    assert!((cpp.report().allocations[0].target_rms - 1.25_f64.sqrt()).abs() < 1e-6);
    assert_eq!(rl.report().domain, "browser");
    assert!(cpp.config().is_target("C++20"));
    assert!(!cpp.config().is_target("C"));
    assert!(Config {
        domain: Some("translation".into()),
        ..spec()
    }
    .is_target("Translation"));
}

#[test]
fn rejects_bad_configs_shapes_and_states() {
    for cfg in [
        Config {
            interval: 0,
            ..spec()
        },
        Config {
            warmup: 11,
            ..spec()
        },
        Config {
            initial_rank: 0,
            ..spec()
        },
        Config {
            lr: f32::NAN,
            ..spec()
        },
        Config {
            sites: vec![Site::new("bad", usize::MAX, 1)],
            ..spec()
        },
        Config {
            sites: vec![Site::new("dup", 1, 2); 2],
            ..spec()
        },
    ] {
        assert!(Engine::new(cfg).is_err());
    }
    let mut e = Engine::new(spec()).unwrap();
    assert!(e.step().is_err());
    assert!(e.select().is_err());
    assert!(e.observe(0, "target", &[1.; 5], &[1.; 3]).is_err());
    assert!(e.observe(3, "target", &[], &[]).is_err());
    assert!(e.observe(1, "target", &[], &[]).is_err());
    e.observe(0, "target", &[1.; 4], &[1.; 3]).unwrap();
    e.select().unwrap();
    assert!(e.select().is_err());
    assert!(e.observe(0, "target", &[1.; 4], &[1.; 3]).is_err());
    assert!(e.forward(1, &[1.; 3], &mut [0.; 5]).is_err());
    assert!(e.forward(0, &[1.; 4], &mut [0.; 4]).is_err());
    assert!(e
        .backward(0, &[1.; 4], &[1.; 3], Some(&mut [0.; 3]))
        .is_err());
    e.backward(0, &[1.; 4], &[1.; 3], None).unwrap();
    assert!(e.save("dirty.safetensors").is_err());
}

#[test]
fn no_signal_does_not_silently_train_random_sites() {
    let mut e = Engine::new(spec()).unwrap();
    e.observe(0, "other", &[1.; 4], &[1.; 3]).unwrap();
    e.observe(1, "cpp", &[1.; 3], &[0.; 5]).unwrap();
    assert!(e.select().is_err());
    e.observe(0, "cpp", &[1.; 4], &[f32::NAN; 3]).unwrap();
    assert!(e.select().is_err());
}

fn update(e: &mut Engine) {
    if e.rank(0).unwrap() > 0 {
        e.backward(0, &[1., -1., 2., 0.5], &[0.2, 1., -0.1], None)
            .unwrap();
    }
    if e.rank(1).unwrap() > 0 {
        e.backward(1, &[0., 0.2, 1.], &[0.3; 5], None).unwrap();
    }
    e.step().unwrap();
}
fn output(e: &mut Engine) -> Vec<f32> {
    let mut y = vec![0.; 8];
    if e.rank(0).unwrap() > 0 {
        e.forward(0, &[0.7; 4], &mut y[..3]).unwrap();
    }
    if e.rank(1).unwrap() > 0 {
        e.forward(1, &[0.2; 3], &mut y[3..]).unwrap();
    }
    y
}

#[test]
fn checkpoint_restores_exact_optimizer_and_pruning() {
    let temp = tempdir().unwrap();
    let file = temp.path().join("state.safetensors");
    for regrow in [true, false] {
        let mut e = calibrated(Config { regrow, ..spec() });
        assert_eq!(output(&mut e), vec![0.; 8]);
        for _ in 0..5 {
            update(&mut e);
        }
        assert_ne!(output(&mut e), vec![0.; 8]);
        e.save(&file).unwrap();
        let mut r = Engine::load(&file, Device::Cpu).unwrap();
        assert_eq!(output(&mut e), output(&mut r));
        while e.report().step < 12 {
            update(&mut e);
            update(&mut r);
            assert_eq!(output(&mut e), output(&mut r));
        }
        assert_eq!(
            e.report().allocations.iter().map(|a| a.rank).sum::<usize>(),
            2
        );
        e.save(&file).unwrap();
        let mut r = Engine::load(&file, Device::Cpu).unwrap();
        assert_eq!(output(&mut e), output(&mut r));
        assert!(r.backward(0, &[1.; 4], &[1.; 3], None).is_err());
    }
    std::fs::write(&file, b"broken").unwrap();
    assert!(Engine::load(&file, Device::Cpu).is_err());
}

#[test]
fn cubic_budget_and_fixed_final_phase() {
    for regrow in [true, false] {
        let mut e = calibrated(Config { regrow, ..spec() });
        let mut ranks = vec![];
        let mut cuts = vec![];
        for _ in 0..12 {
            update(&mut e);
            cuts.push(
                e.report()
                    .allocations
                    .iter()
                    .map(|a| a.kept_at_last_cut)
                    .sum::<usize>(),
            );
            ranks.push(e.report().allocations.iter().map(|a| a.rank).sum::<usize>());
        }
        assert_eq!(cuts, [6, 6, 6, 4, 4, 3, 3, 2, 2, 2, 2, 2]);
        if regrow {
            assert_eq!(ranks, [6, 6, 6, 6, 6, 6, 6, 6, 6, 2, 2, 2]);
        } else {
            assert_eq!(ranks, cuts);
        }
    }
}

#[test]
fn gradient_matches_finite_differences() {
    let mut e = calibrated(spec());
    update(&mut e);
    update(&mut e);
    let x = [1., 2., -3., 0.2, -1., 0., 0.8, -0.2];
    let g = [0.5, 0.3, -0.7, 1., 0.2, -0.8];
    let mut dx = [0.; 8];
    e.backward(0, &x, &g, Some(&mut dx)).unwrap();
    let mut f = |x: &[f32]| {
        let mut y = [0.; 6];
        e.forward(0, x, &mut y).unwrap();
        y.iter().zip(g).map(|(a, b)| a * b).sum::<f32>()
    };
    for i in 0..x.len() {
        let mut a = x;
        let mut b = x;
        a[i] += 0.001;
        b[i] -= 0.001;
        let expected = (f(&a) - f(&b)) / 0.002;
        assert!((expected - dx[i]).abs() < 2e-5);
    }
}

#[test]
fn accumulated_gradients_match_one_batch() {
    let mut a = calibrated(spec());
    let mut b = calibrated(spec());
    for _ in 0..4 {
        a.backward(0, &[1.; 8], &[0.5; 6], None).unwrap();
        for _ in 0..2 {
            b.backward(0, &[1.; 4], &[0.5; 3], None).unwrap();
        }
        a.step().unwrap();
        b.step().unwrap();
        assert_eq!(output(&mut a), output(&mut b));
    }
}

#[test]
fn clipped_surrogate_has_correct_signs_and_saturation() {
    let mut grad = [0.; 4];
    let p = Policy {
        old_logp: &[-2., -0.1],
        advantages: &[1., -1.],
        clip: 0.2,
    };
    tokens(&[0.; 4], &[0, 1], Some(p), &mut grad).unwrap();
    assert_eq!(grad, [0.; 4]);
    let p = Policy {
        old_logp: &[-std::f32::consts::LN_2; 2],
        advantages: &[1., -1.],
        clip: 0.2,
    };
    tokens(&[0.; 4], &[0, 0], Some(p), &mut grad).unwrap();
    assert_eq!(grad, [-0.25, 0.25, 0.25, -0.25]);
    let loss = tokens(&[1000., 1000., -100., -100.], &[0, 1], None, &mut grad).unwrap();
    assert_eq!(grad, [-0.25, 0.25, 0.25, -0.25]);
    assert!((loss - std::f32::consts::LN_2).abs() < 1e-6);
    assert!(tokens(&[0.; 4], &[2, 0], None, &mut grad).is_err());
}

#[test]
fn nonfinite_updates_fail_closed() {
    let mut e = calibrated(spec());
    e.backward(0, &[1.; 4], &[f32::INFINITY; 3], None).unwrap();
    assert!(e.step().is_err());
    assert!(e.forward(0, &[1.; 4], &mut [0.; 3]).is_err());
}

#[test]
fn direct_accumulation_matches_separate_adapter() {
    let mut e = calibrated(spec());
    for _ in 0..3 {
        update(&mut e);
    }
    let x = [0.3; 4 * 7];
    let mut y = [-1.; 3 * 7];
    let mut delta = [0.; 3 * 7];
    e.forward(0, &x, &mut delta).unwrap();
    e.forward_add(0, &x, &mut y).unwrap();
    for (a, b) in y.iter().zip(delta) {
        assert!((a - (b - 1.)).abs() < 1e-6);
    }
}

#[test]
fn calibration_shards_merge_like_a_single_pass() {
    let cfg = Config {
        model_key: Some("model-r1".into()),
        max_sites: Some(1),
        ..spec()
    };
    let mut whole = Engine::new(cfg.clone()).unwrap();
    let mut left = Engine::new(cfg.clone()).unwrap();
    let mut right = Engine::new(cfg.clone()).unwrap();
    for e in [&mut whole, &mut left] {
        e.observe(0, "cpp", &[1.; 4], &[3.; 3]).unwrap();
        e.observe(1, "cpp", &[1.; 3], &[2.; 5]).unwrap();
    }
    for e in [&mut whole, &mut right] {
        e.observe(0, "cpp", &[1.; 4], &[3.; 3]).unwrap();
        e.observe(0, "reference", &[1.; 4], &[10.; 3]).unwrap();
    }
    let mut profile = left.calibration().unwrap();
    profile.merge(&right.calibration().unwrap()).unwrap();
    assert_eq!(whole.calibration().unwrap(), profile);
    assert_eq!(profile.plan(&cfg).unwrap().allocations[1].rank, 3);
    let target_only = Config {
        reference_weight: 0.,
        ..cfg.clone()
    };
    assert_eq!(profile.plan(&target_only).unwrap().allocations[0].rank, 3);
    let mut reloaded = Engine::new(cfg.clone()).unwrap();
    let json = serde_json::to_string(&profile).unwrap();
    reloaded
        .select_from(&serde_json::from_str(&json).unwrap())
        .unwrap();
    whole.select().unwrap();
    update(&mut reloaded);
    update(&mut whole);
    assert_eq!(output(&mut reloaded), output(&mut whole));
    assert!(left.select_from(&profile).is_err());
    assert!(whole.calibration().is_err());
}

#[test]
fn calibration_never_silently_crosses_model_or_task_boundaries() {
    let mut e = Engine::new(spec()).unwrap();
    e.observe(0, "cpp", &[1.; 4], &[1.; 3]).unwrap();
    let p = e.calibration().unwrap();
    for cfg in [
        Config {
            domain: Some("browser".into()),
            ..spec()
        },
        Config {
            model_key: Some("other".into()),
            ..spec()
        },
        Config {
            objective: Objective::Rl,
            ..spec()
        },
        Config {
            sites: vec![Site::new("unknown", 3, 4)],
            ..spec()
        },
        Config {
            reference_weight: -1.,
            ..spec()
        },
    ] {
        assert!(p.plan(&cfg).is_err());
    }
    let mut bad = p.clone();
    bad.measurements[0].target_calls = 0;
    assert!(bad.plan(&spec()).is_err());
    let original = bad.clone();
    assert!(bad.merge(&p).is_err());
    assert_eq!(bad, original);
    let mut bad = p.clone();
    bad.domain = "not-cpp".into();
    assert!(bad.merge(&p).is_err());
}

#[test]
fn generic_labels_must_belong_to_the_same_task() {
    let cfg = Config {
        task: "summarize books".into(),
        ..spec()
    };
    let mut a = Engine::new(cfg.clone()).unwrap();
    a.observe(0, "target", &[1.; 4], &[1.; 3]).unwrap();
    let mut p = a.calibration().unwrap();
    assert!(p.plan(&cfg).is_ok());
    let other = Config {
        task: "answer questions".into(),
        ..cfg
    };
    assert!(p.plan(&other).is_err());
    assert!(p
        .merge(&Engine::new(other).unwrap().calibration().unwrap())
        .is_err());
}

#[test]
fn unvisited_experts_keep_their_weights_and_optimizer_clocks() {
    let cfg = Config {
        budget: Some(6),
        ..spec()
    };
    let mut dense = calibrated(cfg.clone());
    let mut sparse = calibrated(cfg);
    let temp = tempdir().unwrap();
    let path = temp.path().join("sparse.safetensors");
    update(&mut dense);
    update(&mut sparse);
    let before = output(&mut sparse);
    for _ in 0..5 {
        for _ in 0..2 {
            sparse.backward(0, &[1.; 4], &[0.5; 3], None).unwrap();
        }
        sparse.step().unwrap();
        assert_eq!(output(&mut sparse)[3..], before[3..]);
    }
    assert_ne!(output(&mut sparse)[..3], before[..3]);
    assert_eq!(sparse.report().allocations[0].optimizer_steps, 6);
    assert_eq!(sparse.report().allocations[1].optimizer_steps, 1);
    sparse.save(&path).unwrap();
    let mut resumed = Engine::load(&path, Device::Cpu).unwrap();
    update(&mut dense);
    update(&mut resumed);
    assert_eq!(output(&mut resumed)[3..], output(&mut dense)[3..]);
    assert_eq!(resumed.report().allocations[1].optimizer_steps, 2);
}

#[test]
fn peaked_distribution_keeps_the_large_vocab_tail() {
    let mut xs = vec![-18.; 128_000];
    xs[0] = 0.;
    let mut grad = vec![0.; xs.len()];
    let ce = tokens(&xs, &[0], None, &mut grad).unwrap();
    let expected = (1. + 127999. * (-18.0_f64).exp()).ln();
    assert!((ce as f64 - expected).abs() < 1.0e-7);
    assert!(grad.iter().map(|&v| f64::from(v)).sum::<f64>().abs() < 1.0e-7);
}

#[test]
fn fused_projection_ranges_are_checked() {
    let q = Site::new("q", 4, 4).within("qkv", 0, 8);
    for other in [
        Site::new("k", 4, 2).within("qkv", 3, 8),
        Site::new("k", 4, 2).within("qkv", 7, 8),
        Site::new("k", 4, 2).within("qkv", 4, 10),
        Site::new("k", 3, 2).within("qkv", 4, 8),
        Site::new("k", 4, 2).within("qkv", usize::MAX, 8),
        Site::new("qkv", 4, 8),
    ] {
        assert!(Engine::new(Config {
            sites: vec![q.clone(), other],
            ..spec()
        })
        .is_err());
    }
    assert!(Engine::new(Config {
        sites: vec![q, Site::new("v", 4, 2).within("qkv", 6, 8)],
        ..spec()
    })
    .is_ok());
}

#[test]
fn gradient_exchange_handles_unrouted_experts_and_pruning() {
    let mut a = calibrated(Config {
        regrow: false,
        ..spec()
    });
    let mut b = calibrated(a.config().clone());
    let mut combined = calibrated(a.config().clone());
    for _ in 0..12 {
        if a.rank(0).unwrap() > 0 {
            a.backward(0, &[1., -1., 2., 0.5], &[0.4, 2., -0.2], None)
                .unwrap();
        }
        if b.rank(1).unwrap() > 0 {
            b.backward(1, &[0., 0.2, 1.], &[0.6; 5], None).unwrap();
        }
        let mut ap = vec![0.; a.gradient_len().unwrap()];
        let mut bp = vec![0.; b.gradient_len().unwrap()];
        let (mut used, mut other) = ([0; 2], [0; 2]);
        a.pack_gradients(&mut ap, &mut used).unwrap();
        b.pack_gradients(&mut bp, &mut other).unwrap();
        assert_eq!(used[1], 0);
        assert_eq!(other[0], 0);
        assert!(a.replace_gradients(&ap, &[0; 2]).is_err());
        for (x, y) in ap.iter_mut().zip(bp) {
            *x = (*x + y) / 2.;
        }
        used[1] = other[1];
        for e in [&mut a, &mut b] {
            e.replace_gradients(&ap, &used).unwrap();
            e.step().unwrap();
        }
        update(&mut combined);
        assert_eq!(output(&mut a), output(&mut combined));
        assert_eq!(output(&mut b), output(&mut combined));
    }
}

#[test]
fn worker_can_only_finish_with_a_superset_of_its_probes() {
    let mut a = Engine::new(spec()).unwrap();
    let mut b = Engine::new(spec()).unwrap();
    a.observe(0, "cpp", &[1.; 4], &[1.; 3]).unwrap();
    b.observe(1, "cpp", &[1.; 3], &[1.; 5]).unwrap();
    let mut pooled = b.calibration().unwrap();
    assert!(a.select_pooled(&pooled).is_err());
    pooled.merge(&a.calibration().unwrap()).unwrap();
    a.select_pooled(&pooled).unwrap();
    b.select_pooled(&pooled).unwrap();
    assert_eq!(a.gradient_len().unwrap(), b.gradient_len().unwrap());
    let mut data = vec![0.; a.gradient_len().unwrap()];
    assert!(a.pack_gradients(&mut data, &mut [0]).is_err());
    assert!(a.pack_gradients(&mut data[1..], &mut [0; 2]).is_err());
    assert!(a.replace_gradients(&data, &[1, 2]).is_err());
}

#[test]
fn sharded_calibration_matches_fp64_single_pass() {
    let cfg = Config {
        sites: vec![Site::new("one", 1, 1)],
        max_sites: Some(1),
        ..spec()
    };
    let mut whole = Engine::new(cfg.clone()).unwrap();
    let mut left = Engine::new(cfg.clone()).unwrap();
    let mut right = Engine::new(cfg.clone()).unwrap();
    for e in [&mut whole, &mut left] {
        e.observe(0, "cpp", &[1.], &[1.1046390533447266]).unwrap();
    }
    for e in [&mut whole, &mut right] {
        e.observe(0, "cpp", &[1.], &[4.313451766967773]).unwrap();
    }
    let mut merged = left.calibration().unwrap();
    merged.merge(&right.calibration().unwrap()).unwrap();
    let single = whole.calibration().unwrap();
    assert_eq!(single, merged);
    let expected =
        f64::from(1.1046390533447266_f32).powi(2) + f64::from(4.313451766967773_f32).powi(2);
    assert!((merged.measurements[0].target_sum - expected).abs() < 1e-12);
}

#[test]
fn pooled_calibration_must_match_local_observations_at_equal_counts() {
    let mut e = Engine::new(spec()).unwrap();
    e.observe(0, "cpp", &[1.; 4], &[1.; 3]).unwrap();
    let local = e.calibration().unwrap();
    let mut inflated = local.clone();
    inflated.measurements[0].target_sum *= 2.;
    assert!(e.select_pooled(&inflated).is_err());
    assert_eq!(e.report().initial_rank_sum, 0);
    e.select_pooled(&local).unwrap();
}

#[test]
fn selection_ties_follow_site_order() {
    let cfg = Config {
        sites: vec![Site::new("z", 4, 3), Site::new("a", 4, 3)],
        max_sites: Some(1),
        ..spec()
    };
    let mut e = Engine::new(cfg).unwrap();
    e.observe(0, "cpp", &[1.; 4], &[1.; 3]).unwrap();
    e.observe(1, "cpp", &[1.; 4], &[1.; 3]).unwrap();
    let report = e.select().unwrap();
    assert_eq!(
        (report.allocations[0].rank, report.allocations[1].rank),
        (3, 0)
    );
}
