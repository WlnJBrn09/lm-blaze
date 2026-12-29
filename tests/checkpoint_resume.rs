use lm_blaze::{Calibration, Config, Device, Engine, Measurement, Objective, Site};
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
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

fn update(e: &mut Engine, step: usize, sparse: bool) {
    let n = e.config().sites.len();
    for id in 0..n {
        if e.rank(id).unwrap() == 0 {
            continue;
        }
        // Make participation uneven so per-site Adam clocks diverge.
        if sparse && (id == 3 && step % 2 == 1 || id == 1 && step % 2 == 0) {
            continue;
        }
        let s = &e.config().sites[id];
        let x: Vec<f32> = (0..s.input)
            .map(|j| ((step * 7 + id * 3 + j) % 11) as f32 * 0.1 - 0.5)
            .collect();
        let y: Vec<f32> = (0..s.output)
            .map(|j| ((step * 5 + id * 2 + j) % 13) as f32 * 0.1 - 0.6)
            .collect();
        e.backward(id, &x, &y, None).unwrap();
    }
    e.step().unwrap();
}

fn save_bytes(e: &Engine, path: &Path) -> Vec<u8> {
    e.save(path).unwrap();
    std::fs::read(path).unwrap()
}

fn spec_with(slice: bool, regrow: bool, budget: Option<usize>) -> Config {
    let sites = if slice {
        vec![
            Site::new("q", 4, 2).within("qkv", 0, 6),
            Site::new("k", 4, 2).within("qkv", 2, 6),
            Site::new("v", 4, 2).within("qkv", 4, 6),
            Site::new("o", 3, 5),
        ]
    } else {
        vec![Site::new("opaque.0", 4, 3), Site::new("opaque.1", 3, 5)]
    };
    Config {
        task: "SFT for C++ programming".into(),
        sites,
        initial_rank: 3,
        alpha: 3.,
        max_sites: Some(4),
        steps: 14,
        warmup: 2,
        interval: 2,
        final_steps: 2,
        lr: 0.015,
        budget,
        regrow,
        ..Config::default()
    }
}

fn calibrated_sites(cfg: Config) -> Engine {
    let mut e = Engine::new(cfg).unwrap();
    for (id, s) in e.config().sites.clone().iter().enumerate() {
        let x: Vec<f32> = (0..s.input)
            .map(|j| 0.3 + j as f32 * 0.17 + id as f32 * 0.11)
            .collect();
        let y: Vec<f32> = (0..s.output)
            .map(|j| 0.5 - j as f32 * 0.13 + id as f32 * 0.07)
            .collect();
        let y2: Vec<f32> = (0..s.output).map(|j| 0.2 + j as f32 * 0.05).collect();
        e.observe(id, "cpp", &x, &y).unwrap();
        e.observe(id, "browser", &x, &y2).unwrap();
    }
    e.select().unwrap();
    e
}

#[test]
fn resume_every_step_matches_uninterrupted() {
    let dir = tempdir().unwrap();
    for slice in [false, true] {
        for regrow in [true, false] {
            for sparse in [false, true] {
                for budget in [None, Some(4), Some(6)] {
                    let cfg = spec_with(slice, regrow, budget);
                    let steps = cfg.steps;
                    let mut full = calibrated_sites(cfg.clone());
                    let mut reports = vec![];
                    let mut final_state = vec![];
                    let tmp = dir.path().join("state.safetensors");
                    for s in 0..steps {
                        update(&mut full, s, sparse);
                        reports.push(serde_json::to_string(full.report()).unwrap());
                        if s + 1 == steps {
                            final_state = save_bytes(&full, &tmp);
                        }
                    }
                    for save_at in 0..steps {
                        let cfg = spec_with(slice, regrow, budget);
                        let mut fresh = calibrated_sites(cfg);
                        for s in 0..save_at {
                            update(&mut fresh, s, sparse);
                        }
                        let path = dir.path().join(format!("s{save_at}.safetensors"));
                        save_bytes(&fresh, &path);
                        let mut resumed = Engine::load(&path, Device::Cpu).unwrap();
                        let expected = if save_at == 0 {
                            serde_json::to_string(fresh.report()).unwrap()
                        } else {
                            reports[save_at - 1].clone()
                        };
                        assert_eq!(
                            serde_json::to_string(resumed.report()).unwrap(),
                            expected
                        );
                        for s in save_at..steps {
                            update(&mut resumed, s, sparse);
                            assert_eq!(
                                serde_json::to_string(resumed.report()).unwrap(),
                                reports[s],
                                "slice={slice} regrow={regrow} sparse={sparse} budget={budget:?} save_at={save_at} step={s}"
                            );
                        }
                        assert_eq!(
                            save_bytes(&resumed, &tmp),
                            final_state,
                            "slice={slice} regrow={regrow} sparse={sparse} budget={budget:?} save_at={save_at}"
                        );
                    }
                }
            }
        }
    }
}

fn load_error(path: &Path) -> String {
    match Engine::load(path, Device::Cpu) {
        Ok(_) => panic!("invalid checkpoint accepted"),
        Err(err) => format!("{err:#}"),
    }
}

fn rewrite_meta(
    src: &Path,
    dst: &Path,
    key: &str,
    mutate: impl FnOnce(&mut Value),
    edit_tensors: impl FnOnce(&mut Vec<(String, Vec<usize>, Vec<u8>)>),
) {
    let bytes = std::fs::read(src).unwrap();
    let (_, md) = SafeTensors::read_metadata(&bytes).unwrap();
    let source_key = md.metadata().as_ref().unwrap().keys().next().unwrap().clone();
    let raw = md.metadata().as_ref().unwrap()[&source_key].clone();
    let mut meta: Value = serde_json::from_str(&raw).unwrap();
    mutate(&mut meta);
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = st
        .tensors()
        .into_iter()
        .map(|(name, t)| (name, t.shape().to_vec(), t.data().to_vec()))
        .collect();
    edit_tensors(&mut tensors);
    let views = tensors
        .iter()
        .map(|(n, s, raw)| {
            (
                n.as_str(),
                TensorView::new(Dtype::F32, s.clone(), raw).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    serialize_to_file(
        views,
        Some(HashMap::from([(key.to_string(), meta.to_string())])),
        dst,
    )
    .unwrap();
}

#[test]
fn rejects_corrupted_and_scheduled_checkpoints() {
    let dir = tempdir().unwrap();
    let good = dir.path().join("good.safetensors");
    let mut e = calibrated(spec());
    update(&mut e, 0, false);
    e.save(&good).unwrap();
    let step1 = dir.path().join("step1.safetensors");
    std::fs::copy(&good, &step1).unwrap();
    for s in 1..5 {
        update(&mut e, s, false);
    }
    e.save(&good).unwrap();

    // Truncated or missing metadata.
    let broken = dir.path().join("broken.safetensors");
    std::fs::write(&broken, &std::fs::read(&good).unwrap()[..24]).unwrap();
    assert!(Engine::load(&broken, Device::Cpu).is_err());
    rewrite_meta(&good, &broken, "blaze.v3", |_| {}, |_| {});
    assert!(Engine::load(&broken, Device::Cpu).is_err());

    // Corrupted tensors.
    let bad = dir.path().join("bad.safetensors");
    rewrite_meta(
        &good,
        &bad,
        "blaze.v2",
        |_| {},
        |t| t.push(("site.99".into(), vec![5, 1], vec![0u8; 20])),
    );
    assert!(Engine::load(&bad, Device::Cpu).is_err());
    rewrite_meta(&good, &bad, "blaze.v2", |_| {}, |t| {
        t.retain(|(n, _, _)| n != "site.0");
    });
    assert!(Engine::load(&bad, Device::Cpu).is_err());
    rewrite_meta(&good, &bad, "blaze.v2", |_| {}, |t| {
        t[0].2[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    });
    assert!(Engine::load(&bad, Device::Cpu).is_err());
    rewrite_meta(&good, &bad, "blaze.v2", |_| {}, |t| {
        let entry = t.iter_mut().find(|(n, _, _)| n == "site.0").unwrap();
        let data = entry.2[..entry.2.len() - 20].to_vec();
        *entry = ("site.0".into(), vec![5, 23], data);
    });
    assert!(Engine::load(&bad, Device::Cpu).is_err());

    // Invalid optimizer clocks, budgets and schedule metadata.
    rewrite_meta(
        &good,
        &bad,
        "blaze.v2",
        |m| m[1]["allocations"][0]["optimizer_steps"] = json!(6),
        |_| {},
    );
    assert!(Engine::load(&bad, Device::Cpu).is_err());
    rewrite_meta(
        &good,
        &bad,
        "blaze.v2",
        |m| m[1]["allocations"][0]["optimizer_steps"] = json!(-1),
        |_| {},
    );
    assert!(Engine::load(&bad, Device::Cpu).is_err());
    rewrite_meta(
        &good,
        &bad,
        "blaze.v2",
        |m| m[1]["target_rank_sum"] = json!(3),
        |_| {},
    );
    assert!(Engine::load(&bad, Device::Cpu).is_err());
    rewrite_meta(
        &step1,
        &bad,
        "blaze.v2",
        |m| m[1]["allocations"][0]["kept_at_last_cut"] = json!(0),
        |_| {},
    );
    let err = load_error(&bad);
    assert!(err.contains("schedule"), "{err}");
    rewrite_meta(
        &good,
        &bad,
        "blaze.v2",
        |m| m[1]["allocations"][0]["kept_at_last_cut"] = json!(0),
        |_| {},
    );
    let err = load_error(&bad);
    assert!(err.contains("schedule"), "{err}");
    rewrite_meta(
        &good,
        &bad,
        "blaze.v2",
        |m| m[0]["regrow"] = json!(false),
        |_| {},
    );
    let err = load_error(&bad);
    assert!(err.contains("schedule"), "{err}");

    // v1 metadata omitted per-site clocks; all selected sites ran every step.
    let v1 = dir.path().join("v1.safetensors");
    rewrite_meta(
        &good,
        &v1,
        "blaze.v1",
        |m| {
            for a in m[1]["allocations"].as_array_mut().unwrap() {
                a.as_object_mut().unwrap().remove("optimizer_steps");
            }
        },
        |_| {},
    );
    let mut old = Engine::load(&v1, Device::Cpu).unwrap();
    assert_eq!(old.report().step, 5);
    assert!(old
        .report()
        .allocations
        .iter()
        .all(|a| a.optimizer_steps == 5));
    let mut new = Engine::load(&good, Device::Cpu).unwrap();
    update(&mut old, 5, false);
    update(&mut new, 5, false);
    let tmp = dir.path().join("tmp.safetensors");
    assert_eq!(save_bytes(&old, &tmp), save_bytes(&new, &tmp));
}

#[test]
fn save_requires_clean_completed_step() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("state.safetensors");
    let mut e = Engine::new(spec()).unwrap();
    assert!(e.save(&path).is_err());
    e.observe(0, "cpp", &[1.; 4], &[1.; 3]).unwrap();
    e.select().unwrap();
    e.backward(0, &[1.; 4], &[1.; 3], None).unwrap();
    assert!(e.save(&path).is_err());
    e.backward(0, &[1.; 4], &[f32::INFINITY; 3], None)
        .unwrap();
    assert!(e.step().is_err());
    assert!(e.save(&path).is_err());
    assert!(!path.exists());
}

#[test]
fn calibration_plan_recomputes_scores_and_respects_caps() {
    let cfg = Config {
        task: "C++".into(),
        sites: vec![Site::new("a", 5, 3), Site::new("b", 5, 3)],
        max_sites: Some(1),
        initial_rank: 4,
        budget: Some(2),
        ..Config::default()
    };
    let profile = Calibration {
        schema: "lm-blaze/calibration-v1".into(),
        model_key: None,
        domain: cfg.domain(),
        generic_task: None,
        objective: Objective::Sft,
        sites: cfg.sites.clone(),
        measurements: vec![
            Measurement {
                target_calls: 1,
                reference_calls: 1,
                target_sum: 16.,
                reference_sum: 100.,
            },
            Measurement {
                target_calls: 1,
                reference_calls: 1,
                target_sum: 4.,
                reference_sum: 0.,
            },
        ],
    };
    // a: target rms 4, reference rms 10 -> score 16/14; b: target rms 2 -> score 2.
    let plan = profile.plan(&cfg).unwrap();
    assert_eq!(plan.allocations[1].rank, 3);
    assert_eq!(plan.allocations[0].rank, 0);
    assert_eq!(plan.allocations[1].initial, 3);
    let target_only = profile
        .plan(&Config {
            reference_weight: 0.,
            ..cfg.clone()
        })
        .unwrap();
    assert_eq!(target_only.allocations[0].rank, 3);
    assert_eq!(target_only.allocations[0].score, 4.);
    // Rescoring is fresh, not cached from the first plan.
    let again = profile.plan(&cfg).unwrap();
    assert_eq!(plan.allocations[0].score, profile_score(16., 100., 1.));
    assert_eq!(again.allocations[1].score, 2.);
    // Smaller initial_rank caps each site's capacity and scale denominator.
    let small = profile
        .plan(&Config {
            initial_rank: 2,
            max_sites: Some(2),
            budget: Some(2),
            ..cfg.clone()
        })
        .unwrap();
    assert_eq!(small.allocations[0].initial, 2);
    assert_eq!(small.initial_rank_sum, 4);
    assert!(profile
        .plan(&Config {
            budget: Some(5),
            ..cfg.clone()
        })
        .is_err());
    // Mismatched model key or site layout is rejected.
    let mut wrong = profile.clone();
    wrong.model_key = Some("other".into());
    assert!(wrong.plan(&cfg).is_err());
    let mut wrong = profile.clone();
    wrong.sites[0].output = 4;
    assert!(wrong.plan(&cfg).is_err());
}

fn profile_score(target: f64, reference: f64, weight: f64) -> f64 {
    let t = target.sqrt();
    let b = reference.sqrt();
    t * (t / (t + weight * b))
}
