//! Standalone CPU host for pre-tokenized Llama-style decoder training.
mod model;
mod ops;
use anyhow::{ensure, Context, Result};
use clap::Parser;
use lm_blaze::{Config, Device, Engine, Objective};
use model::{Decoder, Mode};
use serde::Deserialize;
use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Train LM Blaze adapters on a local Llama-style safetensors decoder (CPU, FP32)")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    model_key: Option<String>,
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
    config: Option<PathBuf>,
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long, conflicts_with = "resume")]
    profile: Option<PathBuf>,
    /// Use the first N samples in each calibration group, in file order.
    #[arg(long, default_value_t = 16)]
    probe_count: usize,
    /// Save calibration measurements without selecting or training.
    #[arg(long, conflicts_with_all = ["resume", "profile"])]
    calibrate_only: bool,
    #[arg(long, default_value_t = 1)]
    accumulate: usize,
    /// Share identical causal inputs within each optimizer step.
    #[arg(long)]
    group_replays: bool,
    #[arg(long, default_value_t = 0)]
    save_every: usize,
    /// Report held-out objective values before and after training (token-ID JSONL).
    #[arg(long)]
    eval: Option<PathBuf>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Advantage {
    Scalar(f32),
    PerToken(Vec<f32>),
}

#[derive(Deserialize)]
struct Record {
    domain: String,
    prompt: Vec<usize>,
    completion: Vec<usize>,
    old_logp: Option<Vec<f32>>,
    advantage: Option<Advantage>,
    allowed_ids: Option<Vec<usize>>,
    #[serde(skip)]
    advantages: Vec<f32>,
}
impl Record {
    fn same_input(&self, other: &Self) -> bool {
        self.prompt == other.prompt
            && self.allowed_ids == other.allowed_ids
            && self.completion[..self.completion.len() - 1]
                == other.completion[..other.completion.len() - 1]
    }
    fn parse(text: &str, model: &Decoder, rl: bool) -> Result<Self> {
        let mut r: Self = serde_json::from_str(text)
            .context("expected token ID arrays for prompt and completion")?;
        let n = r.completion.len();
        ensure!(
            !r.domain.trim().is_empty() && !r.prompt.is_empty() && n > 0,
            "expected domain, prompt and completion"
        );
        ensure!(
            n + r.prompt.len() - 1 <= model.max_len,
            "example exceeds the context length"
        );
        ensure!(
            r.prompt
                .iter()
                .chain(&r.completion)
                .all(|&v| v < model.vocab),
            "out of vocabulary ID"
        );
        if rl {
            ensure!(
                r.old_logp
                    .as_ref()
                    .is_some_and(|p| p.len() == n && p.iter().all(|v| v.is_finite() && *v <= 0.)),
                "invalid behavior log probabilities"
            );
            r.advantages = match r.advantage.take().context("missing advantage")? {
                Advantage::Scalar(v) => vec![v; n],
                Advantage::PerToken(v) => v,
            };
            ensure!(
                r.advantages.len() == n && r.advantages.iter().all(|v| v.is_finite()),
                "invalid advantages"
            );
            if let Some(ids) = &r.allowed_ids {
                ensure!(
                    ids.iter().collect::<HashSet<_>>().len() == ids.len()
                        && ids.iter().all(|&v| v < model.vocab)
                        && r.completion.iter().all(|v| ids.contains(v)),
                    "invalid allowed_ids"
                );
            }
        } else {
            ensure!(
                r.old_logp.is_none() && r.advantage.is_none() && r.allowed_ids.is_none(),
                "unexpected policy fields for SFT"
            );
        }
        Ok(r)
    }
}

fn records(path: &Path, model: &Decoder, rl: bool) -> Result<Vec<Record>> {
    let reader = BufReader::new(fs::File::open(path)?);
    let mut rows = vec![];
    for (index, line) in reader.lines().enumerate() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(
                Record::parse(&line, model, rl)
                    .with_context(|| format!("{} line {}", path.display(), index + 1))?,
            );
        }
    }
    ensure!(!rows.is_empty(), "empty dataset");
    Ok(rows)
}

fn signal_summary(report: &lm_blaze::Report) -> serde_json::Value {
    let targets: Vec<_> = report
        .allocations
        .iter()
        .filter(|a| a.target_calls > 0)
        .collect();
    let nonzero = targets.iter().filter(|a| a.target_rms > 0.).count();
    let paired: Vec<_> = targets
        .iter()
        .copied()
        .filter(|a| a.reference_calls > 0 && (a.target_rms > 0. || a.reference_rms > 0.))
        .collect();
    let above = paired
        .iter()
        .filter(|a| a.target_rms > a.reference_rms)
        .count();
    let identical = !paired.is_empty()
        && paired.iter().all(|a| {
            (a.target_rms - a.reference_rms).abs()
                <= 1e-9 * a.reference_rms.abs().max(a.target_rms.abs()).max(1e-12)
        });
    let mut ratios: Vec<f64> = paired
        .iter()
        .filter_map(|a| {
            if a.reference_rms > 0. {
                Some(a.target_rms / a.reference_rms)
            } else if a.target_rms > 0. {
                Some(f64::INFINITY)
            } else {
                None
            }
        })
        .collect();
    ratios.sort_by(|a, b| a.total_cmp(b));
    let median = if ratios.is_empty() {
        None
    } else {
        let mid = ratios.len() / 2;
        let value = if ratios.len() % 2 == 1 {
            ratios[mid]
        } else {
            (ratios[mid - 1] + ratios[mid]) / 2.
        };
        value.is_finite().then_some(value)
    };
    let warning = if identical {
        Some(format!(
            "calibration found no useful task-specific signal: target and background \
             measurements are identical on all {} probed sites; selection reflects sensitivity \
             shared with background examples",
            paired.len()
        ))
    } else if !paired.is_empty() && above == 0 {
        Some(format!(
            "calibration found no positive task-specific contrast: target RMS does not exceed \
             background RMS on any of {} probed sites",
            paired.len()
        ))
    } else {
        None
    };
    serde_json::json!({
        "target_sites": targets.len(),
        "nonzero_target_sites": nonzero,
        "reference_sites": paired.len(),
        "sites_target_above_reference": above,
        "median_target_reference_ratio": median,
        "no_task_specific_contrast": !paired.is_empty() && warning.is_some(),
        "warning": warning,
    })
}

fn evaluate(rows: &[Record], model: &Decoder, engine: &mut Engine) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut losses = std::collections::BTreeMap::new();
    for row in rows {
        let (sum, count) = losses.entry(&row.domain).or_insert((0f64, 0usize));
        *sum += model.run(engine, &[row], Mode::Evaluate, 1)? as f64;
        *count += 1;
    }
    for (domain, (sum, count)) in losses {
        println!(
            "eval step={} domain={domain} records={count} loss={:.8}",
            engine.report().step,
            sum / count as f64
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.probe_count > 0 && (1..=i32::MAX as usize).contains(&args.accumulate),
        "counts must be positive"
    );
    let out = &args.output;
    ensure!(
        !out.join("adapter").exists(),
        "output already contains an adapter"
    );
    let base = args.model.to_string_lossy();
    let id = args.model_key.as_deref().unwrap_or(&base);
    let model = Decoder::load(&args.model)?;
    let mut engine = if let Some(path) = &args.resume {
        let engine = Engine::load(path, Device::Cpu)?;
        ensure!(
            engine.config().sites == model.sites,
            "checkpoint site mismatch"
        );
        ensure!(
            engine.config().model_key.as_deref().is_none_or(|v| v == id),
            "checkpoint model_key mismatch"
        );
        engine
    } else {
        let mut cfg: Config =
            serde_json::from_slice(&fs::read(args.config.as_ref().context("missing config")?)?)?;
        ensure!(
            cfg.sites.is_empty() || cfg.sites == model.sites,
            "configuration site mismatch"
        );
        ensure!(cfg.device == Device::Cpu, "this host requires a CPU config");
        cfg.sites = model.sites.clone();
        cfg.model_key = args
            .model_key
            .clone()
            .or(cfg.model_key)
            .or_else(|| Some(id.into()));
        Engine::new(cfg)?
    };
    let rl = engine.config().objective == Objective::Rl;
    let train = records(&args.data, &model, rl)?;
    let eval = if let Some(path) = args.eval {
        let rows = records(&path, &model, rl)?;
        let prompts: HashSet<_> = train.iter().map(|r| &r.prompt).collect();
        ensure!(
            rows.iter().all(|r| !prompts.contains(&r.prompt)),
            "evaluation prompt also in training data"
        );
        rows
    } else {
        vec![]
    };
    let (targets, reference): (Vec<_>, Vec<_>) = train
        .iter()
        .partition(|r| engine.config().is_target(&r.domain));
    ensure!(
        args.calibrate_only || !targets.is_empty(),
        "no target examples for {}",
        engine.config().domain()
    );
    fs::create_dir_all(out)?;
    let select = |result: Result<&lm_blaze::Report>| -> Result<()> {
        match result {
            Ok(_) => Ok(()),
            Err(error) => {
                let text = format!("{error:#}");
                if text.contains("no nonzero target gradients") {
                    anyhow::bail!("calibration found no useful task-specific signal: {text}");
                }
                Err(error)
            }
        }
    };
    if args.resume.is_none() {
        if let Some(path) = args.profile {
            let profile = serde_json::from_slice(&fs::read(path)?)?;
            select(engine.select_from(&profile))?;
            fs::write(
                out.join("calibration.json"),
                serde_json::to_vec_pretty(&profile)?,
            )?;
        } else {
            for group in [&targets, &reference] {
                for row in group.iter().take(args.probe_count) {
                    model.run(&mut engine, &[row], Mode::Probe, 1)?;
                }
            }
            fs::write(
                out.join("calibration.json"),
                serde_json::to_vec_pretty(&engine.calibration()?)?,
            )?;
            if args.calibrate_only {
                println!("saved {}", out.join("calibration.json").display());
                return Ok(());
            }
            select(engine.select())?;
        }
        if let Some(warning) = signal_summary(engine.report())["warning"].as_str() {
            eprintln!("warning: {warning}");
        }
    }
    for (s, a) in model.sites.iter().zip(&engine.report().allocations) {
        if a.rank > 0 {
            println!("{} score={:.7} rank={}", s.name, a.score, a.rank);
        }
    }
    evaluate(&eval, &model, &mut engine)?;
    let snapshot = |engine: &Engine| -> (serde_json::Value, serde_json::Value) {
        let mut ranks = serde_json::Map::new();
        let mut kept = serde_json::Map::new();
        for (site, a) in model.sites.iter().zip(&engine.report().allocations) {
            if a.initial > 0 || a.rank > 0 {
                ranks.insert(site.name.clone(), serde_json::json!(a.rank));
                kept.insert(site.name.clone(), serde_json::json!(a.kept_at_last_cut));
            }
        }
        (
            serde_json::Value::Object(ranks),
            serde_json::Value::Object(kept),
        )
    };
    let mut rank_history = Vec::new();
    let mut last_ranks = snapshot(&engine);
    rank_history.push(serde_json::json!({
        "step": engine.report().step,
        "ranks": last_ranks.0.clone(),
        "kept_at_last_cut": last_ranks.1.clone()
    }));
    for step in engine.report().step..engine.config().steps {
        let start = Instant::now();
        let mut value = 0f64;
        let first = (step as u128 * args.accumulate as u128 % targets.len() as u128) as usize;
        let mut j = 0;
        while j < args.accumulate {
            let row = targets[(first + j) % targets.len()];
            j += 1;
            let mut batch = vec![row];
            while args.group_replays && j < args.accumulate {
                let other = targets[(first + j) % targets.len()];
                if !row.same_input(other) {
                    break;
                }
                batch.push(other);
                j += 1;
            }
            value += model.run(&mut engine, &batch, Mode::Train, args.accumulate)? as f64;
        }
        engine.step()?;
        println!(
            "step={} loss={:.8} ms={:.3}",
            step + 1,
            value / args.accumulate as f64,
            start.elapsed().as_secs_f64() * 1000.
        );
        let ranks = snapshot(&engine);
        if ranks != last_ranks {
            rank_history.push(serde_json::json!({
                "step": step + 1,
                "ranks": ranks.0.clone(),
                "kept_at_last_cut": ranks.1.clone()
            }));
            last_ranks = ranks;
        }
        if args.save_every > 0 && (step + 1).is_multiple_of(args.save_every) {
            engine.save(out.join("state.safetensors"))?;
        }
    }
    engine.save(out.join("state.safetensors"))?;
    engine.export(out.join("adapter"), &base)?;
    fs::write(
        out.join("report.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "config":engine.config(),
            "report":engine.report(),
            "signal":signal_summary(engine.report()),
            "rank_history":rank_history
        }))?,
    )?;
    println!("final ranks:");
    for (site, a) in model.sites.iter().zip(&engine.report().allocations) {
        if a.initial > 0 {
            println!(
                "  {} rank {} -> {} kept_at_last_cut={} optimizer_steps={}",
                site.name, a.initial, a.rank, a.kept_at_last_cut, a.optimizer_steps
            );
        }
    }
    evaluate(&eval, &model, &mut engine)?;
    Ok(())
}
