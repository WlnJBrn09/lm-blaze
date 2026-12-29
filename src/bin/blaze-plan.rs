//! Re-plan a training run from saved aggregate probes without loading the LLM.
use anyhow::{Context, Result};
use lm_blaze::{Calibration, Config};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
fn main() -> Result<()> {
    let args = env::args_os().skip(1).map(PathBuf::from);
    let usage =
        "usage: blaze-plan [--write-profile NEW.json] CONFIG.json PROFILE.json [SHARD.json ...]";
    let mut args = args.peekable();
    if args.peek().is_some_and(|s| s == Path::new("--help")) {
        println!("{usage}");
        return Ok(());
    }
    let merged = if args
        .peek()
        .is_some_and(|s| s == Path::new("--write-profile"))
    {
        args.next();
        Some(args.next().context(usage)?)
    } else {
        None
    };
    let mut cfg: Config = serde_json::from_slice(&fs::read(args.next().context(usage)?)?)?;
    let mut profile: Calibration = serde_json::from_slice(&fs::read(args.next().context(usage)?)?)?;
    for shard in args {
        profile.merge(&serde_json::from_slice(&fs::read(shard)?)?)?;
    }
    if cfg.sites.is_empty() {
        cfg.sites = profile.sites.clone();
    }
    if cfg.model_key.is_none() {
        cfg.model_key = profile.model_key.clone();
    }
    let plan = profile.plan(&cfg)?;
    let paired: Vec<_> = plan
        .allocations
        .iter()
        .filter(|a| {
            a.target_calls > 0
                && a.reference_calls > 0
                && (a.target_rms > 0. || a.reference_rms > 0.)
        })
        .collect();
    if !paired.is_empty() {
        let identical = paired.iter().all(|a| {
            (a.target_rms - a.reference_rms).abs()
                <= 1e-9 * a.reference_rms.abs().max(a.target_rms.abs()).max(1e-12)
        });
        let above = paired
            .iter()
            .filter(|a| a.target_rms > a.reference_rms)
            .count();
        if identical {
            eprintln!(
                "warning: calibration found no useful task-specific signal: target and background \
                 measurements are identical on all {} probed sites; selection reflects sensitivity \
                 shared with background examples",
                paired.len()
            );
        } else if above == 0 {
            eprintln!(
                "warning: calibration found no positive task-specific contrast: target RMS does \
                 not exceed background RMS on any of {} probed sites",
                paired.len()
            );
        }
    }
    if let Some(path) = merged {
        let file =
            fs::File::create_new(&path).with_context(|| format!("creating {}", path.display()))?;
        serde_json::to_writer_pretty(file, &profile)?;
    }
    let mut parameters = 0usize;
    let mut selected = Vec::new();
    for (site, a) in cfg.sites.iter().zip(&plan.allocations) {
        if a.rank == 0 {
            continue;
        }
        let count = a.rank * (site.input + site.output + 1);
        parameters += count;
        selected.push(
            serde_json::json!({"site":site,"score":a.score,"initial_rank":a.rank,
            "parameters":count,"target_rms":a.target_rms,"reference_rms":a.reference_rms}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "model_key":cfg.model_key,"domain":plan.domain,"objective":cfg.objective,
            "initial_rank_sum":plan.initial_rank_sum,"target_rank_sum":plan.target_rank_sum,
            "initial_parameters":parameters,"fp32_state_bytes":parameters*24,"selected":selected
        }))?
    );
    Ok(())
}
