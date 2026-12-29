//! Calibration is independent of the rank, optimizer settings and training device.
//! Keep aggregate statistics so a sweep need not repeat frozen-model backwards.
use crate::{Allocation, Config, Device, Engine, Objective, Report, Site};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

const SCHEMA: &str = "lm-blaze/calibration-v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub target_calls: usize,
    pub reference_calls: usize,
    /// Sums of the per-call means of the squared, width-normalized gradient.
    pub target_sum: f64,
    pub reference_sum: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub schema: String,
    pub model_key: Option<String>,
    pub domain: String,
    // A generic "target" label alone cannot identify the task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generic_task: Option<String>,
    pub objective: Objective,
    pub sites: Vec<Site>,
    pub measurements: Vec<Measurement>,
}

fn generic_task(cfg: &Config) -> Option<String> {
    (cfg.domain() == "target").then(|| cfg.task.trim().to_lowercase())
}

impl Calibration {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == SCHEMA && self.sites.len() == self.measurements.len(),
            "incompatible calibration schema or length"
        );
        for (s, m) in self.sites.iter().zip(&self.measurements) {
            for (count, sum) in [
                (m.target_calls, m.target_sum),
                (m.reference_calls, m.reference_sum),
            ] {
                ensure!(
                    sum.is_finite()
                        && sum >= 0.
                        && sum <= f32::MAX as f64
                        && (count > 0 || sum == 0.),
                    "invalid or nonfinite probes at {}",
                    s.name
                );
            }
        }
        Ok(())
    }

    /// Pool disjoint probe shards. Weight by call counts, including for rare experts.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.validate()?;
        other.validate()?;
        ensure!(
            self.domain == other.domain
                && self.generic_task == other.generic_task
                && self.objective == other.objective
                && self.model_key == other.model_key
                && self.sites == other.sites,
            "incompatible calibration shards"
        );
        let mut pooled = self.clone();
        for (a, b) in pooled.measurements.iter_mut().zip(&other.measurements) {
            a.target_calls = a
                .target_calls
                .checked_add(b.target_calls)
                .context("probe count overflow")?;
            a.reference_calls = a
                .reference_calls
                .checked_add(b.reference_calls)
                .context("probe count overflow")?;
            a.target_sum += b.target_sum;
            a.reference_sum += b.reference_sum;
        }
        pooled.validate()?;
        *self = pooled;
        Ok(())
    }

    /// Determine the initial site set and global budget without allocating weights.
    pub fn plan(&self, cfg: &Config) -> Result<Report> {
        cfg.validate()?;
        self.validate()?;
        ensure!(
            self.domain == cfg.domain()
                && self.generic_task == generic_task(cfg)
                && self.objective == cfg.objective,
            "calibration domain or objective mismatch"
        );
        ensure!(
            self.model_key == cfg.model_key && self.sites == cfg.sites,
            "calibration model key or site layout mismatch"
        );
        let mut report = Report {
            domain: self.domain.clone(),
            step: 0,
            initial_rank_sum: 0,
            target_rank_sum: 0,
            allocations: vec![Allocation::default(); self.sites.len()],
        };
        let mut ids = Vec::new();
        for (id, (a, m)) in report
            .allocations
            .iter_mut()
            .zip(&self.measurements)
            .enumerate()
        {
            a.target_calls = m.target_calls;
            a.reference_calls = m.reference_calls;
            a.target_rms = (m.target_sum / m.target_calls.max(1) as f64).sqrt();
            a.reference_rms = (m.reference_sum / m.reference_calls.max(1) as f64).sqrt();
            if a.target_rms > 0. {
                a.score = a.target_rms
                    * (a.target_rms
                        / (a.target_rms + f64::from(cfg.reference_weight) * a.reference_rms));
                ids.push(id);
            }
        }
        ensure!(
            !ids.is_empty(),
            "no nonzero target gradients for domain '{}'",
            report.domain
        );
        ids.sort_by(|&a, &b| {
            report.allocations[b]
                .score
                .total_cmp(&report.allocations[a].score)
                .then(a.cmp(&b))
        });
        ids.truncate(cfg.max_sites.unwrap_or_else(|| ids.len().div_ceil(4)));
        for id in ids {
            let a = &mut report.allocations[id];
            a.initial = cfg.sites[id].capacity(cfg.initial_rank);
            a.rank = a.initial;
            a.kept_at_last_cut = a.rank;
            report.initial_rank_sum += a.rank;
        }
        report.target_rank_sum = cfg.budget.unwrap_or(report.initial_rank_sum.div_ceil(2));
        ensure!(
            report.target_rank_sum <= report.initial_rank_sum,
            "budget exceeds selected capacity {}",
            report.initial_rank_sum
        );
        Ok(report)
    }
}

impl Engine {
    fn before_selection(&self) -> Result<()> {
        ensure!(
            !self.failed && self.report.initial_rank_sum == 0,
            "engine already selected or failed"
        );
        Ok(())
    }

    /// Snapshot aggregate probes before selection. No raw sequences or weights.
    pub fn calibration(&self) -> Result<Calibration> {
        self.before_selection()?;
        let measurements = if self.config.device == Device::Cpu {
            self.report
                .allocations
                .iter()
                .zip(&self.probes)
                .map(|(a, p)| Measurement {
                    target_calls: a.target_calls,
                    reference_calls: a.reference_calls,
                    target_sum: p[0],
                    reference_sum: p[1],
                })
                .collect()
        } else {
            let raw = self.native.profile(self.config.sites.len())?;
            self.report
                .allocations
                .iter()
                .zip(raw.as_chunks::<2>().0.iter())
                .map(|(a, v)| Measurement {
                    target_calls: a.target_calls,
                    reference_calls: a.reference_calls,
                    target_sum: f64::from(v[0]),
                    reference_sum: f64::from(v[1]),
                })
                .collect()
        };
        let p = Calibration {
            schema: SCHEMA.into(),
            model_key: self.config.model_key.clone(),
            domain: self.config.domain(),
            generic_task: generic_task(&self.config),
            objective: self.config.objective,
            sites: self.config.sites.clone(),
            measurements,
        };
        p.validate()?;
        Ok(p)
    }
    pub fn select(&mut self) -> Result<&Report> {
        let report = self.calibration()?.plan(&self.config)?;
        self.activate(report)
    }
    /// Select using an existing profile on a fresh engine. Explicitly merge shards first.
    pub fn select_from(&mut self, p: &Calibration) -> Result<&Report> {
        self.before_selection()?;
        ensure!(
            self.report
                .allocations
                .iter()
                .all(|a| a.target_calls == 0 && a.reference_calls == 0),
            "cannot replace live observations, merge profiles first"
        );
        self.activate(p.plan(&self.config)?)
    }
    /// Finish live distributed calibration. Supply measurements reduced
    /// across all workers, including this worker's own contributions.
    pub fn select_pooled(&mut self, p: &Calibration) -> Result<&Report> {
        self.before_selection()?;
        let plan = p.plan(&self.config)?;
        let local = self.calibration()?;
        let included = |calls: usize, sum: f64, total_calls: usize, total: f64| {
            calls <= total_calls && sum <= total && (calls < total_calls || sum == total)
        };
        for (a, b) in local.measurements.iter().zip(&p.measurements) {
            ensure!(
                included(a.target_calls, a.target_sum, b.target_calls, b.target_sum)
                    && included(
                        a.reference_calls,
                        a.reference_sum,
                        b.reference_calls,
                        b.reference_sum
                    ),
                "pooled calibration excludes local observations"
            );
        }
        self.activate(plan)
    }
    fn activate(&mut self, report: Report) -> Result<&Report> {
        self.failed = true;
        for (id, a) in report.allocations.iter().enumerate() {
            if a.rank > 0 {
                self.init(id, a)?;
            }
        }
        self.report = report;
        self.failed = false;
        Ok(&self.report)
    }
}
