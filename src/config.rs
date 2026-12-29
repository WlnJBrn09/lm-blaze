use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
#[repr(i32)]
pub enum Device {
    #[default]
    Cpu,
    CudaF32,
    CudaBf16,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Objective {
    #[default]
    Sft,
    Rl,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OutputSlice {
    /// Host module producing the full projection.
    pub module: String,
    pub start: usize,
    pub total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Site {
    pub name: String,
    pub input: usize,
    pub output: usize,
    /// Optional range inside a larger output. Raw calls still use packed
    /// contiguous rows of this site's own width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice: Option<OutputSlice>,
}
impl Site {
    pub fn new(name: impl Into<String>, input: usize, output: usize) -> Self {
        Self {
            name: name.into(),
            input,
            output,
            slice: None,
        }
    }
    /// A separately scored group of output columns within a fused projection.
    pub fn within(mut self, module: impl Into<String>, start: usize, total: usize) -> Self {
        self.slice = Some(OutputSlice {
            module: module.into(),
            start,
            total,
        });
        self
    }
    pub(crate) fn projection(&self) -> (&str, usize, usize) {
        match &self.slice {
            Some(window) => (&window.module, window.start, window.total),
            None => (&self.name, 0, self.output),
        }
    }
    pub(crate) fn capacity(&self, initial_rank: usize) -> usize {
        self.input.min(self.output).min(initial_rank)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub task: String,
    pub model_key: Option<String>,
    pub reference_weight: f32,
    pub domain: Option<String>,
    pub objective: Objective,
    pub sites: Vec<Site>,
    pub device: Device,
    pub seed: u64,
    pub max_sites: Option<usize>,
    pub initial_rank: usize,
    /// Total final rank across the selected sites. Defaults to half the initial sum.
    pub budget: Option<usize>,
    pub alpha: f32,
    pub lr: f32,
    pub orthogonal: f32,
    pub steps: usize,
    pub warmup: usize,
    pub final_steps: usize,
    pub interval: usize,
    /// Let zeroed singular values regrow between masks until the final cut.
    pub regrow: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            task: String::new(),
            model_key: None,
            reference_weight: 1.,
            domain: None,
            objective: Objective::Sft,
            sites: vec![],
            device: Device::Cpu,
            seed: 42,
            max_sites: None,
            initial_rank: 8,
            budget: None,
            alpha: 8.,
            lr: 0.001,
            orthogonal: 0.001,
            steps: 100,
            warmup: 10,
            final_steps: 10,
            interval: 5,
            regrow: true,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.model_key
                .as_deref()
                .is_none_or(|s| !s.trim().is_empty()),
            "empty model key"
        );
        ensure!(
            self.reference_weight.is_finite() && self.reference_weight >= 0.,
            "reference_weight must be finite and nonnegative"
        );
        ensure!(!self.task.trim().is_empty(), "please specify a task");
        ensure!(
            self.domain.as_ref().is_none_or(|s| !s.trim().is_empty()),
            "empty domain"
        );
        ensure!(
            self.steps > 0
                && self.steps <= i32::MAX as usize
                && self.final_steps < self.steps
                && self.warmup < self.steps - self.final_steps
                && self.interval > 0,
            "require steps > warmup + final_steps and interval > 0"
        );
        ensure!(
            (1..=4096).contains(&self.initial_rank),
            "initial_rank must be 1..4096"
        );
        ensure!(
            self.max_sites != Some(0) && self.budget != Some(0),
            "max_sites and budget must be positive"
        );
        ensure!(
            self.lr.is_finite()
                && self.lr > 0.
                && self.alpha.is_finite()
                && self.alpha > 0.
                && self.orthogonal.is_finite()
                && self.orthogonal >= 0.,
            "invalid learning rate, scale or penalty"
        );
        ensure!(
            !self.sites.is_empty() && self.sites.len() <= 1_000_000,
            "expected 1..1000000 sites"
        );
        let mut names = HashSet::new();
        // Multiple slices may share a module but never the same output columns.
        let mut modules = HashMap::new();
        let mut total = 0usize;
        for s in &self.sites {
            ensure!(
                !s.name.trim().is_empty() && names.insert(&s.name),
                "empty or duplicate site name: {}",
                s.name
            );
            let max = i32::MAX as usize;
            ensure!(
                (1..=max).contains(&s.input)
                    && (1..=max).contains(&s.output)
                    && (s.input + s.output + 1) * s.capacity(self.initial_rank) <= max / 6,
                "invalid or oversized site {}",
                s.name
            );
            let (module, start, width) = s.projection();
            ensure!(
                !module.trim().is_empty()
                    && width <= max
                    && start <= width
                    && s.output <= width - start,
                "invalid output slice for {}",
                s.name
            );
            let (input, full, ranges) = modules
                .entry(module)
                .or_insert_with(|| (s.input, width, Vec::new()));
            ensure!(
                *input == s.input && *full == width,
                "inconsistent projection dimensions for {module}"
            );
            ranges.push((start, start + s.output));
            total += s.capacity(self.initial_rank);
        }
        for (module, (_, _, ranges)) in &mut modules {
            ranges.sort_unstable();
            ensure!(
                ranges.windows(2).all(|v| v[0].1 <= v[1].0),
                "overlapping slices of {module}"
            );
        }
        ensure!(total <= i32::MAX as usize, "rank sum too large");
        Ok(())
    }

    /// A small label resolver. It chooses calibration records, never parameter names.
    pub fn domain(&self) -> String {
        self.domain.as_deref().map(canonical).unwrap_or_else(|| {
            let task = canonical(&self.task);
            match task.as_str() {
                "cpp" | "browser" => task,
                _ => "target".to_string(),
            }
        })
    }
    pub fn is_target(&self, label: &str) -> bool {
        let label = canonical(label);
        label == "target" || label == self.domain()
    }

    pub(crate) fn cut(&self, step: usize, initial: usize, target: usize) -> Option<(usize, bool)> {
        let end = self.steps - self.final_steps;
        if initial == target || step <= self.warmup || step > end {
            return None;
        }
        if step == end {
            return Some((target, true));
        }
        if !(step - self.warmup).is_multiple_of(self.interval) {
            return None;
        }
        let remain = (end - step) as f64 / (end - self.warmup) as f64;
        Some((
            target + ((initial - target) as f64 * remain.powi(3)).round() as usize,
            !self.regrow,
        ))
    }
}

fn canonical(s: &str) -> String {
    let text = s.to_lowercase();
    let words: Vec<_> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '+'))
        .filter(|s| !s.is_empty())
        .collect();
    if words.iter().any(|w| {
        matches!(*w, "cpp" | "cxx" | "cplusplus" | "c++")
            || w.strip_prefix("c++")
                .is_some_and(|v| v.bytes().all(|c| c.is_ascii_digit()))
    }) {
        "cpp".into()
    } else if words.contains(&"browser")
        || words.contains(&"browsing")
        || words
            .windows(2)
            .any(|w| w == ["computer", "use"] || w == ["web", "navigation"])
    {
        "browser".into()
    } else {
        text.trim().to_owned()
    }
}
