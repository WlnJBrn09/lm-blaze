//! LM Blaze adapts arbitrary affine sites without owning the frozen model.
//! Call observe on calibration backwards, select once, then alternate
//! forward/backward and step. Outputs and input gradients are *additive deltas*.
mod api;
mod checkpoint;
mod collective;
mod config;
pub mod loss;
mod native;
mod profile;
pub use config::{Config, Device, Objective, OutputSlice, Site};
pub use profile::{Calibration, Measurement};

use anyhow::{ensure, Context, Result};
use native::{Native, Update};
use serde::{Deserialize, Serialize};
use std::ffi::c_void;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Allocation {
    pub target_calls: usize,
    pub reference_calls: usize,
    pub target_rms: f64,
    pub reference_rms: f64,
    pub score: f64,
    pub initial: usize,
    /// Physical rank, including temporarily masked directions during regrowth.
    pub rank: usize,
    pub kept_at_last_cut: usize,
    /// Number of optimizer steps on which this site received a backward call.
    #[serde(default)]
    pub optimizer_steps: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub domain: String,
    pub step: usize,
    pub initial_rank_sum: usize,
    pub target_rank_sum: usize,
    pub allocations: Vec<Allocation>,
}

pub struct Engine {
    config: Config,
    report: Report,
    native: Native,
    updates: Vec<Update>,
    /// CPU probe sums accumulated in FP64 so sharded profiles match a single pass.
    probes: Vec<[f64; 2]>,
    dirty: bool,
    failed: bool,
}

impl Engine {
    pub fn new(config: Config) -> Result<Self> {
        unsafe { Self::on_stream(config, std::ptr::null_mut()) }
    }
    /// Construct on a CUDA stream. Null chooses the default stream.
    /// # Safety
    /// Keep the stream alive and its device current for the entire engine lifetime.
    pub unsafe fn on_stream(config: Config, stream: *mut c_void) -> Result<Self> {
        config.validate()?;
        let report = Report {
            domain: config.domain(),
            step: 0,
            initial_rank_sum: 0,
            target_rank_sum: 0,
            allocations: vec![Allocation::default(); config.sites.len()],
        };
        let native = Native::new(&config, stream)?;
        Ok(Self {
            updates: vec![Update::default(); config.sites.len()],
            probes: vec![[0.; 2]; config.sites.len()],
            config,
            report,
            native,
            dirty: false,
            failed: false,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn report(&self) -> &Report {
        &self.report
    }
    pub fn rank(&self, id: usize) -> Result<usize> {
        Ok(self
            .report
            .allocations
            .get(id)
            .context("unknown site")?
            .rank)
    }
    pub fn synchronize(&self) -> Result<()> {
        self.native.sync()
    }

    fn check(&self, id: usize, n: usize, active: bool) -> Result<&Site> {
        ensure!(
            !self.failed,
            "previous update failed, reload from checkpoint"
        );
        let site = self.config.sites.get(id).context("unknown site")?;
        if active {
            ensure!(self.rank(id)? > 0, "inactive site {}", site.name);
        } else {
            ensure!(
                self.report.initial_rank_sum == 0,
                "calibration already finished"
            );
        }
        let width = site
            .input
            .max(site.output)
            .max(2 * site.capacity(self.config.initial_rank));
        ensure!(
            n > 0 && n <= i32::MAX as usize / width,
            "invalid batch size"
        );
        Ok(site)
    }
    fn cpu_batch(&self, id: usize, x: &[f32], y_len: usize, active: bool) -> Result<usize> {
        ensure!(
            self.config.device == Device::Cpu,
            "host slices require the CPU backend"
        );
        let s = self.config.sites.get(id).context("unknown site")?;
        let n = x.len() / s.input;
        self.check(id, n, active)?;
        ensure!(
            x.len() == n * s.input && y_len == n * s.output,
            "shape mismatch for {}",
            s.name
        );
        Ok(n)
    }

    /// Collect the RMS per-token weight gradient, without constructing a dense gradient.
    pub fn observe(&mut self, id: usize, label: &str, x: &[f32], dy: &[f32]) -> Result<()> {
        let n = self.cpu_batch(id, x, dy.len(), false)?;
        unsafe {
            self.observe_raw(
                id,
                !self.config.is_target(label),
                n,
                x.as_ptr().cast(),
                dy.as_ptr().cast(),
            )
        }
    }
    /// Observe one group of activations and upstream gradients.
    /// # Safety
    /// Both pointers must cover n contiguous rows of the configured input and
    /// output widths with the configured device and dtype, until stream completion.
    pub unsafe fn observe_raw(
        &mut self,
        id: usize,
        reference: bool,
        n: usize,
        x: *const c_void,
        dy: *const c_void,
    ) -> Result<()> {
        self.check(id, n, false)?;
        ensure!(!x.is_null() && !dy.is_null(), "null observation");
        // Host probes stay in FP64 so merged shards match a single pass exactly.
        if self.config.device == Device::Cpu {
            let site = &self.config.sites[id];
            let xs = std::slice::from_raw_parts(x.cast::<f32>(), n * site.input);
            let gs = std::slice::from_raw_parts(dy.cast::<f32>(), n * site.output);
            let mut value = 0f64;
            for row in 0..n {
                let xr = &xs[row * site.input..][..site.input];
                let gr = &gs[row * site.output..][..site.output];
                let xx = xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
                let gg = gr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
                value += xx * gg;
            }
            let divisor = site.input as f64 * site.output as f64 * n as f64;
            self.probes[id][usize::from(reference)] += value / divisor;
        } else {
            self.native.observe(id, reference, n, x, dy)?;
        }
        let a = &mut self.report.allocations[id];
        if reference {
            a.reference_calls += 1;
        } else {
            a.target_calls += 1;
        }
        Ok(())
    }

    fn init(&self, id: usize, a: &Allocation) -> Result<()> {
        self.native.init(
            id,
            &self.config.sites[id],
            a.rank,
            self.config.alpha / a.initial as f32,
            self.config.seed.wrapping_add(id as u64),
        )
    }

    /// Write only the adapter contribution. Add it to the frozen site's output.
    pub fn forward(&mut self, id: usize, x: &[f32], delta: &mut [f32]) -> Result<()> {
        let n = self.cpu_batch(id, x, delta.len(), true)?;
        unsafe {
            self.forward_raw(
                id,
                n,
                x.as_ptr().cast(),
                delta.as_mut_ptr().cast(),
                false,
                std::ptr::null_mut(),
            )
        }
    }
    /// Accumulate the update directly into a precomputed frozen output.
    pub fn forward_add(&mut self, id: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let n = self.cpu_batch(id, x, y.len(), true)?;
        unsafe {
            self.forward_raw(
                id,
                n,
                x.as_ptr().cast(),
                y.as_mut_ptr().cast(),
                true,
                std::ptr::null_mut(),
            )
        }
    }

    /// Write the adapter contribution or add it to a prefilled output.
    /// # Safety
    /// Provide disjoint, contiguous n-row input and writable output matrices
    /// matching the site, device and dtype. Keep them live until stream completion.
    /// When add is true, the destination must already be initialized.
    /// A non-null tape must hold n * rank writable elements in the same dtype.
    pub unsafe fn forward_raw(
        &self,
        id: usize,
        n: usize,
        x: *const c_void,
        delta: *mut c_void,
        add: bool,
        tape: *mut c_void,
    ) -> Result<()> {
        self.check(id, n, true)?;
        ensure!(!x.is_null() && !delta.is_null(), "null forward buffer");
        self.native.forward(id, n, x, delta, add, tape)
    }

    /// Accumulate the adapter gradients and optionally write its input gradient.
    /// The caller controls loss averaging across microbatches.
    pub fn backward(
        &mut self,
        id: usize,
        x: &[f32],
        dy: &[f32],
        dx: Option<&mut [f32]>,
    ) -> Result<()> {
        let n = self.cpu_batch(id, x, dy.len(), true)?;
        ensure!(
            dx.as_ref().is_none_or(|v| v.len() == x.len()),
            "input gradient shape mismatch"
        );
        unsafe {
            self.backward_raw(
                id,
                n,
                x.as_ptr().cast(),
                dy.as_ptr().cast(),
                dx.map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast()),
                std::ptr::null(),
            )
        }
    }
    /// Accumulate gradients from device buffers.
    /// # Safety
    /// The input and upstream pointers must satisfy the observe_raw contract.
    /// dx must be null or a disjoint writable buffer shaped like x, live until
    /// stream completion.
    /// Pass null to recompute or the unchanged forward tape for this call.
    pub unsafe fn backward_raw(
        &mut self,
        id: usize,
        n: usize,
        x: *const c_void,
        dy: *const c_void,
        dx: *mut c_void,
        tape: *const c_void,
    ) -> Result<()> {
        self.check(id, n, true)?;
        ensure!(
            self.report.step < self.config.steps,
            "configured training steps exhausted"
        );
        ensure!(!x.is_null() && !dy.is_null(), "null backward input");
        self.native.backward(id, n, x, dy, dx, tape)?;
        if !self.updates[id].pending() {
            let count = self.report.allocations[id].optimizer_steps;
            self.updates[id] = Update::new(&self.config, count + 1);
        }
        self.dirty = true;
        Ok(())
    }

    pub fn step(&mut self) -> Result<&Report> {
        ensure!(
            !self.failed && self.dirty,
            "step needs a successful backward"
        );
        self.failed = true;
        let next = self.report.step + 1;
        let cut = self.config.cut(
            next,
            self.report.initial_rank_sum,
            self.report.target_rank_sum,
        );
        let mut scores =
            cut.map(|_| vec![0.; self.report.allocations.iter().map(|a| a.rank).sum()]);
        self.native.step(&self.updates, scores.as_deref_mut())?;
        for (update, a) in self.updates.iter_mut().zip(&mut self.report.allocations) {
            if update.pending() {
                a.optimizer_steps += 1;
                *update = Update::default();
            }
        }
        if let (Some((budget, compact)), Some(scores)) = (cut, scores) {
            self.prune(scores, budget, compact)?;
        }
        self.dirty = false;
        self.failed = false;
        self.report.step = next;
        Ok(&self.report)
    }
    fn prune(&mut self, scores: Vec<f32>, budget: usize, compact: bool) -> Result<()> {
        ensure!(
            scores.iter().all(|s| s.is_finite()),
            "nonfinite AdaLoRA score"
        );
        let mut items = Vec::with_capacity(scores.len());
        for (id, a) in self.report.allocations.iter().enumerate() {
            for j in 0..a.rank {
                items.push((scores[items.len()], j, id));
            }
        }
        // Stable tie break distributes equal scores across sites first.
        items.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut keep = vec![vec![]; self.config.sites.len()];
        for (_, j, id) in items.into_iter().take(budget) {
            keep[id].push(j as i32);
        }
        for (id, indices) in keep.iter_mut().enumerate() {
            let a = &mut self.report.allocations[id];
            indices.sort_unstable();
            if indices.len() != a.rank {
                self.native.prune(id, indices, compact)?;
            }
            a.kept_at_last_cut = indices.len();
            if compact {
                a.rank = indices.len();
            }
        }
        Ok(())
    }
}
