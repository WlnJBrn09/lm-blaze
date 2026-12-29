//! Pack only adapter gradients for an external data-parallel collective.
//! Call before step, after all local backward calls. One flag per candidate
//! distinguishes a routed expert with a zero gradient from an unused expert.
use crate::{Device, Engine, Update};
use anyhow::{ensure, Result};

impl Engine {
    /// Number of FP32 elements in the current gradient packet. Recheck after compaction.
    pub fn gradient_len(&self) -> Result<usize> {
        ensure!(
            !self.failed
                && self.report.initial_rank_sum > 0
                && self.report.step < self.config.steps,
            "gradient exchange requires a selected training engine"
        );
        Ok(self
            .report
            .allocations
            .iter()
            .zip(&self.config.sites)
            .map(|(a, s)| a.rank * (s.input + s.output + 1))
            .sum())
    }
    /// Copy local CPU gradients and 0/1 participation flags. A worker may
    /// produce all zeros when no selected expert received any of its tokens.
    pub fn pack_gradients(&self, data: &mut [f32], used: &mut [u8]) -> Result<()> {
        ensure!(
            self.config.device == Device::Cpu,
            "use raw buffers for CUDA"
        );
        unsafe { self.pack_gradients_raw(data.as_mut_ptr(), data.len(), used) }
    }
    /// Replace local gradients by an externally averaged packet. Combine flags
    /// by logical OR (or max), never by averaging.
    pub fn replace_gradients(&mut self, data: &[f32], used: &[u8]) -> Result<()> {
        ensure!(
            self.config.device == Device::Cpu,
            "use raw buffers for CUDA"
        );
        unsafe { self.replace_gradients_raw(data.as_ptr(), data.len(), used) }
    }
    /// # Safety
    /// Data must be a writable aligned FP32 buffer of len elements on the
    /// configured device, disjoint from used, live through stream completion.
    pub unsafe fn pack_gradients_raw(
        &self,
        data: *mut f32,
        len: usize,
        used: &mut [u8],
    ) -> Result<()> {
        ensure!(
            len == self.gradient_len()? && !data.is_null() && used.len() == self.updates.len(),
            "wrong gradient packet shape"
        );
        for (flag, update) in used.iter_mut().zip(&self.updates) {
            *flag = u8::from(update.pending());
        }
        self.native.gradients(data, used, false)
    }
    /// # Safety
    /// Data must contain len aligned FP32 elements on the configured device,
    /// live through stream completion. Supply the same ordered site layout and
    /// rank vector used for packing.
    pub unsafe fn replace_gradients_raw(
        &mut self,
        data: *const f32,
        len: usize,
        used: &[u8],
    ) -> Result<()> {
        ensure!(
            len == self.gradient_len()? && !data.is_null() && used.len() == self.updates.len(),
            "wrong gradient packet shape"
        );
        ensure!(
            used.contains(&1),
            "no worker produced any adapter gradients"
        );
        for (id, &flag) in used.iter().enumerate() {
            ensure!(
                match flag {
                    0 => !self.updates[id].pending(),
                    1 => self.report.allocations[id].rank > 0,
                    _ => false,
                },
                "inconsistent participation flag for site {id}"
            );
        }
        self.failed = true;
        self.native.gradients(data.cast_mut(), used, true)?;
        for (id, &flag) in used.iter().enumerate() {
            if flag != 0 && !self.updates[id].pending() {
                self.updates[id] = Update::new(
                    &self.config,
                    self.report.allocations[id].optimizer_steps + 1,
                );
            }
        }
        self.failed = false;
        self.dirty = true;
        Ok(())
    }
}
