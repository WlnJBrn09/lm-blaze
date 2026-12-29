use crate::{Config, Site};
use anyhow::{bail, Result};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;

type Ptr = *mut c_void;
type Input = *const c_void;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Update {
    lr: f32,
    correction1: f32,
    correction2: f32,
    orthogonal: f32,
}

impl Update {
    pub fn pending(self) -> bool {
        self.lr != 0.
    }
    pub fn new(cfg: &Config, step: usize) -> Self {
        Self {
            lr: cfg.lr,
            correction1: 1. / (1. - 0.9f64.powi(step as i32)) as f32,
            correction2: 1. / (1. - 0.999f64.powi(step as i32)) as f32,
            // The initial rows are orthonormal. Applying the tiny roundoff
            // residual here would let Adam move A/B before the gates open.
            orthogonal: if step == 1 { 0. } else { cfg.orthogonal },
        }
    }
}

extern "C" {
    fn kernel_error() -> *const c_char;
    fn kernel_new(out: *mut Ptr, n: i32, device: i32, stream: Ptr) -> i32;
    fn kernel_free(b: Ptr);
    fn kernel_init(b: Ptr, id: i32, d: i32, o: i32, r: i32, scale: f32, seed: u64) -> i32;
    fn kernel_observe(b: Ptr, id: i32, group: i32, n: i32, x: Input, dy: Input) -> i32;
    fn kernel_loss(b: Ptr, batch: *const crate::loss::TokenBatch) -> i32;
    fn kernel_profile(b: Ptr, host: *mut f32) -> i32;
    fn kernel_forward(b: Ptr, id: i32, n: i32, x: Input, delta: Ptr, add: bool, tape: Ptr) -> i32;
    fn kernel_backward(b: Ptr, id: i32, n: i32, x: Input, dy: Input, dx: Ptr, tape: Input) -> i32;
    fn kernel_gradients(b: Ptr, packet: *mut f32, used: *const u8, restore: bool) -> i32;
    fn kernel_step(b: Ptr, u: *const Update, scores: *mut f32) -> i32;
    fn kernel_prune(b: Ptr, id: i32, n: i32, keep: *const i32, compact: bool) -> i32;
    fn kernel_snapshot(b: Ptr, id: i32, host: *mut f32, restore: bool) -> i32;
    fn kernel_sync(b: Ptr) -> i32;
}

fn checked(rc: i32) -> Result<()> {
    if rc != 0 {
        bail!(
            "native backend: {}",
            unsafe { CStr::from_ptr(kernel_error()) }.to_string_lossy()
        );
    }
    Ok(())
}

pub(crate) struct Native(Ptr);
impl Drop for Native {
    fn drop(&mut self) {
        unsafe { kernel_free(self.0) }
    }
}
impl Native {
    pub fn new(cfg: &Config, stream: Ptr) -> Result<Self> {
        let mut p = ptr::null_mut();
        checked(unsafe { kernel_new(&mut p, cfg.sites.len() as i32, cfg.device as i32, stream) })?;
        let native = Self(p);
        for (id, site) in cfg.sites.iter().enumerate() {
            native.init(id, site, 0, 0., 0)?;
        }
        Ok(native)
    }
    pub fn init(&self, id: usize, s: &Site, r: usize, scale: f32, seed: u64) -> Result<()> {
        checked(unsafe {
            kernel_init(
                self.0,
                id as i32,
                s.input as i32,
                s.output as i32,
                r as i32,
                scale,
                seed,
            )
        })
    }
    pub unsafe fn observe(
        &self,
        id: usize,
        reference: bool,
        n: usize,
        x: Input,
        dy: Input,
    ) -> Result<()> {
        checked(kernel_observe(
            self.0,
            id as i32,
            reference as i32,
            n as i32,
            x,
            dy,
        ))
    }
    pub unsafe fn loss(&self, batch: &crate::loss::TokenBatch) -> Result<()> {
        checked(kernel_loss(self.0, batch))
    }
    pub fn profile(&self, n: usize) -> Result<Vec<f32>> {
        let mut host = vec![0.; 2 * n];
        checked(unsafe { kernel_profile(self.0, host.as_mut_ptr()) })?;
        Ok(host)
    }
    pub unsafe fn forward(
        &self,
        id: usize,
        n: usize,
        x: Input,
        delta: Ptr,
        add: bool,
        tape: Ptr,
    ) -> Result<()> {
        checked(kernel_forward(
            self.0, id as i32, n as i32, x, delta, add, tape,
        ))
    }
    pub unsafe fn backward(
        &self,
        id: usize,
        n: usize,
        x: Input,
        dy: Input,
        dx: Ptr,
        tape: Input,
    ) -> Result<()> {
        checked(kernel_backward(
            self.0, id as i32, n as i32, x, dy, dx, tape,
        ))
    }
    pub unsafe fn gradients(&self, packet: *mut f32, used: &[u8], restore: bool) -> Result<()> {
        checked(kernel_gradients(self.0, packet, used.as_ptr(), restore))
    }
    pub fn step(&self, updates: &[Update], scores: Option<&mut [f32]>) -> Result<()> {
        checked(unsafe {
            kernel_step(
                self.0,
                updates.as_ptr(),
                scores.map_or(ptr::null_mut(), |s| s.as_mut_ptr()),
            )
        })
    }
    pub fn prune(&self, id: usize, keep: &[i32], compact: bool) -> Result<()> {
        checked(unsafe {
            kernel_prune(self.0, id as i32, keep.len() as i32, keep.as_ptr(), compact)
        })
    }
    pub fn snapshot(&self, id: usize, state: &mut [f32], restore: bool) -> Result<()> {
        checked(unsafe { kernel_snapshot(self.0, id as i32, state.as_mut_ptr(), restore) })
    }
    pub fn sync(&self) -> Result<()> {
        checked(unsafe { kernel_sync(self.0) })
    }
}
