//! C ABI. Raw pointers are borrowed for the call (or the stream duration for
//! CUDA tensors). See include/lm_blaze.h for the caller's responsibilities.
use crate::{Device, Engine};
use anyhow::{bail, ensure, Context, Result};
use std::{
    cell::RefCell,
    ffi::{c_char, c_void, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    ptr,
};

struct Handle {
    engine: Engine,
    info: CString,
}
thread_local! { static ERROR:RefCell<CString>=RefCell::default(); }
fn run<T>(failure: T, f: impl FnOnce() -> Result<T>) -> T {
    let result = catch_unwind(AssertUnwindSafe(f));
    let message = match result {
        Ok(Ok(value)) => return value,
        Ok(Err(err)) => format!("{err:#}"),
        Err(_) => "Rust panic in Blaze".to_owned(),
    };
    ERROR.with(|e| *e.borrow_mut() = CString::new(message.replace('\0', "?")).unwrap());
    failure
}

unsafe fn string<'a>(s: *const c_char) -> Result<&'a str> {
    ensure!(!s.is_null(), "null string");
    Ok(CStr::from_ptr(s).to_str()?)
}
fn handle(engine: Engine) -> *mut Handle {
    Box::into_raw(Box::new(Handle {
        engine,
        info: CString::default(),
    }))
}
unsafe fn with(p: *mut Handle, f: impl FnOnce(&mut Engine) -> Result<i32>) -> i32 {
    run(-1, || f(&mut p.as_mut().context("null engine")?.engine))
}

#[no_mangle]
extern "C" fn blaze_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}
#[no_mangle]
unsafe extern "C" fn blaze_new(config: *const c_char, stream: *mut c_void) -> *mut Handle {
    run(ptr::null_mut(), || {
        Ok(handle(Engine::on_stream(
            serde_json::from_str(string(config)?)?,
            stream,
        )?))
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_load(
    path: *const c_char,
    device: i32,
    stream: *mut c_void,
) -> *mut Handle {
    run(ptr::null_mut(), || {
        let device = match device {
            0 => Device::Cpu,
            1 => Device::CudaF32,
            2 => Device::CudaBf16,
            _ => bail!("unknown device"),
        };
        Ok(handle(Engine::load_on_stream(
            Path::new(string(path)?),
            device,
            stream,
        )?))
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_free(p: *mut Handle) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}
#[no_mangle]
unsafe extern "C" fn blaze_info(p: *mut Handle) -> *const c_char {
    run(ptr::null(), || {
        let h = p.as_mut().context("null engine")?;
        h.info = CString::new(serde_json::to_vec(
            &serde_json::json!({"config":h.engine.config(),"report":h.engine.report()}),
        )?)?;
        Ok(h.info.as_ptr())
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_calibration(p: *mut Handle) -> *const c_char {
    run(ptr::null(), || {
        let h = p.as_mut().context("null engine")?;
        h.info = CString::new(serde_json::to_vec(&h.engine.calibration()?)?)?;
        Ok(h.info.as_ptr())
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_select_from(p: *mut Handle, profile: *const c_char) -> i32 {
    with(p, |e| {
        e.select_from(&serde_json::from_str(string(profile)?)?)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_is_target(p: *mut Handle, label: *const c_char) -> i32 {
    with(p, |e| Ok(e.config().is_target(string(label)?) as i32))
}
#[no_mangle]
unsafe extern "C" fn blaze_rank(p: *mut Handle, id: usize) -> i32 {
    with(p, |e| Ok(e.rank(id)? as i32))
}
#[no_mangle]
unsafe extern "C" fn blaze_observe(
    p: *mut Handle,
    id: usize,
    reference: i32,
    n: usize,
    x: *const c_void,
    dy: *const c_void,
) -> i32 {
    with(p, |e| {
        ensure!(matches!(reference, 0 | 1), "reference must be 0 or 1");
        e.observe_raw(id, reference != 0, n, x, dy)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_token_loss(
    p: *mut Handle,
    tokens: *const crate::loss::TokenBatch,
) -> i32 {
    with(p, |e| {
        e.token_loss_raw(tokens.as_ref().context("null token batch")?)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_select(p: *mut Handle) -> i32 {
    with(p, |e| {
        e.select()?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_forward(
    p: *mut Handle,
    id: usize,
    n: usize,
    x: *const c_void,
    y: *mut c_void,
    tape: *mut c_void,
) -> i32 {
    with(p, |e| {
        e.forward_raw(id, n, x, y, false, tape)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_forward_add(
    p: *mut Handle,
    id: usize,
    n: usize,
    x: *const c_void,
    y: *mut c_void,
    tape: *mut c_void,
) -> i32 {
    with(p, |e| {
        e.forward_raw(id, n, x, y, true, tape)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_backward(
    p: *mut Handle,
    id: usize,
    n: usize,
    x: *const c_void,
    dy: *const c_void,
    dx: *mut c_void,
    tape: *const c_void,
) -> i32 {
    with(p, |e| {
        e.backward_raw(id, n, x, dy, dx, tape)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_select_pooled(p: *mut Handle, profile: *const c_char) -> i32 {
    with(p, |e| {
        e.select_pooled(&serde_json::from_str(string(profile)?)?)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_gradient_len(p: *mut Handle) -> i64 {
    run(-1, || {
        Ok(p.as_ref().context("null engine")?.engine.gradient_len()? as i64)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_pack_gradients(
    p: *mut Handle,
    data: *mut f32,
    len: usize,
    flags: *mut u8,
    count: usize,
) -> i32 {
    with(p, |e| {
        ensure!(
            count == e.config().sites.len() && !flags.is_null(),
            "invalid flag array"
        );
        e.pack_gradients_raw(data, len, std::slice::from_raw_parts_mut(flags, count))?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_replace_gradients(
    p: *mut Handle,
    data: *const f32,
    len: usize,
    flags: *const u8,
    count: usize,
) -> i32 {
    with(p, |e| {
        ensure!(
            count == e.config().sites.len() && !flags.is_null(),
            "invalid flag array"
        );
        e.replace_gradients_raw(data, len, std::slice::from_raw_parts(flags, count))?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_step(p: *mut Handle) -> i32 {
    with(p, |e| {
        e.step()?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_sync(p: *mut Handle) -> i32 {
    with(p, |e| {
        e.synchronize()?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_save(p: *mut Handle, path: *const c_char) -> i32 {
    with(p, |e| {
        e.save(string(path)?)?;
        Ok(0)
    })
}
#[no_mangle]
unsafe extern "C" fn blaze_export(p: *mut Handle, path: *const c_char, base: *const c_char) -> i32 {
    with(p, |e| {
        e.export(string(path)?, string(base)?)?;
        Ok(0)
    })
}
