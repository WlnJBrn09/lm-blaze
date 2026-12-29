use crate::{Config, Device, Engine, Report};
use anyhow::{ensure, Context, Result};
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use serde_json::json;
use std::{
    collections::{BTreeMap, HashMap},
    ffi::c_void,
    fs,
    path::Path,
};
use tempfile::{tempdir_in, NamedTempFile};

const KEY: &str = "blaze.v2";
fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Check that ranks and the last cut agree with the configured schedule.
fn validate_schedule(cfg: &Config, report: &Report) -> Result<()> {
    let initial = report.initial_rank_sum;
    let target = report.target_rank_sum;
    let end = cfg.steps - cfg.final_steps;
    let mut last_cut = None;
    if initial > target {
        if report.step >= end {
            last_cut = Some(end);
        } else if report.step > cfg.warmup {
            let intervals = (report.step - cfg.warmup) / cfg.interval;
            if intervals > 0 {
                last_cut = Some(cfg.warmup + intervals * cfg.interval);
            }
        }
    }
    let (budget, compact, cut_made) = match last_cut {
        None => (initial, false, false),
        Some(step) if step == end => (target, true, true),
        Some(step) => {
            let remain = (end - step) as f64 / (end - cfg.warmup) as f64;
            let kept = target + ((initial - target) as f64 * remain.powi(3)).round() as usize;
            (kept, !cfg.regrow, true)
        }
    };
    let mut kept_total = 0usize;
    for a in &report.allocations {
        ensure!(
            a.kept_at_last_cut <= a.initial
                && a.kept_at_last_cut <= a.rank
                && if cut_made {
                    if compact {
                        a.rank == a.kept_at_last_cut
                    } else {
                        a.rank == a.initial
                    }
                } else {
                    a.rank == a.initial && a.kept_at_last_cut == a.initial
                },
            "checkpoint schedule mismatch"
        );
        kept_total += a.kept_at_last_cut;
    }
    ensure!(kept_total == budget, "checkpoint schedule mismatch");
    Ok(())
}

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;
fn write(path: &Path, data: &Tensors, metadata: HashMap<String, String>) -> Result<()> {
    ensure!(
        cfg!(target_endian = "little"),
        "safetensors requires little-endian host"
    );
    let views = data
        .iter()
        .map(|(name, shape, v)| {
            Ok((
                name,
                TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(v))?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    serialize_to_file(views, Some(metadata), path)?;
    Ok(())
}

impl Engine {
    fn state(&self, id: usize) -> Result<Vec<f32>> {
        ensure!(
            !self.failed && !self.dirty,
            "only save between completed steps"
        );
        let site = &self.config.sites[id];
        let mut state = vec![0.; 5 * self.rank(id)? * (site.input + site.output + 1)];
        self.native.snapshot(id, &mut state, false)?;
        ensure!(
            state.iter().all(|v| v.is_finite()),
            "nonfinite state at {}",
            site.name
        );
        Ok(state)
    }

    /// Save all weights, Adam moments, importance statistics and the schedule.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        ensure!(self.report.initial_rank_sum > 0, "select before saving");
        let path = path.as_ref();
        let mut data = vec![];
        for (id, a) in self.report.allocations.iter().enumerate() {
            if a.rank == 0 {
                continue;
            }
            let state = self.state(id)?;
            data.push((format!("site.{id}"), vec![5, state.len() / 5], state));
        }
        let meta = serde_json::to_string(&(&self.config, &self.report))?;
        let file = NamedTempFile::new_in(parent(path))?;
        write(file.path(), &data, HashMap::from([(KEY.to_string(), meta)]))?;
        file.as_file().sync_all()?;
        file.persist(path)?;
        Ok(())
    }
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        unsafe { Self::load_on_stream(path.as_ref(), device, std::ptr::null_mut()) }
    }
    /// Restore to a caller-supplied stream.
    /// # Safety
    /// As for on_stream, keep the stream alive and device current until drop.
    pub unsafe fn load_on_stream(path: &Path, device: Device, stream: *mut c_void) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "safetensors requires little-endian host"
        );
        let bytes = fs::read(path)?;
        let (_, meta) = SafeTensors::read_metadata(&bytes)?;
        let metadata = meta
            .metadata()
            .as_ref()
            .context("missing Blaze checkpoint metadata")?;
        let is_v2 = metadata.contains_key(KEY);
        let raw = metadata
            .get(KEY)
            .or_else(|| metadata.get("blaze.v1"))
            .context("missing Blaze checkpoint metadata")?;
        let (mut cfg, mut report): (Config, Report) = serde_json::from_str(raw)?;
        if !is_v2 {
            // v1 updated every active site even without a backward call.
            for a in &mut report.allocations {
                if a.initial != 0 {
                    a.optimizer_steps = report.step;
                }
            }
        }
        cfg.device = device;
        cfg.validate()?;
        ensure!(
            report.domain == cfg.domain()
                && report.step <= cfg.steps
                && report.allocations.len() == cfg.sites.len(),
            "checkpoint config mismatch"
        );
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mut initial = 0;
        let mut rank = 0;
        let mut active = 0;
        for (id, (site, a)) in cfg.sites.iter().zip(&report.allocations).enumerate() {
            ensure!(
                (a.initial == 0 || a.initial == site.capacity(cfg.initial_rank))
                    && a.optimizer_steps <= report.step
                    && (a.initial > 0 || a.optimizer_steps == 0)
                    && a.rank <= a.initial
                    && a.kept_at_last_cut <= a.rank,
                "invalid ranks in checkpoint"
            );
            initial += a.initial;
            rank += a.rank;
            if a.rank == 0 {
                continue;
            }
            active += 1;
            let t = tensors.tensor(&format!("site.{id}"))?;
            ensure!(
                t.dtype() == Dtype::F32
                    && t.shape() == [5, a.rank * (site.input + site.output + 1)],
                "malformed state for {}",
                site.name
            );
        }
        ensure!(
            active == tensors.len()
                && initial == report.initial_rank_sum
                && report.target_rank_sum == cfg.budget.unwrap_or(initial.div_ceil(2))
                && report.target_rank_sum > 0
                && rank >= report.target_rank_sum
                && (report.step < cfg.steps - cfg.final_steps || rank == report.target_rank_sum),
            "invalid checkpoint budget"
        );
        if is_v2 {
            validate_schedule(&cfg, &report)?;
        }
        let mut engine = Self::on_stream(cfg, stream)?;
        for (id, a) in report.allocations.iter().enumerate() {
            if a.rank == 0 {
                continue;
            }
            let t = tensors.tensor(&format!("site.{id}"))?;
            let mut values: Vec<f32> = t
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite checkpoint tensor"
            );
            engine.init(id, a)?;
            engine.native.snapshot(id, &mut values, true)?;
        }
        engine.report = report;
        Ok(engine)
    }

    /// Convert to a PEFT LoRA directory. Fold gate and fixed scale into B.
    pub fn export(&self, path: impl AsRef<Path>, base: &str) -> Result<()> {
        let path = path.as_ref();
        ensure!(self.report.initial_rank_sum > 0, "select before exporting");
        ensure!(!path.exists(), "export destination already exists");
        let mut data = vec![];
        let mut patterns = BTreeMap::new();
        let mut targets = vec![];
        // PEFT expects one pair per physical module. Stack the A rows of
        // selected slices and scatter their B columns into the full output.
        let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (id, site) in self.config.sites.iter().enumerate() {
            if self.report.allocations[id].rank > 0 {
                groups.entry(site.projection().0).or_default().push(id);
            }
        }
        for (module, ids) in groups {
            let first = &self.config.sites[ids[0]];
            let width = first.projection().2;
            let r: usize = ids.iter().map(|&id| self.report.allocations[id].rank).sum();
            let mut down = Vec::new();
            down.try_reserve_exact(r * first.input)
                .context("export A allocation")?;
            let mut b = Vec::new();
            b.try_reserve_exact(width * r)
                .context("export B allocation")?;
            b.resize(width * r, 0.);
            let mut col = 0;
            for id in ids {
                let s = &self.config.sites[id];
                let a = &self.report.allocations[id];
                let start = s.projection().1;
                let state = self.state(id)?;
                let count = a.rank;
                down.extend_from_slice(&state[..count * s.input]);
                let up = &state[count * s.input..count * (s.input + s.output)];
                let gate = &state[count * (s.input + s.output)..];
                let scale = self.config.alpha / a.initial as f32;
                for j in 0..count {
                    for i in 0..s.output {
                        b[(start + i) * r + col + j] = up[j * s.output + i] * gate[j] * scale;
                    }
                }
                col += count;
            }
            ensure!(
                b.iter().all(|v| v.is_finite()),
                "overflow exporting {module}"
            );
            let name = format!("base_model.model.{module}");
            data.push((format!("{name}.lora_A.weight"), vec![r, first.input], down));
            data.push((format!("{name}.lora_B.weight"), vec![width, r], b));
            let mut escaped = String::new();
            for c in module.chars() {
                if r"\.^$|()[]{}*+?".contains(c) {
                    escaped.push('\\');
                }
                escaped.push(c);
            }
            patterns.insert(format!("^{escaped}"), r);
            targets.push(escaped);
        }
        let cfg = json!({"peft_type":"LORA","base_model_name_or_path":base,"inference_mode":true,
            "target_modules":format!("^(?:{})$",targets.join("|")),"r":1,"lora_alpha":1,
            "rank_pattern":patterns,"alpha_pattern":patterns,"bias":"none","lora_dropout":0.});
        let staging = tempdir_in(parent(path))?;
        fs::write(
            staging.path().join("adapter_config.json"),
            serde_json::to_vec_pretty(&cfg)?,
        )?;
        write(
            &staging.path().join("adapter_model.safetensors"),
            &data,
            HashMap::from([("format".to_string(), "pt".to_string())]),
        )?;
        fs::rename(staging.path(), path)?;
        Ok(())
    }
}
