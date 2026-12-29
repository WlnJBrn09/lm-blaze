use crate::ops::{add, product, swiglu, swiglu_backward, Attention, Norm, Qkv};
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use lm_blaze::{loss, Engine, Site};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::Path,
};

#[derive(Deserialize)]
struct Spec {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    num_hidden_layers: usize,
    hidden_act: String,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    rope_scaling: Option<serde_json::Value>,
    rope_parameters: Option<serde_json::Value>,
    vocab_size: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    rope_interleaved: bool,
    sliding_window: Option<usize>,
    use_sliding_window: Option<bool>,
    max_window_layers: Option<usize>,
    layer_types: Option<Vec<String>>,
}
fn default_rope(value: &Option<serde_json::Value>) -> bool {
    match value {
        None => true,
        Some(serde_json::Value::Object(map)) => {
            let mut declared = false;
            for (key, v) in map {
                if key != "rope_type" && key != "type" || v.as_str() != Some("default") {
                    return false;
                }
                declared = true;
            }
            declared
        }
        Some(_) => false,
    }
}

impl Spec {
    fn attention(&self) -> Result<Attention> {
        ensure!(
            matches!(self.model_type.as_str(), "llama" | "mistral" | "qwen2"),
            "unsupported model_type, use a custom host for {}",
            self.model_type
        );
        ensure!(
            self.hidden_act == "silu"
                && !self.rope_interleaved
                && default_rope(&self.rope_scaling)
                && default_rope(&self.rope_parameters),
            "expected SiLU and default split-half RoPE"
        );
        let heads = self.num_attention_heads;
        let kv = self.num_key_value_heads.unwrap_or(heads);
        let d = self.hidden_size;
        ensure!(
            [
                heads,
                kv,
                d,
                self.intermediate_size,
                self.vocab_size,
                self.num_hidden_layers,
                self.max_position_embeddings
            ]
            .into_iter()
            .all(|v| v > 0 && v <= i32::MAX as usize)
                && heads.is_multiple_of(kv)
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.,
            "invalid model dimensions or RMS epsilon"
        );
        ensure!(
            self.head_dim.is_some() || d.is_multiple_of(heads),
            "invalid head width or RoPE base"
        );
        let dim = self.head_dim.unwrap_or(d / heads);
        let theta = self.rope_theta.unwrap_or(10_000.);
        ensure!(
            dim > 0
                && dim.is_multiple_of(2)
                && dim <= i32::MAX as usize / heads
                && theta.is_finite()
                && theta > 0.,
            "invalid head width or RoPE base"
        );
        let sliding = if let Some(types) = &self.layer_types {
            ensure!(
                types.len() == self.num_hidden_layers
                    && types
                        .iter()
                        .all(|s| s == "full_attention" || s == "sliding_attention"),
                "invalid attention layer types"
            );
            if types.iter().any(|s| s != &types[0]) {
                bail!("mixed attention windows require a custom host");
            }
            if types[0] == "sliding_attention" {
                Some(
                    self.sliding_window
                        .context("sliding attention requires sliding_window")?,
                )
            } else {
                None
            }
        } else {
            match self.model_type.as_str() {
                "mistral" => self.sliding_window,
                "qwen2" => match self
                    .sliding_window
                    .filter(|_| self.use_sliding_window.unwrap_or(false))
                {
                    Some(window) => {
                        let first_sliding = self.max_window_layers.unwrap_or(28);
                        if first_sliding == 0 {
                            Some(window)
                        } else if first_sliding >= self.num_hidden_layers {
                            None
                        } else {
                            bail!("mixed attention windows require a custom host");
                        }
                    }
                    None => None,
                },
                _ => None,
            }
        };
        ensure!(sliding != Some(0), "invalid sliding window");
        Ok(Attention {
            heads,
            kv,
            dim,
            theta,
            window: sliding.unwrap_or(self.max_position_embeddings),
        })
    }
}

struct Weights(HashMap<String, (Vec<usize>, Vec<f32>)>);
impl Weights {
    fn read(dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let files = if index.is_file() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let index: Index = serde_json::from_slice(&fs::read(index)?)?;
            index.weight_map.into_values().collect::<BTreeSet<_>>()
        } else if dir.join("model.safetensors").is_file() {
            BTreeSet::from(["model.safetensors".to_string()])
        } else {
            let mut shards = BTreeSet::new();
            for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
                let name = entry?.file_name();
                if let Some(name) = name.to_str() {
                    if name.ends_with(".safetensors") {
                        shards.insert(name.to_owned());
                    }
                }
            }
            ensure!(
                !shards.is_empty(),
                "missing model.safetensors or sharded weights"
            );
            shards
        };
        let mut data = HashMap::new();
        for file in files {
            ensure!(
                Path::new(&file)
                    .file_name()
                    .is_some_and(|name| name == file.as_str())
                    && file.ends_with(".safetensors"),
                "invalid shard filename"
            );
            let bytes = fs::read(dir.join(&file)).with_context(|| format!("reading {file}"))?;
            for (name, view) in SafeTensors::deserialize(&bytes)?.tensors() {
                let values: Vec<f32> = match view.dtype() {
                    Dtype::F32 => view
                        .data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| f32::from_le_bytes(*v))
                        .collect(),
                    Dtype::F16 => view
                        .data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| f16::from_le_bytes(*v).to_f32())
                        .collect(),
                    Dtype::BF16 => view
                        .data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| f32::from_bits(u32::from(u16::from_le_bytes(*v)) << 16))
                        .collect(),
                    other => anyhow::bail!("unsupported {other:?} weight {name}"),
                };
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "nonfinite weight {name}"
                );
                ensure!(
                    data.insert(name, (view.shape().to_vec(), values)).is_none(),
                    "duplicate weight across shards"
                );
            }
        }
        Ok(Self(data))
    }
    fn take(&mut self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (actual, values) = self
            .0
            .remove(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            actual == shape,
            "{key} shape {actual:?}, expected {shape:?}"
        );
        Ok(values)
    }
    fn norm(&mut self, key: &str, cfg: &Spec) -> Result<Norm> {
        Ok(Norm {
            weight: self.take(key, &[cfg.hidden_size])?,
            eps: cfg.rms_norm_eps,
        })
    }
}

#[derive(Copy, Clone, PartialEq)]
pub enum Mode {
    Probe,
    Train,
    Evaluate,
}

struct Projection {
    id: usize,
    d: usize,
    o: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}
impl Projection {
    fn forward(&self, engine: &mut Engine, x: &[f32], mode: Mode) -> Result<Vec<f32>> {
        let mut y = product(x, &self.weight, self.d, self.o, true);
        if let Some(bias) = &self.bias {
            for row in y.chunks_exact_mut(self.o) {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        }
        if mode != Mode::Probe && engine.rank(self.id)? != 0 {
            engine.forward_add(self.id, x, &mut y)?;
        }
        Ok(y)
    }
    fn backward(
        &self,
        engine: &mut Engine,
        x: &[f32],
        dy: &[f32],
        probe: Option<&str>,
    ) -> Result<Vec<f32>> {
        let mut dx = product(dy, &self.weight, self.o, self.d, false);
        if let Some(label) = probe {
            engine.observe(self.id, label, x, dy)?;
        } else if engine.rank(self.id)? != 0 {
            let mut delta = vec![0.; x.len()];
            engine.backward(self.id, x, dy, Some(&mut delta))?;
            dx = add(dx, &delta);
        }
        Ok(dx)
    }
}

struct Layer {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
    before: Norm,
    after: Norm,
}
struct Tape {
    input: Vec<f32>,
    normalized: Vec<f32>,
    qkv: Qkv,
    context: Vec<f32>,
    residual: Vec<f32>,
    ffn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    mid: Vec<f32>,
}

impl Layer {
    fn forward(
        &self,
        engine: &mut Engine,
        attention: &Attention,
        input: Vec<f32>,
        mode: Mode,
    ) -> Result<(Vec<f32>, Tape)> {
        let normalized = self.before.apply(&input);
        let mut qkv = Qkv {
            q: self.q.forward(engine, &normalized, mode)?,
            k: self.k.forward(engine, &normalized, mode)?,
            v: self.v.forward(engine, &normalized, mode)?,
        };
        attention.rotate(&mut qkv, false);
        let context = attention.forward(&qkv);
        let residual = add(self.o.forward(engine, &context, mode)?, &input);
        let ffn = self.after.apply(&residual);
        let gate = self.gate.forward(engine, &ffn, mode)?;
        let up = self.up.forward(engine, &ffn, mode)?;
        let mid = swiglu(&gate, &up);
        let output = add(self.down.forward(engine, &mid, mode)?, &residual);
        Ok((
            output,
            Tape {
                input,
                normalized,
                qkv,
                context,
                residual,
                ffn,
                gate,
                up,
                mid,
            },
        ))
    }

    fn backward(
        &self,
        engine: &mut Engine,
        attention: &Attention,
        mut t: Tape,
        dy: Vec<f32>,
        probe: Option<&str>,
    ) -> Result<Vec<f32>> {
        let dm = self.down.backward(engine, &t.mid, &dy, probe)?;
        swiglu_backward(&mut t.gate, &mut t.up, &dm);
        let df = add(
            self.gate.backward(engine, &t.ffn, &t.gate, probe)?,
            &self.up.backward(engine, &t.ffn, &t.up, probe)?,
        );
        let dr = add(dy, &self.after.backward(&t.residual, df));
        let da = self.o.backward(engine, &t.context, &dr, probe)?;
        let grad = attention.backward(&t.qkv, &t.context, &da);
        let dn = add(
            add(
                self.q.backward(engine, &t.normalized, &grad.q, probe)?,
                &self.k.backward(engine, &t.normalized, &grad.k, probe)?,
            ),
            &self.v.backward(engine, &t.normalized, &grad.v, probe)?,
        );
        Ok(add(dr, &self.before.backward(&t.input, dn)))
    }
}

pub struct Decoder {
    pub sites: Vec<Site>,
    pub vocab: usize,
    pub max_len: usize,
    input: Vec<f32>,
    head: Option<Vec<f32>>,
    layers: Vec<Layer>,
    norm: Norm,
    attention: Attention,
}

impl Decoder {
    pub fn load(path: &Path) -> Result<Self> {
        let spec: Spec = serde_json::from_slice(&fs::read(path.join("config.json"))?)?;
        let attention = spec.attention()?;
        let mut weights = Weights::read(path)?;
        let d = spec.hidden_size;
        let vocab = spec.vocab_size;
        let input = weights.take("model.embed_tokens.weight", &[vocab, d])?;
        let head = if weights.0.contains_key("lm_head.weight") || !spec.tie_word_embeddings {
            Some(weights.take("lm_head.weight", &[vocab, d])?)
        } else {
            None
        };
        let norm = weights.norm("model.norm.weight", &spec)?;
        let mut sites = vec![];
        let mut layers = vec![];
        let q_width = attention.heads * attention.dim;
        let kv_width = attention.kv * attention.dim;
        let f = spec.intermediate_size;
        for i in 0..spec.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let mut projection = |name: &str, d: usize, o: usize| -> Result<Projection> {
                let name = format!("{prefix}.{name}");
                let id = sites.len();
                let weight = weights.take(&format!("{name}.weight"), &[o, d])?;
                let bias_name = format!("{name}.bias");
                let bias = if weights.0.contains_key(&bias_name) {
                    Some(weights.take(&bias_name, &[o])?)
                } else {
                    None
                };
                sites.push(Site::new(name, d, o));
                Ok(Projection {
                    id,
                    d,
                    o,
                    weight,
                    bias,
                })
            };
            layers.push(Layer {
                q: projection("self_attn.q_proj", d, q_width)?,
                k: projection("self_attn.k_proj", d, kv_width)?,
                v: projection("self_attn.v_proj", d, kv_width)?,
                o: projection("self_attn.o_proj", q_width, d)?,
                gate: projection("mlp.gate_proj", d, f)?,
                up: projection("mlp.up_proj", d, f)?,
                down: projection("mlp.down_proj", f, d)?,
                before: weights.norm(&format!("{prefix}.input_layernorm.weight"), &spec)?,
                after: weights.norm(&format!("{prefix}.post_attention_layernorm.weight"), &spec)?,
            });
        }
        if let Some(name) = weights.0.keys().next() {
            anyhow::bail!("unexpected tensor {name}, check decoder compatibility");
        }
        Ok(Self {
            sites,
            vocab,
            max_len: spec.max_position_embeddings,
            input,
            head,
            layers,
            norm,
            attention,
        })
    }

    pub fn run(
        &self,
        engine: &mut Engine,
        rows: &[&crate::Record],
        mode: Mode,
        accumulate: usize,
    ) -> Result<f32> {
        let row = rows[0];
        debug_assert!(rows.iter().all(|r| r.same_input(row)));
        let d = self.norm.weight.len();
        let n = row.prompt.len() + row.completion.len() - 1;
        let count = row.completion.len();
        let first = (row.prompt.len() - 1) * d;
        let mut x = Vec::with_capacity(n * d);
        for &id in row.prompt.iter().chain(&row.completion).take(n) {
            x.extend_from_slice(&self.input[id * d..(id + 1) * d]);
        }
        // Only keep activations starting at the earliest trainable layer.
        let start = match mode {
            Mode::Probe => 0,
            Mode::Evaluate => self.layers.len(),
            Mode::Train => {
                engine
                    .report()
                    .allocations
                    .iter()
                    .position(|a| a.rank != 0)
                    .context("no active sites")?
                    / 7
            }
        };
        let mut tape = vec![];
        for (i, layer) in self.layers.iter().enumerate() {
            let (y, cache) = layer.forward(engine, &self.attention, x, mode)?;
            x = y;
            if i >= start {
                tape.push(cache);
            }
        }
        let hidden = self.norm.apply(&x[first..]);
        let full = self.head.as_ref().unwrap_or(&self.input);
        // Restrict a menu before projecting into the vocabulary. This avoids
        // both a dense logit tensor and its full-vocabulary backward product.
        let selected: Vec<f32>;
        let head = if let Some(ids) = &row.allowed_ids {
            selected = ids
                .iter()
                .flat_map(|&id| full[id * d..(id + 1) * d].iter().copied())
                .collect();
            &selected
        } else {
            full
        };
        let vocab = head.len() / d;
        let logits = product(&hidden, head, d, vocab, true);
        let mut grad = vec![0.; logits.len()];
        let mut extra = if rows.len() > 1 {
            vec![0.; logits.len()]
        } else {
            Vec::new()
        };
        let mut value = 0.;
        for (j, r) in rows.iter().enumerate() {
            let actions: Vec<usize>;
            let labels = if let Some(ids) = &r.allowed_ids {
                actions = r
                    .completion
                    .iter()
                    .map(|v| ids.iter().position(|x| x == v).unwrap())
                    .collect();
                &actions
            } else {
                &r.completion
            };
            let policy = r.old_logp.as_ref().map(|old| loss::Policy {
                old_logp: old,
                advantages: &r.advantages,
                clip: 0.2,
            });
            if j == 0 {
                value = loss::tokens(&logits, labels, policy, &mut grad)?;
            } else {
                value += loss::tokens(&logits, labels, policy, &mut extra)?;
                grad = add(grad, &extra);
            }
        }
        if mode == Mode::Evaluate {
            return Ok(value);
        }
        let probe = (mode == Mode::Probe).then_some(row.domain.as_str());
        let scale = if probe.is_some() {
            count as f32
        } else {
            1. / accumulate as f32
        };
        for g in &mut grad {
            *g *= scale;
        }
        let mut dx = vec![0.; n * d];
        let tail = self
            .norm
            .backward(&x[first..], product(&grad, head, vocab, d, false));
        dx[first..].copy_from_slice(&tail);
        for (layer, t) in self.layers[start..].iter().zip(tape).rev() {
            dx = layer.backward(engine, &self.attention, t, dx, probe)?;
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn attention(overrides: serde_json::Value) -> Result<Attention> {
        let mut value = json!({
            "model_type": "qwen2",
            "hidden_size": 32,
            "intermediate_size": 53,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "vocab_size": 64
        });
        for (key, v) in overrides.as_object().unwrap() {
            value[key] = v.clone();
        }
        serde_json::from_value::<Spec>(value)?.attention()
    }

    #[test]
    fn layer_types_override_config_sliding_flags() {
        // Qwen2 with max_window_layers >= depth is uniform full attention even
        // when use_sliding_window and sliding_window are set.
        let full = attention(json!({
            "use_sliding_window": true,
            "sliding_window": 3,
            "max_window_layers": 28,
            "layer_types": ["full_attention", "full_attention"]
        }))
        .unwrap();
        assert_eq!(full.window, 64);

        let sliding = attention(json!({
            "use_sliding_window": true,
            "sliding_window": 3,
            "max_window_layers": 0,
            "layer_types": ["sliding_attention", "sliding_attention"]
        }))
        .unwrap();
        assert_eq!(sliding.window, 3);

        let missing = attention(json!({
            "use_sliding_window": true,
            "sliding_window": 3,
            "max_window_layers": 1
        }));
        let error = missing.err().expect("mixed layers must be rejected");
        assert!(error.to_string().contains("mixed attention"));
    }

    #[test]
    fn llama_ignores_sliding_window_and_mistral_honors_it() {
        let llama = attention(json!({
            "model_type": "llama",
            "sliding_window": 3,
            "use_sliding_window": true
        }))
        .unwrap();
        assert_eq!(llama.window, 64);
        let mistral = attention(json!({
            "model_type": "mistral",
            "sliding_window": 3,
            "use_sliding_window": false
        }))
        .unwrap();
        assert_eq!(mistral.window, 3);
    }

    #[test]
    fn default_rope_scaling_is_accepted_but_scaled_rope_is_rejected() {
        let default = attention(json!({"rope_scaling": {"rope_type": "default"}})).unwrap();
        assert_eq!(default.theta, 10_000.);
        for scaling in [
            json!({"rope_type": "linear", "factor": 2.0}),
            json!({"rope_type": "dynamic", "factor": 2.0}),
            json!({"rope_type": "yarn", "factor": 2.0}),
            json!({"rope_type": "default", "factor": 2.0}),
        ] {
            assert!(attention(json!({"rope_scaling": scaling})).is_err());
        }
        assert!(attention(json!({"rope_parameters": {"rope_type": "llama3"}})).is_err());
    }
}
