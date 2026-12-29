//! One frozen policy head, two sampled actions and a domain-specific rank budget.
use anyhow::Result;
use lm_blaze::{
    loss::{tokens, Policy},
    Config, Engine, Objective, Site,
};

fn main() -> Result<()> {
    let config = Config {
        task: "RL for computer use".into(),
        objective: Objective::Rl,
        sites: vec![Site::new("policy", 4, 3)],
        initial_rank: 3,
        alpha: 3.,
        budget: Some(2),
        lr: 0.01,
        steps: 30,
        warmup: 6,
        final_steps: 6,
        interval: 3,
        ..Config::default()
    };
    let mut engine = Engine::new(config)?;
    let features = [1., 0., 0., 1., 0., 1., 0., 1.];
    let frozen = [0.; 6];
    let actions = [2, 0];
    let loss = |logits: &[f32], dy: &mut [f32]| {
        // Frozen behavior policy was uniform over the three allowed actions.
        let policy = Policy {
            old_logp: &[-3.0f32.ln(); 2],
            advantages: &[1., -0.5],
            clip: 0.2,
        };
        tokens(logits, &actions, Some(policy), dy)
    };
    let mut dy = [0.; 6];
    let initial = loss(&frozen, &mut dy)?;
    engine.observe(0, "browser", &features, &dy)?;
    engine.select()?;
    for _ in 0..engine.config().steps {
        let mut logits = frozen;
        engine.forward_add(0, &features, &mut logits)?;
        loss(&logits, &mut dy)?;
        engine.backward(0, &features, &dy, None)?;
        engine.step()?;
    }
    let mut logits = frozen;
    engine.forward_add(0, &features, &mut logits)?;
    let trained = loss(&logits, &mut dy)?;
    println!(
        "policy loss {initial:.5} -> {trained:.5}, rank {}",
        engine.rank(0)?
    );
    anyhow::ensure!(trained < initial && engine.rank(0)? == 2);
    Ok(())
}
