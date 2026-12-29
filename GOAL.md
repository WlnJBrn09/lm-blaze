# The goal of LM Blaze

Build an AdaLoRA engine that learns where to spend a limited fine-tuning budget for a given task. The aim is to reach the same or better quality on unseen examples substantially faster than an optimized PyTorch training pipeline, while preserving the model’s other capabilities.

A user should be able to describe the task, supply representative examples and set a budget without having to know which layers to train.

## How targeting should work

- **C++ supervised fine-tuning.** For a task like “teach this model C++ programming,” use C++ examples to identify promising projections. Evaluate the result on unseen programming problems with compilation and correctness tests.
- **Computer-use reinforcement learning.** For a task like “improve browser use,” use browser trajectories, sampled actions and advantages to identify projections that influence the policy. Evaluate success on new browser tasks.

The task description guides example selection. Activations and loss gradients provide evidence about which projections to adapt. Background examples help distinguish task-specific sensitivity from sensitivity shared across tasks. As training progresses, AdaLoRA reallocates rank among the selected projections while the base weights stay frozen.

The engine should explain its choices by reporting the measurements, selected projections and rank changes. If calibration finds no useful signal, it should say so.

## Engineering priorities

- Keep the core in Rust, C++ and CUDA. Support native training and let existing runtimes integrate through a stable interface.
- Target NVIDIA Hopper, Blackwell and Grace Blackwell, including Arm64 hosts. Reduce memory traffic, kernel launches and synchronization across devices.
- Make the engine usable across LLM architectures. Support fused projections, shared layers and routed experts through a common interface. Provide explicit integration points for operations hidden inside custom kernels.
- Make training reproducible. Save calibration measurements, resume optimizer and rank schedules, and export adapters that other runtimes can load.

## How we’ll know it works

1. **Targeting improves outcomes.** Compare against fixed-rank LoRA, target-only selection and random projections of matching dimensions. Use held-out tasks, multiple seeds and comparable parameter budgets. Report changes on unrelated tasks too.
2. **Training gets faster.** Measure wall-clock time to a shared quality threshold, including calibration. Report throughput and peak GPU memory on each target platform. Match the model, data, precision and hardware across implementations.
3. **Results survive integration.** Check gradients, checkpoint recovery, distributed updates and exported outputs against independent references across model families.

The [verification results](docs/results.md) show promising C++ completion loss on a small test. Browser performance on unseen menus remained near chance. GPU speed and universal architecture coverage are still open goals.
