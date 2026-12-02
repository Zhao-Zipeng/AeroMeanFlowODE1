TODO:

1. Enable AMP (Automatic Mixed Precision) training. 
Ensure that the CUDA versions of the virtual environment and system are consistent.

## Experiment tracking with Weights & Biases

Training no longer writes TensorBoard event files. Each `train_yopo.py` invocation
creates `saved/YopoDROMoE_<n>/` for checkpoints and starts one W&B run with the
same default name. The W&B run stores all command-line hyperparameters, the seed,
batch size, and loss weights as run configuration.

Before the first cloud run, authenticate once:

```bash
wandb login
```

Start training normally, optionally choosing a project, team, and readable run
name:

```bash
python train_yopo.py \
  --num_experts 2 \
  --learning_rate 1.5e-5 \
  --wandb_project AERO \
  --wandb_entity <your-team> \
  --wandb_run_name moe-2experts-lr1.5e-5
```

The W&B workspace exposes `train/loss`, `train/trajectory_loss`,
`train/score_loss`, `detail/*`, and `train/batch_fps` against `train/step`.
`eval/loss`, `eval/trajectory_loss`, and `eval/score_loss` are logged once per
epoch against `epoch`. On an offline robot or server use
`--wandb_mode offline`, then upload the local run with `wandb sync`; use
`--wandb_mode disabled` to turn experiment tracking off completely.
