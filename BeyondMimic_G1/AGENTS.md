# User storage requirements

- Keep action-specific generated data outside source-code repositories, under `~/motion_data/<action>/`.
- Use `source.mp4` for the original video; `gvhmr/`, `gmr/`, and `beyondmimic/` for stage outputs; `~/motion_models/experts/<action>/run_NNN/` for checkpoints and training logs; its `mujoco/` subdirectory for exported policies; `previews/` for videos; `annotations/` for labels; `reports/` for validation results; `provenance/` for processing history.
- Shared cross-action queue records belong in `~/motion_data/_system/queues/`. Never create action artifacts in this repository's `work/`, `logs/`, or `datasets/`.
- Preserve original videos and trained checkpoints unless the user explicitly requests deletion. Avoid deleting unrelated data during archiving.
- Commands shown to the user must include Conda activation and deactivation when a Conda environment is needed. Isaac Sim's bundled Python does not require Conda.
- This host's Isaac Sim 6.1 / Isaac Lab AppLauncher does not accept `--headless`. For conversion and training commands use `HEADLESS=1` before `${ISAAC_PYTHON}`, omit `--headless`, and use `--livestream 0` when appropriate. Check the local CLI before suggesting additional flags.
- As of the latest user instruction, all training and automatic processing remain paused. Archiving does not authorize a training restart.

- Retain extra command transport delay for future regular single-motion training: new runs use 0/5/10/15/20 ms per episode, shared across joints. Keep the explicit off switch for ablations and inherit original settings/entry on resume. Use the delay-capable entry; do not edit frozen trainer identities to change defaults.
