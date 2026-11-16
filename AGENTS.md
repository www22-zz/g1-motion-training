# G1 collaboration contract

- This repository delivers video-to-G1 single-motion experts and single-policy evaluation/export/playback.
- The default new expert recipe is contact supervision ON, adaptive tolerance ON, transport delay ON (0/5/10/15/20 ms), future joint reference ON; future root/contact reference OFF. No actor history or temporal encoder.
- Use `scripts/train_expert.sh`; native entry is `BeyondMimic_G1/scripts/train_delayed_contact_future.py`. Preserve the bytes of versioned trainer/workflow implementations unless intentionally creating a new experiment identity.
- Store generated action data under `MOTION_DATA_ROOT` (default `~/motion_data`), and checkpoints/logs under `MOTION_MODELS_ROOT` (default `~/motion_models`). Never put action output in a source directory.
- Isaac Sim 6.1 bundled Python: `HEADLESS=1 ... --viz none --livestream 0`, without `--headless`. GMR and standalone MuJoCo have their own valid `--headless` flags.
- Original videos and trained checkpoints must be preserved. Do not launch training or automatic processing without an explicit request. This handoff preparation does not authorize restarting training on the author's machine.
- Show Conda activation and deactivation for commands using the GVHMR/GMR environments; run Isaac commands outside Conda.
- The 2026-11-16 handoff also includes the author's four-action-plus-standing MuJoCo DAgger core, its dispatcher dependency and standalone standing evaluation. See docs/collaboration/DISTILLATION.md. Skill-count/path adaptation is explicitly left to the teammate; do not claim arbitrary skill counts are supported. Preserve the imported versioned core bytes and create a new protocol/run for interface changes.
- AMP locomotion and standing-policy training remain outside this handoff. Supporting future/history modules remain when required by evaluation/export imports; their presence does not enable those features. The included dispatcher supplies DAgger teacher labels and student runtime transitions; it is not an authorization to restart local jobs.
