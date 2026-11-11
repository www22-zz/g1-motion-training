# Reference-contact supervision for High_Knee_Lift

The tested contact method is now integrated into the regular local workflow.
Use `scripts/train_local.py` for new actions: new runs default to contact supervision,
and conversion/training generate or reuse labels automatically. The scripts here
remain available for the original matched-baseline study. See `TRAINING.md`.

This is an opt-in experiment on the existing GMR → BeyondMimic pipeline. It
borrows PBHC's contact-supervision idea, not its code or complete training recipe.
Existing tracking tasks, references, policies and deployment defaults are unchanged.

The existing baseline is `~/motion_models/experts/High_Knee_Lift/run_001/best.pt`
(1700 PPO updates; last.pt stopped at 1709). Only one new model is needed.
Train **from scratch**, with baseline seed/architecture/PPO settings and the
same motion. Loading the baseline weights would instead be a fine-tuning study.
The default new training budget is 1700 updates, matching baseline best.pt.
Compare it against new `last.pt` at 1700, not only the new best-selected checkpoint.
One training seed is a case study, not a statistical superiority claim.

## Labels

Adopted sidecar:
`/home/wzq/motion_data/High_Knee_Lift/annotations/contact_v003/contacts.npz`.
Original reference:
`/home/wzq/motion_data/High_Knee_Lift/beyondmimic/motion.npz`.

At the reference's final 50 Hz grid, estimate each foot's minimum clearance from
the training URDF's seven finite-cylinder collisions. Contact enters at <=12 mm and
exits at >=30 mm. Heights between thresholds are ignored. Also ignore >10 mm
penetration and a 20 ms guard around each switch (at 50 Hz this masks the switch
frame and one neighbour on either side). Never fill short flight intervals or
force initial double support. Speed does not override a clear airborne height;
near-ground fast motion may represent sliding rather than flight.

The earlier v001 used a 60 ms guard and masked too much of this action's short
support intervals. v002 shortened the guard. Both drafts assumed capsule
conversion from the config flag. Spawned-USD inspection revealed actual cylinders
on this runtime, so v003 uses finite-cylinder support geometry. All drafts are
retained and the original motion remains unchanged. Review artifacts include a per-frame
CSV, half-open phase intervals, height chart, annotated reference video and
representative frames. Overrides require explicit ranges and reasons and produce
a new version. Labels estimate reference geometry, not actual contact forces or
ground-truth human intent. Significant reference errors need separate repair.

Motion/URDF hashes, foot order, frame count and frequency are checked on load.
The smoke check audits spawned USD cylinder dimensions/local transforms against
the label geometry; this runtime retains cylinders despite the conversion flag.

## Reward

Use two foot sensors filtered to the ground collision plane. A foot is in actual
contact when its current upward ground normal force exceeds 10 N. Instantaneous
force is used so sensor history does not extend apparent contact into flight.

The added reward is `-0.5 * mean(weight * abs(actual - reference))` over two
feet, with range [-0.5, 0]. Unknown feet contribute exactly zero; the denominator
stays two. This differs from PBHC's positive matching reward and avoids adding
a label-dependent survival bonus. All original rewards remain unchanged.
An always-zero monitor runs before the penalty and snapshots labels/forces
before autoreset and reference advancement. No actor/critic inputs are added.

## Validation without training

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/BeyondMimic_G1/tests/test_contact_supervision.py
conda deactivate

HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh /home/wzq/BeyondMimic_G1/scripts/contact_tracking/train.py \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/beyondmimic/motion.npz \
  --labels /home/wzq/motion_data/High_Knee_Lift/annotations/contact_v003/contacts.npz \
  --baseline_run /home/wzq/motion_models/experts/High_Knee_Lift/run_001 \
  --num_envs 8 --smoke_steps 32 \
  --smoke_report /home/wzq/motion_data/High_Knee_Lift/reports/contact_v001/new_smoke.json \
  --livestream 0 --viz none
```

Smoke mode creates no policy, optimizer or PPO updates. It checks geometry,
reference/reward indexing, observation dimensions, actual support and controlled
flight sensor readings. A new report path is required; old reports are retained.

## Training command — prepared, not automatically started

Training remains paused until the user requests starting it. This command uses
an unused external run directory; verify the next run number before launching.

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh /home/wzq/BeyondMimic_G1/scripts/contact_tracking/train.py \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/beyondmimic/motion.npz \
  --labels /home/wzq/motion_data/High_Knee_Lift/annotations/contact_v003/contacts.npz \
  --baseline_run /home/wzq/motion_models/experts/High_Knee_Lift/run_001 \
  --log_dir /home/wzq/motion_models/experts/High_Knee_Lift/run_002 \
  --num_envs 4096 --iterations 1700 --seed 42 \
  --contact_weight 0.5 --force_threshold 10 \
  --save_interval 50 --eval_interval 100 --eval_envs 32 \
  --logger wandb --wandb_project g1-motion-tracking --livestream 0 --viz none
```

Run settings and source snapshots are saved. Resume rejects changed label,
reward, reference, network or PPO signatures. Effective environment configuration
must match the baseline except added instrumentation/contact penalty. Historical
baseline source code was not snapshotted, so matching configuration does not
prove an identical historical software stack.

## Common physical evaluation

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh /home/wzq/BeyondMimic_G1/scripts/contact_tracking/evaluate.py \
  --checkpoint /home/wzq/motion_models/experts/High_Knee_Lift/run_001/best.pt \
               /home/wzq/motion_models/experts/High_Knee_Lift/run_002/last.pt \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/beyondmimic/motion.npz \
  --labels /home/wzq/motion_data/High_Knee_Lift/annotations/contact_v003/contacts.npz \
  --output /home/wzq/motion_data/High_Knee_Lift/reports/contact_comparison_v001 \
  --num_envs 32 --force_threshold 10 --livestream 0 --viz none
```

Both actors execute from frame zero under the same startup randomizations,
without pushes or observation noise. Record full-reference completion, progress,
missed support, unexpected contact, flight contact, joint error and estimated
contact-point slip speed. Never count samples after an episode's first failure;
simulator autoresets do not turn failure into completion. Per-step traces retain
the pre-reset snapshot. Survival-conditioned errors must be read with completion
and valid sample counts. This common protocol differs from historical in-training
evaluation, so evaluate both policies with it. No optimizer or normalizer updates,
checkpoint changes, best-model promotion or deployment switches occur.

## MuJoCo export and comparison recording

`export.py` accepts both the historical tracking baseline and the opt-in contact
task. It exports the same nominal actor observation/control contract, audits the
spawned foot collisions, and checks ten reference/physical-step actor probes.
New bundles explicitly record `collision_shape=cylinder` and the URDF hash.
`play_mujoco.py` honors this metadata; legacy bundles without the field keep
their original capsule conversion. Existing exported bundles are not overwritten.

The first comparison uses:

- Baseline: `~/motion_models/experts/High_Knee_Lift/run_001/mujoco/contact_comparison_v001.pt`
- Contact: `~/motion_models/experts/High_Knee_Lift/run_002/mujoco/contact_comparison_v001.pt`
- Video: `~/motion_data/High_Knee_Lift/previews/mujoco_contact_comparison_v001.mp4`
- Reports/traces: `~/motion_data/High_Knee_Lift/reports/mujoco_contact_comparison_v001/`

`compare_mujoco.py` runs both actors from the same reference-frame-zero state
with the same nominal robot, controller, ground friction and control timing.
It checks Isaac/MuJoCo probes first. During recording, only actions/physics
advance the robot; no reference pose writeback, resets, pushes or policy switching
occur. The synchronized movie includes full-body and foot views plus measured
ground-contact status and reference labels. If a policy fails, its final state
is held and visibly labelled; the other rollout continues. Metrics exclude held
frames. One nominal rollout is a visual case study, not a robustness benchmark.

To play the new policy in a MuJoCo window on a graphical desktop:

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/play_mujoco.py \
  --bundle /home/wzq/motion_models/experts/High_Knee_Lift/run_002/mujoco/contact_comparison_v001.pt \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/beyondmimic/motion.npz
conda deactivate
```
