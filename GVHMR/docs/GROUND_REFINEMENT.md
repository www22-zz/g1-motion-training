# Static flat-ground trajectory refinement

Experimental inference mode on top of the existing GVHMR network and weights.
The default remains `legacy`. This is not a new trained model, dynamics solver,
or guarantee that a robot can execute the recovered motion.

## Scope and stages

Use only a fixed camera (no translation, rotation or zoom), a single person, one
flat floor, and approximately constant distance to the camera. The image-space
floor band used to veto contact candidates is unsuitable for stairs, perspective
depth travel, camera motion, kneeling/hand support, or prolonged occlusion.

1. Original body17 detector and main GVHMR network are unchanged.
2. An independent whole-body ViTPose pass supplies body/foot23 observations.
   Its body predictions do not replace the original body17 network input.
3. Existing static-camera postprocessing and IK provide the common initial pose
   for the baseline and refined result.
4. A new solver changes only global translation, using fixed-camera body
   reprojection, confidence-gated support height/velocity, a correction prior,
   and correction smoothness. Pose, shape, root orientation and camera are fixed.
   There is no further legacy translation correction or IK after this solve.
5. Failed convergence, excessive correction, abrupt correction, poor support
   improvement, missing body evidence, invalid depth or worsened projection
   reject the proposal. The Torch adapter keeps the initial translation and
   records `accepted=false` and a reason. The CLI retains raw diagnostics and
   exits with status 2 WITHOUT exporting a training reference.

The world coordinate convention is **Y up**. Six static probabilities are
left ankle/toe, right ankle/toe, left wrist, right wrist; wrists are not used as
floor support. Dense COCO23 ordering is body17 followed by left big toe, small
toe, heel, right big toe, small toe, heel. Missing evidence means unknown.
Two low static probabilities plus elevated image feet provide an airborne veto;
an elevated jump apex does not become support merely because its velocity is low.

The optimization uses skeleton foot points, with a 2 cm clearance target, not
skin/shoe sole vertices. This is an engineering approximation. It does not force
both heels and toes flat, change ankle rotations, or implement FootMR. Robot sole
geometry must still be checked after GMR. Predicted contacts are not ground truth.

## Run and preserve baselines

Use a NEW output directory/variant. Different refinement recipes cannot replace
an existing prediction; switching a refined output back to legacy is also rejected.
Recipe identity includes the refinement implementation
and, in wholebody mode, the checkpoint SHA256. Original video timing is preserved.

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gvhmr
cd /home/wzq/GVHMR
python tools/demo/demo.py \
  --video /home/wzq/motion_data/Jumping_Jack_and_Squat/source.mp4 \
  --output_root /home/wzq/motion_data/Jumping_Jack_and_Squat/gvhmr \
  --motion_name ground_refine_NEW \
  -s --flat_ground --ground_refinement contact --skip_render
conda deactivate
```

Wholebody mode requires `inputs/checkpoints/vitpose/vitpose-h-wholebody.pth`
or an explicit `--foot_checkpoint`. The wholebody extractor follows the ViTPose
body/foot observation approach used in [FootMR](https://github.com/twehrbein/FootMR),
without loading or training FootMR's 3D ankle model. This host's checkpoint is from
`JunkyByte/easy_ViTPose`, `torch/wholebody/vitpose-h-wholebody.pth`, SHA256
`dbed01fd5bb221610bf26434ec63426025f76eaca46f6177db71c9771a43316c`.
Download is explicit during setup, never automatic during inference.

For an observation ablation, append `--foot_observations ankles` in a separate
directory. This uses original ankle detections and needs no wholebody checkpoint.

## Artifacts and review

- `ground_refinement.json`: scope, configuration, acceptance/rejection, camera
  transform, before/after contact residual and body reprojection error.
- `ground_refinement_trace.npz`: proposed correction, support weights, unknown/
  airborne mask and foot heights, on the **inference** clock (`fps` is included).
- `hmr4d_results_raw.pt`: network outputs, common pre-refinement translation,
  report and trace; `hmr4d_results.pt`: source-clock motion and report metadata.

Acceptance checks are internal consistency checks. They are not independent
accuracy measurements. Review source-aligned videos, true flight/landing timing,
pose fidelity and GMR sole penetration before using a reference for PPO.
No conversion or training is started by this feature.

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gvhmr
cd /home/wzq/GVHMR
python -m unittest tools.bench.test_ground_refinement \
  tools.bench.test_motion_storage_cli tools.bench.test_demo_timing \
  tools.bench.test_source_rate_inference -v
conda deactivate
```

## C: actual sole geometry and bounded local pose (`contact_pose`)

`--ground_refinement contact_pose` first runs the same B trajectory solve, then
refines its accepted result using actual SMPL-X foot skin vertices. It requires
`-s --flat_ground --foot_observations wholebody`. Default inference remains
`legacy`; `contact` retains B's translation-only behavior.

C uses exact partial linear blend skinning with full rest joints, shape and pose
correctives. All selected foot-skin vertices participate in nonpenetration;
anatomical bottom bands split into heel and forefoot are retained for diagnostics.
A support target acts on the **lowest point per foot**, so the solver can retain
heel-only or forefoot-only support rather than forcing the whole sole flat.
The six official toe/heel mesh landmarks provide image reprojection constraints.
The mesh describes the barefoot body model, not the subject's shoes.

The additional degrees of freedom are world height (at most 4 cm), local ankle
rotations (at most 8 degrees), and local knee rotations (at most 3 degrees).
Rotation limits bound the SO(3) angle, not separate axis components. Root X/Z,
root orientation, shape and every other joint remain unchanged from B. Pose
corrections taper around reliable support. Unknown frames receive no contact
height target; nonpenetration can still raise the body there. Reliable airborne
frames retain B's translation and all joint poses **bit for bit**.

Fixed-camera body/foot reprojection, pose/height priors, time-scaled correction
curvature, and changes to horizontal foot velocity constrain the solve. C's
postcheck compares the actual serialized axis-angle result, rejects worsened
support, penetration, excessive reprojection or abrupt height changes, and keeps
B unchanged on rejection. Acceptance measures consistency, not ground-truth
accuracy or robot feasibility. The iteration-budget optimizer is not a proof of
a global optimum. Some residual penetration may remain, especially near flight.

Camera-space C output is derived from the refined world pose and the same fixed
camera (including rotation about the shaped rest pelvis). Raw outputs retain
`smpl_params_before_pose_refinement` (B), `incam_before_pose_refinement` (the
observational prior), and `trajectory_before_refinement` (A translation).
`ground_refinement.json` contains C metrics and the nested `trajectory_refinement`
B report; the trace includes proposed rotation/height corrections, mesh patch
heights, flight masks, loss history and B traces prefixed `trajectory_`.
On rejection raw diagnostics are kept and the CLI exits without exporting a
training reference. Cache identity additionally includes the C implementation,
partial-skinning code and body-model asset SHA256.

```bash
/home/wzq/miniconda3/envs/gvhmr/bin/python tools/demo/demo.py \
  --video /home/wzq/motion_data/Jumping_Jack_and_Squat/source.mp4 \
  --output_root /home/wzq/motion_data/Jumping_Jack_and_Squat/gvhmr \
  --motion_name sole_pose_NEW \
  -s --flat_ground --ground_refinement contact_pose --skip_render
```

Compare A, B and C with unchanged GMR settings and source timing, including robot
collision-sphere sole heights, support floating and flight clearance. C does not
modify GMR, train GVHMR, or start PPO. Tests for exact partial/full mesh agreement,
6D/axis-angle agreement, true radial rotation bounds, contact/flight separation,
unchanged joints, rejection and actual improvement on a synthetic height-error
sequence are in `tools.bench.test_sole_pose_refinement`.
