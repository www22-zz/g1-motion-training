# 可选参考动作修复：统一路径示例

全部工具保留，但不自动对所有视频执行。每个输出目录必须是新版本，检查报告和预览通过后再选为训练参考。以下均不启动训练。

每个终端先运行：

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
source "$CONDA_BASE/etc/profile.d/conda.sh"
export ACTION="teammate_action_001"
export ACTION_DIR="$MOTION_DATA_ROOT/$ACTION"
export G1_XML="$GMR_REPO/assets/unitree_g1/g1_mocap_29dof.xml"
```

## 1. GVHMR 地面/脚底修正

固定相机、单人、平地、脚部证据充分时，可选择 `contact`（全局平移修正）或 `contact_pose`（再用脚底几何修正有限的膝踝姿态）。采用新动作名避免覆盖常规输出：

```bash
conda activate "$GVHMR_ENV"
cd "$GVHMR_REPO"
python tools/demo/demo.py \
  --video "$ACTION_DIR/source.mp4" --motion_name "${ACTION}_sole_v001" \
  -s --flat_ground --ground_refinement contact_pose
conda deactivate
```

输出属于 `${ACTION}_sole_v001` 动作目录，后续 GMR/训练应沿用该动作名。它需要 wholebody ViTPose 权重；详细条件和拒绝行为见 [GVHMR 修正文档](../../GVHMR/docs/GROUND_REFINEMENT.md)。

移动镜头时去掉 `-s` 并使用 `legacy`；不要开启上述固定地面修正。舞蹈、跳跃可以进入主流程，但要逐段检查支撑/腾空。严重脚部遮挡或人物身份混淆不能仅靠开关修复，可改用清晰视频、裁剪或人工审核。

## 2. 首尾站立过渡

输入必须是尚未加站立补段的动作。每端1.5秒过渡/0.5秒保持是工具初始示例，可按动作调整。

```bash
conda activate "$GMR_ENV"
python "$GMR_REPO/scripts/add_standing_transitions.py" \
  --motion_file "$ACTION_DIR/gmr/motion.pkl" \
  --output "$ACTION_DIR/gmr/standing_v001" \
  --transition_seconds 1.5 --hold_seconds 0.5
conda deactivate
```

可分别设置 `--entry_seconds`、`--exit_seconds`，以及 `--standing_pose <按关节名写的JSON>`。输入不覆盖；新候选在输出目录的 `motion.pkl`。

## 3. 支撑脚高度修复

GMR 主入口已有 `--grounding auto`。如果它接受了修正，先看效果，不必重复。需要独立处理原 PKL 或带站立过渡的候选时：

```bash
conda activate "$GMR_ENV"
OPENBLAS_NUM_THREADS=1 python "$GMR_REPO/scripts/ground_feet.py" \
  --motion_file "$ACTION_DIR/gmr/standing_v001/motion.pkl" \
  --output "$ACTION_DIR/gmr/grounded_v001" \
  --gvhmr_dir "$ACTION_DIR/gvhmr" --static_camera --flat_ground
conda deactivate
```

没有站立过渡时把输入改为原始 `gmr/motion.pkl`。两个场景参数必须符合视频事实。缺少图像证据、出现严重遮挡或修复未通过时，保留报告，不能拿未生成的 motion.pkl 继续转换。

非固定镜头可使用工具的人工接触证据接口 `--contacts <weights.npz> --flat_ground`；需要匹配帧数、fps、来源哈希的 support/flat 权重及 airborne 标记，具体格式见 [工具文档](../../GMR/scripts/ground_feet.md)。不能把已有50Hz训练标签直接冒充源视频30/60Hz独立证据。

## 4. 站立过渡减漂移

只针对新增首尾补段，保持中间原动作帧；需要站立补段元数据。放在高度修复之后、CSV之前：

```bash
conda activate "$GMR_ENV"
OPENBLAS_NUM_THREADS=1 python "$GMR_REPO/scripts/reduce_transition_drift.py" \
  --motion_file "$ACTION_DIR/gmr/grounded_v001/motion.pkl" \
  --output "$ACTION_DIR/gmr/drift_v001"
conda deactivate
```

如果跳过高度修复，可用 `standing_v001/motion.pkl`。自动模式没有找到可信支撑脚时会拒绝；人工指定支撑也应符合原视频，不能为降低漂移指标强锁摆动脚。

## 5. 跳跃高度与后续支撑脚修复

仅适用于固定相机、脚清晰、开头站立、帧数和 COCO17 关键点对齐的短片段。先在**未加站立过渡**的参考上执行。以下将同一输入同时作为当前动作和比较基线；如有独立旧候选，可将 `--previous` 换成相同帧数的对应候选：

```bash
conda activate "$GMR_ENV"
python "$GMR_REPO/scripts/repair_video_jump_height.py" \
  --motion "$ACTION_DIR/gmr/motion.pkl" \
  --previous "$ACTION_DIR/gmr/motion.pkl" \
  --keypoints "$ACTION_DIR/gvhmr/preprocess/vitpose.pt" \
  --xml "$G1_XML" --output "$ACTION_DIR/gmr/jump_height_v001"
conda deactivate
```

此工具对脚踝置信度和帧数有明确检查，遮挡多或条件不满足时不适用。高度来自单目比例近似，不是实测跳高。

若该版本仍需专用支撑脚修复：

```bash
conda activate "$GMR_ENV"
OPENBLAS_NUM_THREADS=1 python "$GMR_REPO/scripts/repair_support_feet.py" \
  --motion "$ACTION_DIR/gmr/jump_height_v001/motion.pkl" \
  --curves "$ACTION_DIR/gmr/jump_height_v001/height_curves.npz" \
  --xml "$G1_XML" --output "$ACTION_DIR/gmr/jump_support_v001"
conda deactivate
```

该专用工具依赖上一工具的高度曲线；不能对任意 PKL 单独套用。检查跳跃/落地和支撑几何后，才考虑在最终候选上加站立过渡。

## 6. 最终候选 → 标准训练输入

选定最终候选目录，明确记录其来源。新动作尚未训练时，建议把“最终参考来自哪个候选”记入 `provenance/`；后面使用显式输入输出，避免误读旧的默认 motion.csv。

```bash
export FINAL_GMR_DIR="$ACTION_DIR/gmr/drift_v001"
conda activate "$GMR_ENV"
python "$GMR_REPO/scripts/batch_gmr_pkl_to_csv.py" \
  --folder "$FINAL_GMR_DIR" --output_folder "$FINAL_GMR_DIR"
conda deactivate

HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/csv_to_npz.py" \
  --input_file "$FINAL_GMR_DIR/motion.csv" \
  --output_name "$ACTION" --local_output "$ACTION_DIR/beyondmimic/motion.npz" \
  --output_fps 50 --device cuda:0 --livestream 0 --viz none
```

这里 `--output_name "$ACTION"` 和显式 `--local_output` 将候选归入既定动作名，避免嵌套候选目录被误当作新动作名。转换会重新准备最终 NPZ 的接触标签。参考一旦用于训练，就不要覆盖；改参考应使用新动作名/新版本并开新 run。

全部修复仍是运动学参考处理。几何检查通过不等于策略跟踪合格，正式结果按负责人和队友的既定标准验收。
