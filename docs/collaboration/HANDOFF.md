# 视频到 G1 单动作专家：队友交接手册

2026-11-11。范围和标准配方已经负责人确认；新机器的具体安装路径由队友在本地配置。仓库：https://github.com/www22-zz/g1-motion-training 。

目标是让队友使用本项目的修改版代码，完成视频 → GVHMR 人体动作 → GMR 的 G1 参考动作 → CSV → Isaac NPZ → PPO 专家训练 → 评估/回放/导出。2026-11-16 已额外补充本机 MuJoCo DAgger 核心和必需调度依赖，见 [蒸馏交接](DISTILLATION.md)；其技能数量和机器路径由队友适配。AMP 行走、独立站立策略训练仍不包含。已确认配置见 [范围与方案](DECISIONS.md)。

下列命令是操作说明，本次编写交接文档没有执行视频推理、转换、仿真或训练。先核对每阶段结果，再进入下一阶段。

## 1. 仓库与运行环境

原机器的修改版位置：

| 用途 | 目录 | 当前远程 |
|---|---|---|
| 视频人体重建 | `/home/wzq/GVHMR` | `https://github.com/zju3dv/GVHMR.git`，仍是上游 |
| 动作重定向 | `/home/wzq/GMR` | `https://github.com/YanjieZe/GMR.git`，仍是上游 |
| 单动作专家训练 | `/home/wzq/BeyondMimic_G1` | `https://github.com/Xingzb/BeyondMimic_G1.git`，仍是上游 |
| 训练框架 | `/home/wzq/IsaacLab` | `https://github.com/isaac-sim/IsaacLab.git` |

**团队仓库：https://github.com/www22-zz/g1-motion-training ，私有。** 负责人需先邀请队友为仓库协作者；队友使用自己的 GitHub 凭据拉取。上表是原机器源码位置和来源，不能代替本仓库的修改版。发布文件校验见 `manifests/source-files.json`。

标准源码布局为 `$HOME/g1-motion-training/{GVHMR,GMR,BeyondMimic_G1}`。先执行：

```bash
git clone https://github.com/www22-zz/g1-motion-training.git "$HOME/g1-motion-training"
cd "$HOME/g1-motion-training"
git rev-parse HEAD
cp config/local.env.example config/local.env
```

填写 `config/local.env` 的实际路径，按 [环境安装说明](INSTALL_TEAM.md) 完成两套环境与权重配置。

### 原机器实际版本

| 环境 | 解释器/框架 | 已安装的关键版本 |
|---|---|---|
| GVHMR Conda `gvhmr` | Python 3.10.21 | torch `2.14.0+cu130`、torchvision `0.29.0+cu130`、numpy `1.26.4`、PyTorch3D `0.7.8`、Lightning `2.3.0`、timm `0.9.12` |
| GMR Conda `gmr` | Python 3.10.22 | torch `2.14.1+cu130`（运行时）、numpy `2.2.6`、MuJoCo `3.14.0`、mink `1.3.0`、qpsolvers `4.13.0`、daqp `0.10.3` |
| Isaac Sim bundled Python | Python 3.12.13 | torch `2.11.0+cu128`、rsl-rl-lib `5.4.1`、wandb `0.30.0` |

本机 GPU：RTX 5060 Laptop，约 8GB 显存；驱动 `595.99.02`。这描述原机器，不表示队友应盲目安装同一驱动或并行环境数。

Isaac Sim 的完整 VERSION：`6.1.0-rc.26+release.49347.2d230af4.gl`。
Isaac Lab 源码 HEAD：`248258011975fae656954d21187ab1c3eb5d7981`，根 `VERSION` 为 `3.0.0`，检查时 Git 工作区无本地改动。Python 分发包 `isaaclab` 的元数据版本是 `17.0.2`，`isaaclab-rl` 是 `0.16.3`；它们与源码根 VERSION 不是同一个编号。

完整 Python 包版本见 `environment/*.json`。这些是采集快照，**不是新机器安装锁文件，也不是新机器已经验证通过的证明**。

GVHMR 旧 `requirements.txt` 锁定 torch 2.3/CUDA 12.1 等，与上表实际安装不同。队友已有环境时先采集/比较，再决定调整；不要直接重装旧 requirements。原机器还保留 PyTorch3D/Chumpy 兼容修改，见 [发布清单](PUBLISHING.md)。队友同为 Ubuntu24.04、同型号 GPU/驱动且 Isaac版本相同，本次优先使用两套已打包的可迁移环境，解包、重定位和源码接入见 [环境安装说明](INSTALL_TEAM.md)。

### 本地路径配置

把根目录 `config/local.env.example` 复制为 `config/local.env`，逐项填写实际路径。每个新终端先运行：

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
source "$CONDA_BASE/etc/profile.d/conda.sh"
```

训练使用 Isaac Sim 自带 Python。运行 Isaac 命令前退出激活的 Conda 环境；不要把 Isaac Lab 包安装进 GVHMR/GMR 的 Python 3.10 环境。

### 队友环境采集

先设置输出目录；已有同名文件时采集工具拒绝覆盖，请换目录或文件名。工具只读版本元数据，不导入 torch/Isaac、不运行训练，也不采集 shell 历史、账号凭据或全部环境变量。

```bash
export HANDOFF_REPORT_DIR="$MOTION_DATA_ROOT/_system/handoff/teammate_initial"
mkdir -p "$HANDOFF_REPORT_DIR"

conda activate "$GVHMR_ENV"
python "$G1_CODE_ROOT/docs/collaboration/collect_environment.py" \
  --label teammate-gvhmr --output "$HANDOFF_REPORT_DIR/gvhmr.json" \
  --repo "GVHMR=$GVHMR_REPO"
conda deactivate

conda activate "$GMR_ENV"
python "$G1_CODE_ROOT/docs/collaboration/collect_environment.py" \
  --label teammate-gmr --output "$HANDOFF_REPORT_DIR/gmr.json" \
  --repo "GMR=$GMR_REPO"
conda deactivate

"$ISAAC_PYTHON" "$G1_CODE_ROOT/docs/collaboration/collect_environment.py" \
  --label teammate-isaac --output "$HANDOFF_REPORT_DIR/isaac.json" \
  --repo "BeyondMimic_G1=$BM_REPO" --repo "IsaacLab=$ISAACLAB_ROOT" \
  --isaac-root "$ISAAC_SIM_ROOT"
```

比较双方版本和已有运行结果。安装过的环境也要确认 editable 安装指向修改版目录：

```bash
conda activate "$GVHMR_ENV"
python -m pip install --no-deps --no-build-isolation -e "$GVHMR_REPO"
python -c 'import hmr4d; print(list(hmr4d.__path__))'
conda deactivate

conda activate "$GMR_ENV"
python -m pip install --no-deps --no-build-isolation -e "$GMR_REPO"
python -c 'import general_motion_retargeting as m; print(m.__file__)'
conda deactivate

"$ISAAC_PYTHON" -m pip install --no-deps --no-build-isolation -e "$BM_REPO/source/whole_body_tracking"
```

这些指令只接入源码，不会补齐依赖。缺包/ABI 不匹配时根据环境对比解决，不能用 `--no-deps` 当作完整安装方案。Isaac Lab 必须事先正确接入 bundled Python，并使用选定的源码 commit。

## 2. 权重和机器人资源

GVHMR 从项目相对路径加载权重，运行时必须 `cd "$GVHMR_REPO"`。按此目录准备：

```text
GVHMR/inputs/checkpoints/
  gvhmr/gvhmr_siga24_release.ckpt
  hmr2/epoch=10-step=25000.ckpt
  vitpose/vitpose-h-multi-coco.pth
  yolo/yolov8x.pt
  body_models/smplx/SMPLX_NEUTRAL.npz
  body_models/smpl/SMPL_NEUTRAL.pkl
  vitpose/vitpose-h-wholebody.pth       contact/contact_pose + wholebody 时需要
  dpvo/dpvo.pth                       仅启用 DPVO 时需要

GMR/assets/
  unitree_g1/                         XML、mesh 及相关资源
  body_models/smplx/SMPLX_NEUTRAL.npz

BeyondMimic_G1/source/whole_body_tracking/whole_body_tracking/assets/
  unitree_description/
    urdf/g1/main.urdf
    ...                              对应 mesh、包结构和必要资源
```

GVHMR 权重来源见其 [安装文档](../../GVHMR/docs/INSTALL.md)；SMPL/SMPL-X 按原始网站获取要求配置。团队资源共享地址与各文件 SHA256：见 `manifests/resource-files.json` 与 `manifests/delivery-files.json`；共享下载地址由负责人选择后告知队友。不要只传符号链接而漏传链接实际指向的文件。

GVHMR 的 `hmr4d/utils/body_model/` 内还有随代码使用的关节回归/映射资源，必须保留。BeyondMimic 的 `assets/` 被当前 Git ignore 排除；发布时须单独补齐。机器人资源与原机器不一致会改变几何、标签或模型兼容性，不能随便替换成另一个 G1 URDF。

## 3. 标准数据与模型目录

默认值为 `$HOME/motion_data` 和 `$HOME/motion_models`，也可通过环境文件换盘。禁止把动作生成数据写进代码仓库的 `work/`、`logs/`、`datasets/`。

```text
motion_data/<action>/
  source.mp4                         原视频
  gvhmr/
    hmr4d_results.pt                  交给 GMR
    hmr4d_results_raw.pt              原始/诊断输出
    preprocess/                      检测、关键点、特征等缓存
    video_timing.json
    processing_info.json
  gmr/
    motion.pkl
    motion.csv
    motion.fps.json                   必须随 CSV 一起交接
    motion.grounding.json             GMR 修正结果/跳过原因
  beyondmimic/motion.npz              50Hz、29关节、xyzw
  annotations/                       接触和运动/静止标注
  previews/                          视频
  reports/                           验证、评估结果
  provenance/                        来源、命令、版本

motion_models/experts/<action>/run_NNN/
  best.pt                            固定评估选出的最佳检查点
  last.pt                            最近保存的训练状态
  run_info.json                      训练参数、signature 和来源
  mujoco/best.pt                     导出后的策略 bundle
  ...                                TensorBoard/W&B 等日志

motion_data/_system/queues/           跨动作队列记录
```

首次试跑用新动作名，避免更新已有动作中间结果：

```bash
export ACTION="teammate_walking_001"
export ACTION_DIR="$MOTION_DATA_ROOT/$ACTION"
mkdir -p "$ACTION_DIR"/{gvhmr,gmr,beyondmimic,annotations,previews,reports,provenance}
mkdir -p "$MOTION_MODELS_ROOT/experts/$ACTION"
```

动作名要唯一，避免空格与 `/`。把待处理视频的绝对路径保存为 `INPUT_VIDEO`，后面传入 GVHMR；它会复制归档为 `source.mp4`。重名视频内容不同时会拒绝覆盖，应使用新的动作名。

## 4. 视频 → GVHMR

固定相机意味着没有移动、旋转或变焦；确认后才使用 `-s`。常规先用 `legacy`；地面和脚底修正保留为人工选择的可选步骤，不对移动镜头或遮挡视频强行开启。

```bash
export INPUT_VIDEO="/实际路径/walking.mp4"
conda activate "$GVHMR_ENV"
cd "$GVHMR_REPO"
python tools/demo/demo.py \
  --video "$INPUT_VIDEO" --motion_name "$ACTION" \
  --inference_fps source --ground_refinement legacy -s
conda deactivate
```

移动相机时去掉 `-s`，不要为跳过相机估计而误声明固定相机。默认使用非 DPVO 相对相机方案；是否交接移动相机场景另行确认。

输出：`$ACTION_DIR/gvhmr/hmr4d_results.pt`。检查人物身份、关键点、身体朝向、腾空与落地时刻、全局轨迹和视频时长。默认按源视频实际帧率推理，并不意味着 GVHMR 权重经过对应帧率专门训练。

实验修正 `--ground_refinement contact`（平移）或 `contact_pose`（再加有界膝踝/脚底修正）只适用于经过确认的固定相机平地场景，需要 `-s --flat_ground`，wholebody 模式还需额外权重。不同修正方案使用新动作/变体目录；不要直接覆盖已训练的参考。修正拒绝时 CLI 可能保留诊断并以状态 2 退出，不能把旧的输出文件当成此次成功结果。详见 [地面修正文档](../../GVHMR/docs/GROUND_REFINEMENT.md)。

## 5. GVHMR → GMR → CSV

适合桌面和 SSH 的无窗口转换：

```bash
conda activate "$GMR_ENV"
cd "$GMR_REPO"
python scripts/gvhmr_to_robot.py \
  --gvhmr_pred_file "$ACTION_DIR/gvhmr/hmr4d_results.pt" \
  --robot unitree_g1 --motion_name "$ACTION" \
  --save_path "$ACTION_DIR/gmr/motion.pkl" --headless --grounding auto
conda deactivate
```

这里的 `--headless` 属于 GMR 自己的参数，Isaac 的命令不能照抄它。
`auto` 会检查视频证据与平地适用条件，无法修正时保留原 IK 并记录原因；**命令成功不代表贴地修正通过**。检查 `motion.grounding.json` 的状态和动作预览；若决定必须修正成功，用 `--grounding required`。不要为了通过检查误加 `--static_camera`/`--flat_ground`。

在有桌面的机器可用以下方式检查已导出的参考：

```bash
conda activate "$GMR_ENV"
cd "$GMR_REPO"
python scripts/vis_robot_motion.py \
  --robot unitree_g1 --robot_motion_path "$ACTION_DIR/gmr/motion.pkl"
conda deactivate
```

注意区分“参考动作运动学播放”和“训练策略实际控制”。GMR 默认保留人体输出的实际帧率；`--rate_limit` 只限制预览速度，不是帧率设置。

如果要添加站立过渡或修复，先按第 10 节确定最终 PKL，再转换成 CSV。以下按唯一最终输入 `motion.pkl` 演示：

```bash
conda activate "$GMR_ENV"
cd "$GMR_REPO"
python scripts/batch_gmr_pkl_to_csv.py --folder "$ACTION_DIR/gmr"
conda deactivate
```

输出 `motion.csv` 和 `motion.fps.json`。文件夹转换也可能处理 `.raw.pkl` 等其他 PKL；后续明确只使用选定的最终 CSV，不要误选原始/中间版本。CSV 是 36 列：根位置3 + xyzw根四元数4 + 29关节。复制 CSV 必须带同名 `.fps.json`。

## 6. CSV → NPZ、自动标注

退出 Conda 后使用 Isaac Sim bundled Python：

```bash
HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/csv_to_npz.py" \
  --input_file "$ACTION_DIR/gmr/motion.csv" \
  --output_name "$ACTION" --local_output "$ACTION_DIR/beyondmimic/motion.npz" \
  --output_fps 50 --device cuda:0 --livestream 0 --viz none
```

输入 fps 从 `.fps.json` 读取。缺失时会回落到历史 30fps；因此 59.94/60fps 的 CSV 若没有该文件，必须显式给真实 `--input_fps`，不能靠输出设为50修复动作速度。

新 NPZ 应有 29 个关节、关节/刚体名、`fps=50`、`quaternion_order=xyzw`，数值有限，动作持续时间与原参考相符。不要手工按旧版 wxyz 约定重排。

转换默认只在本地保存并准备接触标注，不需要 W&B Registry。检查 `annotations/contacts_auto/` 下的报告和图示；无可靠接触标签时应先检查参考。训练的自适应课程还会自动准备运动/静止标注。

有桌面时，把无窗口参数改为 `HEADLESS=0`、`--viz kit` 并加 `--preview` 可检查参考。预览前避免覆盖正在使用的参考；如果只是看已有训练结果，使用后面的策略播放命令。

## 7. PPO 新训练与续训

**已确认的团队新训练配方**：接触监督开启、自适应容忍度开启、控制延迟开启（每回合各环境独立抽0/5/10/15/20ms，所有关节共用）、未来关节参考开启，窗口0.02/0.10/0.20/0.40秒。未来根参考和未来脚接触参考关闭，无历史观测和时序编码器。使用 `train_delayed_contact_future.py`，不能用 `train_control_delay.py` 替代。关闭的根/接触窗口保留零输入占位，不提供这些未来信息；兼容辅助代码仍被保留。

本机 Isaac Sim/AppLauncher 不接受 `--headless`。使用 `HEADLESS=1`、`--viz none`，不添加旧教程的 `--headless`。

正式训练前，先由操作者在队友机器用小环境数进行验证；本次文档准备不执行这些命令：

```bash
HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/train_delayed_contact_future.py" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz" \
  --num_envs 8 --iterations 2 --eval_envs 8 \
  --control_delay on --delay_min_ms 0 --delay_max_ms 20 \
  --contact_supervision on --adaptive_tolerance on \
  --future_reference on --future_offsets 0.02 0.10 0.20 0.40 \
  --future_root_reference off --future_contact_reference off \
  --device cuda:0 --livestream 0 --viz none --seed 42 \
  --save_interval 1 --eval_interval 1 --logger tensorboard
```

这会产生一个真实短训练 run，不是收敛模型。通过后，按约定的正式参数另起新 run。团队正式训练已确定为4096环境、2000总迭代、TensorBoard，命令如下。也可在仓库根目录使用 `bash scripts/train_expert.sh "$ACTION"`，其默认参数与本节一致：

```bash
HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/train_delayed_contact_future.py" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz" \
  --num_envs 4096 --iterations 2000 \
  --control_delay on --delay_min_ms 0 --delay_max_ms 20 \
  --contact_supervision on --adaptive_tolerance on \
  --future_reference on --future_offsets 0.02 0.10 0.20 0.40 \
  --future_root_reference off --future_contact_reference off \
  --device cuda:0 --livestream 0 --viz none --seed 42 \
  --save_interval 50 --eval_interval 100 --logger tensorboard
```

省略 `--log_dir` 时自动分配 `run_NNN`。**以启动打印的 `TRAINING_OUTPUT` 为准**，短验证可能已占用 `run_001`。把正式输出路径保存为 `RUN_DIR`，不要照抄一个不存在或属于其他实验的目录。

若决定使用 W&B，在正式命令替换为 `--logger wandb --wandb_project <团队项目名>`，提前用个人/团队约定账号登录 bundled Python 的 W&B。密钥只保存在本机凭据配置中。数据转换仍可完全使用本地文件。

续训时使用该 run 原始入口、动作文件、环境数、seed、日志配置和方法设置。示例仅适用于上面的团队未来关节＋延迟 run：

```bash
export RUN_DIR="/实际的/TRAINING_OUTPUT/目录"
HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/train_delayed_contact_future.py" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz" \
  --resume "$RUN_DIR/last.pt" \
  --num_envs 4096 --iterations 2500 --control_delay auto \
  --adaptive_tolerance auto --contact_supervision auto \
  --future_reference auto --future_root_reference auto --future_contact_reference auto \
  --device cuda:0 --livestream 0 --viz none --seed 42 \
  --save_interval 50 --eval_interval 100 --logger tensorboard
```

`--iterations 2500` 表示续训至总共2500轮，不是再加2500轮。省略 `--log_dir` 会沿用 checkpoint 目录。正常中断应给保存退出留时间，勿直接强杀；从 `last.pt` 恢复最近已保存状态。

改变目标/观测、延迟开关、数据或实现身份通常需要新 run；现有签名检查会拒绝不兼容的精确续训。不要为了绕过错误删除 signature 或随意改冻结的训练入口。

### TensorBoard 查看训练曲线

在退出 Conda 的终端中运行以下命令，不启动仿真或训练：

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
"$ISAAC_PYTHON" -m tensorboard.main \
  --logdir "$MOTION_MODELS_ROOT/experts" --host 127.0.0.1 --port 6006
```

在同一机器浏览器打开 `http://127.0.0.1:6006`。SSH 操作时可将服务器6006端口转发到本地，再在本地打开同一地址。曲线用于观察训练过程，最终动作质量按双方既定标准验收。

## 8. 评估、播放与 MuJoCo 导出

固定评估（不加会修改排名的 `--update_best`）：

```bash
HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/eval_local.py" \
  --checkpoint "$RUN_DIR/best.pt" "$RUN_DIR/last.pt" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz" \
  --device cuda:0 --livestream 0 --viz none \
  > "$ACTION_DIR/reports/evaluation.txt" 2>&1
```

上例会写指定报告文件，需保留不同评估时换名。若标签迁移到不同机器，可显式指定 `--contact_labels` 指向同内容、同哈希的标注。

桌面 Isaac 策略回放：

```bash
HEADLESS=0 "$ISAAC_PYTHON" "$BM_REPO/scripts/play_local.py" \
  --checkpoint "$RUN_DIR/best.pt" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz" \
  --device cuda:0 --livestream 0 --viz kit --realtime
```

MuJoCo 导出：

```bash
HEADLESS=1 "$ISAAC_PYTHON" "$BM_REPO/scripts/export_mujoco.py" \
  --checkpoint "$RUN_DIR/best.pt" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz" \
  --device cuda:0 --livestream 0 --viz none
```

MuJoCo 播放：

```bash
conda activate "$GMR_ENV"
python "$BM_REPO/scripts/play_mujoco.py" \
  --bundle "$RUN_DIR/mujoco/best.pt" \
  --motion_file "$ACTION_DIR/beyondmimic/motion.npz"
conda deactivate
```

无桌面时可在 MuJoCo 播放命令加 `--headless --steps 500 --report <新的报告路径>` 检查运行结果，或约定远程桌面。MuJoCo 的 `--headless` 是其自己的有效参数。历史编码器等专用模型应使用对应文档中的播放入口，不能假定此通用入口支持所有变体。

MuJoCo bundle 默认仍引用动作路径；跨机器时显式传入实际 NPZ，内容哈希必须一致。训练续跑后需要重新导出，旧 bundle 不会自动更新；导出器拒绝覆盖已有文件，重新导出请加 `--output "$RUN_DIR/mujoco/best_after_resume.pt"`，播放时跟随该路径。

## 9. 团队配方与停用模块

新专家统一使用 `scripts/train_expert.sh`，底层为 `train_delayed_contact_future.py`。未来脚接触参考是观测输入，脚接触监督是奖励；关闭前者不会关闭后者。

根垂直窗口和未来脚接触窗口显式 `off`，其占位输入为零。历史观测/时序编码器未启用。评估、导出、MuJoCo 播放会导入一部分未来/历史辅助代码，这是共享代码依赖，不表示默认训练启用了相应方法。旧实验训练入口保留作为来源参考；队友不需要使用它们。

本次只交接从新视频训练，不需要迁移原作者已有专家，也不需要旧 checkpoint 作为初始化。新 run 的恢复仍按第7节操作。不要将不同入口、动作或方法的旧模型混入本流程。

## 10. 可选参考动作修复

GMR 中已有以下工具。全部工具保留为可选步骤。常用次序为：GMR → 站立过渡（可选）→ 支撑高度修复（必要时）→ 过渡减漂移（必要时）→ CSV/NPZ。站立过渡初始示例采用每端1.5秒过渡、0.5秒保持，可按实际动作调整；不是统一强制标准。不要把某个历史动作的修复结果当成通用参数。

| 需求 | 工具/文档 |
|---|---|
| 前后站立与进出过渡 | GMR `scripts/add_standing_transitions.py` / 同名 `.md` |
| 原动作内部支撑脚浮空 | `scripts/ground_feet.py`、`repair_support_feet.py` 及文档 |
| 站立过渡的水平漂移 | `scripts/reduce_transition_drift.py` / 同名 `.md` |
| 视频证据支持的跳跃高度修复 | `scripts/repair_video_jump_height.py` / 同名 `.md` |

每种候选输出使用独立路径，保留原视频/原动作。确定最终参考后再转 CSV/NPZ、重建对应标签并开新训练。运动学修复的接受检查不等于动作能够保持平衡或策略已学会。

## 11. 完成标准与常见问题

交接验收建议记录：团队 commit/tag；三套环境版本；资源校验；一个共同样例；每阶段输出路径和时长；短训练权重更新及保存/恢复；正式评估与策略回放结果。正式动作质量按负责人已与队友约定的标准验收；文档不另外发明阈值。不能仅以奖励增长或文件存在判定动作合格。

| 现象 | 先检查 |
|---|---|
| 拉代码后还是旧行为 | 是否用团队修改版、是否漏未跟踪源码、editable 安装是否仍指向官方目录 |
| 读不到预训练模型 | 是否在 GVHMR 根目录运行、权重相对目录和文件名是否完整 |
| PyTorch3D 导入/编译失败 | Python/Torch/CUDA/编译器 ABI、本地补丁和编译来源，不要装旧 Torch2.3 的专用 wheel 来碰运气 |
| 找不到 G1 URDF/mesh | BeyondMimic 的 assets 是否因 ignore 没有交付，mesh 相对引用是否齐全 |
| 动作太快或太慢 | 源 fps、GVHMR/PKL fps、CSV 同名 `.fps.json` 是否一致；输出50Hz不修正错误输入fps |
| GMR 命令成功但仍浮空 | 查看 grounding JSON 是否 skipped/rejected，按证据处理参考质量 |
| Isaac 报不认识 `--headless` | 使用本机约定的 HEADLESS 和 viz 参数；先核实队友 AppLauncher 的实际版本 |
| OOM | 先减少并行环境做验证；正式配置与续训环境数须重新明确，不凭显卡名假设4096一定可行 |
| 续训被签名校验拒绝 | 是否同一数据/标签、方法/入口/实现版本/控制参数；跨机器旧绝对路径是否需要显式覆盖 |
| 回放效果与参考不同 | 区分 GMR/NPZ参考播放与策略实际执行，核对 checkpoint、导出时间、motion哈希与控制配置 |

已核对训练入口参数、默认配方和本机包元数据；发布检查结果见 `manifests/validation.json`。队友机器的仿真、训练和质量验收仍需队友实际执行。交接准备不启动原机器训练。
