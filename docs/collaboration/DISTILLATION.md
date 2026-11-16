# MuJoCo 多教师 DAgger 核心交接

2026-11-16。负责人要求上传本机已用的核心代码；队友负责技能数量和本机路径适配。教师模型通过压缩包另行传输，不进入 Git。本次不启动原机器训练。

## 已交付的代码

均位于 `BeyondMimic_G1/`：

| 文件 | 用途 |
|---|---|
| `scripts/multiteacher_dagger/prepare.py`、`storage.py` | 固定教师/参考/源码哈希，准备新 run |
| `scripts/multiteacher_dagger/model.py`、`environment.py` | 学生、均衡回放、连续物理采样和教师标签 |
| `scripts/multiteacher_dagger/run.py` | 教师轨迹 → BC 初始化 → 在线 DAgger，支持续训 |
| `scripts/multiteacher_dagger/refine.py` | 难动作优先采样与教师前缀课程的新分支 |
| `scripts/multiteacher_dagger/inference.py`、`evaluate.py`、`play.py` | 纯学生加载、连续评估和回放 |
| `scripts/multiteacher_dagger/compare_quality.py` | 独立比较动作幅度、时序滞后等质量指标 |
| `scripts/mujoco_scheduler.py` | 教师切换标签及学生部署的过渡/延迟规则依赖 |
| `scripts/standing/evaluate.py` | 已有站立教师的连续物理验收；不是站立训练 |

原理与原机器历史命令见 [原版说明](../../BeyondMimic_G1/scripts/multiteacher_dagger/README.md) 和 [改进分支](../../BeyondMimic_G1/scripts/multiteacher_dagger/REFINEMENT.md)。这些原版文件保留了 `/home/wzq` 路径；队友使用下文的显式路径，不直接复制原机器命令。

这是纯监督动作 MSE 蒸馏：MuJoCo 在 CPU 推进物理、冻结教师产生标签，学生优化可使用 CUDA。没有新增 Isaac PPO 阶段。部署只加载一个学生网络，仍需要动作参考与机器人资源。`rounds` 是 DAgger 采样/监督循环数，不是专家 PPO 训练的 `iterations`。

## 当前接口和扩展边界

**当前版本固定四动作＋站立：`standing, squat, jump, highkneelift, dancing`，共五个教师。** 队友自己的五个动作，加上负责人四个动作，若要合并为九动作＋站立，必须先改接口；只在 JSON 添加教师会被准备流程拒绝。不要把不相干的动作重命名为现有角色来绕过检查。

适配时至少检查：

1. `model.py`：`NAMES`、每位教师观测补齐上限 300、`OBS_DIM=736`、Student 和 Replay；第一层包含两份教师观测、源/目标技能 one-hot 和过渡/历史字段。初始化假设站立教师输入 160、MLP 为 512/256/128/29。
2. `environment.py`、`storage.py`：教师集合、按参考哈希识别技能、共享物理/关节/PD/时钟一致性；每位教师沿用自己的观测、normalizer 和未来参考字段。历史编码教师当前拒绝接入。
3. `mujoco_scheduler.py`：`ACTIONS` 的命令词/目录、默认基础模型、动作队列、返回站立、站稳门控及技能切换规则。
4. `run.py`：所有动作的完整种子覆盖、进入/返回采样和均衡分组；`refine.py` 的 Dancing 40% 权重、其他动作 10% 和舞蹈前缀目前是四动作专用配方，不能原样套到九动作。
5. `evaluate.py`、`play.py`、质量对比及测试：扩展完整动作、连续序列、有向动作对和命令解析。12 个动作对来自四动作；九动作有 72 个有向对。
6. 改输入、技能表或采样方法时使用新 `PROTOCOL`/实验身份、新 run 和新源码快照；原 736 维学生及 optimizer 不能当作新维度模型的精确续训状态。

适配在准备 run 之前完成；准备后的源文件哈希会固定。不要通过删除哈希检查继续旧 run。

## 教师压缩包需要包含什么

每位教师必须是 `export_mujoco.py` 生成、带 metadata/probes 的 MuJoCo **bundle**，不是 PPO 根目录的原始 `best.pt`。负责人现有选择文件 `motion_models/experts/standing/selected_policy.json` 固定了四动作和站立 bundle。

压缩包需要包含或明确对应到队友已有文件：

- 五个所选导出 bundle，及选择文件中的 `action_bundles`、`action_bundle_sha256`、`bundle`、`bundle_sha256`、`validation_report`。
- 各 bundle `metadata.motion_file` 对应的原始 NPZ，内容必须匹配 `motion_sha256`。动作名相同不等于参考相同，不能随意重建或替换。
- `metadata.urdf` 指向的 URDF 和它引用的 mesh/资源；仓库已包含 G1 资源，需核对版本及控制参数。
- 若有 `future_contact_reference`，保留导出 bundle 中 `future_contact_data`。其他参考标签按导出器所需一并保留。
- 与站立 bundle SHA256 匹配的 120 秒验收报告。要在队友机器重做该验收，还需对应 `reset_bank.npz`。

**跨机器绝对路径不会自动迁移。** `Dispatcher` 直接读取 bundle 内的 motion/URDF 路径；仅修改选择 JSON 不能修复这些内部路径。队友应适配路径加载或从原 checkpoint 在本机重新导出；保留原文件，记录迁移前后哈希并复核 probes。不要把旧报告的哈希改成新 bundle 的哈希冒充重新验收。

本次检查发现：作者所选 squat bundle 指向的 `/home/wzq/motion_data/squat/beyondmimic/motion.npz` 当前不存在；相应本机物理夹具检查因此未能运行。**打教师包前须找回哈希匹配的参考，或用完整、重新验收的替代教师。** 不能只把五个权重压缩后就认为交付完整。

## 队友操作顺序

先更新仓库。已有本地改动先提交或备份，不覆盖适配工作；不要把原有单动作训练 run 改成蒸馏目录。

```bash
cd "$HOME/g1-motion-training"
git pull --ff-only origin main
source scripts/env.sh
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$GMR_ENV"
python -c 'import torch, numpy, scipy, mujoco; print(torch.__version__, mujoco.__version__, torch.cuda.is_available())'
conda deactivate
```

使用原有 GMR Conda 环境。该环境已含 torch、numpy、scipy、mujoco，不要求另装 Isaac 或用 bundled Python 运行 DAgger。当前核心不接入 TensorBoard logger，训练写 `training.jsonl`、逐轮 JSON 报告和 checkpoints。

先完成技能表/路径适配及教师各自实际回放，再准备选择 JSON。原版四动作选择结构见 [模板](../../config/dagger_selection.example.json)；路径与 SHA256 填真实值，报告必须由相应模型真实验收产生。模板里的占位值不能直接训练。

以下命令展示原版四动作接口。**扩展后的九动作版本必须先完成对应测试和教师基线，不是直接运行此模板即可。** 模型和数据目录都必须是全新、不同且位于源码仓库外的目录；`--selection`、`--data-dir` 始终显式传入，避免落到作者的默认绝对路径。

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
source "$CONDA_BASE/etc/profile.d/conda.sh"
export DAGGER_RUN="$MOTION_MODELS_ROOT/multiskill/team_dagger/run_001"
export DAGGER_DATA="$MOTION_DATA_ROOT/multiskill/team_dagger/run_001"
export DAGGER_SELECTION="$MOTION_DATA_ROOT/multiskill/team_dagger/selected_policy.json"
conda activate "$GMR_ENV"

python "$BM_REPO/scripts/multiteacher_dagger/prepare.py" \
  --run-dir "$DAGGER_RUN" --data-dir "$DAGGER_DATA" --selection "$DAGGER_SELECTION"

python "$BM_REPO/scripts/multiteacher_dagger/run.py" \
  --run-dir "$DAGGER_RUN" --device cuda:0 \
  --warmup-updates 1000 --rounds 40 --updates-per-round 200 \
  --batch-size 512 --beta-decay-rounds 10
conda deactivate
```

先用**另一套全新 run/data 目录**准备检查 run，再执行 `run.py --run-dir <检查run> --smoke --device cpu` 或 `cuda:0`。它会真实采集教师、做少量监督更新，标记 validation-only；不能把检查 run 续训成正式模型。正式预算只是原版试验起点，不保证新增动作收敛。

续训时沿用相同身份参数，给 `run.py` 加 `--resume`；例如 `--rounds 80` 表示训练到总共 80 轮。只恢复最后完整 round，不恢复中途物理状态。改进分支用 `refine.py --parent-checkpoint <完整checkpoint> --run-dir <新目录> --data-dir <新数据目录>`；动作扩展后先修改其专用采样配方。

纯学生验证与回放：

```bash
conda activate "$GMR_ENV"
python "$BM_REPO/scripts/multiteacher_dagger/evaluate.py" \
  --bundle "$DAGGER_RUN/student_latest.pt" --suite pairs --control-delay-ms 20 \
  --report "$DAGGER_DATA/reports/student_pairs_delay20_v001.json"
python "$BM_REPO/scripts/multiteacher_dagger/play.py" \
  --bundle "$DAGGER_RUN/student_latest.pt" --commands '深蹲,跳舞,高抬腿,开合跳'
conda deactivate
```

测试其他延迟时用新报告名；覆盖每位带延迟的教师，不能沿用原文“仅 Dancing 带延迟”的历史描述。验收查看报告 `passed`、动作完成、物理轨迹、`teacher_queries=0`、`teacher_control_steps=0`、case 内重置为零；MSE 下降不等于动作合格。学生包自动保存，不需再运行专家用的 `export_mujoco.py`。保留 `last.pt` 供续训，`student_NNNN.pt` 供纯学生部署；回放仍依赖参考文件和机器人资源。

## 检查与来源记录

核心逐字节复制自作者当前工作区，未修改原机器代码、教师或已有模型。原版训练预算及绝对路径仅为历史接口，不代表队友环境已验证。文件来源和实际检查见 `manifests/distillation-validation.json`；源码清单已更新。

```bash
conda activate "$GMR_ENV"
cd "$BM_REPO"
python -m unittest discover -s tests -p 'test_multiteacher_dagger.py' -v
python -m unittest discover -s tests -p 'test_dagger_refinement.py' -v
python -m unittest discover -s tests -p 'test_dagger_quality.py' -v
python -m unittest discover -s tests -p 'test_mujoco_scheduler.py' -v
python -m unittest discover -s tests -p 'test_transition_interpolation.py' -v
conda deactivate
```

物理夹具测试默认跳过，避免自动访问作者文件。完整准备好教师后，显式设置 `DAGGER_TEST_SELECTION` 为本机选择文件；已有同源码第 40 轮学生时可设置 `DAGGER_TEST_PARENT`。跳过物理测试不等于通过物理验收；适配后的接口还需补齐对应合约。
