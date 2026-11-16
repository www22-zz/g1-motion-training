# 四动作与站立的多教师 DAgger

这是独立的纯监督蒸馏入口，与 `scripts/unified_motion` 的跑步／深蹲 PPO 实验分开。
第一版复用现有 MuJoCo 模型和已经验证过的调度规则采样；MuJoCo 物理和教师推理在 CPU，
学生的监督优化可使用 CUDA。没有 Isaac PPO、critic、回报或优势估计。
本实现面向当前 MuJoCo 控制系统；尚未验证 Isaac 和真机迁移。

## 实现

- `prepare.py`：读取 `standing/selected_policy.json`，固定四个动作与站立的导出文件，
  检查文件哈希、站立报告、机器人控制参数及每位教师的 Isaac/MuJoCo probe。
  创建新外部目录、源码快照、参考包和 manifest，不启动训练。
- `environment.py`：继承现有调度器的动作队列、站稳门控、参考对齐和共享延迟队列。
  每个教师使用自己的原始观测、normalizer 和 actor。
  同一控制时刻先查询标签，再决定由教师还是学生执行，之后物理时间真实推进。
- `model.py`：一个 `736 → 512 → 256 → 128 → 29` ELU 学生。
  输入包含源／目标参考对应的两组原始观测（分别补齐到 300 维）、源／目标技能 ID、
  调度阶段、参考进度、混合进度、C2 边界条件、最近三个 issued target 及当前模拟延迟。
  补零只表示该教师没有这些字段；不把缺失的脚标签当成腾空。
  物理状态字段和参考字段均保留既有项目的坐标与单位约定。
- `run.py`：先采集完整专家轨迹并做 BC 初始化，再反复进行学生闭环采样与监督更新。
  学生最初复用站立网络；新的归一化通过第一层权重／偏置变换保留初始站立函数。
  从专家轨迹估计一次学生 normalizer 后固定，教师 normalizer 全程固定。
- `inference.py`／`play.py`：只加载一个学生和参考元数据，不打开任何专家 checkpoint。
  仍依赖固定 NPZ、URDF／网格和相应参考脚标签；这些不是新增控制网络。

当前教师输入：站立／深蹲／高抬腿 160 维，开合跳 276 维，Dancing 300 维。
Dancing 的 300 维包括 8 维关闭的根部未来参考占位和 16 维未来脚接触字段，不能删列重排。
共享物理由已选深蹲导出的 capsule 模型构建，积分 2.5 ms、控制 20 ms，与现有调度器一致；
这不是把原来各独立训练的碰撞几何重新统一训练。

## 标签与动作切换

正常执行由对应动作专家标注。进入动作／返回站立时，使用现有调度器的双教师混合与
C2 边界平滑输出作为标签。学生输入显式包含这段规则依赖的条件。
标签是 **进入延迟 FIFO 之前的 issued action**，不是延迟后已施加的 PD target。
各教师和学生的 previous_action 都表示上一条实际发出的指令。

同一片段与连续指令序列内部不重置 qpos／qvel，不清空延迟历史。训练仅在明确的 episode
边界调用重置；失稳会记录失败并结束该 episode，下一训练 episode 才重新开始。
部署与评估没有专家救援，也不在失稳后自动瞬移继续。

## 采样与优化

首次采集必须完整通过五个教师 episode，覆盖 13 个组：站立 1 组、四动作正常执行 4 组、
进入动作 4 组、返回站立 4 组。随后保留专家种子回放；每个训练 batch 的一半来自种子，
另一半来自累积的在线 DAgger 回放。各组均衡抽样，组内再均衡抽取已有的 10 个进度分箱，
避免长 Dancing 挤占短动作，也避免回放只聚集在开头。每组使用有界 reservoir，而非无限存储。

第 `r` 轮教师执行概率 `beta=max(0,1-r/beta_decay_rounds)`；默认第 10 轮开始完全由学生控制。
这里按概率选择完整教师／学生输出，不是在 DAgger 中强行平均两个动作。
即使由学生执行，标签仍在它实际访问的同一个状态上查询。
动作切换中的双教师混合则是原调度器监督规则的一部分。

唯一优化损失为归一化动作空间的 MSE，Adam 默认学习率 `3e-4`，梯度范数上限 1。
BC warmup 是为学生闭环采样准备初始控制能力；后面没有固定的 PPO 阶段。
默认 1000 次 warmup、40 轮 DAgger、每轮 200 次更新只是首版可复现的试验配置，
不构成已验证的收敛轮数或成功率承诺。round 是一次采样／监督更新循环，与 PPO iteration 不同。

## 创建与训练

以下目录必须未被使用。原专家、原控制器选择与单动作训练 checkpoint 不会被覆盖。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/prepare.py \
  --run-dir /home/wzq/motion_models/multiskill/four_actions_dagger/run_001

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/run.py \
  --run-dir /home/wzq/motion_models/multiskill/four_actions_dagger/run_001 \
  --device cuda:0 \
  --warmup-updates 1000 --rounds 40 --updates-per-round 200 \
  --batch-size 512 --beta-decay-rounds 10

conda deactivate
```

模型和 optimizer／回放／随机数状态位于该模型目录；种子回放、源码快照和逐轮报告位于
`/home/wzq/motion_data/multiskill/four_actions_dagger/run_001/`。
`student_NNNN.pt` 是对应轮次的独立播放包；`last.pt` 用于续训；`student_latest.pt` 是最新学生。
不自动创建或提升 `best.pt`，监督训练 MSE 不等于物理闭环效果。

## 续训

保存边界是完整 DAgger round；中断时从最后完成的一轮继续。`--rounds` 表示最终总轮数，
例如从第 40 轮到总共 80 轮。warmup／每轮更新数、采样参数等身份字段必须与原 run 一致。
冻结文件变化会拒绝续训。每轮重新开始独立 episode，因此不恢复半段物理轨迹。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/run.py \
  --run-dir /home/wzq/motion_models/multiskill/four_actions_dagger/run_001 \
  --device cuda:0 --resume \
  --warmup-updates 1000 --rounds 80 --updates-per-round 200 \
  --batch-size 512 --beta-decay-rounds 10

conda deactivate
```

## 物理评估与播放

评估只运行学生：120 秒站立、四个完整动作、四动作连续序列；`pairs` 再检查 12 个有向动作对。
每个测试 case 可以独立初始化，但一个 case 的技能之间不得重置。
报告检查完整完成、原调度器的跟踪／姿态／站立漂移阈值、case 内重置次数和教师调用次数。
固定种子和起点的通过结果不等于任意扰动、任意时刻切换或真机保证。
可用新报告文件名分别测试 `--control-delay-ms 0/5/10/15/20`，该参数只影响原本带延迟的 Dancing。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/evaluate.py \
  --bundle /home/wzq/motion_models/multiskill/four_actions_dagger/run_001/student_latest.pt \
  --suite pairs --control-delay-ms 20 \
  --report /home/wzq/motion_data/multiskill/four_actions_dagger/run_001/reports/student_pairs_delay20_v001.json

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/play.py \
  --bundle /home/wzq/motion_models/multiskill/four_actions_dagger/run_001/student_latest.pt \
  --commands '深蹲,跳舞,高抬腿,开合跳'

conda deactivate
```

终端可继续输入动作、站立、状态、退出。当前版本失稳时结束播放，不掩盖失败。

## 有界功能检查

新建独立目录，用 `run.py --smoke --device cpu` 或 `cuda:0` 运行完整教师基线、5 次 warmup、
一轮受限学生采样和 2 次优化。输出标注 `validation_only=true`，不能作为正式策略或续训父模型。
评估／播放它需显式 `--allow-validation-only`；缩短站立检查不能获得正式通过标记。

合约测试涵盖原教师调度器的物理一致性、学生执行与教师标签的先后关系、纯学生部署不加载专家、
初始化归一化变换、技能／进度均衡和回放随机数恢复。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
cd /home/wzq/BeyondMimic_G1
python -m unittest discover -s tests -p 'test_multiteacher_dagger.py' -v
conda deactivate
```
