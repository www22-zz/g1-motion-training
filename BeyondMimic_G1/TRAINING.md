# 本地 G1 PPO 训练与断点续训

新动作默认目录和最新命令见 [DATA_STORAGE.md](DATA_STORAGE.md)。省略 `--log_dir` 的新训练
会自动保存到 `~/motion_models/experts/<动作名>/run_NNN/`；续训省略它时自动沿用检查点目录。
模型目录同时记录 `run_info.json`，包含动作路径、内容哈希及训练配置。
下文 tennis 示例使用项目外的模型目录。

使用本机 Isaac Sim 自带 Python；不需要激活 Conda。动作使用修正后的 `tennis_isaaclab3.npz`。


## 默认自动脚接触标注与监督

本机新动作常规入口现在是 `scripts/csv_to_npz.py` → `scripts/train_control_delay.py --control_delay on`；
旧入口保持冻结供原模型续训。常规队列新run默认保留0～20ms额外控制延迟，支持显式关闭。
新训练默认启用脚接触监督和自适应身体位置容忍度，不需要额外传入标注路径，也不需要已有基线模型。
NPZ 自动生成接触标签及运动/静止标签；后者保存在 `annotations/activity_auto/`，用于分段统计和自适应课程。

- 转换最终训练 NPZ 后，自动生成左右脚接触标签、可信权重、CSV、接触高度检查图和报告。
- 标注保存在动作目录的 `annotations/contacts_auto/`。按动作内容、机器人描述和算法版本区分，匹配时复用；原始 NPZ 和旧标注不覆盖。
- 不确定高度、起落转换和严重穿地帧不参与接触奖励。默认惩罚幅度 0.5、地面法向力阈值 10 N。
- 自动流水线会经过 `contact_labels` 阶段；单独调用训练入口时，如缺标签，也会先自动补齐。
- `run_motion_pipeline.py`、`run_four_actions.py` 在训练前统一准备接触及活动标签，即使恢复队列时跳过了 NPZ 转换，也会检查和复用标注缓存。
- 人工检查发现错误时，制作新版本，再用 `--contact_labels /绝对路径/contacts.npz` 选择。自动生成不代表人工审核或真机可行性验证。
- 这是接触时序监督，不保证脚底锁定或消除滑脚。

做无接触监督对照时，在常规训练命令追加：

```bash
--no_contact_supervision
```

转换阶段单独跳过标注可用 `--no_contact_labels`；若后续新训练仍使用默认监督，训练入口会自动补齐标签。

旧模型 `--resume` 默认继承原目标：旧基线继续不带监督，已带接触监督的模型继续使用原标签、权重和阈值。
不能通过续训切换监督开关或改变标签/奖励；应新建运行。
`eval_local.py`、`play_local.py` 会读取模型对应的标注配置；`export_mujoco.py` 同时支持旧基线和接触监督模型。
MuJoCo 新导出明确记录实际碰撞几何；旧导出包保持原行为。

原 W&B registry 的 `scripts/rsl_rl/train.py` 和多技能/站立专项入口保持原任务定义；上述默认行为适用于本机常规单动作流水线。

## 开始训练

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/train_control_delay.py \
  --motion_file /home/wzq/motion_data/tennis/beyondmimic/motion.npz \
  --control_delay on --delay_min_ms 0 --delay_max_ms 20 \
  --num_envs 4096 --iterations 1000 --device cuda:0 --viz none \
  --logger wandb --wandb_project g1-motion-tracking \
  --log_dir /home/wzq/motion_models/experts/tennis/run_001
```

同一目录只保留两个正式检查点，更新时覆盖：

- `best.pt`：固定评估中表现最好的策略，同时含完整续训状态。
- `last.pt`：最近保存的完整训练状态，推荐用它续训。

默认每 50 轮覆盖 `last.pt`；第一轮、正常结束、评估完成以及主动停止时也保存。
不再生成 `model_N.pt` 或 `compat_model.pt`。
先写同目录临时文件并同步到磁盘，写成功后原子替换正式文件；磁盘写入失败保留旧检查点。
断电或强制杀进程时可能留下未使用的隐藏 `.tmp` 文件，原有正式文件仍可用于恢复。

## 评估与“最优”定义

第一轮、每 100 轮以及正常训练结束时评估。`--eval_interval` 可以修改间隔。
从参考动作前半段均匀选定起点，跟踪各自的剩余片段；默认给前 32 个环境评分（不足时使用全部环境）。
固定起点、评估随机种子和动作数据；使用策略确定性输出，关闭初始姿态扰动及外力推搡。
保留启动时已生成、由训练种子确定的机器人参数随机化，观测噪声使用固定随机种子。
按下列顺序比较评估结果：

1. 片段完成率较高者优先。
2. 完成率相同时，平均跟踪进度较高者优先。
3. 上述相同时，有效跟踪帧上的平均身体位置误差较小者优先。

`best.pt` 表示本次固定评估协议下已测到的最优，并不保证真机表现或任意环境下全局最优。
评估数据不进入 PPO 经验、观测归一化或训练奖励统计。评估复用同一仿真器，结束后重新开始训练回合。
物理世界仍会推进全部并行环境，因此评估也有时间开销；实际训练时间比此前纯训练短测估算略长。

W&B 增加 `Eval/completion_rate`、`Eval/mean_progress`、`Eval/mean_position_error` 和 `Eval/valid_tracking_samples`。

## 主动中断

训练开始后按一次 **Ctrl+C**，或发送 SIGTERM。程序等待当前 PPO 更新完成，然后保存 `last.pt` 并退出。
若正处于评估，会取消本次未完成的评估，保持已有 `best.pt`。
请等待 `TRAINING_FINISHED ... stopped=True` 后再关闭终端。SIGKILL/断电无法触发主动保存，只能使用上一次检查点。

## 恢复训练

保留原命令并追加：

```bash
--resume /home/wzq/motion_models/experts/tennis/run_001/last.pt
```

`--iterations` 表示**总目标轮数**。例如保存于第 300 轮，仍设置 `--iterations 1000`，就再训练 700 轮。
已经达到总目标时会提示 `TARGET_ALREADY_REACHED`，不会重复训练或覆盖模型。

必须沿用同一个训练目录（省略 `--log_dir` 时自动采用 `--resume` 所在目录），并保持动作内容、环境数、训练种子、策略结构、PPO 参数和评分协议一致。
脚本检查这些设置，避免把不同实验误当成续训。保存/评估间隔及总目标轮数可调整。
同一目录已有模型时，必须显式传 `--resume`，以免误覆盖。

检查点恢复 actor、critic、观测归一化、优化器状态、学习率、已完成轮数、动作采样统计、随机数状态和最优记录。
仿真场景及进行到一半的回合重新初始化；这不是逐物理帧的精确快照重放。

如果原运行使用 W&B，检查点记录 run ID，续训时在同一个 run 中继续记录，项目名称保持不变。
若原检查点使用 TensorBoard，之后改用 W&B 会新建运行。W&B 登录凭据仍由本机 SDK 管理。

## 验证

纯逻辑检查：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/tests/test_local_checkpoints.py
```

实际恢复及 Ctrl+C 验证使用 8 个环境与临时目录，不启动正式 4096 环境训练。

本机验收（2026-10-16）已通过：4 项逻辑检查；真实 PPO 训练 2 轮后恢复到 4 轮，实际发送 Ctrl+C 保存退出，再恢复到 6 轮。
优化器步数由 40 增至 80、120；观测归一化计数继续增长、学习率恢复、最优记录保留，目录仅含 best.pt 与 last.pt。
本次验收产生的测试模型、报告、日志及归档目录已按用户要求全部删除。W&B 续训参数经过模拟 SDK 检查，本次未新建云端测试训练。

## 查看训练后的实际控制效果

使用兼容当前 IsaacLab 3 / RSL-RL 5 检查点的本地播放入口：

```bash
HEADLESS=0 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/play_local.py \
  --checkpoint /home/wzq/motion_models/experts/tennis/run_001/best.pt \
  --motion_file /home/wzq/motion_data/tennis/beyondmimic/motion.npz \
  --device cuda:0 --livestream 0 --viz kit --realtime
```

默认一个机器人、固定相机，从第 0 帧开始循环。失败时终端输出 FAILED，完成片段输出 COMPLETED；两者都会重新开始。
策略通过关节目标和物理仿真控制机器人，没有逐帧覆盖参考姿态；只在重启片段时初始化状态。
关闭外力推搡和初始姿态扰动，保留启动参数随机化与观测噪声；这是观看设置，并非训练中 32 个固定起点的完整评分复现。
显式 reset 后立即刷新参考位置和方向，播放、训练开始及评估前后共用同一处理。刷新不会推进参考帧或更新失败采样统计。
不会训练、创建 W&B 运行、导出模型或覆盖检查点。Ctrl+C 退出。
默认始终播放评分最优的 best.pt；last.pt 用于断点续训或对比最新策略；--start_frame 可以指定动作起点，--steps 可以限制播放控制步数。

## 重置同步修复与评估协议 v2（2026-10-17）

此前显式 env.reset() 没有立即刷新对齐后的身体参考位置和方向，第一步可能误判失败。
现使用 MotionCommand.refresh_reference() 与 reset_motion_env() 同步参考与观测，不再通过减一帧再调用 _update_command() 来刷新，避免副作用。
自动回合重置仍由现有 command.compute() 更新；奖励、控制频率、PPO 超参数没有更改。

修复后的评分协议标记为 2，新训练在 W&B 记录 Eval/protocol。
旧 W&B 曲线保留历史记录；本地检查点的评分基准在重评后更新，不与旧协议分数直接比较。
从协议 1 检查点续训时，只允许这项协议升级，其余训练设置仍必须匹配；程序先重评目录内已有 best.pt 和 last.pt，按统一规则把胜出的完整检查点写入 best.pt，再恢复所选续训文件。
重评不学习新权重；best.pt 随评分更新，last.pt 保留自己的策略、优化器及训练进度，只更新最优记录和评分协议。没有历史中间模型，因此无法重评已经被覆盖的各轮策略。

单独重新评估现有模型（不训练，不创建 W&B 运行，不保存模型）：

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/eval_local.py \
  --checkpoint /home/wzq/motion_models/experts/tennis/run_001/best.pt \
               /home/wzq/motion_models/experts/tennis/run_001/last.pt \
  --motion_file /home/wzq/motion_data/tennis/beyondmimic/motion.npz \
  --device cuda:0 --viz none
```

默认复用原训练环境数、启动随机种子、32 个固定起点和评估种子。可用 --num_envs 减小规模，但启动随机化不同，分数不应视为原布局的完全复现。
--verify_reset 会先构造旧参考数据，验证刷新消除初始误判，且参考帧、失败采样统计和随机数状态不变。
输出 LOCAL_EVALUATION，包含完成率、进度、跟踪误差和 first_step_failures（首步终止数）；首步终止也可能来自实际跟踪失败，不能仅凭该数认定为缓存问题。

修复验收：7 项逻辑检查通过；原 4096 环境布局内对 32 个固定起点进行真实物理评估。
构造旧参考时 32/32 个初始高度判断错误，刷新后 0/32，参考帧、采样统计与 CUDA 随机数状态不变。
第 700 轮 best.pt：完成率 30/32（93.75%），平均进度 95.397%，有效帧平均身体位置误差 0.1061 m，首步终止 0。
第 1000 轮 last.pt：完成率 31/32（96.875%），平均进度 97.768%，有效帧平均身体位置误差 0.0997 m，首步终止 0。
两份文件哈希及 actor/critic（含归一化）状态均未改变，没有训练或创建新模型、W&B 运行。
上述是首次只读重评的历史结果，后来追加了持久化最优模型重选：当 last.pt 获胜时将其完整状态写入 best.pt，而不是改变播放目标。固定片段评分不代表任意条件下成功率或平滑度保证。

## 最优模型重选

播放始终使用 best.pt，续训通常使用 last.pt。重评后需要修正旧模型排名时，在上述 eval_local.py 命令末尾增加 --update_best。
必须同时评估同一目录的 best.pt、last.pt，使用原训练环境数；全部评分成功且评估期间文件未变化后才更新。
按完成率、平均进度、位置误差依次比较，完全相同时保留已有 best；不依据文件名或最新轮数强行选择。
best.pt 保存获胜模型完整的权重、归一化、优化器和训练进度；last.pt 始终保留自己的完整续训状态。
新训练过程原有的自动最优模型保存继续生效。无需根据每次比较结果修改播放命令。

本次重选已执行：在同一物理评估中，第 1000 轮策略以 31/32 完成率胜出，已保存为 best.pt；best.pt 和 last.pt 当前均对应第 1000 轮。
last.pt 的权重、优化器和训练状态内容指纹与重选前一致，仅修正评分元数据；没有继续训练。8 项逻辑检查通过，包含最新策略更差/打平时保留旧 best 的检查。

## 自动识别参考动作的运动与静止（2026-10-25）

`csv_to_npz.py` 保存最终机器人参考动作后，会自动生成运动／静止标签，与脚接触标签独立。
现有 NPZ 可单独处理，无需仿真或训练：

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/motion_activity_workflow.py \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/beyondmimic/motion.npz
conda deactivate
```

结果存入 `~/motion_data/<动作>/annotations/activity_auto/<内容版本>/`：
`activity.npz`（逐帧布尔 moving 标签与运动信号）、`summary.json`（参数、来源哈希及半开时间段）、
`signals.csv` 和 `timeline.svg`。参考数据、识别算法或参数变化会生成新版本，已有版本不覆盖。
橙色代表运动，蓝色代表静止保持。静止保持不限于站立，深蹲保持也可以静止。

识别只读取参考动作：根节点平移／角速度、左右臂腿和腰部各组的关节角速度 RMS、
关键身体点在根节点坐标系中的速度。任一信号超过进入阈值即进入运动，所有信号低于退出阈值持续 0.30 秒才退出；
平滑窗口约 0.12 秒，短于 0.40 秒的内部静止间隙合并到运动，运动边缘再保护 0.12 秒。
这避免把抬腿顶点和换脚瞬间判作静止，也会保守地把姿态准备、收腿归位归入运动。
默认速度阈值是初始工程参数，不是动作语义标注或通用最优值。
独立脚本的 `--config` 可提供 ActivityConfig 参数 JSON 做离线校准；当前训练评估使用默认参数，
不会自动采用任意离线自定义版本。

本地训练的固定评估和 `eval_local.py` 增加 `moving_*`、`static_*` 指标：
参考帧数、有效样本数、失败次数、参考帧覆盖率、位置误差（米）和平方误差（平方米）。
每帧先平均，再在同一类别内平均，因此重复起点导致某帧多次采样不会增加其权重；
两个类别独立报告，不让站立时长改变运动误差。终止帧只计失败，排除重置后的假低误差，
未访问帧不会填零，无有效样本的类别省略误差项。协议 v2 的最后一帧不执行跟踪步，覆盖率中会如实显示缺失。
这些分组指标仅为诊断；旧的总误差与 best.pt 排名规则保持一致。

自动识别和分组统计现已用于下文的自适应奖励 std 控制：使用运动段平方误差，并结合覆盖率、失败和完成率检查，不能只用成功样本的误差收紧。

## 参考动作首尾平滑工具（2026-10-25）

`scripts/smooth_reference_transitions.py` 根据 GMR 的 `standing_transitions` 元数据定位首尾过渡窗口，
各覆盖约 0.2 秒原动作端点；没有元数据时可用重复的 `--window START END` 指定 GMR 帧范围。
整段联合求解关节／根节点轨迹的三阶差分、姿态保真及足部路径约束，
保留每个窗口最外侧三个样本，避免把运动端点速度强制归零。
检查求解收敛、jerk 改善、脚部路径变化及新增穿地后才发布新版本。
该工具不会启动训练或覆盖原参考。默认运动学模型是 GMR G1；最终训练几何须在 NPZ 上另行验证。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/smooth_reference_transitions.py \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/gmr/motion.pkl \
  --output /home/wzq/motion_data/High_Knee_Lift/gmr/transitions_smooth_NEW
conda deactivate
```

平滑后的 PKL 经过 GMR CSV 导出时，侧车保存过渡窗口并推荐 C2 重采样。
`csv_to_npz.py --interpolation auto` 读取该推荐：在过渡窗口内使用位置／关节三次样条和 SO(3) 旋转样条，
窗口边缘平滑淡出修正，窗口外保留旧的线性／球面插值，避免改变快速运动的接触和腾空。
重采样后检查机器人关节范围，超限时拒绝输出而不是截断关节值。
没有推荐的旧 CSV 默认仍使用原线性方法；`--interpolation linear` 可显式选择旧方法。
新 NPZ 仍自动生成活动标签和接触标签。可用的高抬腿候选参考为
`/home/wzq/motion_data/High_Knee_Lift/beyondmimic/transitions_smooth_v002/motion.npz`，
对应 `/home/wzq/motion_data/High_Knee_Lift/gmr/transitions_smooth_v003/motion.pkl`。
原模型的参考路径和检查点保留；新参考需要作为新训练实验，不能冒充旧模型的精确续训输入。

## 接触监督＋自适应位置容忍度（2026-10-25）

本地 `train_local.py` 新运行默认开启自适应，`--adaptive_tolerance off` 保留固定宽度对照；
`--adaptive_tolerance on` 显式开启。`auto` 续训沿用检查点配置，不能通过 resume 改变训练目标。
两种自动流水线也支持相同开关，默认 `auto`，并在队列状态中记录请求值；实际配置和课程状态以训练检查点为准。
以后的新动作沿用上面的常规训练命令即可，无需再运行双模型实验脚本，也无需手工分段。
固定容忍度的旧模型续训仍保持固定；要切换自适应，请新建运行。
仅 `motion_body_pos` 的 std 可变；全局位置、姿态、速度与脚接触监督配置不随课程变化。

初始 std=0.30m，下限=0.10m。每轮收集运动参考帧的身体位置平方误差，
每帧先平均再汇总，排除自动重置样本；覆盖率不足 95%、误差无效或真实失败比例超过 1% 时保持不动。
正常超时不计作真实失败。误差 EMA 系数 0.02，目标 std=sqrt(EMA)，每次 PPO 更新完成后最多下降 0.5%。
同一轮采样及优化期间奖励宽度固定，不会在 PPO 多轮优化中途改变奖励定义。

前 50 轮不收紧；还需连续两次固定评估达到 95% 完成率、运动和静止参考帧覆盖率达到 95%、
静止段无失败，且静止段 MSE 不超过已接受最佳值的 1.5 倍加 0.0001 平方米。
评估不通过会关闭收紧门槛；静止帧不存在时跳过对应检查，运动帧不存在时不开启课程。
宽度只减不增。以上是保守初始工程参数，不表示已验证最优。

TensorBoard/W&B 的 `Tolerance/` 下记录 std、EMA、覆盖率、真实失败比例和评估门槛。
检查点保存课程配置、EMA、当前 std、静止基准和成功评估次数；恢复时一并恢复，
并验证识别算法、课程实现和标签身份。评估入口按每个模型的检查点恢复 std，
best.pt 的排序继续使用固定的完成率、进度、实际位置误差，不按可变训练奖励选优。

`scripts/train_tolerance_pair.py` 是当前授权的两组顺序训练入口：两组共用新平滑 GMR、
脚接触监督、种子 42、4096 环境、1700 更新及 32 个评估环境。
失败或停止会中止后续任务，不自动恢复其他暂停的队列。
计划和进度：`/home/wzq/motion_data/_system/queues/high_knee_tolerance_pair_v001.json`。


## 可选的未来参考窗口第一版（2026-10-26）

使用 `scripts/train_future_reference.py`，完整设置及命令见 [FUTURE_REFERENCE.md](FUTURE_REFERENCE.md)。
新增四个未来时刻 `.02 .10 .20 .40` 秒的参考关节位置变化；`on` 读取未来，`off` 为同尺寸零输入对照。
两组都保留脚接触监督、自适应容忍度、现有奖励时间轴和 MLP 隐层。
原 `train_local.py` 及旧模型的 160 维观测保留，窗口模型为 276 维，切换方法须新建训练。
不同窗口模式请分别调用 `eval_local.py`，让每次评估恢复该模型保存的观测设置。
本次实现只进行了逻辑测试、零 PPO 更新的仿真检查与未训练网络的导出一致性检查，没有启动正式训练。

## 可选：额外控制延迟

将常规入口换为 `scripts/train_control_delay.py`，可加 `--control_delay on --delay_min_ms 0 --delay_max_ms 20`。
每回合每环境抽取0/5/10/15/20ms，关节目标按物理子步排队后交给原隐式PD执行。
默认不自动开启；`auto` 续训继承检查点，变更设置需要新run。导出与独立MuJoCo播放恢复同一毫秒协议。
完整说明和当前支持范围见 [CONTROL_DELAY.md](CONTROL_DELAY.md)。

常规队列默认：新run额外控制延迟开启；续训继承原入口与配置。
`run_motion_pipeline.py` / `run_four_actions.py --control_delay off` 可关闭。
手动使用底层入口时显式传 `--control_delay on`；006按原组合入口恢复，旧检查点不迁移。

## 历史观测实验

新入口 `scripts/train_history_reference.py`，默认沿用006的未来关节＋接触参考、0～20ms延迟、
当前接触监督和自适应容忍度。`--actor_history on` 使用过去4帧，`off` 在同尺寸槽位重复当前帧。
Actor均672维，Critic保持426维，需新run。旧006仍使用原入口恢复。
详见 [HISTORY_REFERENCE.md](HISTORY_REFERENCE.md)。历史未设为常规新任务的自动默认，等待A/B结果。


## 时序编码历史（008实验）

使用 `scripts/train_temporal_history.py`，从零训练2000轮；历史通道/时间长度不变，改为32维时间编码＋独立当前通路。006与007的2000轮快照作为对照。详见 [TEMPORAL_HISTORY.md](TEMPORAL_HISTORY.md)。该入口暂不设为常规流程默认。
