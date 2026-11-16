# MuJoCo 指令调度器

支持深蹲、开合跳深蹲、高抬腿、跳舞四个已经导出的 G1 策略。在同一个 MuJoCo
模型和同一个物理状态上运行，切换时只改变策略输出和参考指令，不重置机器人。
参考轨迹自动按机器人当前位置和平面朝向对齐，保持原始离地高度。

## 启动

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/mujoco_scheduler.py
conda deactivate
```

MuJoCo 窗口打开后，在启动它的终端输入指令并回车。窗口可用鼠标旋转和缩放。
输入 `退出` 或关闭窗口结束运行。

| 输入 | 行为 |
| --- | --- |
| `深蹲` | 执行 squat 策略的一整段动作 |
| `开合跳` | 执行 Jumping_Jack_and_Squat 策略的整段组合动作 |
| `高抬腿` | 执行 High_Knee_Lift 策略的一整段动作 |
| `跳舞` / `舞蹈` / `dance` / `dancing` | 执行 Dancing 策略的一整段动作 |
| `跳舞2次` | 连续执行两遍舞蹈，中间返回站立并等待站稳 |
| `深蹲2次` | 连续执行两遍整段策略 |
| `先深蹲然后高抬腿再开合跳` | 加入顺序队列 |
| `停止` / `站立` | 清空后续队列，当前动作执行到末尾再等待 |
| `状态` | 显示当前动作、帧号、队列和成功/失败记录 |
| `重置` | 清空队列并明确重新放置机器人到初始站立状态 |
| `退出` | 结束仿真 |

执行中下达新动作会追加到队列。每个指令最多重复 20 遍，队列最多 100 段。
这是预定义动作调度器，暂不调用语言模型或麦克风；不识别的命令会提示重输。

启动后也可以向 `/home/wzq/motion_data/_system/queues/mujoco_scheduler_commands.txt`
追加一行指令，从其他终端或 Codex 控制当前窗口。启动前已有的历史指令会被忽略，
只有写入完整换行的新指令会被执行。同一指令文件只允许一个调度器使用。
旁边的 `mujoco_scheduler_commands.status.json` 每 0.5 秒记录一次运行状态，
可检查当前进程、动作、队列和完成情况；退出时状态标记为 `exited`。

## 等待与切换

已接入独立训练的 `standing/run_002` 最佳站立策略（第 900 轮），通过四类
留出起点、每类两次、每次 120 秒的持续物理验收。
默认从 `/home/wzq/motion_models/experts/standing/selected_policy.json` 读取选择。
正常等待时由站立策略持续控制，物理时间一直推进。动作结束后立即交给站立策略，
保留实际速度和上一控制动作，站稳至少 0.5 秒后才执行下一条动作指令。
切换前检查双脚接触、躯干直立及线/角速度，不通过重置或覆写姿态来接手。

启动时应显示 `IDLE_MODE continuous`。选择文件绑定了站立验收报告及各动作
权重的哈希；更新模型后需要重新验证，防止自动加载未经检查的新组合。
没有已验证的站立选择文件时仍可用旧的暂停等待方式，显示 `IDLE_MODE paused`；
`--pause-idle` 可以明确选择这个旧方式。异常失稳时会暂停并清空队列。

站立到动作默认用 1.5 秒平滑混合站立策略输出和下一策略的起始输出。
这是未经专门训练的过渡方法，成功取决于当前状态和两个策略的覆盖范围。
检测到动作跟踪失败、严重倾斜或过低的躯干时，会清空队列并暂停仿真，
输入 `重置` 才能重新开始。不会自动瞬移继续下一动作。

## 策略文件

默认优先使用 `standing/selected_policy.json` 中固定的动作路径；未被选择文件指定的动作
才尝试发现 `run_*/mujoco/best.pt`，避免新实验模型意外替换已验证的专家。
启动时打印实际路径；每个策略会检查动作哈希和
Isaac/MuJoCo 观测、输出对齐，且要求机器人控制参数一致。

更新模型后应重新运行 `export_mujoco.py`。也可以显式指定：

```bash
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/mujoco_scheduler.py \
  --bundle squat=/home/wzq/motion_models/experts/squat/run_001/mujoco/best.pt
conda deactivate
```

`--bundle` 支持多次指定，名称为 `squat`、`jump`、`highkneelift`、`dancing`。

## Dancing 与控制延迟

Dancing 使用 `Dancing/run_001/mujoco/best_iter15000.pt`（第 15000 轮）。
它的未来关节和脚接触参考按自己的时间轴读取，末帧站立保持也只使用末帧接触标签。

调度器共用一个按物理子步推进的目标历史队列，进入或退出动作不清空历史、不重置姿态。
带延迟的动作每次开始时抽取训练范围内的延迟（Dancing 为 0/5/10/15/20 ms），
进入混合、整段动作、返回站立混合使用同一延迟。回到站立后恢复零额外延迟；原无延迟动作
继续零延迟。所有策略的 previous_action 都表示上一条发出的指令，不能误用延迟后才施加的指令。
显式 `重置` 会重新放置机器人并初始化目标历史；普通切换不会。

`--control-delay-ms 20` 可以在训练范围内固定带延迟动作的延迟，用于验证；不改变原无延迟动作。
历史观测模型仍不接入本调度器，避免遗漏历史缓存的切换语义。
单动作使用自己的导出碰撞模型；调度器使用原有共享物理模型，因此接入后另做连续切换验收。

2026-10-30 接入时，旧选择中的开合跳导出文件已与旧哈希不一致；它在返回站立时失稳。
当前四动作选择固定开合跳 `run_002`、深蹲 `run_001`、高抬腿 `run_001`、Dancing 第 15000 轮，
站立仍为 `standing/run_002`。19 组连续物理检查全部通过，覆盖五档舞蹈延迟、与原三个动作
双向切换（0/20 ms）、重复舞蹈和原三动作序列；无失败、无手动重置。
报告：`/home/wzq/motion_data/Dancing/reports/scheduler_dancing_v002.json`。
使用默认入口另跑了深蹲→跳舞→站立，连续物理仿真 160 秒，舞蹈返回站立后持续超过 120 秒，
无失败、无重置；报告为同目录的 `scheduler_default_dancing_v001.json`。
旧选择保存在 `standing/selected_policy_before_dancing_20261030.json`，原模型文件未覆盖。
这些是固定模型与初始条件下的检查，不代表任意扰动或所有重复次数均已验证。

## 无窗口验证

```bash
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/mujoco_scheduler.py \
  --headless --steps 6000 --commands '深蹲,开合跳,高抬腿,深蹲' \
  --report /home/wzq/motion_data/_system/queues/mujoco_scheduler_validation.json
conda deactivate
```

`--steps` 包括等待时的调度循环次数；报告单独记录实际 `simulation_time`。
无窗口模式尽快运行，不限制为真实时间。报告保存事件、完成/失败动作和模型路径。
验证现有模型和固定初始状态不等于保证任意扰动下的动作切换都成功。

## 平滑切换 v2（2026-10-25）

默认 `--transition-curve quintic`：混合权重改为五次曲线，端点一、二阶导数为零。
切换前记录最近三个实际 PD 目标，短时间衔接其速度和加速度，再交给新策略；
这只平滑控制目标，不写入机器人位置或速度。混合期间两个策略的 previous_action 都保持为实际施加的动作。
动作完成后增加同样的渐变返回站立阶段，状态为 `returning`；新动作等待返回完成并通过现有站稳检查。
`停止` 在返回阶段也只清空队列，`重置` 才重新放置机器人。
`--transition-curve cubic_legacy` 保留旧三次曲线和立即返回站立行为，用于对比。
控制策略本身仍会随状态变化，平滑混合权重不等于整个闭环轨迹具有严格的 C2 连续性。

在原有已选策略上，深蹲→站立→开合跳→站立→高抬腿→站立的连续物理播放通过，
仿真 52.04 秒，三个动作完成，无失败或手动重置。
高抬腿单动作的新旧对比和控制目标曲线位于
`/home/wzq/motion_data/High_Knee_Lift/reports/transitions_smooth_v001/`。
