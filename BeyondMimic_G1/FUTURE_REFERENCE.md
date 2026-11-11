# 未来参考窗口第一版

在 C 版参考动作、脚接触监督和自适应容忍度之上，给现有 PPO/MLP 增加未来关节参考。
本页描述原关节窗口入口。可选的未来身体高度变化与竖直速度扩展已加入，见 [根节点窗口](ROOT_FUTURE_REFERENCE.md)；未来接触标签扩展见 [接触窗口](FUTURE_CONTACT_REFERENCE.md)，时序编码器尚未加入。
本次没有启动正式训练。

## 输入与模式

窗口为未来 **0.02、0.10、0.20、0.40 秒**。在 50 Hz 的 NPZ／控制时间轴上，对应未来 **1、5、10、20 帧**，不使用原视频的 30 Hz 帧号。

每个环境按自己的参考时刻，读取：

```text
q_ref[min(t + offset, T - 1)] - q_ref[t]
```

按“时间点 → 29 个关节”的顺序拼接，共新增 116 维。策略输入为 276 维，价值网络输入为 402 维；MLP 隐层仍为 `[512, 256, 128]`。原有奖励、接触监督时间对齐、PD 控制和动作输出不变。

- `--future_reference on`：Actor 和 Critic 都接收真实未来关节变化。
- `--future_reference off`：同样的输入尺寸和网络参数量，新增 116 维全部置零，作为对照。
- `auto`：新窗口训练默认开启；续训继承检查点设置。

超出末尾时保持末帧，不绕回开头，也不读取下一条动作指令。调度器的单帧站立保持会得到零变化。重置后直接查询新的参考时间，不缓存上一回合的未来姿态。

可以用 `--future_offsets` 指定其他时间偏移，要求正值、严格递增，并能准确落在参考控制时间轴上。当前参考关节位置已经是输入，因此上述变化量包含了还原未来姿态所需的信息。

## 入口与兼容

新增训练入口为 `scripts/train_future_reference.py`。原 `train_local.py`、接触工作流、自适应容忍度控制器和检查点管理器保持原代码，避免破坏已有训练签名。

窗口参数、参考频率、关节顺序、表示方法、末尾规则和实现哈希都保存在检查点和 `run_info.json` 中。
续训拒绝改变模式、窗口或实现；旧的 160 维模型需要新建窗口训练，不能直接续训成 276 维模型。

现有 `eval_local.py`、`play_local.py`、`export_mujoco.py` 和 `play_mujoco.py` 会自动恢复模型保存的窗口。
导出检查布局及 Actor 输出一致性，MuJoCo 检查关节顺序、时间轴、实现身份和仿真探针。
不同窗口模式应分别调用评估入口，使每次评估使用该模型自己的观测设置。旧模型保持原有布局。

## 正式训练指令

以下指令会开始正式训练，需要用户明确决定启动。本次实现只进行了零 PPO 更新的验证。
两组使用同一个转换后的 C 参考、标注、PPO 参数、随机种子和预算，在本机顺序运行。

先训练零窗口对照：

```bash
cd /home/wzq/BeyondMimic_G1
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh scripts/train_future_reference.py \
  --motion_file /home/wzq/motion_data/Jumping_Jack_and_Squat/beyondmimic/future_reference_v001/motion.npz \
  --future_reference off --contact_supervision on --adaptive_tolerance on \
  --num_envs 4096 --iterations 2000 --seed 42 --eval_envs 32 \
  --eval_interval 100 --save_interval 50 --logger tensorboard \
  --device cuda:0 --livestream 0 --viz none
```

实验组使用相同指令，将 `--future_reference off` 改为 `on`，新建训练运行。
省略 `--log_dir` 会在 `~/motion_models/experts/Jumping_Jack_and_Squat/run_NNN/` 分配新目录。
不要把对照组的检查点作为开启窗口实验的续训起点。

## 导出与播放

把下面的 `/ABSOLUTE/NEW_RUN` 替换为正式训练产生的实际目录：

```bash
cd /home/wzq/BeyondMimic_G1
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh scripts/export_mujoco.py \
  --checkpoint /ABSOLUTE/NEW_RUN/best.pt \
  --motion_file /home/wzq/motion_data/Jumping_Jack_and_Squat/beyondmimic/future_reference_v001/motion.npz \
  --device cuda:0 --livestream 0 --viz none
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python scripts/play_mujoco.py --bundle /ABSOLUTE/NEW_RUN/mujoco/best.pt
conda deactivate
```

## 验证范围

逻辑测试覆盖按秒取帧、末尾截断、独立环境重置、零窗口、Torch／NumPy 一致性、元数据和旧布局。
真实环境冒烟测试通过 `--smoke_steps` 运行，不进行 PPO 更新。
可选 `--smoke_checkpoint` 只生成显式标记为 `validation_only` 的未训练测试网络，用于验证网络创建、导出与播放；它不是训练好的动作模型。

正式实验需要使用固定的评估起点／扰动，比较完成率、物理跟踪误差、起跳落地相位、滑脚和执行器饱和。
自适应容忍度会改变训练奖励的尺度，不能仅凭训练总奖励判断效果。第一轮先比较两个模型；确认收益时再补多个随机种子。
