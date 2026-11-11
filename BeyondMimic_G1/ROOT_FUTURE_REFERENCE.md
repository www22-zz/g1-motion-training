# 未来身体高度与竖直速度窗口

在已有未来关节窗口上，新增未来根节点（`pelvis`）的世界竖直方向参考信息。
时间点沿用 **0.02、0.10、0.20、0.40 秒**，50 Hz 控制对应 **1、5、10、20 帧**。

每个时间点按以下顺序输入：

```text
参考高度[t + offset] - 当前参考高度[t]，未来参考竖直速度[t + offset]
```

共增加8维，Actor输入为284维，Critic输入为410维；原有未来关节116维保持原顺序。
速度直接读取NPZ的`body_lin_vel_w`中pelvis的world-z分量，单位m/s，保留向上/向下符号；
高度变化单位m，不是机器人当前跟踪误差，也不使用未来仿真状态。
本入口不增加水平速度、奖励或时序编码器。可选未来接触标签扩展见 [FUTURE_CONTACT_REFERENCE.md](FUTURE_CONTACT_REFERENCE.md)。MLP隐层与PPO参数沿用现有配置。

超出末尾时截断到末帧，不循环，末帧记录的速度也按原值保留，不人为改成零。
单帧站立保持参考应使用零速度；高度变化自然为零。
按各环境自己的当前参考帧查询，重置后立即切换，不缓存回合内未来值。

## 训练入口与对照

新增入口`scripts/train_root_future.py`，与原关节窗口训练入口分开：

- `--future_reference on`继续开启原关节窗口。
- `--future_root_reference on`加入真实高度/速度窗口。
- `--future_root_reference off`保留8维输入但填零，供相同网络大小的对照。
- `auto`新训练默认on，续训继承保存值。

下面是正式训练指令模板；实现阶段只运行零PPO更新的检查，未执行正式训练：

```bash
cd /home/wzq/BeyondMimic_G1
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh scripts/train_root_future.py \
  --motion_file /home/wzq/motion_data/Jumping_Jack_and_Squat/beyondmimic/motion.npz \
  --future_reference on --future_root_reference on \
  --contact_supervision on --adaptive_tolerance on \
  --num_envs 4096 --iterations 2000 --seed 42 \
  --eval_envs 32 --eval_interval 100 --save_interval 50 \
  --logger tensorboard --device cuda:0 --livestream 0 --viz none
```

训练物理步长仍为5ms、控制周期20ms；MuJoCo默认2.5ms播放是另一项设置。
默认自动创建新的外部run_NNN目录，TensorBoard日志只保存在本地。
不要用现有276维模型直接续训为284维。现有run_002可作历史参考对照，但首层参数量不同；
若要排除增加8维和首层参数带来的影响，应新建root off与on的配对实验，两组均284维。

## 兼容、导出与播放

原future_reference.py、future_reference_workflow.py、joint mdp和train_future_reference.py保持原实现，
因此旧160/276维模型与原续训实现身份不受这次扩展影响。
新根节点窗口单独保存future_root_reference协议、时间轴、单位、末尾规则和实现哈希。
新训练续训拒绝改变root模式/时间轴/实现，也拒绝从缺少root协议的旧模型接续。

现有eval_local.py、play_local.py、export_mujoco.py和play_mujoco.py按元数据自动恢复新窗口。
导出仍使用原export_mujoco.py入口，指定新训练得到的checkpoint和相同NPZ。
MuJoCo独立NumPy采样与训练Torch采样核对；并排比较允许不同观测维度，但物理参数必须相同，
每个模型独立验证自己的观测布局和探针。

## 验证

单元测试覆盖逐时间点顺序、各环境重置、末尾截断、站立保持、正负速度、绝对高度平移不变性、
Torch/NumPy一致性、body顺序映射、非法数据、零输入对照、元数据与续训保护、旧模型兼容。
真实仿真检查使用4环境8控制步，覆盖起始、动作中段和末尾，验证Actor/Critic布局及接触奖励时钟，
还检查自适应容忍度仍更新原奖励。可选未训练fixture只验证导出和播放，不代表动作能力。

正式训练后应在相同MuJoCo设置下比较完成率、起落地相位、滑脚、穿透和接触力，
不能把新增功能已接通等同于效果已提升。
