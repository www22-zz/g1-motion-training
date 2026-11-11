# 在 MuJoCo 中验证本地策略

入口位于 `scripts/export_mujoco.py` 与 `scripts/play_mujoco.py`。
这里由训练策略输出关节位置目标，MuJoCo 通过限力 PD 执行物理仿真。
NPZ 提供参考指令和重置状态，不会逐帧覆盖机器人姿态。

播放器默认使用蓝色棋盘格地面和镜面反射。外观在 `play_mujoco.py` 的 `build_model()`
中设置，重新打开播放窗口即可生效，无需重新导出策略。材质和灯光只影响渲染，
地面碰撞几何、摩擦及控制参数保持不变。

MuJoCo 播放默认物理步长为 2.5 ms（若导出步长更小则保留更小值），
策略控制周期保持导出值：50 Hz 策略每次输出后执行 8 个物理子步。
这只影响 MuJoCo 播放，不改变训练配置、模型权重或导出文件中的原始步长。
`--physics_dt 0.005` 可复现旧的 5 ms 播放；并排对比入口也支持相同选项。
播放报告分别记录实际物理步长、导出步长、控制周期和子步数。

## 已导出的两组最佳模型

```bash
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/play_mujoco.py \
  --bundle /home/wzq/motion_models/experts/aist/infer60/run_001/mujoco/best.pt
```

查看 30 fps 识别那组时，把目录 `aist_infer60_4096_run_001` 改成
`aist_infer30_4096_run_001`。关闭一个窗口后再打开另一个。
播放按真实时间进行；失败或动作结束后会从起点重新开始。
可用 `--start_frame 150` 从指定参考帧开始。

窗口中鼠标操作遵循 MuJoCo 默认设置：左键旋转、右键平移、滚轮缩放。
日志 `MUJOCO_ATTEMPT` 会说明完成情况和失败原因。

## 模型更新之后重新导出

导出文件是当时模型的快照。继续训练或重选 best.pt 后，需要重新导出。
下面以 60 fps 识别那组为例；30 fps 组同样替换对应路径。

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/export_mujoco.py \
  --checkpoint /home/wzq/motion_models/experts/aist/infer60/run_001/best.pt \
  --motion_file /home/wzq/motion_data/aist/beyondmimic/infer60/motion.npz \
  --device cuda:0 --viz none --livestream 0
```

默认导出至原模型目录下的 `mujoco/best.pt`，不会覆盖训练模型。
训练仍在更新检查点时，应先复制快照再导出。快照目录必须同时包含检查点和原训练目录的
`run_info.json`，因为接触监督模型需要从相邻的 `run_info.json` 恢复标签路径；只复制 `.pt`
会导致导出失败。标签文件本身继续使用原路径，导出器会检查它与检查点的哈希是否一致。
每次导出使用新的输出文件名，只有出现 `MUJOCO_BUNDLE_SAVED ... actor_parity=PASS` 后才播放。
导出使用实际 Isaac 配置中的关节顺序、默认角度、动作缩放、刚度、阻尼、
电机转动惯量、力矩限制和控制频率，并验证便携 actor 与原策略的输出一致。
训练只读加载本地 checkpoint；MuJoCo bundle 用 `weights_only=True` 读取。

## 无窗口检查

```bash
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/play_mujoco.py \
  --bundle /home/wzq/motion_models/experts/aist/infer60/run_001/mujoco/best.pt \
  --headless --report /home/wzq/motion_data/aist/reports/infer60/check60.json
```

每次启动先检查动作文件哈希、关节顺序、频率，以及多个参考重置和实际物理步
之后的观测/策略输出是否与 Isaac 对齐。默认无窗口检查运行一段动作的控制步数；
发生失败时会重置，所以查看日志中的失败次数，不能只看总步数。

失败条件使用导出时训练任务的躯干高度、倾斜和手脚高度阈值。
打印的 `mean_world_body_error_m` 是未做平移/偏航对齐的世界坐标身体误差，
不是 Isaac 评估器中对齐后的 `mean_position_error`，两者不能直接比较数值。

当前入口面向本项目的 G1FlatEnvCfg、29 关节、160 维观测、归一化 ELU MLP，
策略在 CPU 上推理，MuJoCo 默认以 50 Hz 控制、400 Hz 物理步运行。
使用训练时相同的 URDF；碰撞体类型遵循导出元数据，新版审计导出保留圆柱体，旧版按原胶囊体兼容。
MuJoCo 和 PhysX 的接触、求解器与驱动实现不同；这里采用名义模型、固定地面摩擦，
关闭观测噪声和随机推扰，不复现训练环境所有随机化。
一次动作完成只代表该次设置下通过，需要更多起始状态检查才能判断稳定性。
