> 2026-10-16 更新：训练入口已支持 best.pt / last.pt、固定评估、Ctrl+C 保存及断点续训。
> 当前操作请看 [TRAINING.md](TRAINING.md)。下方为历史测试说明，测试权重、日志、截图及归档目录均已按用户要求删除。

# 本机适配验证（2026-10-11）

已在现有 RTX 5060 Laptop 8GB、Isaac Sim 6.1.0 RC、本地 IsaacLab 3.0.0 源码、Python 3.12.13、torch 2.11.0+cu128、rsl-rl-lib 5.4.1 上验证。
未安装、升级、降级或重装任何 Python 包或仿真环境。

## 已通过

- 现有 GMR `tennis.pkl`（311 帧、30 Hz、29 关节）导出 CSV。
- 29 个 GMR 关节的顺序与转换器显式关节表一致。
- 在官方指定的 G1 模型上转换成 517 帧、50 Hz NPZ；包含 29 个关节、30 个刚体及关节/刚体名字。
- 数据有限，刚体四元数最大单位长度误差约 2.4e-7。
- 8 个真实 G1 跟踪环境、2 轮 PPO、共 384 个环境步；策略权重有更新且有限。
- checkpoint 保存、新实例严格重载、重载前后推理输出一致、加载策略执行一步物理仿真。

## 改动范围

- 噪声类 `AdditiveUniformNoiseCfg` 改为 `UniformNoiseCfg`，保留加性噪声。
- PhysX 设置迁移到 `sim.physics`，仍使用 Isaac Sim PhysX。
- 质心随机化改用公开的 `body_com_pose_b.torch` / `set_coms_index` 接口。
- 终止条件显式读取重力 Tensor。
- PPO 配置声明 actor/critic 观测组；本地入口调用 IsaacLab 自带配置迁移工具。
- 新增 `scripts/train_local.py`，使用已安装的新版 RSL-RL runner 和本地 TensorBoard。
- `csv_to_npz.py` 新增 `--local_output`：本地保存后退出，保存关节与刚体名字，不访问 W&B。

原始 W&B 训练/回放入口和专用 ONNX 导出没有完成新版接口适配；不要直接照旧 README 的训练命令运行。
新增本地训练入口现支持 `--logger wandb`，但仍从本地读取动作 NPZ，不使用动作 Registry。
短测试通过只代表链路可运行，不代表动作质量合格、策略收敛或真机部署成功。

## 重现短测试

使用 Isaac Sim 自带 Python，不使用 ai_env/gmr 环境安装训练依赖。

```bash
cd /home/wzq/BeyondMimic_G1
/home/wzq/isaacsim-6.1/python.sh scripts/train_local.py \
  --motion_file /home/wzq/BeyondMimic_G1/datasets/compat/tennis.npz \
  --num_envs 8 --iterations 2 --device cuda:0 \
  --log_dir /home/wzq/BeyondMimic_G1/logs/compat_retry
```

新 CSV 转换：

```bash
/home/wzq/isaacsim-6.1/python.sh scripts/csv_to_npz.py \
  --input_file /path/to/motion.csv --input_fps 30 \
  --output_name motion --output_fps 50 \
  --local_output /path/to/motion.npz --device cuda:0
```

`input_fps` 必须取实际运动文件帧率。本机当前 IsaacLab 3 的数学与姿态接口使用 xyzw；修正后的本地 CSV 和 NPZ 均为 xyzw，NPZ 用 quaternion_order 明确标注。旧版 IsaacLab/BeyondMimic 的 wxyz 约定不能直接套用。
动作数据保存在 `datasets/compat`；历史测试日志与检查点已清理。

## W&B 训练日志

在 Isaac Sim 自带 Python 中安装并登录 W&B 后：

```bash
cd /home/wzq/BeyondMimic_G1
/home/wzq/isaacsim-6.1/python.sh scripts/train_local.py \
  --motion_file datasets/compat/tennis.npz \
  --num_envs 8 --iterations 2 --device cuda:0 \
  --logger wandb --wandb_project g1-motion-tracking \
  --log_dir logs/wandb_test_new
```

W&B 中实验名取 `log_dir` 的最后一级目录名；每次实验使用不同目录。
上传奖励、跟踪误差、损失、训练配置和训练 checkpoint，完成后自动结束实验。
未指定 `--logger wandb` 时仍使用本地 TensorBoard。

项目内 `utils/wandb_writer.py` 兼容 W&B 0.30：不传已删除的 `start_method`，
用自定义 `metric_step` 坐标保存指标，避免 RSL-RL 时间/轮数混用导致数据丢弃。
历史测试曾额外保存 `compat_model.pt` 和 `model_*.pt`；当前入口已改为仅保留 `best.pt` 与 `last.pt`，详见 TRAINING.md。


## 2026-10-16：预览显示与旋转格式修正

此前“能够更新策略、保存/加载”的短测试仅验证执行链路，未验证参考动作的旋转语义。
旧 `datasets/compat/tennis.npz` 使用了不适用于本机 IsaacLab 3 的 wxyz 重排，导致根部朝向与身体位置错误；请不要继续用旧文件训练。
保留旧文件供对比，重新生成的本机数据为 `datasets/compat/tennis_isaaclab3.npz`，含 `quaternion_order=xyzw`。

预览问题定位：

- 原回放逐帧移动相机，轨迹起伏及循环接缝会引起视角抖动。
- 原预览修复将扁平化 USD 的子树复制到显示模型，丢失子树外的实例原型：源模型 35 个网格，复制模型 0 个，导致机器人消失。
- 已用 USD 引用保留网格，放在同一环境内，明确覆盖显示副本可见性，运行时检查网格数量。
- 统一 CSV、当前 IsaacLab 姿态/数学 API 与保存 NPZ 为 xyzw；写入 USD 的 Gf.Quatd 时显式调整为 scalar-first。
- 身体数据与模型节点顺序已核对一致；显示仍按部位名称匹配，避免依赖节点枚举顺序。

已实际渲染并检查第 1 与第 251 帧：模型完整可见、各部位连接正常、姿态变化且相机固定。
已生成全部 517 帧，检查数据有限，首帧根部四元数与原始 CSV 一致（最大误差约 1.5e-7）。
此项验证仍不代表 PPO 已学会动作或动作具备动力学可行性。

本地循环预览（在本机桌面终端运行，不需要 Conda 环境）：

```bash
HEADLESS=0 /home/wzq/isaacsim-6.1/python.sh /home/wzq/BeyondMimic_G1/scripts/csv_to_npz.py \
  --input_file /home/wzq/BeyondMimic_G1/datasets/compat/tennis.csv \
  --input_fps 30 --output_name tennis_preview --output_fps 50 \
  --local_output /tmp/tennis_preview.npz \
  --device cuda:0 --livestream 0 --viz kit --preview
```

本机启动器使用 `--viz none` 选择无窗口模式；不要传入当前版本不支持的 `--headless`。
未来训练请使用修正后的 `datasets/compat/tennis_isaaclab3.npz`，重新验证后再增加训练量。
