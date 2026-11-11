# 额外控制延迟

独立单动作训练入口 `scripts/train_control_delay.py` 支持可选的关节目标传输延迟。原 `train_local.py` 保持冻结。
策略仍每20ms输出一次，训练每5ms推进物理。每个物理子步把当前关节目标送入FIFO，
读取相应时间之前的目标，再交给原隐式PD；不更换电机模型、不修改仿真步长。

## 训练选项

将原命令的入口改为 `scripts/train_control_delay.py`，并增加：

```text
--control_delay on --delay_min_ms 0 --delay_max_ms 20
```

每个环境每回合独立均匀抽取0/5/10/15/20ms，同一回合内固定，所有关节共用同一延迟。
重置后按新初始姿态填充队列；部分环境重置不会清空其他环境的指令。
参考动作时钟正常前进，奖励不改；Actor/Critic维度不变，last_action仍表示上一次发出的动作。
本功能不增加观测延迟、策略动作随机性、历史观测或计算时间抖动。

`--control_delay off` 作为无延迟对照。默认 `auto`：新训练保持原先无延迟行为，
断点续训继承已保存配置。改变开关或范围须创建新run，不能用旧无延迟模型直接resume成延迟训练。
延迟协议及实现身份保存在checkpoint signature和run_info，固定起点评估也保留延迟。
评估使用原固定随机种子；重置会重新抽取各环境延迟。

已有未来参考专用训练入口保持冻结，不接受这些新参数；第一版延迟训练使用 `train_control_delay.py`。
这避免修改历史未来窗口实验的代码身份或默认方案。没有自动开启任何正式训练。

## 导出与播放

`export_mujoco.py` 导出延迟配置；`eval_local.py`、`play_local.py` 从检查点恢复。
`play_mujoco.py` 默认从bundle恢复0/5/10/15/20ms分布；旧bundle缺字段时仍无延迟。
MuJoCo步长2.5ms时会换算物理子步数，例如15ms对应6步，不会变成训练的3步所代表的7.5ms。

播放选项：

```text
--control_delay_ms 10 --delay_seed 42
```

`--control_delay_ms` 强制固定毫秒值，也能用来测试旧模型；0表示关闭。
不指定时继承bundle。延迟必须是当前物理步长的整数倍。
`--delay_seed` 控制每回合抽样，观测/动作探针对齐检查不会改变实际播放的延迟随机序列。

单模型独立播放使用本模型的延迟队列。`mujoco_scheduler.py` 现已支持带延迟动作，
使用同一物理时钟上的共享目标历史，切换时保留旧命令，并按上一条发出的指令更新观测。
当前接入 Dancing 第 15000 轮策略；配置与连续切换检查见 [调度器说明](MUJOCO_SCHEDULER.md)。
历史观测模型仍使用独立播放入口。

## 验证边界

功能测试检查物理子步时序、CPU/Torch队列一致、部分重置、不跨回合残留、零延迟等价、
断点设置约束，以及已有未来参考和调度器回归。另有Isaac真实环境smoke、未训练fixture导出与MuJoCo播放。
验证fixture标记 `validation_only`，不代表训练完成或性能提高。已有run_001～005没有重新训练。

## 组合未来关节与接触参考

新增独立入口 `scripts/train_delayed_contact_future.py`，支持原未来关节、根高度/速度、
接触标签窗口与控制延迟共同配置。原 `train_contact_future.py` 保持冻结。
推荐本轮配置：`--future_reference on --future_root_reference off --future_contact_reference on`
加 `--control_delay on --delay_min_ms 0 --delay_max_ms 20`。
窗口默认0.02/0.1/0.2/0.4秒，与run_005相同；关闭的根窗口保留8维零输入，Actor仍300维。
使用同一新入口的 `--control_delay off` 可建立同尺寸无延迟对照。
该入口独立保存future_training_code_sha256，新增/改变延迟须新run，不继承旧实验的PPO状态。
已在8个真实Isaac环境验证组合观测、当前接触奖励时钟及物理子步延迟；未启动正式训练。

## 后续常规默认（2026-10-28）

用户决定保留额外控制延迟。run_motion_pipeline.py 和 run_four_actions.py 的新run默认
选择 train_control_delay.py 并明确传 --control_delay on，范围默认0～20ms。
队列 --control_delay off 保留无延迟实验。队列auto恢复已有run时，根据run_info选择原训练入口，
旧无延迟模型仍无延迟，006恢复独立的组合入口并继承其原延迟/未来参考配置。
底层冻结训练入口的auto语义不改；手动训练新run仍应显式给 --control_delay on。
本次只修改入口选择与记录偏好，没有启动训练或实现历史观测。
