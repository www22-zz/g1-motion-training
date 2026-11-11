# 未来脚接触状态窗口

在未来关节窗口和未来根节点高度变化/竖直速度基础上，增加未来左右脚接触状态和标注有效性权重。
沿用0.02、0.10、0.20、0.40秒四个时间点；50Hz控制对应1、5、10、20帧。

每个时间点按以下顺序追加4维：

```text
左脚状态，右脚状态，左脚权重，右脚权重
```

已知状态用1=接触、0=腾空；权重为0的未知标签统一编码为状态0.5、权重0。
0.5只是未知标记，不是预测接触概率；权重来自标注有效性，未经概率校准。
即使未知帧原始mask为0或1，输出都相同，避免泄漏不可靠的原始判定。

新增16维，Actor300维、Critic426维。原来的关节116维和根节点8维顺序不变。
Actor和Critic都接收此窗口。只读取参考标签，绝不读取未来仿真状态/接触力。
按环境各自的当前参考帧查询；末尾截断到最后一个标签，保持其未知/有效状态，不循环。

## 训练入口

新增独立入口`scripts/train_contact_future.py`，保留旧训练入口和协议的实现身份。

- `--future_contact_reference on`：真实未来接触状态及权重。
- `--future_contact_reference off`：保留相同16维、全部填零，供同网络尺寸对照。
- `auto`：新接触窗口训练默认on；续训继承。
- 本入口要求`--contact_supervision on`，标签与当前接触奖励共用同一artifact。

下面是正式训练模板；本次接入只执行零PPO更新的验证，没有启动正式训练。
按此前设置使用W&B，执行此模板需要联网：

```bash
cd /home/wzq/BeyondMimic_G1
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh scripts/train_contact_future.py \
  --motion_file /home/wzq/motion_data/Jumping_Jack_and_Squat/beyondmimic/motion.npz \
  --future_reference on --future_root_reference on --future_contact_reference on \
  --contact_supervision on --adaptive_tolerance on \
  --num_envs 4096 --iterations 2000 --seed 42 \
  --eval_envs 32 --eval_interval 100 --save_interval 50 \
  --logger wandb --wandb_project g1-motion-tracking \
  --device cuda:0 --livestream 0 --viz none
```

如需断网，改为`--logger tensorboard`并移除`--wandb_project`即可。
训练物理步长仍5ms，策略周期20ms；MuJoCo播放默认2.5ms。
默认新建外部run_NNN目录，不能把run_003的284维模型直接续训成300维。
run_003可以作为历史对照，但两者输入尺寸/首层参数量不同；严格消融需新建300维contact off/on配对。

## 数据与兼容

检查点记录接触标签文件SHA、标准化mask/weight内容SHA、动作SHA、帧数、左右脚顺序、时间偏移、
未知编码、末尾规则和实现SHA。续训拒绝更换模式、数据或实现。
当前动作共604帧：左脚约64.7%、右脚约60.6%有效，其余明确未知。
已知接触/腾空标签与生成时的脚底高度阈值一致，但不是人工确认的真值；本次没有改标注或奖励。

导出会恢复参考接触命令，并将mask/weight内置到MuJoCo bundle；播放核对内容SHA与训练标签身份。
因此播放不依赖额外标签文件路径，也不能悄悄换成另一套标注。现有export_mujoco.py/play_mujoco.py入口可用。
旧的160/276/284维模型按元数据选择原布局，旧joint/root协议与训练入口未改。

## 验证与效果判断

验证覆盖未知不泄漏、时间点顺序、独立重置、末尾、零输入、数据与布局篡改、Torch/NumPy对齐、
当前接触奖励时钟、旧模型兼容、真实环境观测和导出播放。
验证fixture标记validation_only、PPO更新为0，不代表训练好的动作模型。

训练后与run_003在相同MuJoCo设置下比较完成率、接触错配、腾空匹配、滑脚、落地冲击与穿透。
未知帧不当作监督真值；不能把新增输入接通当成效果已经改善。
