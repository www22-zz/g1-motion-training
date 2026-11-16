# 从第 40 轮继续改善 Dancing

该入口是原 v1 蒸馏的独立改进分支。原 trainer、Student、推理代码和 `run_001` 均不修改。
新分支继承父 checkpoint 的学生权重、Adam 状态、固定 normalizer、种子与在线回放；
继续使用同一个 736 维输入、29 维输出的学生，不新增部署专家或 PPO。

## 本机诊断依据

- 原教师在 0/5/10/15/20 ms 五档延迟、固定起点的 Dancing 诊断中均完成动作并返回站立。
  第 40 轮学生在这五个对应测试中均未完整通过；零延迟也失败。
  [延迟诊断](/home/wzq/motion_data/multiskill/four_actions_dagger/run_001/reports/dancing_delay_diagnosis_20261101_v001.json)
- 学生在当前在线回放上的 Dancing 正式动作 MSE 约 0.00642，高抬腿约 0.00106、深蹲约
  0.00114，而进入／返回过渡大多只有 0.0002～0.0012。
  这些是训练回放诊断，不是独立留出误差或成功率。
  [分项与进度误差](/home/wzq/motion_data/multiskill/four_actions_dagger/run_001/reports/replay_errors_20261101_v001.json)
- 原采样对 13 个组等量分配，Dancing 正式动作约占 1/13，8 个过渡组合计约占 8/13。
  后半段可用状态也偏少：在线舞蹈末进度分箱仅保留 94 条，前两个分箱分别为 669、689 条。
  v1 已在组内均衡采样已有进度分箱，但这不能凭空产生尚未访问过的后半段学生状态。

这些结果支持先针对采样和状态覆盖做改进试验，尚未证明改进配方一定提升成功率。

## 改进配方

1. 对完整的 13 组回放，Dancing 正式动作抽样概率改为 40%；其他三个动作各 10%；站立
   10%；8 个进入／返回过渡共 20%。种子和在线回放各占 batch 一半，组内仍均衡进度分箱。
2. 每轮保留四个完整动作和站立的纯学生采样，增加一个纯学生动作对。
3. 每轮额外练习一次舞蹈后段：教师真实控制机器人到 25%、50% 或 75% 进度，再交给学生
   控制剩余动作、返回及站立；起始进度和五档延迟循环覆盖。整个 episode 内不改写姿态、
   不清空控制历史、不瞬移到参考帧。教师前缀的通过不能算作学生完整动作通过。
4. 学习率改为 `1e-4`，每轮 300 次监督更新；保留原模型容量、正常延迟语义和纯动作 MSE。
5. 每 10 轮使用独立进程运行纯学生 basic 验收：120 秒站立、四个完整动作、四动作连续序列。
   只有全部通过的轮次才进入 `reports/passed_basic_rounds.json`；不自动替换默认控制器。

新的训练 MSE 使用了不同的抽样权重，不能直接与 v1 的总体 MSE 比大小。
正式判断依据是独立物理验收，以及额外的五档延迟和 `pairs` 测试。

## 开始新分支

以下是一条正式改进训练指令，自动创建新目录，不再运行旧 `prepare.py`。
`--rounds 160` 表示从父模型的第 40 轮继续到第 160 轮，新增 120 轮。
这仍是待验证的试验预算，不是收敛保证。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/refine.py \
  --parent-checkpoint /home/wzq/motion_models/multiskill/four_actions_dagger/run_001/checkpoint_0040.pt \
  --run-dir /home/wzq/motion_models/multiskill/four_actions_dagger/run_002 \
  --device cuda:0 \
  --rounds 160 \
  --updates-per-round 300 \
  --lr 1e-4 \
  --eval-every 10

conda deactivate
```

模型输出位于 `motion_models/multiskill/four_actions_dagger/run_002/`；数据、源码快照、
配置、逐轮记录和验收报告位于 `motion_data/multiskill/four_actions_dagger/run_002/`。
`student_NNNN.pt` 每轮保存；`last.pt` 每轮更新，含完整续训状态；完整历史 checkpoint
默认每 10 轮归档，另保存分支起点和最后一轮，避免每轮重复归档约 136 MiB 的回放。

加 `--prepare-only` 只创建分支和固定配置，不训练；正式执行时去掉该参数。
`--smoke` 仅执行有界采样和两次优化，输出为 validation-only，不能作为正式策略或续训父模型。

## 中断后继续

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr

python /home/wzq/BeyondMimic_G1/scripts/multiteacher_dagger/refine.py \
  --parent-checkpoint /home/wzq/motion_models/multiskill/four_actions_dagger/run_001/checkpoint_0040.pt \
  --run-dir /home/wzq/motion_models/multiskill/four_actions_dagger/run_002 \
  --device cuda:0 --resume \
  --rounds 160 --updates-per-round 300 --lr 1e-4 --eval-every 10

conda deactivate
```

它从新分支最后一个完整 round 继续，不重新做 BC warmup。采样／学习率等身份字段须一致；
可增大最终总轮数。任何源码变化需要新分支，避免悄悄改变冻结运行。

## 评估与播放

沿用原 `evaluate.py` 和 `play.py`，将 bundle 指向新分支的具体学生轮次。
验收报告的 `teacher_queries` 和 `teacher_control_steps` 必须为 0，序列内部重置次数必须为 0。
训练报告中带教师前缀的 episode 明确标为 `teacher_prefix_curriculum`，不得代替上述验收。
