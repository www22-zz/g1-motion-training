# 首尾站姿过渡减漂移

`scripts/reduce_transition_drift.py` 对当前 G1 的不同动作复用同一入口，默认从
`standing_transitions.original_frame_range_zero_based` 识别原动作与首尾补段。

只修改首尾人工补段；输入中的原动作帧、FPS、根朝向、腰和上肢保持逐值不变。
这一步应放在接地修复之后、CSV/NPZ 转换之前。

## 用法

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
OPENBLAS_NUM_THREADS=1 python /home/wzq/GMR/scripts/reduce_transition_drift.py \
  --motion_file /home/wzq/motion_data/Dancing/gmr/grounded_v003/motion.pkl \
  --output /home/wzq/motion_data/Dancing/gmr/drift_reduced_NEW
conda deactivate
```

输出目录必须不存在。换动作只需换输入输出路径。
已有 `transition_drift_repair` 的输入会拒绝重复处理；试参数时始终从前一阶段输入创建新版本。

流程：`GMR → 首尾站姿补段 → 必要时接地修复 → 首尾减漂移 → CSV → NPZ → 新训练`。
工具不会修改现有默认参考、启动训练或自动切换模型。

## 如何避免误锁脚

- 在原动作首末帧附近读取脚底高度、平坦程度、线速度和转动速度，自动挑选可信支撑脚。
  当前默认要求最低点在 -1..12 mm、脚底高度差不超过 20 mm、速度不超过 0.15 m/s、
  转动速度不超过 1 rad/s。这些是初始工程参数，不是接触力真值。
- 支撑脚以动作接缝处的世界坐标脚印为锚，联合调整根 XYZ 和双腿十二关节。
  根节点允许小幅移动以适应新站姿，根朝向与上身仍保留。
- 未被选为支撑的脚，进行短距离抬脚落位，然后保持最终脚印；不把摆动脚瞬间锁死，
  也不强迫它在地面拖行。默认摆动间隙 3.5 cm、落位时间 0.8 秒（受实际补段长度限制）。
  这是对人工补段的重新设计，不改变原动作中的真实迈步和转身。
- 原动作连接帧及紧邻它的两个补段采样保持不变，保留原接缝有限差分速度/加速度。
  因而接缝附近可能保留数毫米残余位移，而不是承诺严格零滑动。
- 整段联合优化接触目标、姿态保真、修正速度和加速度。检查脚底高度、目标误差、
  锁脚漂移、站稳后漂移、关节限位及新的腿部突变，失败时只保留诊断，不发布动作。

自动模式找不到可信支撑脚时会拒绝，而不是猜测双脚都必须锁定。
人工确认后可追加 `--entry_support left|right|both`、`--exit_support left|right|both`；
显著离地或脚跟/脚尖翻滚的脚仍不能被强行当作完整平脚支撑。

## 参数

| 参数 | 含义 |
|---|---|
| `--entry_end` / `--exit_start` | 缺少元数据时，分别给出原动作第一帧、最后一帧；0 起算，含端点，两项一起提供 |
| `--entry_support` / `--exit_support` | 默认 auto，或人工指定 left/right/both |
| `--settle_seconds` | 摆动脚落位时长，默认 0.8 秒 |
| `--swing_height_m` | 摆动脚额外抬脚间隙，默认 0.035 米 |
| `--max_root_xy_m` | 根水平修正上限，默认 0.2 米；报告还检查水平位移范数 |
| `--max_leg_change_rad` | 腿关节偏移上限，默认 0.6 弧度，仍受原关节范围约束 |
| `--max_evaluations` | 每段求解预算，默认 80；达到上限但未收敛会拒绝发布 |
| `--model` | 同布局 G1 MuJoCo XML；默认 GMR 的 29 关节 G1、每脚四个碰撞球 |

默认验收包括支撑脚最大锚位移不超过 8 mm、自由脚/接触目标误差不超过 15 mm、
无超过 1 mm 的脚底穿透、腿部最大单帧变化不超过原来的 1.5 倍或按时间换算的 2.4 rad/s 下限。
验收参数没有依照某次结果事后放宽。修改求解参数要换新输出版本，保留旧报告。

## 输出和解释

- `motion.pkl`：仅验收通过时生成。
- `report.json`：每段选择的支撑脚、首尾位置漂移、站稳后位移、腿部变化、求解状态和输入/输出/代码哈希。
- `audit.npz`：首尾帧号、前后脚底点、目标点、支撑选择与修正量。

报告的 `after_anchor_displacement_m` 对**被锁定的支撑脚**才是漂移指标。
没有锁定的摆动脚发生十余厘米位移，可能正是设计的落位步；不能当成支撑滑动，也不能把
最终站稳后的微小位移冒充整段所有脚都没动。

此工具保留的是输入版本的中间原动作。若输入已经做过接地修复，原始视频/GMR 到该输入的
改动仍存在。前置阶段的元数据作为历史来源保留；最新状态以 `transition_drift_repair` 为准。
`local_body_pos` 清空，后续转换重算；旧的平滑标记移除。

这是平地、人工站姿补段的运动学修复，不处理整段原动作的全局漂移，也不验证动力学、
平衡、摩擦、自碰撞或真机稳定性。腾空起点、快速支撑脚旋转、深蹲单脚起身等情况可能拒绝。
参考改变后重新导出 CSV/NPZ，并使用新训练 run，不能替换旧模型的参考后假装原样续训。

## 固定世界视角对比

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
MUJOCO_GL=egl python /home/wzq/GMR/scripts/render_support_comparison.py \
  --before /home/wzq/motion_data/Dancing/gmr/grounded_v003/motion.pkl \
  --after /home/wzq/motion_data/Dancing/gmr/drift_reduced_NEW/motion.pkl \
  --xml /home/wzq/GMR/assets/unitree_g1/g1_mocap_29dof.xml \
  --output /home/wzq/motion_data/Dancing/previews/drift_reduced_NEW.mp4 \
  --fixed-camera --snapshot-frames 27 480 495 515
conda deactivate
```

固定相机对两份动作使用相同的世界视角，避免分别跟随根节点掩盖脚的世界位移。
