# 自动修正 G1 支撑脚悬空

`scripts/gvhmr_to_robot.py` 现已默认集成本模块，参数为 `--grounding auto`。
它从 GVHMR 元数据检查固定相机，并检查图像地面带是否一致；适用且验收通过时，
预览和导出均使用实际脚底修正。`--grounding off` 可关闭，`--grounding required`
要求成功，否则只保留诊断并返回失败。原始 IK 会另存为 `<stem>.raw.pkl`。
下面的独立入口仍可用于处理已有 PKL，不会批量改写历史动作。

入口 `scripts/ground_feet.py`，适用于当前 29 关节 G1 的不同动作。输入原始 GMR PKL 或
已经补首尾站姿的 PKL，输出独立新版本。已有视频、动作、模型不覆盖，不启动训练或队列。

它解决的是**应当支撑的脚浮空**，不是让抬腿、踢腿和跳跃的双脚始终贴地。
前一个首尾补段工具只检查不穿地，并保持原动作内部不变；本工具允许修正整个动作的
根高度和两条腿，用于处理原参考中已经存在的浮空。

## 自动模式

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
OPENBLAS_NUM_THREADS=1 python /home/wzq/GMR/scripts/ground_feet.py \
  --motion_file /home/wzq/motion_data/Dancing/gmr/standing_v001/motion.pkl \
  --output /home/wzq/motion_data/Dancing/gmr/grounded_NEW \
  --static_camera --flat_ground
conda deactivate
```

换动作只需换输入和输出路径。输出目录必须不存在。自动从 PKL 的 `source_file` 找到
GVHMR 目录，读取 `hmr4d_results_raw.pt` 和 `preprocess/vitpose.pt`。
找不到时用 `--gvhmr_dir /该动作的/gvhmr目录` 指定。原预测和原视频关键点必须保留。

自动图像证据仅适用于**固定相机、单人、平地、人物纵深变化较小**的画面；没有相机平移、
旋转和变焦，脚踝应清晰可见。楼梯、斜坡、坐卧、手支撑、严重遮挡不适合本模式。
两个场景参数是调用者对原视频的确认，不是从现有 GVHMR 配置自动判断。
报告会保留原 GVHMR 的 `static_cam` 设置供排查；例如固定镜头误按移动镜头处理时可能产生额外漂移。

## 算法与边界

1. 用独立的图像脚踝位置和 GVHMR 的静止概率估计地面图像带，判断左右脚支撑、腾空和未知。
   脚在地面附近移动仍可能是滑步支撑，不把“非静止”一概视为离地。
   双脚明显高于图像地面、且静止概率低时，不给接触目标；缺证据不当作接触真值。
2. 对齐视频、GMR 帧率和首尾站姿元数据。时长不匹配拒绝处理，不靠文件名猜帧对齐。
3. 只用支撑证据估计平滑的全局高度偏差；通过腾空区间时插值偏差，而不是逐帧减去最低脚高。
4. 使用实际 GMR G1 每脚四个球形碰撞体，联合求解根 Z 和双腿十二个关节。
   约束脚底最低点、不穿地、原脚部水平路径和姿态保真，并惩罚修正速度、加速度。
   脚踝和脚趾均有较高静止概率时，才增加整块脚底平坦约束，允许其他阶段脚跟/前掌接触。
5. 保留根 XY、根旋转、腰和上肢逐值不变；腾空帧的全部关节角不改。
   腾空可接受平滑高度偏差修正，必要时只向上补少量间隙；需要超过 3 cm 的额外补高时拒绝。
6. 检查关节范围、支撑残差、穿地、脚部水平路径变化和高度突变。拒绝结果只输出报告及诊断，
   不生成 `motion.pkl`。不会通过放宽验收阈值或剪裁关节角来自动宣布成功。

默认：根高度总修正上限 0.6 m、腿关节偏移上限 0.4 rad、脚部路径变化上限 3 cm、
支撑高度误差 P95 不超过 6 mm、最大误差不超过 15 mm。它们是初始工程验收阈值，不是通用最优值。
可通过 `--max_root_correction_m`、`--max_leg_correction_rad`、`--max_evaluations` 设置求解边界或预算。
修改这些参数要换新的输出版本，保留失败报告。

这不是动力学、平衡或水平锁脚控制器；脚步的原始滑动、动作误差、自碰撞可能仍存在。
接触来自单目估计，无法保证自动识别每个极短腾空或复杂支撑。模型限于当前 GMR G1 球形脚底，
换机器人或圆柱脚底模型需要相应扩展。导出 CSV→Isaac NPZ 后，还要按最终训练的碰撞几何检查。

首尾补段存在水平滑动时，在本步骤之后使用
[`reduce_transition_drift.py`](reduce_transition_drift.md) 约束支撑脚脚印；该工具保留中间原动作不变。

## 输出与后续处理

- `motion.pkl`：仅在验收通过时生成；帧数、FPS 和参考时间不变。
- `report.json`：前后误差、判定、求解状态、最大改动、来源和代码哈希。
- `audit.npz`：逐帧支撑/腾空、脚底点、高度偏差及关节修正，便于检查失败。

报告的支撑误差只在估计为支撑的脚上统计。`both_feet_above_3cm_frames` 包括真实腾空，
不能用“越少越好”评判跳跃。腾空保护不表示恢复了实测跳高。

本工具会把首尾元数据的 `original_motion_unchanged` 改为 false，避免继续声称原参考未变。
`local_body_pos` 缓存清空，后续转换重算；旧的平滑元数据失效后移除。

确认候选和报告后，将 CSV 导出和 NPZ 转换的输入改成新版本，而不是继续读 `standing_v001`：

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/GMR/scripts/batch_gmr_pkl_to_csv.py \
  --folder /home/wzq/motion_data/Dancing/gmr/grounded_NEW \
  --output_folder /home/wzq/motion_data/Dancing/gmr/grounded_NEW
conda deactivate
```

NPZ 也应另存到 `Dancing/beyondmimic/grounded_NEW/motion.npz`，重新生成接触标签。
已训练模型绑定旧参考，需要新 run，不能把参考替换后继续当作原样续训。

## 非固定镜头或人工标注

可显式提供 `--contacts /绝对路径/weights.npz --flat_ground`。
NPZ 必须包含与输入 PKL 同一帧率、帧数的 `support_weights[T,2]`、`flat_weights[T,2]`（0..1，且
flat<=support）、`airborne[T]`、标量 `fps` 和字符串 `source_motion_sha256`（该 PKL 的 SHA256）。
这是可信人工/独立流程提供的接口，不能把基于浮空脚高生成的标签当作独立证据。
现有 50 Hz 训练标签不能未经时间轴和来源核对直接套到 30 Hz GMR 上。
