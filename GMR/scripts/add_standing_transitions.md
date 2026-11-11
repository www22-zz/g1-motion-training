# 通用 G1 首尾站姿补段

入口：`scripts/add_standing_transitions.py`。对不同 G1 动作使用同一份脚本，无需修改动作名或脚本里的路径。
输入为 **尚未补站姿** 的 GMR PKL，输出到一个新目录：

`站立保持 → 过渡到原动作 → 完整原动作 → 过渡回站立 → 站立保持`

这是当前 29 关节 G1 的通用动作预处理工具，不是任意机器人通用的站立控制器。
世界坐标 Z 朝上、根四元数为 xyzw，关节列顺序必须与指定 MuJoCo XML 的 qpos 一致。

## 使用

以下示例使用保留的高抬腿原始参考，生成新的候选目录，不替换现有动作或训练输入。
把输入路径换成新动作的原始 GMR PKL 即可。输出目录必须不存在；再次处理时选新的版本名。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/GMR/scripts/add_standing_transitions.py \
  --motion_file /home/wzq/motion_data/High_Knee_Lift/provenance/inputs/motion_before_standing.pkl \
  --output /home/wzq/motion_data/High_Knee_Lift/gmr/standing_custom_v001 \
  --transition_seconds 1.5 --hold_seconds 0.5
conda deactivate
```

常用参数：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--motion_file` | 必填 | 原始动作 PKL |
| `--output` | 必填 | 新版本目录，含 `motion.pkl` 与 `report.json` |
| `--transition_seconds` | 1.5 | 首尾每段过渡时长，秒 |
| `--entry_seconds` / `--exit_seconds` | 沿用上项 | 分别设置进入、退出时长 |
| `--hold_seconds` | 0.5 | 每端站立保持时长，允许 0 |
| `--standing_pose` | 默认 G1 站姿 | JSON 文件；按名字覆盖关节角，单位弧度 |
| `--boundary_mode` | `velocity` | `velocity` 匹配原动作端点速度；`acceleration` 同时估计并匹配加速度；`zero` 使用零速度、零加速度端点 |
| `--clearance_mm` | 1 | 站立时最低脚底与地面的间隙，毫米 |
| `--max_lift_m` | 0.15 | 新增过渡允许的最大向上修正，米；超出则拒绝 |
| `--model` | GMR 的 `g1_mocap_29dof.xml` | 同布局的 G1 模型 |
| `--foot_bodies` | 左右 `ankle_roll_link` | 两个脚部刚体名 |

时间按输入 FPS 换算并四舍五入到帧；实际时长记录在报告中。不更改原动作帧率和速度。
每段过渡至少两个帧间隔。默认站姿髋俯仰 -0.1、膝 0.2、踝俯仰 -0.1、肩俯仰 0.2、
左右肩外展 ±0.2、肘 0.3 rad，其余关节为零。根水平位置与对应动作端点相同，身体直立，
保持端点平面朝向；高度由实际脚底碰撞几何决定。

自定义站姿 JSON 示例（只写需要改动的关节，其余沿用默认）：

```json
{
  "left_elbow_joint": 0.4,
  "right_elbow_joint": 0.4,
  "left_shoulder_roll_joint": 0.15,
  "right_shoulder_roll_joint": -0.15
}
```

将文件放在动作目录的 `annotations/` 下，调用时追加 `--standing_pose /绝对路径/standing_pose.json`。

## 插值和检查

- 五次 Hermite 插值处理根位置、关节角，以及相对原动作端点的旋转向量。
  旋转以 SO(3) 相对旋转构造，绕正负 180° 的朝向和四元数正负号不会被当作数值直线插值。
- 默认用首尾相邻样本估计速度，匹配原动作的进入/退出速度，站立端速度和加速度为零。
  `acceleration` 用至多三个样本估计导数，噪声或较长过渡可能造成过冲，需查看报告和预览。
- 原始三个轨迹数组的中央片段、精度和顺序保持不变，输入文件不写入。
  `local_body_pos` 缓存清空，CSV→NPZ 时重新生成身体运动数据。
- 新增片段按球、胶囊、圆柱、盒、椭球碰撞体的解析最低点检查脚底高度；必要时抬高根节点。
  保留原端点离地高度，避免把腾空端点强拉到地面。原端点穿地时直接拒绝，先修参考。
- 检查有限值、单位四元数、关节限位；插值超限时拒绝，不截断关节角。
  已有 `standing_transitions` 元数据的输入拒绝重复补段，应选择补段前原始文件。
- `report.json` 记录原动作所在帧区间、各段实际时间、脚底高度、脚部水平路径长度、
  接缝有限差分速度跳变，以及输入、输出、XML、实现代码和自定义站姿文件的哈希。
  XML 哈希不覆盖被引用的外部网格等全部资产依赖。

这些检查不验证平衡、摩擦、自碰撞或动力学可行性。抬高根节点可能改变插值导数，
因此不保证最终几何修正后的整段轨迹严格 C2 连续。脚部水平路径是运动学诊断，不是接触滑速，
本工具不会锁脚；需要双脚固定的起身过程时应另做任务空间 IK。原动作内部错误仍保留。

若原动作本身也悬空，可在补段后使用 [`ground_feet.py`](ground_feet.md) 结合视频证据修复支撑高度。
它会改动原动作的根高度及腿部，需作为新的参考版本检查。

## 接入现有链路

先检查新候选 `motion.pkl` 和报告，再导出 CSV。显式输出到候选目录，避免同名 CSV 替换当前默认文件：

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
python /home/wzq/GMR/scripts/batch_gmr_pkl_to_csv.py \
  --folder /home/wzq/motion_data/High_Knee_Lift/gmr/standing_custom_v001 \
  --output_folder /home/wzq/motion_data/High_Knee_Lift/gmr/standing_custom_v001/csv
conda deactivate
```

然后按常规入口将该 CSV 转换到新的 BeyondMimic NPZ 版本并重新生成标签。
参考改变后训练要开新 run，不能冒充旧模型的原样续训。工具本身不会启动转换队列或训练。
需要进一步优化接缝时，`BeyondMimic_G1/scripts/smooth_reference_transitions.py` 可读取这里保存的
`standing_transitions.original_frame_range_zero_based`；它会另建候选，并可能改动少量原动作端点帧。

## 验证

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
cd /home/wzq/GMR
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_standing_transitions.py' -v
conda deactivate
```
