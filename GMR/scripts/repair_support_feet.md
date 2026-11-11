# G1 支撑脚接地修复

独立入口 `repair_support_feet.py`，不改共享 GMR 配置。输入上一版视频高度修复
的 motion.pkl 和 height_curves.npz；对左右脚各四个球形脚底碰撞点同时约束高度。
调整根节点 z 与两条腿的十二个关节，保留上身、根节点旋转和水平位置。
使用有界逐帧 IK 初始化，再以整段稀疏雅可比优化约束时间连续性。
在 3 mm 到 8 cm 的高度区间逐渐释放脚底姿态约束，避免起跳/落地阈值造成腿部突变。
完全腾空的高点不改；过渡帧也保留原来的最低脚底离地目标。

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
cd /home/wzq/GMR
OPENBLAS_NUM_THREADS=1 python scripts/repair_support_feet.py \
  --motion /home/wzq/motion_data/Jumping_Jack_and_Squat/gmr/jump_repair_v001/repaired/motion.pkl \
  --curves /home/wzq/motion_data/Jumping_Jack_and_Squat/gmr/jump_repair_v001/repaired/height_curves.npz \
  --xml /home/wzq/GMR/assets/unitree_g1/g1_mocap_29dof.xml \
  --output /home/wzq/motion_data/Jumping_Jack_and_Squat/gmr/jump_repair_v006
conda deactivate
```

已展示版本为 `jump_repair_v005`。v002 的逐帧 IK 导致腿部突变，v003 的起落
过渡仍然过快，均没有采用；v004 未通过接地阈值检查，未输出。
v005 在 80 次整段优化求值上限停止，未宣称优化器收敛或全局最优。
独立 FK 检查通过：153 个近地面帧脚底最高角 3.03 mm，所有帧最低角不穿地，
第一次跳跃最低脚底高度保持 9.197 cm；下肢单帧最大变化由 0.369 降至 0.348 rad。
输入哈希保持一致。原 motion.pkl、CSV 和旧版本均不覆盖，未切换默认入口。

这只是参考动作的几何修复，不包含跨支撑阶段的水平锁脚、接触力、摩擦、平衡
或策略跟踪验证。渲染脚底贴地不能证明真实机器人能稳定执行。
`render_support_comparison.py` 生成同步全身及脚部近景对比；运行前设 MUJOCO_GL=egl。
