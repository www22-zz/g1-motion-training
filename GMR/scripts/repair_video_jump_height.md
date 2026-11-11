# 视频跳跃高度修复

`repair_video_jump_height.py` 是独立的离线修复入口，不修改共享重定向配置。
适用于固定相机、脚部清晰且站立开头的短视频。输入为新生成的 GMR 结果、
旧结果、对齐的 COCO-17 关键点及 G1 XML；输出目录必须不存在。

方法：用双脚中更靠近地面的脚踝跟踪接地/腾空，以局部接地极值插值地面线；
按初始站姿的人体像素高度和机器人网格高度换算近似尺度，校正根节点高度。
保持新 GMR 的全部关节角、根节点旋转和水平位置。八个脚底碰撞球的正向运动学
校验用于检查离地高度和地面穿透。报告保存输入哈希、尺度假设、关键帧及限制。

2026-10-22 的开合跳与下蹲实例：

```bash
source /home/wzq/miniconda3/etc/profile.d/conda.sh
conda activate gmr
cd /home/wzq/GMR
python scripts/repair_video_jump_height.py \
  --motion /home/wzq/motion_data/Jumping_Jack_and_Squat/gmr/jump_repair_v001/unmodified_retarget.pkl \
  --previous /home/wzq/motion_data/Jumping_Jack_and_Squat/gmr/motion.pkl \
  --keypoints /home/wzq/motion_data/Jumping_Jack_and_Squat/gvhmr/preprocess/vitpose.pt \
  --xml /home/wzq/GMR/assets/unitree_g1/g1_mocap_29dof.xml \
  --output /home/wzq/motion_data/Jumping_Jack_and_Squat/gmr/jump_repair_v002/repaired
conda deactivate
```

原修正结果输入前的 GMR 文件哈希与本次重新重定向结果一致，说明可复现原始
重定向阶段。原版本第一次跳跃根节点上升约 6.7 cm，新 GMR 约 15.5 cm。
视频驱动修复后约 16.2 cm；脚底净离地由 5.2 cm 变为约 9.2 cm。

限制：厘米数来自单目图像的身体比例近似，不是实测高度；没有动力学可行性、
全身非足接触、接触力或策略跟踪验证。不能把回放腾空等同于机器人能实际完成。
关节角沿用新 GMR，也未消除全部姿态误差。原 motion.pkl / CSV 保留且不切换默认。
