# 本机动作数据与模型保存位置

动作数据保存在 `/home/wzq/motion_data/<动作名>/`，动作模型保存在 `/home/wzq/motion_models/experts/<动作名>/`。2026-10-22 已完成分离归档。
禁止将动作产物输出到源代码项目的 work、logs、datasets 目录。显式输出也应指向对应动作目录。

```text
/home/wzq/motion_data/<动作名>/
  source.mp4                         原视频归档（首次交给 GVHMR 时复制）
  gvhmr/
    hmr4d_results.pt                  交给 GMR 的人体动作
    hmr4d_results_raw.pt              网络原始结果
    preprocess/                      检测、关键点、图像特征等缓存
    video_timing.json                帧率、时间戳与缓存标识
    processing_info.json             输入来源与实际处理帧率
    ...mp4                           输入副本、人体网格预览
  gmr/
    motion.pkl                       G1 重定向动作
    motion.csv
    motion.fps.json                  CSV 帧率说明，复制 CSV 时一起保留
    motion.mp4                       仅指定 --record_video 时生成
  beyondmimic/
    motion.npz                       默认 50fps，匹配当前训练控制频率

/home/wzq/motion_models/experts/<动作名>/run_001/
  best.pt / last.pt                 模型检查点
  run_info.json                     配置、来源和校验信息
  mujoco/best.pt                    导出的 MuJoCo 策略
  wandb/                            训练日志缓存

/home/wzq/motion_data/<动作名>/
  previews/                         当前预览视频
  annotations/                      支撑/腾空等标注
  reports/                          验证报告
  provenance/                       处理来源和历史脚本

/home/wzq/motion_data/_system/queues/  跨动作调度记录
```

GVHMR 默认按原始视频帧率识别，不再自动建立 30fps/60fps 分类目录。
它仍使用现有的帧率适配器，不代表模型权重经过 60fps 专门训练，也不保证精度提高。
GMR 和 CSV 默认保留实际帧率。NPZ 默认转换为当前训练使用的 50fps。
原视频重名但内容不同时会拒绝覆盖，请换一个 `--motion_name`。
同一动作重新处理会更新该动作的中间结果；需要保留不同实验时应选不同动作名或显式输出路径。

下面统一使用动作名 `walking_001`。只需在第一步取好名字，之后会沿用。

## 1. 视频 → GVHMR

```bash
conda activate gvhmr
cd /home/wzq/GVHMR
python tools/demo/demo.py \
  --video /实际路径/walking.mp4 \
  --motion_name walking_001 \
  -s
```

相机完全固定才加 `-s`。视频从任意位置送入时，会复制归档到
`/home/wzq/motion_data/walking_001/source.mp4`；原位置的文件不会删除。
也可直接把视频放进这个位置后再运行。浏览器本身的下载位置没有修改。
默认不需要 `--inference_fps source`。显式 `--inference_fps 30` 可使用原来的 30fps 方案。

## 2. GVHMR → GMR PKL

```bash
conda activate gmr
cd /home/wzq/GMR
python scripts/gvhmr_to_robot.py \
  --gvhmr_pred_file /home/wzq/motion_data/walking_001/gvhmr/hmr4d_results.pt \
  --robot unitree_g1 \
  --rate_limit
```

省略 `--save_path` 时自动保存 `gmr/motion.pkl`。中途停止且未完成一个完整动作周期时不保存。
`--record_video` 可另外保存 MuJoCo 预览视频。

## 3. PKL → CSV

```bash
python /home/wzq/GMR/scripts/batch_gmr_pkl_to_csv.py \
  --folder /home/wzq/motion_data/walking_001/gmr
```

CSV 和帧率说明文件保存在同一个 `gmr` 目录中，不再多套一层 `csv/`。

## 4. CSV → NPZ

```bash
HEADLESS=0 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/csv_to_npz.py \
  --input_file /home/wzq/motion_data/walking_001/gmr/motion.csv \
  --device cuda:0 --livestream 0 --viz kit --preview
```

输入帧率从 CSV 的 `.fps.json` 自动读取，默认输出 50fps。
默认本地保存，不上传 W&B。需要上传时显式加 `--upload_wandb`。
`--local_output` 仍可以指定任意 NPZ 保存路径。
没有 `.fps.json` 的旧 CSV 仍按 30fps 解释；必要时显式指定 `--input_fps`。

## 5. 新训练

常规单动作新训练默认使用脚接触监督＋自适应身体位置容忍度；接触和运动/静止标签自动生成或复用，保存在动作目录的 `annotations/`。
只做固定容忍度对照时追加 `--adaptive_tolerance off`，接触监督仍保留。续训默认继承检查点中的方法与课程状态。

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/train_local.py \
  --motion_file /home/wzq/motion_data/walking_001/beyondmimic/motion.npz \
  --num_envs 4096 --iterations 2000 --device cuda:0 --viz none \
  --save_interval 50 --eval_interval 100 --seed 42
```

新训练自动分配 `experts/walking_001/run_001`、`run_002` 等独立目录。
以启动时打印的 `TRAINING_OUTPUT` 路径为准。默认使用 TensorBoard；
需要 W&B 时加 `--logger wandb --wandb_project g1-motion-tracking`。
继续使用旧命令中的 `--log_dir` 会覆盖新默认保存位置。

## 6. 续训

保留同一个动作、环境数、种子和日志配置。`--iterations` 是总目标轮数。
以下示例把第一轮实验继续训练到 2500 轮；若实际目录不同，请替换 `run_001`。

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/train_local.py \
  --motion_file /home/wzq/motion_data/walking_001/beyondmimic/motion.npz \
  --num_envs 4096 --iterations 2500 --device cuda:0 --viz none --seed 42 \
  --resume /home/wzq/motion_models/experts/walking_001/run_001/last.pt
```

省略 `--log_dir` 时，续训自动使用 `--resume` 检查点所在目录；旧项目内的模型同样支持。

## 7. Isaac 播放与 MuJoCo 导出

```bash
HEADLESS=0 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/play_local.py \
  --checkpoint /home/wzq/motion_models/experts/walking_001/run_001/best.pt \
  --motion_file /home/wzq/motion_data/walking_001/beyondmimic/motion.npz \
  --device cuda:0 --livestream 0 --viz kit --realtime
```

```bash
HEADLESS=1 /home/wzq/isaacsim-6.1/python.sh \
  /home/wzq/BeyondMimic_G1/scripts/export_mujoco.py \
  --checkpoint /home/wzq/motion_models/experts/walking_001/run_001/best.pt \
  --motion_file /home/wzq/motion_data/walking_001/beyondmimic/motion.npz \
  --device cuda:0 --livestream 0 --viz none
```

```bash
conda activate gmr
python /home/wzq/BeyondMimic_G1/scripts/play_mujoco.py \
  --bundle /home/wzq/motion_models/experts/walking_001/run_001/mujoco/best.pt
```

MuJoCo 导出默认跟随检查点目录，无需修改脚本；播放不会另存训练模型。
训练继续后，需要重新导出才能让 MuJoCo 使用新权重。

## 更换磁盘

三个项目都读取 `MOTION_DATA_ROOT` 和 `MOTION_MODELS_ROOT` 环境变量。
不设置时就是上面的两个本机目录；以后搬到其他硬盘时，可设置这两个变量。
它们不会自动搬迁已有文件，也不会重写旧模型里记录的动作路径。
