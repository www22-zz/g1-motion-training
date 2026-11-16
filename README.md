# G1 视频动作专家训练协作仓库

团队私有仓库：<https://github.com/www22-zz/g1-motion-training>

本仓库包含原项目的修改版 **GVHMR → GMR → BeyondMimic_G1**，用于从新视频训练 G1 29DOF 单动作专家，并完成单模型评估、Isaac/MuJoCo 回放和导出。请从本仓库拉取三个模块，不能用各自官方仓库覆盖。

**标准训练方案已确认**：脚接触监督、自适应容忍度、0～20ms 控制延迟、未来关节参考开启；未来根参考、未来脚接触参考、历史观测及其编码器关闭。默认4096环境、2000总迭代、seed42、本地TensorBoard。

1. 阅读 [队友上手与完整指令](docs/collaboration/HANDOFF.md)。
2. 使用 [环境和资源安装说明](docs/collaboration/INSTALL_TEAM.md) 配置环境、权重和本地路径。
3. 将 [配置模板](config/local.env.example) 复制为 `config/local.env`，填写自己机器上的 Isaac Sim/Isaac Lab/Conda 路径。
4. 按文档逐阶段检查新动作，再启动标准训练：

```bash
bash scripts/train_expert.sh teammate_action_001 --dry-run
# 核对命令与数据后，启动正式训练：
bash scripts/train_expert.sh teammate_action_001
```

权重、人体模型、动作数据、训练结果和 Conda 环境压缩包不放进 Git。配套交接包由负责人单独传送，文件名与 SHA256 见 `manifests/`。训练质量按双方已经约定的标准验收。

固定相机平地单人视频为主线。移动相机和遮挡场景保留原有估计能力；地面/脚底修正只在其适用条件满足时使用。全部可选动作修复工具保留，详见流程文档。

2026-11-16 已补充本机“四动作＋站立教师”的 MuJoCo 多教师 DAgger 核心，包括初始蒸馏、改进分支、续训、纯学生评估和回放，以及必需的调度器依赖。请先阅读 [蒸馏交接与适配说明](docs/collaboration/DISTILLATION.md)。队友已有五个动作，技能数量扩展由队友适配，本版本不能直接将九个动作一起蒸馏。

源码来自多个上游并保留修改；上游版本和本地补丁见 [来源说明](THIRD_PARTY.md)。AMP行走和独立站立策略训练仍不在本仓库交接范围。教师权重、参考数据和站立报告通过压缩包另行交付，不上传 Git。
