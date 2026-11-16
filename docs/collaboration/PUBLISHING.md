# 版本与发布说明

仓库：https://github.com/www22-zz/g1-motion-training ，私有。

三个子目录是从原机器的“当前已跟踪文件内容＋必要未跟踪源码”整理的普通目录，没有嵌套Git仓库。GVHMR/GMR/BeyondMimic原作者上游与基准版本见根目录THIRD_PARTY.md和环境快照。

GMR只附带G1机器人资源，不能用此交接包运行其他机器人。BeyondMimic的G1 URDF和mesh已纳入发布，避免上游ignore遗漏。GVHMR的小型骨架映射.pt/.pth文件保留。可选DPVO需另外按其上游安装，主线不需要启用。

首次单动作交接未包含蒸馏、多技能任务、独立站立、调度器和原机器自动队列入口。2026-11-16 按新授权补入 `scripts/multiteacher_dagger/`、`scripts/mujoco_scheduler.py`、`scripts/standing/evaluate.py` 及对应合约测试/说明。DAgger 及调度器、站立评估核心逐字节保留本机版本；物理合约测试改为显式指定本地夹具，避免自动读取原作者绝对路径。未适配新增动作数量，未加入站立训练或原机器自动队列。其余共享future/history辅助代码保留以满足评估和导出的import依赖；它们不在默认专家训练中启用。

版本化训练入口与workflow保持原字节；只在复制出的发布版本修正两个辅助工具的本机绝对模型路径。默认团队配方通过新增scripts/train_expert.sh固定，不改动原机器源码和已有模型的实现身份。

预训练权重、人体模型、环境压缩包、动作数据及训练结果不纳入Git。资源列表含相对路径、大小、SHA256和必需性。大文件大小规则见[GitHub官方说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。资源共享地址由负责人另行告知队友。

manifest中的source-files.json记录源码/机器人资源校验（不包含manifest自身，避免自引用），validation.json记录实际完成的检查及验证边界。队友的训练质量验收仍需在队友机器完成。
