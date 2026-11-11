# 队友环境与资源安装

适用目标：Ubuntu24.04、与原机器相同型号 NVIDIA GPU/显存/驱动，已装相同版本 Isaac Sim/Isaac Lab。具体目录不要求与原作者一致。

## 1. 拉取私有仓库

负责人在 GitHub 的仓库 Settings → Collaborators 邀请队友；队友接受邀请后，用自己的 GitHub 账号执行：

```bash
git clone https://github.com/www22-zz/g1-motion-training.git "$HOME/g1-motion-training"
cd "$HOME/g1-motion-training"
cp config/local.env.example config/local.env
```

按实际位置填写 `config/local.env`。找不到 Isaac 安装位置时，可先运行：

```bash
find "$HOME" /opt -maxdepth 4 -type f \( -name python.sh -o -name isaaclab.sh \) 2>/dev/null
```

`ISAAC_SIM_ROOT` 是含 `python.sh` 和 `VERSION` 的目录，`ISAACLAB_ROOT` 是含 Isaac Lab 的 `source/` 与 `VERSION` 的源码目录。不要将系统 Python 或 Conda Python 填作 `ISAAC_PYTHON`。

```bash
source scripts/env.sh
cat "$ISAAC_SIM_ROOT/VERSION"
git -C "$ISAACLAB_ROOT" rev-parse HEAD
"$ISAAC_PYTHON" -c 'import sys, importlib.metadata as m; print(sys.version); print({k:m.version(k) for k in ["torch","isaaclab","isaaclab-rl","rsl-rl-lib"]})'
```

对照本仓库 `docs/collaboration/environment/author-isaac.json`。原 Lab HEAD 为 `248258011975fae656954d21187ab1c3eb5d7981`，Sim VERSION 为 `6.1.0-rc.26+release.49347.2d230af4.gl`。若不同，先比较，不要覆盖队友现有安装或盲目升级。

## 2. 两套 Conda 环境：优先使用迁移包

负责人提供以下独立文件，具体大小与 SHA256 见 `manifests/delivery-files.json`：

- `gvhmr-linux-x86_64.tar.gz`
- `gmr-linux-x86_64.tar.gz`

这些是用 conda-pack 制作的环境包，保留原机器的 PyTorch、PyTorch3D/Chumpy 兼容安装和其他依赖；不复制 Isaac Sim。迁移步骤依据 [conda-pack 官方说明](https://conda.github.io/conda-pack/)。解包后必须先执行重定位，再重新接入本仓库源码。

把收到的两个压缩包放在自己选择的位置，以下使用 `$HOME/g1-delivery/environments`；相应修改 `DELIVERY_DIR`。
**目标环境目录必须是新目录**；如果已有同名环境，不在其中覆盖解包，改用新环境名并更新 `config/local.env`。

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
source "$CONDA_BASE/etc/profile.d/conda.sh"
export DELIVERY_DIR="$HOME/g1-delivery/environments"
python3 "$G1_CODE_ROOT/scripts/check_delivery.py" "$HOME/g1-delivery" --group environment

bash "$G1_CODE_ROOT/scripts/unpack_envs.sh" "$DELIVERY_DIR"

conda activate "$GVHMR_ENV"
python -c 'import torch, hmr4d, chumpy; from pytorch3d import _C; from pytorch3d.renderer import MeshRasterizer; print(torch.__version__, torch.cuda.is_available()); print(list(hmr4d.__path__))'
conda deactivate

conda activate "$GMR_ENV"
python -c 'import torch, mujoco, mink, general_motion_retargeting as m; print(torch.__version__, mujoco.__version__); print(m.__file__)'
conda deactivate
```

脚本会先检查两个目标环境均不存在，再依次解包、激活、`conda-unpack`、重新安装对应修改版包、退出环境。任一阶段失败立即退出，已有环境不会被覆盖。

若目标目录已存在，安装脚本会拒绝操作；修改为新环境名后再运行。`conda-unpack` 完成后不要再移动环境目录；如需换盘，应重新从压缩包解包到新位置。

原环境中的 editable 源码指针没有随包作为有效安装保留，以上两个 `pip install -e` 是必要步骤。源码始终来自团队仓库。

如果选择从空环境编译，参照 `manifests/conda-*-explicit.txt`、环境版本快照和 `docs/collaboration/dependencies/` 的上游 commit/补丁。此方式需要相匹配的 CUDA Toolkit/编译器，并重新验证 PyTorch3D 算子；不要直接安装 GVHMR 旧 `requirements.txt` 中针对 Torch2.3/CUDA12.1 的 wheel。迁移包是本次优先交付方案。

## 3. Isaac 训练源码接入

退出 Conda 后，使用现有的 Isaac Sim bundled Python：

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
"$ISAAC_PYTHON" -m pip install --no-deps --no-build-isolation -e "$BM_REPO/source/whole_body_tracking"
"$ISAAC_PYTHON" "$G1_CODE_ROOT/docs/collaboration/collect_environment.py" \
  --label teammate-isaac --output "$HOME/teammate-isaac-environment.json" \
  --repo "IsaacLab=$ISAACLAB_ROOT" --isaac-root "$ISAAC_SIM_ROOT"
```

仅接入修改版包，不替换现有 Isaac Lab。如果 bundled Python 还不能找到 `isaaclab`，应按现有相同版本 Lab 的安装方式接入它，先核实路径和版本，再运行任何转换/训练。

## 4. 权重和人体模型

预训练权重包和人体模型单独交接，获取要求仍按各原始来源执行。清单：`manifests/resource-files.json`。

`gvhmr-pretrained.tar.gz` 包含主线所需的 GVHMR、HMR2、body17 ViTPose、YOLO 四个预训练文件，解包到仓库根目录后落在 `GVHMR/inputs/checkpoints/`。先校验收到的文件，再解包：

```bash
cd "$HOME/g1-motion-training"
python3 scripts/check_delivery.py "$HOME/g1-delivery" --group pretrained
tar -xzf "$HOME/g1-delivery/pretrained/gvhmr-pretrained.tar.gz"
```

可选 `contact/contact_pose` 的 wholebody 权重未放进主线压缩包。由负责人另行提供原文件，或按 [GVHMR 地面修正文档](../../GVHMR/docs/GROUND_REFINEMENT.md) 给出的来源和 SHA256 获取，放到 `GVHMR/inputs/checkpoints/vitpose/vitpose-h-wholebody.pth`。可选 DPVO 同理需要自己的代码/权重；移动镜头默认非DPVO估计不要求它。

人体模型不上传 GitHub，原作者不自动再分发。队友按 [GVHMR 上游安装说明](../../GVHMR/docs/INSTALL.md) 的原始来源获取所需文件，放置为：

```text
GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz
GVHMR/inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl
GMR/assets/body_models/smplx/SMPLX_NEUTRAL.npz
```

GMR 与 GVHMR 可使用同一份 SMPL-X neutral 文件的两个本地副本。人体模型的本机大小/哈希也列在清单中，便于检查版本，但哈希清单不包含模型本体。

G1 XML/URDF 与 mesh 已随代码一并纳入，不需要队友再凭经验下载另一个机器人版本。

```bash
source scripts/env.sh
python3 scripts/check_resources.py
```

脚本核对必需文件与记录的 SHA256，并检查可选 wholebody/DPVO 资源。文件齐全只证明资源匹配，实际新视频与训练质量仍按完整流程验证。

## 5. 数据与模型目录

```bash
source "$HOME/g1-motion-training/scripts/env.sh"
python3 "$G1_CODE_ROOT/scripts/init_action.py" teammate_action_001
```

原视频/中间结果保存在 `$MOTION_DATA_ROOT/<action>/`；新模型/日志保存在 `$MOTION_MODELS_ROOT/experts/<action>/run_NNN/`。不要把交接压缩包、视频或模型提交回源码仓库。

回到 [完整流程](HANDOFF.md)，先用新动作做短验证，再按4096环境/2000轮正式训练。短验证会消耗一个 run 编号，以训练打印的 `TRAINING_OUTPUT` 路径为准。
