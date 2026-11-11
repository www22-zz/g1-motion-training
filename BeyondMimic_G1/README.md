> 团队协作请先阅读仓库根目录 README 和 `docs/collaboration/HANDOFF.md`。下文保留上游或历史说明，默认训练以团队手册为准。

# 50系显卡复现BeyondMimic

本机常规单动作流程：CSV → NPZ → 自动脚接触及运动/静止标注 → 脚接触监督＋自适应容忍度 PPO。新训练默认开启两项方法，旧模型续训继承原设置。保留接触监督、只关闭自适应时用 `--adaptive_tolerance off`；关闭接触监督用 `--no_contact_supervision`。详见 [TRAINING.md](TRAINING.md)。

未来参考窗口第一版使用独立入口 `scripts/train_future_reference.py`：`--future_reference on` 提供未来关节参考，`off` 提供同维度的零窗口对照。脚接触监督和自适应容忍度继续启用；训练、导出和 MuJoCo 使用保存的同一窗口配置。详见 [FUTURE_REFERENCE.md](FUTURE_REFERENCE.md)。

本机最新的项目外数据目录、自动保存和完整操作命令见 [DATA_STORAGE.md](DATA_STORAGE.md)。
`csv_to_npz.py` 默认本地保存，不再默认上传 W&B；需要上传请加 `--upload_wandb`。
`train_local.py` 省略 `--log_dir` 时自动保存到 `~/motion_models/experts/<动作名>/run_NNN/`。

**在复现BeyondMimic之前需要提前安装好isaac Lab**

本项目使用显卡5090，CUDA13.0

## 安装

- 先安装Isaac Lab（本项目安的2.3.0）
- 在Isaac Lab目录外clone项目

```powershell
git clone <https://github.com/HybridRobotics/whole_body_tracking.git>
```

- 进入到isaaclab的conda环境中（本项目叫env_isaaclab）

```powershell
conda activate env_isaaclab
```

- 进入从 whole_body_tracking文件

```powershell
cd whole_body_tracking
```

- 从GCS 中拉取机器人描述文件
    - 如果出现找不到命令 “curl”直接sudo apt install curl安装就行

```powershell
curl -L -o unitree_description.tar.gz <https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz> && \\
tar -xzf unitree_description.tar.gz -C source/whole_body_tracking/whole_body_tracking/assets/ && \\
rm unitree_description.tar.gz

```

- 使用已安装的 Isaac Lab 的 Python 解释器，安装该库

```
python -m pip install -e source/whole_body_tracking

```

- 进入python，运行import whole_body_tracking检查是否成功安装库
    - 如果出现No module named 'omni'不管它。
    - 有`/home/userb/BeyondMimic/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/__init__.py", line 6, in <module>`说明Python **成功找到并加载了** `whole_body_tracking` 这个包

```
python
import whole_body_tracking
```

## 下载数据

- 在[hugging face](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)里的Files-g1里下载csv文件（可以先下载几个试试）
- 在终端执行

```powershell
# 1. 回到项目根目录
cd ~/BeyondMimic/whole_body_tracking

# 2. 创建一个存放原始 csv 文件的文件夹
mkdir -p datasets/motions_csv
```

- 把下载好的文件都放进motions_csv里

## **配置 WandB**

- 打开浏览器访问[WandB](https://wandb.ai/authorize)
- 根据要求注册/登录一下
- 登录成功后会看到一个API key，没有的话点右上角的头像，在菜单里可以点击查看，这个API key一会要用
- 然后在左边的列表中点击Registry，然后点击右上角Create registry，命名为Motions（注意首字母大写）
- 配置就先结束了。

## 格式转换（CSV -> NPZ）

本机新版 GMR 导出的 CSV 会附带同名的 `.fps.json` 文件，请将两者一起复制。
省略 `--input_fps` 时会自动读取该文件中的实际帧率（支持 30、59.94、60 等）。
旧 CSV 没有记录文件时默认按 30 fps 处理；显式指定 `--input_fps` 会覆盖自动读取值。
输入帧率与 `--output_fps` 是两个概念：后者仍默认 50，可按训练需要设置，转换时保持动作速度。

- 在终端运行格式转换 (CSV -> NPZ)
    - 说明：如果是多人共同使用的主机，报错的话可以尝试清理一下缓存sudo rm -rf /tmp/IsaacLab，不会有什么影响

```powershell
# 转换一个文件 (dance1_subject2)
/home/userb/IsaacLab/isaaclab.sh -p scripts/csv_to_npz.py \
	#dance1_subject1是我下载的文件input_file后面是它放的路径
  --input_file datasets/motions_csv/dance1_subject2.csv \
  --input_fps 30 \
  #这里需要注意output_name后面只能是一个纯净的名字，而不是能路径
  --output_name dance1_subject2 \
  --upload_wandb \
  --headless
```

- 运行成功后，会出现一个选择项如下，选择2，因为刚刚已经注册过了：
    
    wandb: (1) Create a W&B account
    
    wandb: (2) Use an existing W&B account
    
    wandb: (3) Don't visualize my results
    
- 选择后，会让你填API key，就是刚刚准备好的那个，直接复制进去，复制进去他不会显示，是隐藏的，直接回车就行。
- 我们可以去WandB看一下，点击**Registry**就能看到[Motions](https://wandb.ai/orgs/2633273314-shanghai-university-org/registry/Motions)里面多了一个刚刚转换的文件dance1_subject2（我的名字），并且点击左上角，点击csv_to_npz可以看到详细信息
- 回到终端，如果它一直不动了，就是成功了，他不会自动回到终端，直接ctrl+c退出。

## **用 Isaac Sim 回放动作**

- 运行以下命令

```powershell
/home/userb/IsaacLab/isaaclab.sh -p scripts/replay_npz.py \
	#wandb的企业名字指的是你在wandb主页左上角头像下面的东西
	#dance1_subject2是刚刚转换的那个，latest表示最新的
  --registry_name "wandb的企业名字/csv_to_npz/dance1_subject2:latest" 
```

- 如果用的是ssh连接或者没有图形界面，最后面一行加一个--headless

```powershell
/home/userb/IsaacLab/isaaclab.sh -p scripts/replay_npz.py \
  --registry_name "wandb的企业名字/csv_to_npz/dance1_subject2:latest" \
  --headless
```

- 最后终端显示wandb:   1 of 1 files downloaded.说明成功了，按ctrl+c返回

## 开始训练

- 终端运行以下命令开始训练

```powershell
/home/userb/IsaacLab/isaaclab.sh -p scripts/rsl_rl/train.py \
  --task=Tracking-Flat-G1-v0 \
  --registry_name="wandb的企业名字/csv_to_npz/dance1_subject2:latest" \
  --num_envs=4096 \
  --headless \
  --logger wandb \
  --log_project_name "G1_Tracking_Experiment" \
  --run_name "Dance1_Test_Run"
```

### 报错

- 如果运行后报错ImportError: cannot import name 'dump_pickle' from '[isaaclab.utils.io](http://isaaclab.utils.io/)'这说明：BeyondMimic 的代码有点旧，想用一个旧版 Isaac Lab 的工具函数 `dump_pickle`，但是现在安装的 Isaac Lab 是超级新版（5.1），这个函数已经被删掉或改名了。不用去降级，可以试着改一下whole_body_tracking/scripts/rsl_rl/train.py文件

1.找到大概 **第 60 行** 左右的这行代码：

```powershell
from isaaclab.utils.io import dump_pickle, dump_yaml
```

2.把它删掉（或注释掉），换成下面这一大段代码，保存后重试

```powershell
# === 修复开始: 手动定义缺失的函数 ===
import pickle
import yaml
import os

def dump_pickle(filename, data):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'wb') as f:
        pickle.dump(data, f)

def dump_yaml(filename, data):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        yaml.dump(data, f, sort_keys=False)
# === 修复结束 ===
```

- 如果报错AttributeError: 'MotionOnPolicyRunner' object has no attribute 'obs_normalizer’说明前面跑通了，后面保存有点问题，还是版本差异，BeyondMimic 的代码认为你的训练器里有一个叫 `obs_normalizer` （观测归一化器）的变量，但在新版的 `rsl_rl` 库中，这个变量可能改名了或者被移除了，导致保存时找不到它，程序崩了。

1.打开文件source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py
找到大概 **第 38 行** 左右的 `save` 函数。你会看到类似这样的一行代码。

```powershell
self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename
```

2.**请修改这行代码**，把 `self.obs_normalizer` 改成 `getattr(self, "obs_normalizer", None)`。然后重新运行。

```powershell
# 修改前：
# self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename

# 修改后 (请复制这一行替换)：
self.env.unwrapped, self.alg.policy, normalizer=getattr(self, "obs_normalizer", None), path=policy_path, filename=filename
```

## 测试

- 运行命令，会看到打开了窗口
    - wandb_path怎么看：打开wandb网页，点左上角，在弹出来的列表中点击project中刚刚训练的模型，进去之后左边有一个NAME，点击下面的模型右边三个点，可以直接复制Run path

```powershell
python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-v0 --num_envs=2 --wandb_path={wandb-run-path}
```
- 如果报错：`AttributeError: 'OnPolicyRunner' object has no attribute 'obs_normalizer'` 说明使用的 `rsl_rl` 库版本比较新（或者 Isaac Lab 更新了依赖），而 `BeyondMimic` 项目里的 `play.py` 脚本还是按旧版本的写法写的。旧版本里 `ppo_runner` 直接有一个 `obs_normalizer` 属性，新版本里可能改名了或者被移除了。
修改 `scripts/rsl_rl/play.py` 这个文件。

```powershell
# 修改后 (修复的代码)
EXPORT_POLICY_FILE_NAME,
#normalizer=ppo_runner.obs_normalizer,  # <--- 就是这一行炸了
normalizer=getattr(ppo_runner, "obs_normalizer", None),  # <--- 改成这样
path=log_root_path,
```

- 如果报错`IndexError: tuple index out of range` 说明动作张量 `actions` 是一个 **一维向量**（例如 `[58]`），只有一个维度，所以取 `shape[1]`（第二个维度）时报错了。
Isaac Lab 的环境管理器要求动作必须是 **二维矩阵**：`[环境数量, 动作维度]`（例如 `[2, 29]`）。
修改 `scripts/rsl_rl/play.py` 这个文件。

```powershell
# ...
actions = policy(obs)
# --- 插入下面这一行 ---
actions = actions.reshape(env.num_envs, -1)
obs, _, _, _ = env.step(actions) # <--- 报错行
# ...
```

- 如果报错`ValueError: not enough values to unpack (expected 2, got 1)`
这意味着代码以为 `env.get_observations()` 会返回两个东西（观测值 + 额外信息），结果新版本的环境**只返回了一个东西**（只有观测值）。
修改 `scripts/rsl_rl/play.py` 这个文件。

```powershell
#找到下面这一行：
#obs, _ = env.get_observations()
#删掉逗号和下划线，改成：
obs = env.get_observations()
```

未来身体高度变化与竖直速度窗口的独立训练入口、兼容说明及对照指令见 [ROOT_FUTURE_REFERENCE.md](ROOT_FUTURE_REFERENCE.md)。

未来脚接触状态及有效性权重窗口的独立入口与对照说明见 [FUTURE_CONTACT_REFERENCE.md](FUTURE_CONTACT_REFERENCE.md)。
