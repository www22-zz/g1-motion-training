# GVHMR 的第三方本地兼容修改

这两个补丁来自原机器保留的依赖源码，不能只用原项目的 `requirements.txt` 或 `pip freeze` 替代。

## PyTorch3D

- 上游：`https://github.com/facebookresearch/pytorch3d.git`
- 基准 commit：`75ebeeaea0908c5527e7b1e305fbc7681382db47`
- 补丁：`pytorch3d-local.patch`
- 改动：C++/CUDA 编译标准从 C++17 调为 C++20；禁用 GVHMR 没有使用的 Pulsar 构建及 Python 导入。原源码的注释说明该模块在 nvcc 13 下存在链接问题。
- 已验证补丁可以在当前保留的修改版源码上反向检查通过；尚未在队友环境重新编译验证，也未核实该源码与本机安装的扩展二进制完全对应。

在新建的依赖源码目录操作，保留上游许可证：

```bash
git clone https://github.com/facebookresearch/pytorch3d.git pytorch3d-src
cd pytorch3d-src
git checkout 75ebeeaea0908c5527e7b1e305fbc7681382db47
git apply --check /实际交接包路径/dependencies/pytorch3d-local.patch
git apply /实际交接包路径/dependencies/pytorch3d-local.patch
```

这只是恢复源码的方法。编译所用 Python/Torch/CUDA Toolkit/编译器、GPU 架构和构建选项必须在队友机器确定，再在 GVHMR Conda 环境编译。不要把只为旧版 Torch/CUDA 编译的 wheel 装入当前环境。

## Chumpy

- 版本：`0.70`。
- 基准：从 PyPI 的 `chumpy/0.70` 元数据获取 sdist，并按元数据中的 SHA256 验证下载内容；具体 URL 与校验值记录在 `provenance.json`。
- 补丁：`chumpy-local.patch`。
- 改动：不再从 numpy 导入已移除的 `bool/int/float/...` 别名，改用内建类型别名，保留 `nan/inf`。
- 比较范围：保留的 Chumpy Python 源文件、setup.py 和 requirements.txt。没有安装任何包，也没有修改原依赖目录。

恢复时下载该 sdist、验证 SHA256、解压，在其根目录应用补丁，再进入已具备兼容依赖的 GVHMR Conda 环境构建。不能把本说明当作完整依赖安装顺序。

## 记录和验证边界

`provenance.json` 同时记录两个补丁文件的 SHA256。队友验收应包含实际 imports、GVHMR 小样例，以及需要的渲染/几何算子，而不只是版本号相同。
