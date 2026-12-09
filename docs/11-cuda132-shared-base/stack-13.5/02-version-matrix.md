# 02 版本矩阵与新增版本

## 现行版本

| stack id | cudart | cuBLAS(Lt) | 驱动垫片 | 目标 | 状态 |
|---|---|---|---|---|---|
| `13.5.37-13.10.0.20` | 13.5.37 | 13.10.0.20 | 620.52 | aarch64 / sm_110 | **已验证**（2026-12-09，四板实测 63/63 kernel 测试 + 逐 token 一致性 11/11） |
| `13.2-runtime-legacy` | 13.2.x | 混装（cublas 13.11.0.7 / cublasLt 13.4.48） | 板载 | aarch64 / sm_110 | 仅 A/B 基线，**勿用于新项目** |

> 13.2 那份是历史归档包里的运行时，内部版本本身不齐（cublas 与 cublasLt 不同号），
> 保留只是为了复现当时的对照数据。

## 上游当前有什么（2026-12 查询）

官方 apt 仓库 `ubuntu2404/sbsa` 的 `Packages.gz` 里，同一包名同时存在多代版本：

| 包 | 旧 | 新 |
|---|---|---|
| `cuda-cudart-13-5` | 13.5.37-1 | 13.5.76-1 |
| `libcublas-13-5` | 13.10.0.20-1 | 13.11.0.59-1 |
| `cuda-compat-orin-13-5` | 13.5.47659993-1 | 13.5.48883410-1 |

本栈**钉在 13.5.37 / 13.10.0.20**：这是四块目标板跑通并做过逐 token 一致性验证的组合。
上游更新不等于我们要动——要升就整栈一起升并重跑验收。

## 查上游版本（不改任何东西）

```bash
curl -sL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/Packages.gz \
  | gunzip | awk '/^Package: (cuda-cudart-13-5|libcublas-13-5|cuda-compat-orin-13-5)$/{p=1} p&&/^(Package|Version|Filename|SHA256|Size):/{print} /^$/{p=0}'
```

`Filename` + 仓库根 URL 就是下载地址；`SHA256` 可直接填进 `STACK.json`。

## 新增一个版本（例如升到 13.11.0.59）

`STACK.json` 里 `debs[]` 每个条目对应一个官方包：
- `cuda-cudart-13-5` → `runtime/aarch64/libcudart.so.*`
- `libcublas-13-5` → `runtime/aarch64/libcublas*.so.*`
- `cuda-compat-orin-13-5` → `compat/aarch64/`（整目录）
- `libcublas-dev-13-5` → `include/*.h`（**标记 `headers_only`**：仓库已带头文件，
  默认跳过这个 586 MB 的包，只有加 `--with-headers` 才下载）

```bash
mkdir -p versions/13.5.76-13.11.0.59/{runtime/aarch64,compat/aarch64,include,toolchain}
cp versions/13.5.37-13.10.0.20/STACK.json versions/13.5.76-13.11.0.59/STACK.json
# 改 STACK.json：stack_id / components / debs[].version / debs[].filename / debs[].sha256 / debs[].size
./scripts/fetch_stack.py --stack versions/13.5.76-13.11.0.59
./scripts/verify_stack.sh versions/13.5.76-13.11.0.59
./scripts/gen_manifest.sh versions/13.5.76-13.11.0.59
```

要点：
- `include/` 必须与被钉的 cuBLAS **同版**（`cublas_api.h` 的 `CUBLAS_VER_MINOR` 要对得上）；
- 驱动垫片版本要与板端驱动策略匹配，不是越新越好（新版垫片会带来新符号依赖）；
- 新版本目录独立存在，旧目录不动——回滚就是改一行路径。

## sm 版本口径

CUDA 13 栈下 Thor 级 SoC 报 **sm_110**；只有 CUDA 12.8 栈才报 sm_101。
编译参数写 `-arch=sm_110`（或用 `-gencode arch=compute_110,code=sm_110`）。
混用会在运行时得到 `no kernel image is available for execution on the device`。
