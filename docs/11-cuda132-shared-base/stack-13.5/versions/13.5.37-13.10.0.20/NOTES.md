# 13.5.37 / cuBLAS 13.10.0.20 / 驱动垫片 620.52 —— 验证过的组合

**状态**：validated（2026-12-09）
**目标**：aarch64 / sm_110（Thor 级 SoC，CUDA 13 栈口径）
**宿主机**：x86_64，`nvcc 13.5.37`（PyPI `nvidia-cuda-nvcc`）+ `aarch64-linux-gnu-g++`

## 组成与来源

| 组件 | 版本 | 来源 |
|---|---|---|
| `libcudart.so.13.5.37` | 13.5.37 | apt `cuda-cudart-13-5_13.5.37-1_arm64.deb` |
| `libcublas.so.13.10.0.20` | 13.10.0.20 | apt `libcublas-13-5_13.10.0.20-1_arm64.deb` |
| `libcublasLt.so.13.10.0.20` | 13.10.0.20 | 同上 |
| `cublasLt.h` / `cublas_api.h` / `cublas_v2.h` | 13.10.0.20 | 同上（包内 `targets/sbsa-linux/include/`） |
| 驱动垫片 `compat_orin` | 620.52 | apt `cuda-compat-orin-13-5_13.5.47659993-1_arm64.deb` |
| `nvcc` | 13.5.37 | PyPI `nvidia-cuda-nvcc==13.5.37`（宿主机侧） |

仓库根：`https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa`
每个包的 sha256 与大小见 `STACK.json`。

## 这个版本的实测结果

在四块同代目标板上（同 binary，同 bundle 布局）：

| 项目 | 结果 |
|---|---|
| 内核自测 | 63/63 通过 |
| 逐 token 一致性（投机解码开/关） | 11/11 bit-exact |
| 单流 decode | 130–199 t/s（随板而异） |
| 4 路并发聚合 | 247–266 t/s |
| 冷 prefill 4.9K / 29.4K | 7.6–7.8K / 7.8–7.9K tok/s |

（具体板型与模型不在本仓库讨论范围内，这里只说明这套运行时本身健康。）

## 这个版本特有的三个坑

1. **头库不同版**：`nvcc 13.5.37` 自带 `include/cublas_api.h` 的版本宏是 **13.1.1.3**，
   而运行库是 13.10.0.20。`cublasLtGroupedMatrixLayoutCreate` 等 grouped GEMM API
   在自带头上**没有声明**，必须用本目录 `include/` 覆盖 `-I`。
   验证：`grep CUBLAS_VER_MINOR include/cublas_api.h` → `10`。
2. **链接垫片要放行未定义符号**：`libcuda.so.1.1` 依赖 `NvRmGpu*`/`NvRmSync*`（板端系统库提供），
   宿主机链接必须 `-Xlinker --allow-shlib-undefined`；写成 `-Wl,--allow-shlib-undefined` 会失效。
3. **必须 `--cudart=shared`**：静态 cudart 与 13.10 共享 cuBLAS 冲突。

## 一个容易误会的细节

`libcublas.so.13.10.0.20` 二进制里自带的版本串是 **13.10.0.8**（构建号与发行号不同），
这是正常的；判断版本请看文件名/包版本，不要用 `strings` 的结果去否定包版本。
`libcudart.so.13.5.37` 里则没有可 grep 的版本串（同理，以文件名为准）。

## 已知非问题

- **同一份源码重新 `make clean` 后 sha256 变化**：BuildID 与体积不变，属编译期非确定性
  （时间戳/路径注入），不影响功能；对账以每次发布包内 `MANIFEST.sha256` 为准。
- **宿主机 qemu 预检报 `libnvrm_gpu.so` 缺失**：板端专有库，宿主机没有属正常。

## 快速使用

```bash
./scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20
./scripts/verify_stack.sh versions/13.5.37-13.10.0.20
```
