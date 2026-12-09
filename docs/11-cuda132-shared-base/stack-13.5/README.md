# 11.1 · CUDA 13.5 全栈（cudart 13.5.37 + cuBLAS(Lt) 13.10.0.20 + 驱动垫片 620.52）

> 本目录是 [13.2 共用底座](README.md) 的 **13.5 升级线**（2026-12-09 入库）。
> 13.2 底座继续服务既有 llama.cpp / H3 / Image / vLLM 线；**需要 CUDA 13.5 新 API
> （如 cuBLAS grouped GEMM）或 TRT 11.5 路线时，用本栈**。

## 版本口径（写死，别记混）

| 组件 | 版本 | 来源包（NVIDIA 官方 apt `ubuntu2404/sbsa`） |
|---|---|---|
| cudart | 13.5.37 | `cuda-cudart-13-5_13.5.37-1_arm64.deb` |
| cuBLAS / cuBLASLt | 13.10.0.20 | `libcublas-13-5_13.10.0.20-1_arm64.deb` |
| cuBLAS 头 | 13.10.0.20 | `libcublas-dev-13-5_13.10.0.20-1_arm64.deb` |
| 驱动垫片 | 620.52 | `cuda-compat-orin-13-5_13.5.47659993-1_arm64.deb` |
| 目标架构 | aarch64 / **sm_110** | CUDA 13 口径（12.8 栈才是 sm_101） |

实测背书（2026-12-09，四块同代目标板）：63/63 kernel 自测、逐 token 一致性
11/11 bit-exact、单流 decode 130–199 t/s、4 路并发聚合 247–266 t/s。
细节见 [versions/13.5.37-13.10.0.20/NOTES.md](versions/13.5.37-13.10.0.20/NOTES.md)。

## 目录

| 文件 | 内容 |
|---|---|
| [01-overview.md](01-overview.md) | 总览：头库不同版 / 板端驱动低两大故障模式与目标形态 |
| [02-version-matrix.md](02-version-matrix.md) | 版本矩阵、上游当前版本、新增版本流程、sm 口径 |
| [03-crossbuild-aarch64.md](03-crossbuild-aarch64.md) | x86_64 交叉编译 aarch64：关键三件套与常见报错对照 |
| [04-driver-shim.md](04-driver-shim.md) | 驱动垫片（compat shim）：何时需要、怎么启用、已知坑 |
| [05-bundle-rpath.md](05-bundle-rpath.md) | bundle 布局与 DT_RPATH：零环境变量运行 |
| [06-publish.md](06-publish.md) | 发布口径：什么入仓、什么不入、为什么 |
| [versions/13.5.37-13.10.0.20/](versions/13.5.37-13.10.0.20/) | STACK.json（官方包坐标 + sha256）+ NOTES + 13.10 同版 cuBLAS 头 |
| [scripts/](scripts/) | fetch_stack.py（官方源拉取+校验+解包）/ verify_stack.sh |

## 三个已知坑（全文档反复强调，先记这里）

1. `nvcc 13.5.37` 自带的 cuBLAS 头其实是 **13.1.x**，缺 grouped GEMM →
   必须 `-I versions/13.5.37-13.10.0.20/include` 覆盖。
2. 不传 `-ccbin aarch64-linux-gnu-g++` 会编出 **x86-64** 产物（看起来成功、实际跑不了）。
3. 链接 compat 垫片要 `-Xlinker --allow-shlib-undefined`；静态 cudart 与共享 cuBLAS
   冲突，必须 `--cudart=shared`。

## 与本仓其他线的关系

- **llama.cpp / H3 / Image / vLLM 0.32 线**：继续用 13.2 底座（[README](README.md)，
  ModelScope `navyyang/thor-cuda132-shared`），不必迁移。
- **TRT 11.5 路线**（Edge-LLM APEX Qwen3.8-35B，95.0 t/s 纪录）：用的正是本栈
  （libcudart 13.5.37 / libcublas 13.10.0.20 / libcublasLt 13.10.0.20，sha256 与
  `isenlink/thor-edge-llm-cu13-trt` 的 `apex-qwen38-35b-text/trt-11.5.0/checksums.md`
  逐件一致）。
- 完整可复现栈（含二进制自取脚本与全部历史版本）见
  **`isenlink/thor-edge-llm-cu13-trt` 的 [`cuda13-stack/`](https://github.com/isenlink/thor-edge-llm-cu13-trt/tree/main/cuda13-stack)**。

## 二进制获取（不入仓）

运行库/垫片/工具链均为 NVIDIA 专有二进制（单件最大 624 MB，超 GitHub 上限；
再分发需自行确认 NVIDIA 许可）。按 [versions/13.5.37-13.10.0.20/STACK.json](versions/13.5.37-13.10.0.20/STACK.json)
的官方包坐标与 sha256，运行 `scripts/fetch_stack.py` 从 NVIDIA 官方源下载校验。
