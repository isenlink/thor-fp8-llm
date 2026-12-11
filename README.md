# NVIDIA DRIVE Thor (Tegra264) LLM Deployment Notes / 车规域控本地大模型部署实战笔记

> **一句话**：NVIDIA DRIVE Thor（Tegra264 / DriveOS 7.0.3，民间首套从零到生产）上
> **llama.cpp / vLLM 本地 LLM 部署的全链路实战笔记**——交叉编译、NVFP4 量化、投机解码、
> 大页池、断电自愈、CUDA 13 底座，全部实测数据与踩坑记录。
>
> **本仓是历史评测线保留**（llama.cpp / vLLM 0.32 / Qwen3.8 系列）：数据与方法论仍有参考价值。
> **现役生产部署**（Qwen4-35B-A3B 256K 多模态，纯 C++ 引擎）已迁至
> **[isenlink/thor-pico-qwen4-mm](https://github.com/isenlink/thor-pico-qwen4-mm)**（预构建件见其
> [Release `v0.6.0-cu135u1-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.6.0-cu135u1-thor)）；
> 标准版权重直接取 **[HF Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**（Apache-2.0 官方开源，无需镜像）。

---

## 从这里开始（目录索引）

| 你想要 | 去哪 |
|---|---|
| 遇到问题排障（30 条踩坑速查，含报错原文） | **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** ← 优先看这个 |
| 看关键实测数据总表 | [Key results](#key-results--关键实测结果) |
| 拿 CUDA 13 底座（四线共用） | [docs/11-cuda132-shared-base](docs/11-cuda132-shared-base/README.md)（含 stack-13.5 升级线） |
| 拿预编译二进制（llama.cpp / vLLM 两条线） | [预编译二进制快速下载](#-预编译二进制快速下载) |
| 看 NVFP4 量化与投机解码全部实验记录 | [docs/04](docs/04-nvfp4-optimization/)（含失败实验与否决路线） |
| 看大页池扩容/内存增长/断电自愈 | [docs/05](docs/05-system-tuning/) · [docs/10](docs/10-power-loss-self-healing/) |
| 看历史时间线 | [Timeline](#timeline--时间线主要节点) |
| 板端环境/交叉编译/模型转换 | [docs/01](docs/01-hardware-recon/) · [docs/02](docs/02-cross-compile/) · [docs/03](docs/03-model-conversion/) |
| 英文版本 | [README.en.md](README.en.md) |

> 民间实测记录：在 NVIDIA DRIVE Thor 域控板（p3960-0010 / Tegra264, sm_101a, DriveOS 7.0.3, CUDA 12.8）上
> 从零部署 llama.cpp GPU 推理并调优至 NVFP4 量化路线的全过程。
>
> Grassroots field notes: deploying and optimizing llama.cpp GPU inference on an
> NVIDIA DRIVE Thor automotive domain controller, from cross-compilation to
> NVFP4 quantization, all numbers measured on real hardware.

> 📦 **两条部署线 / Two stacks**：本页（main）= **llama.cpp 线**；同板 **vLLM 线**（262144 长上下文 /
> 2 并发 / MTP 投机 / 多模态，10-01 生产定稿）在
> **[`vllm-sm101-replica` 分支](https://github.com/isenlink/thor-fp8-llm/tree/vllm-sm101-replica)**，
> 其二进制（torch + vLLM wheel 732 MB + 离线 gcc 工具链）在
> **ModelScope**：<https://www.modelscope.cn/models/navyyang/thor04-vllm-p3-sm101-deploy>
>
> 📦 **Two stacks**: this page (main) = the **llama.cpp** line; the **vLLM** line for the same
> board (262144 ctx / 2 concurrent / MTP spec / multimodal, production-final 2026-10-01) lives on the
> **[`vllm-sm101-replica` branch](https://github.com/isenlink/thor-fp8-llm/tree/vllm-sm101-replica)**,
> with its binaries (torch + vLLM
> wheels 732 MB + offline gcc toolchain) on **ModelScope**:
> <https://www.modelscope.cn/models/navyyang/thor04-vllm-p3-sm101-deploy>

## Why this repo exists / 为什么有这个仓库

DRIVE Thor 的民间本地 LLM 部署资料几乎为零：官方只提供 DriveOS SDK 视角，
社区讨论停留在"能不能跑"。我们在 2026-09 用约一周时间从零摸索走通了全链路，
踩过的坑、失败实验、实测数据都完整记录在这里，希望能省下下一个人的摸索时间。

> **🔧 遇到问题请先看 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)** —
> 按症状索引的踩坑速查表，收录 30 条实际踩过的坑（含英文报错原文，便于搜索命中），
> 覆盖交叉编译、模型转换、推理调优、系统/挂载四大类。

## Timeline / 时间线（主要节点）

| 日期 | 主要节点 |
|------|---------|
| **2026-12-09** | **🚀 CUDA 13.5 全栈入库（13.2 底座的升级线）** — cudart 13.5.37 + cuBLAS(Lt) 13.10.0.20 + 驱动垫片 620.52（aarch64/sm_110），四板实测 63/63 kernel + 逐 token 11/11 bit-exact；与 Edge-LLM APEX 35B TRT 11.5 线（95.0 t/s）所用库栈逐件同源 → [docs/11-cuda132-shared-base/stack-13.5](docs/11-cuda132-shared-base/stack-13.5/README.md)；完整可复现栈见 [isenlink/thor-edge-llm-cu13-trt](https://github.com/isenlink/thor-edge-llm-cu13-trt/tree/main/cuda13-stack) |
| **2026-11-07** | **vLLM 0.32 cu13 线增量：三臂投机 + 全模态 + 256K 验收**（AR/MTP/DFlash2 三臂全表，≥200K DFlash2 反超 MTP +23%；文字+视觉多模态两臂过；池 50G；256K 起服 5min）→ [docs/11-cuda132-shared-base/vllm032-line](docs/11-cuda132-shared-base/vllm032-line/vllm032-cu13-deployment.md) |
| **2026-10-25** | **vLLM 0.32 · CUDA 13 生产部署线**（thor05:8081 现役，断电重启 runbook + JIT 编译纪律 + 100K 验收基准）→ [docs/11-cuda132-shared-base/vllm032-line](docs/11-cuda132-shared-base/vllm032-line/vllm032-cu13-deployment.md) |
| **2026-10-22** | **🚀 CUDA 13.2 共用底座（统一底座）** — LLM / H3 / Image / vLLM 四线共用，**后续所有部署基于此底座** → [docs/11-cuda132-shared-base](docs/11-cuda132-shared-base/README.md) |
| 2026-10-22 | H3 线：CUDA13 前向兼容已成功复现（Thor02:8189，ComfyUI cu130，8 步 LoRA **3.63×**） |
| 2026-10-22 | vLLM 0.32 / SM101 优化验证并入 main |
| 2026-10-21 | vLLM 0.32 / SM101 优化验证（测试节点，未作生产升级） |
| 2026-10-07 | 四模型 256K 同档横比 |
| 2026-10-01 | vLLM-P3 生产定稿 + T4/ARES 定案版（262K + DFlash2 + mmproj） |
| 2026-09-30 | 200K 空答定案 → 改 vLLM-P3 路线 |
| 2026-09-26~29 | GPU 大页池 52/54/56G，50G 档定案 |
| 2026-09-23 | Occamy-1.0 200K KV 实测 |
| 2026-09-19 | FP8 快路服务端（网盘分发） |
| 2026-09-16 | sm_101a 硬件实测 + DFlash2 修订 + KV 256K + 投机配方 + 多 slot 并发 |
| 2026-09-15 | Qwen3.6-35B-A3B MoE + 投机解码矩阵 |
| 2026-09-11 | 交叉编译打通（91 个 ARM64 二进制）+ NVFP4 26.48 t/s |

## Hardware / 硬件

| 项目 | 规格 |
|------|------|
| SoC | NVIDIA Tegra264 (DRIVE Thor, Blackwell 架构) |
| CPU | ARM 12 核【实测 /proc/cpuinfo: implementer 0x41 part 0xd83】，无 SMT，6 个 cpufreq 域，54 MHz–2.6 GHz（核型 marketing 名称板上查不到，外界称 Neoverse V3AE 系【推断】） |
| GPU | compute capability 10.1 (sm_101a), 14 SM @ 1530MHz, L2 24MiB（Linux 域可见数，板在 hypervisor 下）⚠️ 与 Jetson AGX Thor (sm_110/20SM) 不是同一颗 |
| GPU 可见显存 | 20 GiB（统一内存分区，物理内存 58 GiB，差额为设备树级内核 carveout） |
| 系统 | DriveOS 7.0.3, aarch64, CUDA 12.8 运行库齐全但无任何编译器 |

## Key results / 关键实测结果

| 项目 | 结果 |
|------|------|
| llama.cpp 交叉编译 | 0.4.0-dev 全套 91 个二进制，含 CUDA sm_101a 后端 ✅ |
| Qwen3-4B Q4_K_M 基准 | pp128 1516 tok/s / tg64 40.2 tok/s（ngl=99 全 GPU） |
| Qwen3.8-27B NVFP4 | decode **26.48 tok/s**（超社区 25.89 目标），accuracy 85.9% |
| **生产模型精度回归（35 题程序判分）** | uncensored NVFP4-mixed 34/35 → **官方基座 Unsloth-NVFP4-Q8 35/35**（跳步算术题修复；速度 −15% 换精度，26.2 t/s）→ [详见](docs/06-benchmarks/thor04-model-switch-unsloth-nvfp4q8-2026-09-18.md) |
| **10-07 四模型 256K 同档横比** | 同板同二进制同口径（256K+DFlash2+temp0.2+KV f16）四变体横比：**uncensored HF 版 20.25 t/s 最快** > HIGH 18.58 > ollama 打包版 17.12 > **官方基座 Q8 15.44 垫底**——精度优先换 Q8 在 256K 档代价放大到 −24%；**同模型不同打包（HF vs ollama）实测差 18%**；⚠️ Q8 历史数字 26.2 为 temp=0 短 prompt 口径，不可与本表直比 → [详见](docs/06-benchmarks/thor03-4model-256k-bench-2026-10-07.md) |
| 128K 长上下文 decode | 16.4±0.7 tok/s（生产基线，MTP K7 + F8 attn + NVFP4 MLP） |
| B3 kernel 优化（standalone） | NVFP4 MMVQ gemv 144→207 GB/s（+44%），根因 = y 向量重复 L2 读取（见 04 目录） |
| B3 定案（perj 修复 + MTP K12 p0.5） | 2K decode **31.02 tok/s**（+20.6%）、128K decode **19.61 tok/s**（+16.2%），输出与基线逐字一致（见 04 目录 b3-final-results） |
| 9-13 后续优化复盘 | B4/B5 verify kernel 路线、vocab crop、draft F8 均经配对 A/B 否决；19.61 tok/s 维持生产最优（见 04 目录 takeover / draft-levers / incidents） |
| 9-16 DFlash2 结论修订 | **撤回**"DFlash2 已淘汰"：当时"acc 崩"的真因是目标模型权重被重编码损坏，非 DFlash2 本身；配对重测（6 类 × 5 题）DFlash2 **全面快于内置 MTP**（全类中位 +8.1%、代码类 +28.3%），且草稿量化到 560MB 后**输出逐字一致**（见 04 目录 `dflash2-revalidation-2026-09-16.md`） |
| 9-16 投机草稿配方 | 无置信门控时：内置 MTP 甜点 **n_max=2-3**、DFlash2 甜点 **n_max=5**（n4-n7 全在 ±2% 平台区；硬上限 = draft 头 block size 8）；外挂 MTP 与内置**完全等价**（20.31 vs 20.32，白占 1.37G）；**`p-min` 门控各档全部低于无门控最优**（不要设）；**`dspark` 与 `dflash` 是同一实现**（无额外收益）；收益**强依赖内容类型**（见 04 目录 `speculative-drafting-recipes`） |
| 9-16 KV 预算与 256K | 65 层中**只有 16 层全注意力**（其余线性注意力）⇒ KV 仅 **64 KB/token**，256K f16 只 16.8 GB，**实测跑通**；TTFT 30K→256K = 67 s→25.6 min，解码仅 −28%；**同一长文后续提问 TTFT 5.9 s**（前缀缓存）；**KV 类型消融：q8_0 省 6.5GB 但解码 −34~36%**（acceptance 不变 ⇒ 纯反量化开销），**256K 定档 f16**（见 05 目录 `kv-budget-and-256k`） |
| 9-16 运行期内存增长 **已定案** | 每**新提示词** +626 MB ⇒ 约 12 条后 OOM：根因 = **主机侧 prompt cache 默认上限 8 GiB > 本机可用内存（46 GiB 大页池后只剩 ~7.5 GB）**；三臂剂量-反应坐实（`--cache-ram` 0/512/默认 → 平台 +0.7G/+1.2G/线性至 OOM）；**修复 = `--cache-ram 512`**（见 05 目录 `runtime-memory-growth`） |
| 9-16 板上部署 Agent | 官方安装脚本在板端**跑不了**（无 `curl`/`git`/编译器）⇒ 板端镜像自举 / 离线轮子两条路；**Agent 全量落非易失分区**，overlay 只留薄壳并由恢复脚本重建；**自启靠板外常电主机经串口触发**（两种挂点对照）；两个"看起来像装坏了"的硬约束：**模型窗口必须 ≥64K**、**本地 llama-server 必须 `--cache-ram 512`**；另有 DNS 坑：出厂解析器指向平台预置遗留地址 ⇒ 首轮请求静默 180 s 超时（修后 3 min 11 s → 2–3 s）（见 07 目录） |
| 9-16 投机解码全矩阵（第一轮） | NVFP4-Q8 主模型 + DFlash2 草稿（n=7）**28.39 t/s 均值 / 29.85 峰值，对比无投机 11.38（+149%）**；**NVFP4 必须配 tcgen05**——体积小 27% 的 K-quant 构建反而慢 16%（K-quant 要先反量化再进 Tensor Core）；DFlash2 全面优于内置 MTP（+149% vs +71%）；**深度分场景**：代码/JSON n=7、中文散文 n=3（n=7 时中文仅 8.5 t/s，低于无投机基线）→ [详见](docs/06-benchmarks/thor03-dflash2-speculative-matrix-2026-09-15.md) |
| 9-16 多 slot 并发 + KV/前缀复用 | **`np` ≥ 峰值并发数**（让波数 = ⌈并发/np⌉ = 1）：4 路/8 路瞬时聚合 **2.12×/2.67×**，`np=1` 控制组**零提升**（收益 100% 来自多 slot 连续批处理）；**开多 slot 不拖慢单流**（逐请求差 ≤0.06 t/s）；多轮前缀复用 **91–97%**（末尾 4 token 由上游 checkpoint 设计必重算，源码 `{4+n_ubatch, 4}`）；**跨请求前缀缓存不可用**（`llama_memory_can_shift()`=false ⇒ `--cache-reuse` 无效）⇒ 并发下 prefill 放大 **3.9×**、TTFT 恶化；结论：**多轮对话场景不需要 vLLM**，只有「固定长 system prompt + 大量独立短请求」才值得考虑 → [详见](docs/06-benchmarks/thor04-multi-slot-concurrency-kv-reuse-2026-09-16.md) |
| 9-15 Qwen3.6-35B-A3B（Q4_K_M MoE） | pp512 **739.98 t/s** / tg128 **40.24 t/s** —— 达到 4B 稠密模型的速度但容量大 9 倍；GQA 极不对称（2 个 KV 头）⇒ 256K f16 KV 仅 **20 GB**；风冷峰值 71°C → [详见](docs/06-benchmarks/thor03-qwen36-35b-a3b-moe-2026-09-15.md) |
| 9-23 Occamy-1.0 200K KV（Q4_K_M MoE） | **`-c 200000`（`n_ctx_slot=200192`）实测可用**：35,651 token 的 prompt 完整接收（32768 基线装不下）；prefill 694–705 t/s；短上下文 decode **50.4 t/s 与 32K 基线 50.11 持平**（容量扩 6.1×、速度不掉），34K 上下文 decode **43.9 t/s（−12.5%）**；⚠️ 负面结果：把 27B 的 DFlash2 草稿挂上来会在投机初始化 `GGML_ASSERT(ggml_can_repeat)` 崩溃，需 `qwen35moe` 兼容草稿 → [详见](docs/06-benchmarks/thor04-occamy-moe-200k-context-2026-09-23.md) |
| GPU 大页池 | 20G → 42G → 46G，2026-09-26 三板再扩 **52/54/56G**（先开 swap 再扩池；池全空闲时 live 一轮直达，碎片天花板只在池被占用时出现）；⚠️ **只能扩不能缩**（缩池会导致 `unable to allocate CUDA0 buffer`，A/B 实测）；⚠️ **56G 档实测拉不动 27B 级长上下文 LLM**——两块板、常驻与按需拉起同崩 `CUDA error: out of memory`（宿主天花板 1.7G，与生命周期无关）；⚠️ **v2.3（2026-09-29）：54G 档也有边界**——主模型叠加 mmproj+draft 后宿主峰值 3.49G→5.28G，54G 天花板 ~4G 装不下，CUDA OOM 崩溃循环 845 次；降到 **50G 档一次加载成功**（33-35 t/s 稳定服务）⇒ **跑多组件推理管线的池上限 = 50G，宿主工作集按全部组件峰值算**；**同档跑 MiniMax-H3 扩散可行**（43.0 GB 权重全在池、引擎自报 RAM 0.00MB）⇒ 档位划界 = 负载宿主工作集，见 05 目录 |
| 满载温度 | 72–74°C（被动散热，稳定） |

## Repo structure / 目录结构

### ⚡ 预编译二进制快速下载

**CUDA 13.2 共用底座（2026-10-22，LLM/H3/Image/vLLM 四线共用，方法致谢 [souyou233](https://github.com/souyou233)）**
→ 底座 **ModelScope**：<https://www.modelscope.cn/models/navyyang/thor-cuda132-shared>
（forward-compat 驱动 134 MB + CUDA 13.2 runtime 1.17 GB + 原生 `sm_110a` llama.cpp 二进制 81 MB
+ 源码快照 + 交叉编译工具链 + 全件 SHA256SUMS；部署文档见 [docs/11-cuda132-shared-base](docs/11-cuda132-shared-base/README.md)）
→ 8080 模型权重 **ModelScope**：<https://www.modelscope.cn/models/navyyang/qwen38-27b-gguf-t4ares-thor01>
（RadixArk-F8attn-v2 + DFlash2-BF16 + mmproj，Apache 2.0；8082 的 VL-8B 两件走 HF，链接见 docs/11）

**vLLM 线（262144 长上下文 / 2 并发 / MTP / 多模态，10-01 生产定稿）**
→ 引擎二进制 **ModelScope**：<https://www.modelscope.cn/models/navyyang/thor04-vllm-p3-sm101-deploy>
（torch + vLLM wheel 732 MB + 离线 gcc 工具链 + 全件 SHA256SUMS；文档与补丁在 `vllm-sm101-replica` 分支）
→ 模型权重 **ModelScope**：<https://www.modelscope.cn/models/navyyang/qwen38-27b-nvfp4-vllm-p3-thor04>
（HF safetensors 23.8G + MTP 头 849M + configs，即板上在跑的生产权重，开箱即 serve；Apache 2.0）

**vLLM 0.32 / SM101 优化验证（2026-10-21，测试节点验证完成，未作生产升级）**
→ 引擎二进制 **ModelScope**：<https://www.modelscope.cn/models/navyyang/thor05-vllm032-sm101-deploy>
（vLLM 0.32.0 aarch64 wheel 337 MB + SM101 原生 FA2 扩展 + tested-site overlay + 合格代码文档包 + 全件 SHA256SUMS；文档与脚本见仓内 `docs/09-vllm032-sm101` 与 `scripts/vllm032-thor`）

**最新生产版（2026-10-01，T4/ARES 定案版：262K + DFlash2 + mmproj，200K decode 22 t/s / 短提示 34.8 t/s）**
→ 引擎二进制 **ModelScope**：<https://www.modelscope.cn/models/navyyang/thor01-qwen38-27b-dflash2-t4ares-deploy>
（79 MiB 二进制 + 源码快照 + 测试数据 + 全件 SHA256SUMS；部署文档见 [docs/t4ares-deploy-download.md](docs/t4ares-deploy-download.md)，完整版同在 ModelScope 仓内）
→ 模型权重 **ModelScope**：<https://www.modelscope.cn/models/navyyang/qwen38-27b-gguf-t4ares-thor01>
（RadixArk-F8attn-v2.gguf 19.57G + DFlash2-BF16 草稿 + mmproj，三件 sha 与文档一致；Apache 2.0）

> ⚠️ 两条线的**模型权重分属两仓**：vLLM 线=safetensors（thor04 仓），llama.cpp 线=GGUF（thor01 仓），勿混用。

旧版 FP8 快路服务端（2026-09-19，74.7 MiB）走百度网盘分发：

🔗 **<https://pan.baidu.com/s/16CNsjD3J2psvBo57oJZ2ZQ?pwd=d8bc>** （提取码 `d8bc`）

- 包名 `thor-prebuilt-2026-09-19`：llama-server + NVFP4 数值自检工具 + `optional-drafter/` 起草器目录
- 下载后务必核对 sha256（清单见 [docs/08-fp8-fastpath-server/README.md](docs/08-fp8-fastpath-server/README.md)）
- ⚠️ 跑之前**必须先做宿主机准备（大页池冷启动分配），否则速度会明显偏低甚至起不来**——照该 README 的"快速开始"两步走

```
TROUBLESHOOTING.md        踩坑速查（症状索引，含报错原文 ← 优先看这个）
docs/
  01-hardware-recon/      板端环境摸底：显存真相、carveout、tmpfs、存储布局
  02-cross-compile/       x86 主机交叉编译 aarch64 + sm_101a 全套工具链
  03-model-conversion/    FP8 → GGUF 转换三层障碍（架构名分发/分片命名/numpy ABI）+ 模型文件台账
  04-nvfp4-optimization/  NVFP4 量化路线实验记录（含失败实验 MTP K7、B3 kernel 级优化决策链、microbench 拆解、正确性事故修复链、定案成绩、后续否决路线与 GPU 死锁事故纪律、多板并行测试准备、**投机草稿配方（深度甜点/混合量化/内容类型依赖）**、**DFlash2 结论撤销**）
  05-system-tuning/       GPU 大页池扩容与固化（**含"只能扩不能缩"的反证 + 52/54/56G 阶梯、swap 先行、五源头固化、56G 档两板 LLM 拉起失败实测**）、overlay 持久化方法论、断电自愈架构、温度管理、**KV 预算与 256K 实测**、**运行期内存增长调查（已定案：prompt cache 上限 > 可用内存）**、**llama-server 部署配置速查（Q4_K_M MoE 实例）**、**MTP 投机解码启用（Qwen3.5-MoE 实测）** |
  06-benchmarks/          各阶段基准数据与复现命令（含 200K 基准台账）、**基准方法论（三个口径陷阱 + 配对设计）**、**投机解码全矩阵**、**多 slot 并发 + KV/前缀复用实测**、**Q4_K_M MoE 吞吐与 200K KV 实测**、社区同款板实测汇总、**二手 Orin-X/Thor 捡漏市场调研（丝印对照/行情/千问实测速度转引）**
  07-hermes-agent/        在板上部署 Agent：**全量落非易失分区 + 脏断电自愈**、两条安装路径对照、两条硬约束、等价验收
  08-prebuilt-server/     **预编译服务端配套**：完整源码补丁集（pin 72797e89 + 12 补丁 + 4 新增 FP8 源文件）、交叉编译配方、启动脚本、128K/200K 实测读数、9 t/s 排障清单、精度自检（**二进制本体走网盘分发，见该目录 README**）
  09-thor-hardware-unlock/ **Thor 硬件解锁 / 保电（拆车件台架）**：断电睡眠循环的机制与方向性说明（双闸门模型、四种方法并列），只讲方向不含可照抄的操作参数
  10-power-loss-self-healing/ **断电自愈（板内钩子链方案）**：借用原厂开机脚本槽位实现零人工介入恢复（七个恢复步骤、网络修复两个坑、本地模型服务托管）；**含 [交给 AI 执行的复现手册](docs/10-power-loss-self-healing/AI-REPRODUCTION-GUIDE.md) + 探测/恢复/钩子三个可直接使用的脚本**
  11-cuda132-shared-base/ **CUDA 13.2 共用底座（10-22）**：forward-compat 驱动 + 13.2 runtime + 原生 sm_110a llama.cpp 二进制（LLM/H3/Image/vLLM 四线共用，方法致谢 souyou233）；底座走 ModelScope，本文档含部署步骤/实测/边界；**内含 stack-13.5/ 子目录 = CUDA 13.5 全栈升级线（12-09 入库：cudart 13.5.37 + cuBLAS(Lt) 13.10.0.20 + 垫片 620.52，四板实测，与 Edge-LLM TRT 11.5 线库栈同源）**
scripts/                  板端/主机实用脚本（串口探测、GPU 池检查、B3 kernel microbench 全家桶）；
                          tcgen05 实验线的代码级整理包在 `tcgen05` 分支（实验未定论，不进主线）
```

## Status / 状态

🚧 内容整理中（源文档脱敏与重组进行时）。已转 public，敏感信息已按全历史审查记录复核（见仓库审查留档）。

## License

MIT — 见 [LICENSE](LICENSE)。本仓文档与脚本为 MIT；仓内引用的 llama.cpp / vLLM 等上游组件沿用各自上游许可；NVIDIA 专有件与模型权重不在本仓发布范围。
