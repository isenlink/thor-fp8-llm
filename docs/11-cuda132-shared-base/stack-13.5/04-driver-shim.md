# 04 驱动垫片（compat shim）：什么时候需要、怎么用

## 什么时候需要

运行库按新驱动编译，板端驱动旧 → 启动即失败：

```
CUDA driver version is insufficient for CUDA runtime version
```

判断板端驱动版本：

```bash
cat /proc/driver/nvidia/version 2>/dev/null   # 有 nvidia 驱动时
nvidia-smi --query-gpu=driver_version --format=csv,noheader
# 或看系统里的驱动库
strings /usr/lib/aarch64-linux-gnu/libcuda.so.1 | grep -m1 "version"
```

若板端 `< 620.52`（本栈要求的驱动版本），就需要官方 `cuda-compat-orin` 垫片。

## 垫片是什么

`cuda-compat-orin-13-5_*_arm64.deb` 解包到 `/usr/local/cuda-13.5/compat_orin/`，包含：

| 文件 | 作用 |
|---|---|
| `libcuda.so.1` / `libcuda.so.1.1` | 新版驱动 API 的用户态实现（**转调系统的内核驱动**） |
| `libnvidia-nvvm.so.620.52` | nvvm（JIT 相关） |
| `libnvidia-ptxjitcompiler.so.620.52` | PTX JIT 编译器 |
| `libnvidia-gpucomp.so.620.52` | GPU 编译器组件 |
| `libcudadebugger.so.1` | 调试器接口 |
| `libnvidia-tileiras.so.620.52` | Tile IR（新架构相关） |

**它不是"又一个 CUDA"，只是驱动用户态的替换层**：真正的硬件管理仍由板上内核驱动完成，
所以版本必须与板端内核驱动同代（垫片 620.52 ↔ 内核侧 620.x）。

## 怎么启用（推荐：bundle 内相对路径）

不要改 `/etc/ld.so.conf`，不要 export `LD_LIBRARY_PATH`（会影响同机其他进程）。做法是：

```
myapp/
├── bin/myapp
└── cuda13/
    ├── rt/lib/        libcudart.so.13.5.37
    ├── cublas/lib/    libcublas.so.13.10.0.20, libcublasLt.so.13.10.0.20
    └── compat/        libcuda.so.1 → libcuda.so.1.1 (来自 compat_orin)
```

编译时 `-Xlinker -rpath='$ORIGIN/../cuda13/...'`，运行时动态链接器自动优先取 bundle 内的垫片。

验证（板上）：

```bash
readelf -d bin/myapp | grep -E "RPATH|NEEDED"
cat /proc/$(pgrep -f 'bin/myapp' | head -1)/maps | grep -E "libcuda|libcublas|libcudart"
# 期望：三个库全部来自 myapp/cuda13/...，且 libcuda.so.1 来自 cuda13/compat
```

## 已知坑

1. **链接期 undefined**：垫片的 `libcuda.so.1.1` 对 `NvRmGpu*` / `NvRmSync*` 是弱解析，
   板端由系统库提供；宿主机链接必须加 `-Xlinker --allow-shlib-undefined`。
2. **宿主机 qemu 预检会报缺 `libnvrm_gpu.so`**：这是板端专有库，宿主机没有属正常；
   想看完整解析可放一个空桩 `hoststub/libcuda.so.1` 绕过（只用于预检，装机不带）。
3. **不要混代**：垫片 620.52 配 13.5 运行库；拿 13.2 垫片配 13.5 运行库会出现
   `undefined symbol: cuTensorMapEncodeTiled` 之类的新 API 缺失。
4. **升级内核驱动后**：如果板端驱动已经 ≥ 运行库要求，把 `cuda13/compat/` 清空即可，
   二进制不用重编（RPATH 指向空目录无害）。

## 每台板都要确认的一件事

不同目标板的**出厂驱动版本不同**。同一份 bundle 上不同板子时，先查一次驱动版本：

```bash
nvidia-smi --query-gpu=driver_version --format=csv,noheader   # 或看 /proc/driver/nvidia/version
```

低于 620.52 的板子才需要把 `versions/<ver>/compat/aarch64/` 拷进 bundle 的 `cuda13/compat/`；
高于的板子留空更干净（少 1.1 GB）。
