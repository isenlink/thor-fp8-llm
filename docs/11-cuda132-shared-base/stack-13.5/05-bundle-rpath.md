# 05 bundle 布局与 RPATH：让程序零环境变量跑起来

## 布局

```
myapp/
├── bin/
│   └── myapp                     # DT_RPATH 指向 $ORIGIN/../cuda13/...
├── cuda13/
│   ├── rt/lib/                   # libcudart.so.13 → .13.5.37
│   ├── cublas/lib/               # libcublas.so.13 → .13.10.0.20、libcublasLt.so.13 → ...
│   └── compat/                   # 驱动垫片（板端驱动旧时才有内容）
├── py-deps/                      # 需要 Python 依赖时：wheel 解包的结果
├── server.py / wheels-aarch64/   # 语言侧代码与离线依赖
└── serve.sh                      # 启动脚本（只设业务环境变量，不设 LD_LIBRARY_PATH）
```

## 为什么用 DT_RPATH 而不是 LD_LIBRARY_PATH

| 方案 | 优点 | 缺点 |
|---|---|---|
| `DT_RPATH=$ORIGIN/...` | 随二进制走，换机器不用改配置；优先级高于系统库 | 需要链接期写死；`$ORIGIN` 必须同 bundle 布局 |
| `LD_LIBRARY_PATH` | 简单 | 影响子进程；多版本共存时互相污染；systemd 里要另外配 |
| `ld.so.conf.d` | 全局生效 | 改机器状态，回滚麻烦；不适合一份 bundle 多板部署 |

结论：**只认 `$ORIGIN`**。bundle 里换 CUDA 版本 = 换目录内容，二进制不动。

## NEEDED 必须是 soname 级

```bash
readelf -d bin/myapp | grep NEEDED
#  0x... (NEEDED)  Shared library: [libcublas.so.13]
#  0x... (NEEDED)  Shared library: [libcublasLt.so.13]
#  0x... (NEEDED)  Shared library: [libcudart.so.13]
#  0x... (NEEDED)  Shared library: [libcuda.so.1]
```

如果出现 `libcublas.so.13.10.0.20` 这种**带完整版本号**的 NEEDED，说明链接时用的是具体文件路径，
换一个小版本就加载失败。解决办法：链接时 `-lcublas`（走库搜索路径 + symlink），不要 `libcublas.so.13.10.0.20`。

## 自检三连

```bash
# 1) 依赖项与 RPATH
readelf -d bin/myapp | grep -E "NEEDED|RPATH"

# 2) 宿主机模拟加载（推荐每次打包后跑）
LD_LIBRARY_PATH=/usr/aarch64-linux-gnu/lib qemu-aarch64 \
  -L /usr/aarch64-linux-gnu /usr/aarch64-linux-gnu/lib/ld-linux-aarch64.so.1 --list bin/myapp

# 3) 板上真跑后看实际映射
cat /proc/$(pgrep -f 'bin/myapp' | head -1)/maps | grep -E "cuda13|libcuda"
```

第 2 步的判据：所有 `libcublas*/libcudart*/libcuda*` 都指向 bundle 内路径，
且**没有任何**宿主机 `/usr/lib` 或 `/usr/local/cuda` 路径混进来。

## 打包与传输

```bash
# 板端通常没有 rsync，用 tar 管道；排除宿主机专用的可选垫片副本
tar -C myapp --exclude=compat135-optional -cf - . \
  | ssh target 'tar -xf - -C /data/myapp'

# 落地后立即对账
ssh target 'cd /data/myapp && sha256sum bin/myapp && ldd bin/myapp | grep -c "not found"'
```

`ldd ... | grep -c "not found"` 必须是 0；`libcuda.so.1 => not found` 在**宿主机**上属正常
（驱动库只在板上有），在**板端**出现就是 compat 没放对。

## 空间账（参考）

| 内容 | 体积 |
|---|---|
| cudart 13.5.37 | 0.8 MB |
| libcublas 13.10.0.20 | 69 MB |
| libcublasLt 13.10.0.20 | 624 MB |
| 驱动垫片 compat_orin 全量 | 1.1 GB |
| 合计（不含垫片） | ~700 MB |
| 合计（含垫片） | ~1.8 GB |

板端存储紧张时：垫片只拷板端确实需要的（`libcuda.so.1.1` + `libnvidia-nvvm` +
`libnvidia-ptxjitcompiler` + `libnvidia-gpucomp` + `libcudadebugger`），可省掉 `tileiras`/`instrumentation` 等大件。
