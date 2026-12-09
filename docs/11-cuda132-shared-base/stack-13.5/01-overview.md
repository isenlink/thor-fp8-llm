# 01 总览：这套栈解决什么问题

## 两个真实故障模式

**（一）头文件版本与运行库版本不一致**
某些 CUDA 工具链发行版里，`nvcc` 自带的 `include/cublasLt.h` 落后于同批发布的 `libcublasLt.so`。
表现：代码里用了新版 cuBLAS(Lt) API（例如 grouped GEMM 的
`cublasLtGroupedMatrixLayoutCreate` / `CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY`），
编译直接报「未声明」，但运行库其实已经导出了这些符号。

判断方法（30 秒）：

```bash
grep -E "CUBLAS_VER_MAJOR|CUBLAS_VER_MINOR|CUBLAS_VER_PATCH" $CUDA_HOME/include/cublas_api.h
nm -D --defined-only libcublasLt.so.13.* | grep GroupedMatrixLayoutCreate
```

两者对不上 → 用本仓库 `versions/<ver>/include/` 覆盖 `-I`（见 `docs/03`）。

**（二）板端驱动低于运行库要求**
运行库按新驱动编的，板上驱动版本偏低，程序启动即报
`CUDA driver version is insufficient for CUDA runtime version`。
官方解法是 `cuda-compat-orin` 包提供的驱动垫片：把垫片目录放进 bundle，用 RPATH 生效
（见 `docs/04`、`docs/05`）。

## 我们的目标形态

```
host (x86_64)                         target (aarch64, sm_110)
┌────────────────────┐   tar/ssh    ┌──────────────────────────────┐
│ nvcc 13.5.37       │ ───────────► │ myapp/bin/myapp              │
│ aarch64-linux-gnu-g++ │            │ myapp/cuda13/rt/lib/*.so     │
│ versions/<ver>/...  │              │ myapp/cuda13/cublas/lib/*.so │
└────────────────────┘               │ myapp/cuda13/compat/*        │
                                     └──────────────────────────────┘
                                      运行: 无 LD_LIBRARY_PATH、无环境变量
```

- 链接期用 `DT_RPATH=$ORIGIN/../cuda13/...` 写死相对路径；
- 目标机只要解包就能跑，不需要装 CUDA、不需要改 `ld.so.conf`；
- 换 CUDA 版本 = 换 bundle 里的目录内容，二进制不用重编（soname 不变时）。

## 目录约定

| 路径 | 内容 | 是否入库 |
|---|---|---|
| `versions/<id>/STACK.json` | 组件版本、来源 URL、sha256、解包目标 | 是（小文件） |
| `versions/<id>/NOTES.md` | 该版本口径、实测数据、坑 | 是 |
| `versions/<id>/runtime/aarch64/` | 目标端运行库 | 否（脚本获取） |
| `versions/<id>/compat/aarch64/` | 驱动垫片 | 否 |
| `versions/<id>/include/` | 与运行库同版的头文件 | 是（数百 KB） |
| `scripts/` | 获取 / 解包 / 校验 / 清单 | 是 |
| `docs/` | 本文档集 | 是 |

二进制不入库的原因见 `docs/06`（体积 + 上游许可）。
