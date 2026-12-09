# 03 在 x86_64 上交叉编译 aarch64 CUDA 程序

## 工具链准备

```bash
# 宿主机 nvcc（PyPI 分发，版本=13.5.37）
pip install nvidia-cuda-nvcc==13.5.37 nvidia-cuda-crt==13.5.37
NVCC=$(python -c "import nvidia.cuda_nvcc,os;print(os.path.join(os.path.dirname(nvidia.cuda_nvcc.__file__),'bin','nvcc'))")

# 交叉编译器 + 目标端 libc
sudo apt install g++-aarch64-linux-gnu
```

验证 nvcc 真在为 aarch64 干活（而不是偷偷用 host 编译器）：

```bash
$NVCC -arch=sm_110 -o /tmp/probe.o -c probe.cu --dryrun 2>&1 | head -3
# 输出里应出现 aarch64-linux-gnu-g++ ...
```

## 编译命令（关键三件套）

```bash
$NVCC -arch=sm_110 \
  -ccbin aarch64-linux-gnu-g++ \                    # (0) 不写这一行会编出 x86-64 产物（见 toolchain/README.md）
  --cudart=shared \
  -I versions/13.5.37-13.10.0.20/include \          # (1) 与运行库同版的 cuBLAS 头
  -L versions/13.5.37-13.10.0.20/runtime/aarch64 \
  -lcublas -lcublasLt \
  -Xlinker --allow-shlib-undefined \                # (2) 垫片有驱动侧未定义符号
  -Xlinker -rpath='$ORIGIN/../cuda13/cublas/lib:$ORIGIN/../cuda13/compat:$ORIGIN/../cuda13/rt/lib' \
  app.cu -o app
```

三条都是踩过坑才加上的：

| 参数 | 不加会怎样 |
|---|---|
| `-I .../include` | `dense.cu` 一类的新 API 直接「未声明」；工具链自带头是 13.1.x |
| `--cudart=shared` | 静态 cudart 与共享 cuBLAS 冲突，链接期重复符号 / 运行期崩 |
| `-Xlinker --allow-shlib-undefined` | compat 垫片的 `libcuda.so.1` 依赖 `NvRmGpu*`/`NvRmSync*`（板端由系统库提供），链接期判 undefined 直接失败 |

注意 `-Wl,--allow-shlib-undefined` 在某些 nvcc 组合下**不生效**（会被当成 host 链接器参数吞掉），
用 `-Xlinker --allow-shlib-undefined` 才稳。

## 编完自证（不靠"看起来编过了"）

```bash
file app                                    # 必须是 ELF 64-bit LSB pie executable, ARM aarch64
find . -name "*.o" -exec readelf -h {} \; | grep -c AArch64   # 目标文件数要与源文件数一致
readelf -d app | grep -E "NEEDED|RPATH"     # NEEDED 应为 soname 级；RPATH 为 $ORIGIN 相对路径
```

宿主机上做「能不能加载」的预检（不需要板子）：

```bash
sudo apt install qemu-user-static
LD_LIBRARY_PATH=/usr/aarch64-linux-gnu/lib \
  qemu-aarch64 -L /usr/aarch64-linux-gnu /usr/aarch64-linux-gnu/lib/ld-linux-aarch64.so.1 \
  --list ./app
```

预期：`libcublas.so.13` / `libcublasLt.so.13` / `libcudart.so.13` 全部解析到 bundle 内的路径；
`libcuda.so.1` 解析到 compat 目录；**不应该**出现任何宿主机路径。

## 常见报错对照

| 现象 | 原因 | 处理 |
|---|---|---|
| `identifier "cublasLtGroupedMatrixLayoutCreate" is undefined` | 头版本旧 | 加 `-I .../include`（13.10 头） |
| `undefined reference to NvRmGpu*` | 缺 `--allow-shlib-undefined` | 用 `-Xlinker --allow-shlib-undefined` |
| `cannot find -lcublas` | 没加 `-L` 或库是 aarch64 而主机在编 x86 | 检查 `-L` 与 `-arch` |
| `no kernel image is available` | 编译 sm 与运行栈不匹配 | CUDA 13 栈用 `sm_110` |
| `CUDA driver version is insufficient` | 板端驱动旧 | 启用 compat 垫片（`docs/04`） |
