#!/usr/bin/env bash
# 校验一个版本目录：sha256 / ELF 架构 / 库版本 / 关键符号 / 符号链接
# 用法: ./scripts/verify_stack.sh versions/13.5.37-13.10.0.20
set -uo pipefail
export LC_ALL=C   # readelf/file 输出固定英文，避免本地化导致解析失败
DIR="${1:?用法: verify_stack.sh <版本目录>}"
fail=0
say() { printf '%-58s %s\n' "$1" "$2"; }
chk() { if [ "$2" = "1" ]; then say "$1" "OK"; else say "$1" "FAIL"; fail=$((fail+1)); fi; }

echo "== 目录 =="
echo "$DIR"
[ -f "$DIR/MANIFEST.sha256" ] && chk "MANIFEST.sha256 存在" 1 || chk "MANIFEST.sha256 存在" 0

echo
echo "== sha256（对照 MANIFEST）=="
if [ -f "$DIR/MANIFEST.sha256" ]; then
  if (cd "$DIR" && sha256sum -c --quiet MANIFEST.sha256 2>/dev/null); then chk "全部文件校验和匹配" 1; else chk "全部文件校验和匹配" 0; fi
fi

echo
echo "== 符号链接 =="
broken=0
while IFS= read -r l; do
  [ -e "$l" ] || { echo "  断链: $l"; broken=1; }
done < <(find "$DIR" -type l)
chk "符号链接完整" $((1-broken))

echo
echo "== ELF 架构（目标应为 AArch64）=="
while IFS= read -r f; do
  real=$(readlink -f "$f")
  m=$(readelf -h "$real" 2>/dev/null | awk -F: '/Machine/{gsub(/^ +/,"",$2); print $2}')
  [ -z "$m" ] && m=$(file -b "$real" | grep -o "ARM aarch64" || true)
  [ "$m" = "AArch64" ] && chk "  $(basename "$f")" 1 || { say "  $(basename "$f")" "FAIL ($m)"; fail=$((fail+1)); }
done < <(find "$DIR" -type f -name "*.so*" | sort)

echo
echo "== 库版本字符串 =="
shopt -s nullglob
for f in "$DIR"/runtime/aarch64/libcudart.so.13 "$DIR"/runtime/aarch64/libcudart.so.13.* \
         "$DIR"/runtime/aarch64/libcublas.so.13 "$DIR"/runtime/aarch64/libcublas.so.13.* \
         "$DIR"/runtime/aarch64/libcublasLt.so.13 "$DIR"/runtime/aarch64/libcublasLt.so.13.*; do
  [ -f "$f" ] || continue
  v=$(strings "$f" | grep -m1 -oE "(13\.[0-9]+\.[0-9]+(\.[0-9]+)?)" || true)
  [ -z "$v" ] && v="（二进制内无版本串；按文件名 $(basename "$f")）"
  say "  $(basename "$f")" "${v:-（无版本串）}"
done

echo
echo "== 关键符号 =="
LT=$(find "$DIR/runtime/aarch64" -name "libcublasLt.so.13.*" | head -1)
if [ -n "$LT" ]; then
  if nm -D --defined-only "$LT" 2>/dev/null | grep -q "cublasLtGroupedMatrixLayoutCreate"; then
    chk "cuBLASLt grouped GEMM API 存在" 1
  else
    chk "cuBLASLt grouped GEMM API 存在" 0
  fi
fi
HDR=$(find "$DIR/include" -name "cublasLt.h" 2>/dev/null | head -1)
[ -n "$HDR" ] && { grep -q "cublasLtGroupedMatrixLayoutCreate" "$HDR" && chk "头文件含 grouped GEMM 声明" 1 || chk "头文件含 grouped GEMM 声明" 0; }
API_HDR=$(find "$DIR/include" -name "cublas_api.h" 2>/dev/null | head -1)
[ -n "$API_HDR" ] && { grep -qE "define +CUBLAS_VER_MINOR +10\b" "$API_HDR" && chk "头文件版本宏 = 13.10 (cublas_api.h)" 1 || chk "头文件版本宏 = 13.10 (cublas_api.h)" 0; }

echo
if [ "$fail" -eq 0 ]; then echo "结果: 全部通过"; else echo "结果: $fail 项失败"; fi
exit $([ "$fail" -eq 0 ] && echo 0 || echo 1)
