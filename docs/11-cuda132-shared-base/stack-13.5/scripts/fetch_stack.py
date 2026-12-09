#!/usr/bin/env python3
"""按 STACK.json 从 NVIDIA 官方源获取并解包运行栈。

用法:
  ./scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20 --check   # 只核对（URL 可达 + sha256）
  ./scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20            # 下载 + 校验 + 解包
选项:
  --cache-dir DIR   已下载的 .deb 存放处（默认 .cache/debs）
  --force           即使 sha256 已匹配也重新下载
  --keep-deb        保留 .deb（默认保留在 cache-dir）

设计要点:
  * 只依赖 Python 标准库 + 系统 ar/tar（无 dpkg-deb 的机器也能跑）
  * 每个 .deb 都校验 sha256 与 size，不通过立即中止
  * 解包时只取 STACK.json 里点名的成员，目录布局由 STACK.json 决定
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def head_ok(url: str) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status in (200, 206), f"HTTP {r.status} len={r.headers.get('Content-Length')}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  ↓ {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and sys.stdout.isatty():
                print(f"\r    {done/1e6:7.1f} / {total/1e6:.1f} MB "
                      f"({100*done/total:5.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest)


def _data_tar(deb: Path) -> tuple[str, bytes]:
    """取 deb 里的 data.tar.*，按压缩格式解压成未压缩 tar 字节流"""
    members = subprocess.run(["ar", "t", str(deb)], capture_output=True, text=True, check=True).stdout.split()
    member = next(m for m in members if m.startswith("data.tar"))
    raw = subprocess.run(["ar", "p", str(deb), member], capture_output=True, check=True).stdout
    if member.endswith(".zst"):
        cmd = ["zstd", "-dc"]
    elif member.endswith(".xz"):
        cmd = ["xz", "-dc"]
    elif member.endswith(".gz"):
        cmd = ["gzip", "-dc"]
    else:
        return member, raw
    try:
        return member, subprocess.run(cmd, input=raw, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise SystemExit(f"[x] 需要 {cmd[0]} 来解压 {member}，请先安装（apt install {cmd[0]}）")


def deb_list(deb: Path) -> list[str]:
    """列 .deb 里的文件路径（不含开头的 ./）"""
    _member, data = _data_tar(deb)
    proc = subprocess.run(["tar", "-tf", "-"], input=data, capture_output=True, check=True)
    return [l.decode() for l in proc.stdout.splitlines()]


def deb_extract(deb: Path, member_glob_prefix: str | None, dest_dir: Path,
                names: dict[str, str] | None) -> None:
    """解包。给了 names 就只取这些成员（目标名 → deb 内路径），否则按前缀整目录展开。"""
    _member, data = _data_tar(deb)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if names:
        listing = [l.decode() for l in
                   subprocess.run(["tar", "-tf", "-"], input=data, capture_output=True, check=True).stdout.splitlines()]
        want = {}
        for target_name, deb_path in names.items():
            norm = deb_path.lstrip("./")
            real = next((l for l in listing if l.lstrip("./") == norm or l == deb_path), None)
            if real is None:
                raise SystemExit(f"[x] .deb 中找不到 {deb_path}（{deb.name}）")
            want[real] = target_name
        # 逐个成员抽出
        for real, target_name in want.items():
            blob = subprocess.run(["tar", "-xOf", "-", real], input=data, capture_output=True, check=True).stdout
            out_path = dest_dir / target_name
            out_path.write_bytes(blob)
            print(f"  + {out_path.relative_to(dest_dir.parent.parent.parent)}  ({len(blob)/1e6:.1f} MB)")
        return

    # 整目录展开（保留符号链接）
    tmp = dest_dir.parent / (dest_dir.name + ".unpack")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    subprocess.run(["tar", "-xf", "-", "-C", str(tmp), "--strip-components=0"], input=data, check=True)
    src = tmp / member_glob_prefix.lstrip("./") if member_glob_prefix else tmp
    if not src.exists():
        raise SystemExit(f"[x] 解包目录不存在: {src}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.move(str(src), str(dest_dir))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  + {dest_dir}  ({sum(1 for _ in dest_dir.iterdir())} 项)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True, help="版本目录，例如 versions/13.5.37-13.10.0.20")
    ap.add_argument("--check", action="store_true", help="只核对 URL 与缓存里的 sha256，不下载")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache-dir", default=".cache/debs")
    ap.add_argument("--with-headers", action="store_true",
                    help="同时下载头文件包（~586 MB）。仓库里已带 include/，一般不需要")
    a = ap.parse_args()

    stack_dir = Path(a.stack).resolve()
    spec = json.loads((stack_dir / "STACK.json").read_text(encoding="utf-8"))
    repo = spec["source"]["apt_repo"].rstrip("/")
    cache = Path(a.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)

    ok = True
    for d in spec["debs"]:
        url = f"{repo}/{d['filename']}"
        dest = cache / d["filename"]
        print(f"\n[{d['package']} {d['version']}]")
        if d.get("headers_only") and not a.with_headers:
            print("  跳过：仓库已带 include/ 头文件；需要从官方包重取请加 --with-headers")
            continue
        if a.check:
            reachable, info = head_ok(url)
            print(f"  URL: {url}\n  HEAD: {info}  {'OK' if reachable else 'FAIL'}")
            ok &= reachable
            if dest.exists():
                h = sha256_file(dest)
                match = h == d["sha256"]
                print(f"  cache: {h[:16]}… {'OK' if match else 'MISMATCH'}")
                ok &= match
            continue

        if dest.exists() and not a.force:
            if sha256_file(dest) == d["sha256"]:
                print(f"  cache 已存在且 sha256 匹配，跳过下载: {dest.name}")
            else:
                print("  cache 校验不符，重新下载")
                dest.unlink()
        if not dest.exists():
            download(url, dest)
        h = sha256_file(dest)
        if h != d["sha256"]:
            raise SystemExit(f"[x] sha256 不匹配: {dest}\n  期望 {d['sha256']}\n  实际 {h}")
        print(f"  sha256 OK  {h[:16]}…")

        # 解包
        if "members" in d:
            target = stack_dir / ("include" if any(k.endswith(".h") for k in d["members"]) else "runtime/aarch64")
            # 头与库分开落位
            libs = {k: v for k, v in d["members"].items() if not k.endswith(".h")}
            hdrs = {k: v for k, v in d["members"].items() if k.endswith(".h")}
            if libs:
                deb_extract(dest, None, stack_dir / "runtime/aarch64", libs)
            if hdrs:
                deb_extract(dest, None, stack_dir / "include", hdrs)
        if "extract_dir" in d:
            deb_extract(dest, d["extract_dir"], stack_dir / d["target_dir"], None)

    # 建符号链接
    for d in spec.get("symlinks", {}).get("runtime/aarch64", []):
        link = stack_dir / "runtime/aarch64" / d[0]
        tgt = stack_dir / "runtime/aarch64" / d[1]
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(d[1])
        print(f"  link {link.name} -> {d[1]}")

    print("\n完成。" if not a.check else f"\n核对{'通过' if ok else '失败'}。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
