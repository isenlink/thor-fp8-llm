# 06 发布到 GitHub 的口径

## 放什么、不放什么

| 内容 | 入库 | 原因 |
|---|---|---|
| `docs/`、`README.md` | ✅ | 知识主体 |
| `scripts/` | ✅ | 可复现的关键 |
| `versions/*/STACK.json`、`NOTES.md` | ✅ | 版本事实与校验和 |
| `versions/*/include/*.h` | ✅ | 每个 ~300 KB，公开头文件 |
| `versions/*/runtime/**.so*` | ❌ | 单个最大 624 MB，GitHub 单文件上限 100 MB；且属上游二进制分发 |
| `versions/*/compat/**` | ❌ | 1.1 GB 驱动垫片 |
| `*.deb`、`*.whl`、`.cache/` | ❌ | 同上 |

`.gitignore` 已覆盖上述排除项。仓库克隆下来是「说明书 + 脚本 + 清单」，
二进制由 `scripts/fetch_stack.py` 从 NVIDIA 官方源按 `STACK.json` 里的 sha256 取回。

## 为什么不直接把 .so 传上去

1. **体积**：全栈 ~1.8 GB，超 GitHub 仓库建议上限；用 LFS 还要占配额。
2. **许可**：CUDA 运行库与驱动垫片按 NVIDIA 的 EULA 分发，**再分发需自行确认授权**；
   指向官方 apt 源下载既合规又保证来源可验证。
3. **可审计**：`STACK.json` 里带着官方包的 sha256 与大小，任何人可以独立核对。

如果确实需要「开箱即用」的二进制包，用 **GitHub Releases** 挂 tar（每件 < 2 GB），
仓库里只放 checksum 与下载说明——不要塞进 git 历史。

## 首次发布步骤（本地准备完再推）

```bash
cd cuda13-stack
./scripts/gen_manifest.sh                # 生成各版本与仓库根 MANIFEST.sha256
git init && git add -A
git status --short | head               # 确认没有 .so / .deb 被暂存
du -sh .git                             # 应远小于 50 MB
git commit -m "cuda13 stack: 13.5.37 + cuBLAS 13.10.0.20 (aarch64/sm_110) 交叉编译与运行栈"
git remote add origin <你的仓库地址>
git push -u origin main
```

推送前自查清单：

- [ ] `git ls-files | grep -E '\.so|\.deb|\.whl'` 无输出
- [ ] `git ls-files -s | wc -l` 数量与预期文件数一致
- [ ] 任一版本目录 `MANIFEST.sha256` 里的路径都是相对路径（不含宿主机绝对路径）
- [ ] 文档里没有内网 IP、主机名、个人路径（`/home/xxx`）、凭据
- [ ] `README.md` 里的快速开始命令可原样执行
- [ ] 新增版本时，旧版本目录保持不动（回滚靠路径切换）

## 仓库根该有什么

```
README.md            # 是什么、怎么用、三条硬规则
LICENSE              # 你的仓库许可（文档与脚本）
MANIFEST.sha256      # 全仓文件校验和
.gitignore
docs/ scripts/ versions/
```

## 可选：CI 自检

把 `scripts/verify_stack.sh` 挂到 GitHub Actions（ubuntu-latest 自带 `ar/tar/binutils`），
在 PR 上跑一次就能防止「改了 STACK.json 但 sha256 对不上」这类错误：

```yaml
- run: ./scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20 --check
- run: ./scripts/verify_stack.sh versions/13.5.37-13.10.0.20
```

（`--check` 只做 HEAD 与缓存校验，不下载 500 MB 的 cuBLAS，适合 CI。）
