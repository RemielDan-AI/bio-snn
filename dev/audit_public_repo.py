"""公开仓库前的自查：查私密信息、本机路径、体积异常、可疑内容。

用法：
    python dev/audit_public_repo.py [目录]
默认检查仓库根目录。

检查项：
  1 令牌 / 密码 / 密钥（ghp_、sk-、password= 等）
  2 本机绝对路径（C:\\Users\\<名字>、D:\\Project\\...）
  3 邮箱、手机号
  4 体积异常（>10MB 的文件、音频/视频文件）
  5 可疑关键词（TODO 里的内部地址、内网 IP）
  6 文档里的过度断言（"100% 准确"之类没有限定语的说法）
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEXT_EXT = {".py", ".md", ".txt", ".json", ".ps1", ".bat", ".yml", ".yaml",
            ".cfg", ".toml", ".gitignore", ".srt"}
MEDIA_EXT = {".wav", ".mp3", ".m4s", ".m4a", ".mp4", ".flac", ".ogg", ".webm", ".avi", ".mov"}

PATTERNS = {
    "令牌/密钥": re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"),
    "密码赋值": re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*['\"][^'\"]{6,}"),
    "Windows用户路径": re.compile(r"[Cc]:\\+Users\\+[^\\\s'\"]+"),
    "盘符绝对路径": re.compile(r"\b[A-Za-z]:\\+(Project|Users|feiyu|code)\\+[^\\\s'\"]+"),
    "邮箱": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "手机号": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "内网IP": re.compile(r"\b(10\.\d{1,3}|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "内网域名": re.compile(r"\b(localhost|127\.0\.0\.1):\d{2,5}\b"),
}

CLAIM_PATTERNS = {
    "无限定语的100%": re.compile(r"100%\s*(准确|正确|精确|识别)"),
    "最好/最优(无数据支撑)": re.compile(r"(业界最|全球最|史上最|完美)"),
}


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    print(f"自查目录：{root.resolve()}\n")

    findings: dict[str, list[tuple[str, str]]] = {k: [] for k in PATTERNS}
    claim_hits: dict[str, list[tuple[str, str]]] = {k: [] for k in CLAIM_PATTERNS}
    big_files, media_files = [], []
    total = 0
    n_text = 0

    for f in root.rglob("*"):
        if not f.is_file() or ".git" in f.parts:
            continue
        if f.name == "audit_public_repo.py":   # 脚本本身含示例字符串，跳过自身
            continue
        total += f.stat().st_size
        if f.suffix.lower() in MEDIA_EXT:
            media_files.append((str(f.relative_to(root)), round(f.stat().st_size / 1e6, 1)))
        if f.stat().st_size > 10 * 1024 * 1024:
            big_files.append((str(f.relative_to(root)), round(f.stat().st_size / 1e6, 1)))
        if f.suffix.lower() not in TEXT_EXT and f.name != ".gitignore":
            continue
        n_text += 1
        try:
            t = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(f.relative_to(root))
        for name, pat in PATTERNS.items():
            for m in pat.finditer(t):
                findings[name].append((rel, m.group(0)[:70]))
        for name, pat in CLAIM_PATTERNS.items():
            for m in pat.finditer(t):
                claim_hits[name].append((rel, m.group(0)))

    print(f"文件总数 {sum(1 for _ in root.rglob('*') if _.is_file() and '.git' not in _.parts)}"
          f"，其中文本 {n_text}，合计 {total/1e6:.1f} MB\n")

    print("=== 1. 敏感信息 ===")
    any_hit = False
    for name, hits in findings.items():
        if hits:
            any_hit = True
            print(f"  [{name}] {len(hits)} 处")
            seen = set()
            for f, s in hits[:10]:
                if (f, s) in seen:
                    continue
                seen.add((f, s))
                print(f"    {f}: {s}")
    if not any_hit:
        print("  ✅ 未发现令牌、密码、邮箱、手机号、内网地址、本机路径")

    print("\n=== 2. 体积与媒体文件 ===")
    print(f"  >10MB 的文件：{len(big_files)}" + (f" → {big_files}" if big_files else " ✅"))
    print(f"  音频/视频文件：{len(media_files)}" + (f" → {media_files[:5]}" if media_files else " ✅"))

    print("\n=== 3. 过度断言（建议加限定语或数据来源）===")
    any_claim = False
    for name, hits in claim_hits.items():
        if hits:
            any_claim = True
            print(f"  [{name}] {len(hits)} 处")
            for f, s in hits[:6]:
                print(f"    {f}: {s}")
    if not any_claim:
        print("  ✅ 未发现无限定语的绝对化表述")

    print("\n=== 4. 结论 ===")
    ok = (not any_hit) and (not big_files) and (not media_files)
    print("  ✅ 可以公开" if ok else "  ⚠️ 有需要处理的项目，见上")


if __name__ == "__main__":
    main()
