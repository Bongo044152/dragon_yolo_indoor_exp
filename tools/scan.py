"""掃描不該進 git 的東西：金鑰、姓名、信箱、session 連結、圖片與影片。用法：python tools/scan.py（掃整個歷史）

hook 會自動跑：commit 時掃要提交的檔案與訊息，push 時掃遠端還沒有的所有 commit。
只印位置和種類，不印內容。姓名寫在根目錄的 names.txt（一行一個，不進 git），沒有這個檔就只能靠檔名規則抓。"""
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from project import CONFIG, ROOT, git, utf8

NAMES = ROOT / "names.txt"
LIMIT = 20_000_000  # 單檔上限
BANNED = re.compile(r"(^|/)(\.env[^/]*|names\.txt|config\.local\.toml|pods\.json)$|\.(jpe?g|png|webp|gif|heic|mp4|mov|avi|mkv|pt|onnx|zip)$", re.I)
RULES = {
    "金鑰": re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|AKIA[A-Z0-9]{16}|rpa_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY"),
    "信箱": re.compile(r"[\w.+-]+@(?!anthropic\.com)[\w-]+\.(?:com|net|org|edu|tw|io)\b"),
    "session 連結": re.compile(r"claude\.ai/(?:code|chat|share)"),
    "檔名含中文的影片或照片（可能是姓名）": re.compile(r"(?<![一-鿿])(?!(?:影片|輸出)\.)[一-鿿][^\s/\\\"'`，、。；：（）「」|<>*]*\.(?:mp4|mov|avi|jpe?g|png|heic)", re.I),
}


def private() -> dict[str, list[str]]:
    """只存在這台電腦的字：.env 的密碼與 token、names.txt 的姓名、不公開的 Hugging Face 帳號名。"""
    env = ROOT / ".env"
    pairs = [x.split("=", 1) for x in env.read_text(encoding="utf-8").splitlines() if "=" in x and not x.startswith("#")] if env.exists() else []
    secret = [v.strip().strip("\"'") for k, v in pairs if re.search("PASS|TOKEN|KEY|SECRET", k.upper())]
    names = NAMES.read_text(encoding="utf-8-sig").split() if NAMES.exists() else []
    return {".env 裡的密碼或 token": [v for v in secret if len(v) >= 6], "姓名": [n for n in names if len(n) >= 2],
            "Hugging Face 帳號名": [CONFIG["hf_owner"]] if CONFIG.get("hf_owner") else []}


def run(*args: str) -> bytes:
    out = git(*args)
    if out is None:
        raise ValueError(f"git {args[0]} 失敗")  # 掃不了就擋下，不能當成通過
    return out


def staged() -> list[tuple[str, str]]:
    """要 commit 的檔案：(blob, 路徑)。"""
    x = run("diff", "--cached", "--raw", "-z", "--no-renames", "--abbrev=40", "--diff-filter=d", "HEAD").decode().split("\0")
    return [(meta.split()[3], path) for meta, path in zip(x[::2], x[1::2])]


def history(*revs: str) -> list[tuple[str, str]]:
    """這些 commit 帶來的所有檔案，包含後來刪掉的。"""
    lines = run("-c", "core.quotepath=off", "rev-list", "--objects", *revs).decode().splitlines()
    return [(x[:40], x[41:]) for x in lines if len(x) > 41]


def contents(items: list[tuple[str, str]]) -> Iterator[tuple[str, bytes]]:
    p = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input="".join(f"{s}\n" for s, _ in items).encode(), capture_output=True, check=True)
    at = 0
    for _, path in items:
        end = p.stdout.index(b"\n", at)
        _, kind, size = p.stdout[at:end].split()
        at = end + 1 + int(size) + 1
        if kind == b"blob":
            yield path, p.stdout[end + 1:at - 1]


def look(where: str, text: str) -> list[str]:
    words = private()
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        found += [f"{where}:{n} {k}" for k, r in RULES.items() if r.search(line)]
        found += [f"{where}:{n} {k}" for k, ws in words.items() if any(w in line for w in ws)]
    return found


def scan(items: list[tuple[str, str]]) -> list[str]:
    bad = []
    for path, data in contents(items):
        if BANNED.search(path):
            bad.append(f"{path} 這種檔案不進 git")
        elif len(data) > LIMIT:
            bad.append(f"{path} 太大（{len(data) / 1e6:.0f} MB）")
        else:
            bad += look("檔名", path) + look(path, data.decode("utf-8", "replace"))
    return bad


def messages(*revs: str) -> list[str]:
    bad = []
    for one in run("log", "--format=%h%x00%B%x01", *revs).decode("utf-8", "replace").split("\x01"):
        if "\0" in one:
            sha, text = one.strip().split("\0", 1)
            bad += look(f"{sha} 的 commit 訊息", text)
    return bad


def main(args: list[str]) -> int:
    if args == ["--commit"]:
        bad = scan(staged())
    elif args[:1] == ["--message"]:
        bad = look("commit 訊息", Path(args[1]).read_text(encoding="utf-8"))
    elif args[:1] == ["--push"]:  # git 從 stdin 給：本機 ref、本機 sha、遠端 ref、遠端 sha
        new = [x.split()[1] for x in sys.stdin.read().splitlines() if x.strip()]
        new = [s for s in new if s.strip("0")]  # 全 0 是刪除遠端分支
        revs = (*new, "--not", f"--remotes={args[1]}")
        bad = scan(history(*revs)) + messages(*revs) if new else []
    elif not args:
        bad = scan(history("--all")) + messages("--all")
    else:
        raise ValueError(__doc__)
    if bad := list(dict.fromkeys(bad)):
        print(f"不該進 git 的內容 {len(bad)} 處\n" + "\n".join("  " + x for x in bad[:50]))
        if args:
            print("已擋下")
        return 1
    if args[:1] in ([], ["--push"]):
        print("掃描通過" + ("" if NAMES.exists() else "。沒有 names.txt，姓名只能靠檔名規則抓"))
    return 0


if __name__ == "__main__":
    utf8()
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, subprocess.CalledProcessError) as e:
        sys.exit(f"錯誤：{e}")
