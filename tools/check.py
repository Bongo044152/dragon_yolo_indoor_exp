"""檢查紀錄：引用、路徑、欄位、總覽有沒有更新。用法：python tools/check.py

git commit 會自動跑（--hook），那時檢查的是即將 commit 的內容；通過後把確認過的文件寫進訊息最後（--message）。
查以前的確認：git log --format="%h %an %s%n%(trailers:key=Confirmed,key=Wording-only)" """
import sys

import overview
import record as R
from project import git, utf8


def shrunk(hook: bool) -> list[str]:
    """val 只增不減：已經 commit 的圖、標註與預測，不能改也不能刪。"""
    out = git("-c", "core.quotepath=off", "diff", *(["--cached"] if hook else []), "--numstat", "--no-renames", "HEAD", "--",
              "records/val/images.csv", "records/val/predictions", "records/val/L027", "records/datasets/packs/exam.csv") or b""
    rows = [x.split("\t") for x in out.decode().splitlines()]
    return [f"{name} 有 {gone} 行被改掉或刪掉。val 只能增加；標註要修正就做新的一版" for _, gone, name in rows if gone != "0"]


def sign(path: str) -> int:
    """把確認紀錄加到 commit 訊息最後。訊息是空的就不加，讓 git 照常取消 commit。"""
    with open(path, encoding="utf-8") as f:
        if not any(x.strip() and not x.startswith("#") for x in f):
            return 0
    tree = git("write-tree")
    if tree is None:
        raise ValueError("git write-tree 失敗")
    lines = R.trailers(R.snapshot(tree.decode().strip()))
    if lines and git("interpret-trailers", "--in-place", "--if-exists", "addIfDifferent", *(x for t in lines for x in ("--trailer", t)), path) is None:
        raise ValueError("寫不進 commit 訊息")
    return 0


def main(hook: bool) -> int:
    tree = git("write-tree") if hook else None
    if hook and tree is None:
        raise ValueError("git write-tree 失敗")
    lost = shrunk(hook)
    files = R.snapshot(tree.decode().strip() if hook else None)
    recs = R.load_records(files)
    errors, notes = R.check(recs, files)
    errors += lost
    if files.get(overview.OUT) != overview.build(recs):
        errors.append(f"{overview.OUT} 沒有更新。跑 python tools/overview.py{'，再 git add' if hook else ''}")
    soft = R.reworded(files)
    old = [f"{i} {recs[i].title}{'（只有文字變）' if i in soft else '（狀態或數字變了）'} → {'、'.join(ds)}" for i, ds in R.pending(files).items()]
    for title, xs in (("錯誤", errors), ("引用的內容改過，右邊的文件要重新確認", old), ("提醒", [] if hook else notes)):
        if xs:
            print(f"{title} {len(xs)}\n" + "\n".join("  " + x for x in xs))
    if old:
        print("逐份讀過：結論不成立就改，仍成立或改好後，把右邊的編號寫進 confirmed.txt（一行一個）")
        if any(x.split()[0] in soft for x in old):
            print(f"只有文字變、意思也沒變的，可以改寫一行「編號 {R.WORDING}」，不必逐份確認")
    if not errors and not old:
        print(f"檢查通過：{len(recs)} 份紀錄")
    elif hook:
        print("commit 已擋下")
    return 1 if errors or old else 0


if __name__ == "__main__":
    utf8()
    try:
        sys.exit(sign(sys.argv[2]) if sys.argv[1:2] == ["--message"] else main("--hook" in sys.argv))
    except ValueError as e:
        sys.exit(f"錯誤：{e}")
