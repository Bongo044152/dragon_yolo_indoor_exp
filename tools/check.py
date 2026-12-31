"""檢查紀錄：引用、路徑、欄位、總覽有沒有更新。用法：python tools/check.py

git commit 會自動跑（--hook），那時檢查的是即將 commit 的內容。"""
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
    old = [f"{i} {recs[i].title} 改過 → {'、'.join(ds)}" for i, ds in R.pending(files).items()]
    for title, xs in (("錯誤", errors), ("引用的內容改過，右邊的文件要重新確認", old), ("提醒", [] if hook else notes)):
        if xs:
            print(f"{title} {len(xs)}\n" + "\n".join("  " + x for x in xs))
    if old:
        print("逐份讀過：結論不成立就改，仍成立或改好後，把右邊的編號寫進 confirmed.txt（一行一個）")
    if not errors and not old:
        print(f"檢查通過：{len(recs)} 份紀錄")
    elif hook:
        print("commit 已擋下")
    return 1 if errors or old else 0


if __name__ == "__main__":
    utf8()
    try:
        sys.exit(main("--hook" in sys.argv))
    except ValueError as e:
        sys.exit(f"錯誤：{e}")
