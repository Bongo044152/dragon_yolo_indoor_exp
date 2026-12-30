"""檢查紀錄：引用、路徑、欄位、總覽有沒有更新。用法：python tools/check.py

git commit 會自動跑（--hook），那時檢查的是即將 commit 的內容。"""
import sys

import overview
import records as R


def main(hook):
    tree = R.git("write-tree") if hook else None
    if hook and tree is None:
        raise ValueError("git write-tree 失敗")
    files = R.snapshot(tree.decode().strip() if hook else None)
    recs = R.load(files)
    errors, notes = R.check(recs, files)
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
    R.utf8()
    try:
        sys.exit(main("--hook" in sys.argv))
    except ValueError as e:
        sys.exit(f"錯誤：{e}")
