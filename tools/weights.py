"""模型權重放 Hugging Face 私有 repo。檔名就是模型名稱，雜湊以 records/models/names.csv 為準。

  python tools/weights.py check            本機、雲端和對照表一不一致
  python tools/weights.py push             上傳雲端還沒有的；已經在上面的不會覆蓋
  python tools/weights.py card [--push]    產生 repo 首頁的說明 tmp/card.md；加 --push 才上傳
  python tools/weights.py pull [模型...]   下載本機沒有的，核對雜湊；不寫模型就是全部

說明的文字在 records/card-weights.md（人寫），成績表由 names.csv 與 records/val/ 產生。
新模型要先登記到 names.csv（名稱、SHA256）才能上傳。token 放 .env 的 HF_TOKEN，repo 名稱在 config.toml 的 hf_weights，帳號名在 config.local.toml 的 hf_owner。"""
import os
import re
import sys
from pathlib import Path

from data import sha, token
from project import DATA, ROOT, hf, utf8

sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from utils import models  # noqa: E402

REPO, HERE = hf("hf_weights"), DATA / "weights"


def book() -> dict[str, str]:
    """{模型名稱: SHA256}，只列有登記雜湊的。"""
    return {n: r["SHA256"] for n, r in models.table().items() if r["SHA256"]}


def cloud(api) -> dict[str, str]:
    """雲端上的 {模型名稱: SHA256}。雜湊是 Hugging Face 收到檔案後記的，不用下載就能核對。"""
    return {Path(f.path).stem: f.lfs.sha256 for f in api.list_repo_tree(REPO) if f.path.endswith(".pt")}


def compare(have: dict[str, str], where: str) -> list[str]:
    want = book()
    return [f"{where}：{n} " + ("沒有登記在 names.csv" if n not in want else "雜湊和 names.csv 不同") for n, s in have.items() if want.get(n) != s]


def card() -> str:
    """把說明裡的 {{ }} 換成成績表。"""
    os.environ.setdefault("DB_DATA", str(DATA))
    import val as V
    val, seen = V.load(), models.table()
    show = ("失敗", V.SEVERE, "漏抓", "中位誤差%", "p95 誤差%")

    def table(names: list[str]) -> str:
        rows = []
        for n in names:
            s = V.score(val, n)
            rows.append([f"`{n}`" + ("（練過 val）" if seen[n]["練過val"] else ""), seen[n]["說明"], *(V.number(m, s.get((m, V.ALL))) for m in show)])
        return V.grid(["模型", "說明", *show], rows)

    names = list(book())
    done = [n for n in names if V.predictions(n)]  # 有成績的
    other: dict[tuple[str, str], int] = {}
    for n in names:
        if n not in done:
            k = re.sub(r"_s\d+(e\d+)?$", "", n), seen[n]["輸入"] or "三幀灰階"
            other[k] = other.get(k, 0) + 1
    text = (ROOT / "records/card-weights.md").read_text(encoding="utf-8")
    fill = {"repo": REPO, "dataset": hf("hf_repo"), "count": str(val.size(V.ALL)), "version": str(val.version),
            "versions": table([n for n in done if n[0] == "v"]), "experiments": table([n for n in done if n[0] != "v"]),
            "others": V.grid(["模型", "輸入", "檔案數"], [[f"`{g}`", k, str(c)] for (g, k), c in other.items()])}
    for k, v in fill.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def main(args: list[str]) -> int:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    act, names = (args[0], args[1:]) if args else ("", [])
    if act == "card" and names in ([], ["--push"]):
        to = ROOT / "tmp/card.md"
        to.parent.mkdir(exist_ok=True)
        to.write_text(card(), encoding="utf-8", newline="\n")
        print(to.as_posix())
        if names:
            HfApi(token=token()).upload_file(path_or_fileobj=str(to), path_in_repo="README.md", repo_id=REPO, commit_message="更新說明")
            print(f"已上傳 https://huggingface.co/{REPO}")
        return 0
    if act not in ("check", "push", "pull") or (names and act != "pull"):
        sys.exit(__doc__)
    if lost := set(names) - set(book()):
        sys.exit(f"names.csv 沒有登記：{'、'.join(sorted(lost))}")
    api = HfApi(token=token())
    if act == "push":
        api.create_repo(REPO, private=True, exist_ok=True)
        if not api.repo_info(REPO).private:
            sys.exit(f"{REPO} 是公開的，停止上傳")
    there = cloud(api)
    if act == "pull":
        for n in names or list(there):
            if n not in there:
                sys.exit(f"雲端沒有 {n}")
            if (HERE / f"{n}.pt").exists():
                continue
            f = Path(hf_hub_download(REPO, f"{n}.pt", token=token(), local_dir=HERE))
            if sha(f) != book().get(n):
                sys.exit(f"{f.name} 雜湊不符，刪掉再試")
            print(f"下載 {n}", flush=True)
        return 0
    here = {f.stem: sha(f) for f in sorted(HERE.glob("*.pt"))}
    bad = compare(here, "本機") + compare(there, "雲端")
    if bad:
        print("\n".join(bad))
        return 1
    new = [n for n in here if n not in there]
    if act == "push" and new:
        api.create_commit(REPO, [CommitOperationAdd(f"{n}.pt", str(HERE / f"{n}.pt")) for n in new], commit_message=f"新增 {len(new)} 個模型")
        there = cloud(api)
        new = [n for n in here if there.get(n) != here[n]]
    print(f"本機 {len(here)} 個，雲端 {len(there)} 個，雜湊都和 names.csv 相同")
    if new:
        print("雲端還沒有：" + "、".join(new))
    if gone := [n for n in there if n not in here]:
        print("本機沒有：" + "、".join(gone))
    return 0


if __name__ == "__main__":
    utf8()
    sys.exit(main(sys.argv[1:]))
