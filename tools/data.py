"""資料集的圖與標註。圖放 Hugging Face 私有 repo，標註與清單在 records/datasets/（進 git）。

  python tools/data.py check              資料區的圖、標註和 records/ 一不一致
  python tools/data.py recipe [DS-xx...]  由 recipe.toml 產生訓練清單 list.csv 與可讀的 recipe.md（每支影片幾張、什麼場地）
  python tools/data.py labels [圖包...]   由 csv 產生 YOLO 標註檔（改完 csv 就跑）
  python tools/data.py pack [圖包...]     打包成 資料區 packs/<圖包>.zip，雜湊記進 records/datasets/packs/index.csv
  python tools/data.py upload 版本        上傳圖包並打 tag，例如 upload v1；index.csv 的版本會更新
  python tools/data.py pull [圖包...]     下載 index.csv 記的那一版，核對雜湊後解壓，並產生標註
  python tools/data.py card [--push]      產生 repo 首頁的說明 tmp/card-dataset.md；加 --push 才上傳。文字在 records/card-dataset.md

圖包：human、auto、still、short、exam。token 放 .env 的 HF_TOKEN，repo 名稱在 config.toml 的 hf_repo，帳號名在 config.local.toml 的 hf_owner。"""
import csv
import hashlib
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import recipe
from project import DATA, ROOT, hf, utf8
from record import load_records

sys.path.insert(0, str(ROOT))
from utils import dataset, labels  # noqa: E402

BOOK, OUT = dataset.BOOK / "packs", DATA / "packs"
COLS = "圖 cx cy w h p1x p1y p1v p2x p2y p2v".split()
EXTRA = {"exam": ["exam/L027.mp4", "exam/labels.csv"]}  # 圖以外要一起打包的


def table(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def save(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(2 ** 22):
            h.update(b)
    return h.hexdigest()


def line(r: dict[str, str]) -> str:
    return " ".join(["0", *(r[c] for c in COLS[1:])])


def write_labels(pack: str) -> None:
    if pack == "exam":
        return  # 考題的標註就是 exam/labels.csv
    folder = DATA / dataset.PACKS[pack][0].replace("images", "labels")
    folder.mkdir(parents=True, exist_ok=True)
    rows = table(BOOK / f"{pack}.csv")
    for r in rows:
        (folder / (Path(r["圖"]).stem + ".txt")).write_text(line(r) + "\n", encoding="utf-8", newline="\n")
    print(f"{pack}：寫出 {len(rows)} 個標註檔")


def check() -> int:
    bad, have = [], {}
    for pack in dataset.PACKS:
        files = {os.path.basename(f): f for f in dataset.images(DATA.as_posix(), pack)}
        if pack == "exam":
            same = (DATA / "exam/labels.csv").read_text(encoding="utf-8").split() == (BOOK / "exam.csv").read_text(encoding="utf-8").split()
            bad += [] if same else ["exam：資料區的 labels.csv 和 records/ 不同"]
            continue
        want = {r["圖"]: line(r).split() for r in table(BOOK / f"{pack}.csv")}
        have[pack] = set(want)
        rows = labels.read_all(list(files.values()))
        differ = [n for n, f in files.items() if n in want and rows[f] != [want[n]]]
        for what, xs in (("少了圖", set(want) - set(files)), ("多了圖", set(files) - set(want)), ("標註和 csv 不同", differ)):
            if xs:
                bad.append(f"{pack}：{what} {len(xs)} 張，例如 {sorted(xs)[0]}")
    for r in load_records().values():
        if r.kind == "DS" and r.folder and (r.folder / "list.csv").exists():
            rows = table(r.folder / "list.csv")
            lost = [x["圖"] for x in rows if x["圖"] not in have.get(x["圖包"], ())]
            bad += [f"{r.id}：清單有 {len(lost)} 張不在圖包裡，例如 {lost[0]}"] if lost else []
            print(f"{r.id}：{len(rows)} 張，訓練清單 {sum(int(x['重複']) for x in rows)}")
    short = recipe.short_paddles()
    for r in recipe.recipes(load_records()):
        bad += [f"{r.id}：{n} 和 recipe.toml 對不起來，跑 python tools/data.py recipe" for n, text in recipe.build(r, short).items()
                if not (r.folder / n).exists() or (r.folder / n).read_text(encoding="utf-8") != text]
    print("\n".join(bad) or "圖、標註、清單、配方都一致")
    return 1 if bad else 0


def pack(names: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    book = BOOK / "index.csv"
    known = {r["圖包"]: r for r in table(book)} if book.exists() else {}
    for name in names:
        files = [Path(f) for f in dataset.images(DATA.as_posix(), name)] + [DATA / f for f in EXTRA.get(name, [])]
        to = OUT / f"{name}.zip"
        with zipfile.ZipFile(to, "w", zipfile.ZIP_STORED) as z:  # 圖已經壓過；時間固定，內容相同雜湊就相同
            for f in files:
                with z.open(zipfile.ZipInfo(f.relative_to(DATA).as_posix()), "w") as fh:
                    fh.write(f.read_bytes())
        known[name] = {"圖包": name, "檔案數": str(len(files)), "大小": str(to.stat().st_size), "SHA256": sha(to), "版本": ""}
        print(f"{name}：{len(files)} 個檔案，{to.stat().st_size / 1e6:.0f} MB", flush=True)
    save(book, [known[n] for n in dataset.PACKS if n in known])


def token() -> str:
    f = ROOT / ".env"
    env = dict(x.strip().split("=", 1) for x in f.read_text(encoding="utf-8-sig").splitlines() if "=" in x) if f.exists() else {}
    t = env.get("HF_TOKEN") or os.environ.get("HF_TOKEN", "")
    if not t:
        sys.exit("沒有 HF_TOKEN。在 .env 加一行 HF_TOKEN=...")
    return t.strip().strip("\"'")


def upload(version: str) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi
    api, repo = HfApi(token=token()), hf("hf_repo")
    rows = table(BOOK / "index.csv")
    for r in rows:
        if sha(OUT / f"{r['圖包']}.zip") != r["SHA256"]:
            sys.exit(f"{r['圖包']}.zip 和 index.csv 的雜湊不同，先重新 pack")
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        sys.exit(f"{repo} 是公開的，圖裡有人臉，停止上傳")
    if version in [t.name for t in api.list_repo_refs(repo, repo_type="dataset").tags]:
        sys.exit(f"{version} 已經存在，換一個版本名")
    adds = [CommitOperationAdd(f"{r['圖包']}.zip", str(OUT / f"{r['圖包']}.zip")) for r in rows]
    c = api.create_commit(repo, adds, commit_message=version, repo_type="dataset")
    api.create_tag(repo, tag=version, revision=c.oid, repo_type="dataset")
    save(BOOK / "index.csv", [{**r, "版本": version} for r in rows])
    print(f"已上傳 {repo}，版本 {version}")


def pull(names: list[str]) -> None:
    from huggingface_hub import hf_hub_download
    rows = {r["圖包"]: r for r in table(BOOK / "index.csv")}
    for name in names:
        r = rows[name]
        if not r["版本"]:
            sys.exit(f"{name} 還沒上傳過")
        f = Path(hf_hub_download(hf("hf_repo"), f"{name}.zip", repo_type="dataset", revision=r["版本"], token=token(), local_dir=OUT))
        if sha(f) != r["SHA256"]:
            sys.exit(f"{name}.zip 雜湊不符，刪掉 {f} 再試")
        with zipfile.ZipFile(f) as z:
            z.extractall(DATA)
        print(f"{name}：{r['檔案數']} 個檔案", flush=True)
        write_labels(name)


def card() -> str:
    """把說明裡的 {{ }} 換成由清單算出的表。"""
    book, place = table(BOOK / "index.csv"), {r["影片"]: r["場地"] for r in table(dataset.BOOK / "videos.csv")}
    about = {"human": "人工標註", "auto": "自動標註", "still": "合成的靜止畫面", "short": "短槳新圖", "exam": "考題的圖、標註，和一支影片片段"}
    grid = lambda head, rows: "\n".join("| " + " | ".join(x) + " |" for x in (head, ["---"] * len(head), *rows)) + "\n"
    count = {p: Counter(place[dataset.video(r["圖"])] for r in table(BOOK / f"{p}.csv")) for p in about if p != "exam"}
    where = sorted(set().union(*count.values()), key=lambda s: -sum(c[s] for c in count.values()))
    lines = [[s, *(f"{c[s]:,}" for c in count.values()), f"{sum(c[s] for c in count.values()):,}"] for s in where]
    lines.append(["合計", *(f"{c.total():,}" for c in count.values()), f"{sum(c.total() for c in count.values()):,}"])
    text = (ROOT / "records/card-dataset.md").read_text(encoding="utf-8")
    fill = {"repo": hf("hf_repo"), "weights": hf("hf_weights"), "version": "、".join(sorted({r["版本"] for r in book})),
            "total": f"{sum(int(r['檔案數']) for r in book):,}", "scenes": grid(["場地", *count, "合計"], lines),
            "packs": grid(["檔案", "內容", "檔案數", "大小"], [[f"`{r['圖包']}.zip`", about[r["圖包"]], f"{int(r['檔案數']):,}", f"{int(r['大小']) / 1e6:,.0f} MB"] for r in book])}
    for k, v in fill.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def main(args: list[str]) -> int:
    act, rest = (args[0], args[1:]) if args else ("", [])
    if act == "upload" and len(rest) == 1:
        upload(rest[0])
        return 0
    if act == "recipe":
        found, short = recipe.recipes(load_records()), recipe.short_paddles()
        if lost := set(rest) - {r.id for r in found}:
            sys.exit(f"沒有 recipe.toml：{'、'.join(sorted(lost))}")
        for r in found:
            if not rest or r.id in rest:
                for n, text in recipe.build(r, short).items():
                    (r.folder / n).write_text(text, encoding="utf-8", newline="\n")
                print((r.folder / "recipe.md").as_posix())
        return 0
    if act == "card" and rest in ([], ["--push"]):
        to = ROOT / "tmp/card-dataset.md"
        to.parent.mkdir(exist_ok=True)
        to.write_text(card(), encoding="utf-8", newline="\n")
        print(to.as_posix())
        if rest:
            from huggingface_hub import HfApi
            HfApi(token=token()).upload_file(path_or_fileobj=str(to), path_in_repo="README.md", repo_id=hf("hf_repo"), repo_type="dataset", commit_message="更新說明")
            print(f"已上傳 https://huggingface.co/datasets/{hf('hf_repo')}")
        return 0
    names = rest or list(dataset.PACKS)
    if act not in ("check", "labels", "pack", "pull") or set(names) - set(dataset.PACKS):
        sys.exit(__doc__)
    if act == "check":
        return check()
    if act == "labels":
        for n in names:
            write_labels(n)
    else:
        {"pack": pack, "pull": pull}[act](names)
    return 0


if __name__ == "__main__":
    utf8()
    sys.exit(main(sys.argv[1:]))
