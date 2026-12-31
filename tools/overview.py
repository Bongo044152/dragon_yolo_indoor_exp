"""產生 records/overview.md。用法：python tools/overview.py

內容只來自 records/，同樣的紀錄一定產生同樣的檔案，所以 commit 時能檢查它有沒有更新。"""
from collections.abc import Iterable, Sequence

import record as R
from project import ROOT, utf8

OUT = "records/overview.md"


def build(recs: dict[str, R.Record]) -> str:
    def link(i: str, title: bool = False) -> str:
        r = recs.get(i)
        if not r:
            return i
        url = r.path.relative_to(ROOT / "records").as_posix().replace("%", "%25").replace(" ", "%20").replace("(", "%28").replace(")", "%29")
        return f"[{i}{' ' + r.title if title else ''}]({url})"

    def table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
        clean = lambda c: " ".join(str(c).split()).replace("|", "\\|")
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(clean, r)) + " |" for r in rows), ""]

    def depth(r: R.Record) -> int:
        n = 0
        seen: set[str] = set()
        while (p := next(iter(R.REF.findall(r.parent)), None)) in recs and p not in seen:
            seen.add(p)
            r, n = recs[p], n + 1
        return n

    kind = lambda k: sorted((r for r in recs.values() if r.kind == k), key=lambda r: (len(r.id), r.id) if k == "D" else (depth(r), r.id))
    D, M, S = kind("D"), kind("M"), kind("DS")
    links = lambda text: "、".join(link(i) for i in dict.fromkeys(R.REF.findall(text)))
    out = ["# 總覽", "", "由 `python tools/overview.py` 產生，不要手改。要改內容就改各筆紀錄，再重跑一次。", "",
           "- 現用模型：" + ("、".join(link(r.id, True) for r in M if r.status == "現用") or "無"),
           "- 候選模型：" + ("、".join(link(r.id, True) for r in M if r.status == "候選") or "無"), "", "## 待決定", ""]
    out += [f"- {link(r.id, True)}：{' '.join(r.key.split())}" for r in D if r.status == "待決定"] or ["無"]
    out += ["", "## 決策", ""]
    for topic in dict.fromkeys(r.topic for r in D):
        out += [f"### {topic}", "", *table(("決策", "狀態", "原因", "依據", "其他"), [(link(r.id, True), r.status, r.reason, links(r.evidence) or r.basis, "" if r.untested == "不適用" else f"沒測：{r.untested}") for r in D if r.topic == topic])]
    out += ["## 模型演進", "", "2026-12-31 以前寫的「失敗」張數多半是舊定義，現在叫「大錯」，見 " + link("D-22") + "。現在的成績跑 `python tools/run.py val`。", "", *table(("模型", "狀態", "前一版", "改了什麼", "資料集", "依據"),
            [(link(r.id, True), r.status, links(r.parent) or "—", r.change, links(r.dataset), links(r.evidence)) for r in M])]
    used = lambda s: "、".join(link(m.id) for m in M if s.id in R.REF.findall(m.dataset))
    out += ["## 資料集演進", "", *table(("資料集", "狀態", "張數", "前一版", "改了什麼", "效果", "依據", "用它練的模型"),
            [(link(r.id, True), r.status, r.count, links(r.parent) or "—", r.change, r.effect or "—", links(r.evidence) or "—", used(r) or "—") for r in S])]
    E = kind("E")
    gaps = [r for r in (*E, *S, *M) if r.missing]
    out += ["## 缺東西的紀錄", "", "照現在的 repo 跑不起來或無法重現的都列在這裡，結論仍然有效。原因寫在各筆的「缺什麼」。", "",
            f"{len(E)} 個實驗裡，{sum(not r.missing for r in E)} 個不缺東西。", "",
            *table(("紀錄", "狀態", "缺什麼", "怎麼補"), [(link(r.id, True), r.status, r.missing, R.gap(r)[1]) for r in gaps])]
    out += ["## 結論還不確定的實驗", "", *table(("實驗", "狀態", "結論"),
            [(link(r.id, True), r.status, r.key) for r in E if r.status in ("不明", "進行中", "沒做完")])]
    return "\n".join(out)


if __name__ == "__main__":
    utf8()
    text = build(R.load_records())
    (ROOT / OUT).write_text(text, encoding="utf-8", newline="\n")
    print(f"已更新 {OUT}")
