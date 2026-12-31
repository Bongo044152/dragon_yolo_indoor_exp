"""讀寫 records/、檢查引用。

引用有沒有過期，是拿現在的內容和上一個 commit 比：重點（狀態、原因、已測、沒測、重點段落）改過的紀錄，
所有引用它的文件都要重新確認，把編號寫進 confirmed.txt 才能 commit。commit 成功後 hook 會清空它。
只比重點，改錯字或補細節不會擋；一次只往外看一層。
狀態和數字都沒變時，可以改寫「D-14 只改用詞」，引用它的文件就不必逐份確認。"""
import csv
import io
import re
import tarfile
from pathlib import Path

from project import DATA, ROOT, git

# 種類：資料夾、重點段落、必填欄位、可用狀態
KINDS = {
    "D": ("decisions", "結論", ("title", "topic", "status", "reason", "tested", "untested"), ("採用", "不採用", "證據不足", "待決定", "擱置")),
    "E": ("experiments", "結論", ("title", "date", "status", "decision", "seeds"), ("有效", "無效", "不明", "進行中", "沒做完")),
    "DS": ("datasets", "內容", ("title", "status", "count", "change"), ("使用中", "舊版", "考題")),
    "M": ("models", "結論", ("title", "status", "dataset", "change"), ("現用", "候選", "舊版", "參考")),
}
REF = re.compile(r"(?<![A-Za-z0-9_-])((?:D|E)-\d+|(?:DS|M)-[a-z0-9_]+(?:\.[0-9]+)*)(?![A-Za-z0-9_])")
PATH = re.compile(r"(?<![\w/])(?:archive|results|exam|weights|train|src|tools|utils)/[^\s,，、。；`（）()]+")
# 紀錄是「種類/編號 標題.md」；也可以是資料夾「種類/編號 標題/README.md」，實驗旁邊放 code/、data/、log/，資料集旁邊放 list.csv、code/
NOTE = re.compile(r"records/(?:[^/]+/[^/]+\.md|[^/]+/[^/]+/README\.md)")
EXTRA = re.compile(r"records/experiments/([^/]+)/data/.+")
TOML = re.compile(r"records/(?:experiments|datasets)/([^/]+)/(?:experiment|recipe)\.toml")
CODE = re.compile(r"(?:records/[^/]+/[^/]+/code|src|tools|utils)/[^/]+\.(?:py|sh)")
JUDGE = re.compile(r"有效|無效|採用|不[^，。；]|沒有?|更?[好壞差多少高低]|增加|減少|退步|改善")  # 判斷用的詞，換了意思就不同
HARD = re.compile(r"(?<![\w.}:/])/(?:home|workspace|persistent|vault|root|mnt|Users)(?![\w-])|\b[A-Za-z]:[\\/]+(?:Users|home)\b|\\t/(?:home|workspace|vault)")  # 只有某台電腦才有的位置
BOOK = "records/models/names.csv"
CONFIRM = ROOT / "confirmed.txt"
WORDING = "只改用詞"
# 比數字前先拿掉編號與模型名稱；中文數字只看後面有量詞的，「一個」太常見不算
NAMED = re.compile(r"(?:DS|D|E|M)-[A-Za-z0-9_.]+|v\d[\d.]*")
NUMBER = re.compile(r"[+−-]?\d[\d,.]*|[二兩三四五六七八九十百千]+(?=[組張支幀個次間份種輪部趟])")
VAGUE = re.compile(r"另一台|別台|這台|那台|舊機器|舊電腦|新電腦")  # 沒有上下文就看不懂是哪一台
TMP = re.compile(r"(?<![\w./])tmp/")


class Record:
    def __init__(self, path: Path, text: str) -> None:
        self.path, self.text = path, text
        self.folder = path.parent if path.name == "README.md" else None  # 一個實驗一個資料夾時才有
        self.id = (self.folder.name if self.folder else path.stem).split(" ")[0]
        self.kind = self.id.split("-")[0]
        m = re.match(r"---\n(.*?)\n---\n(.*)", self.text, re.S)
        if not m:
            raise ValueError(f"{path.parent.name}/{path.name}：開頭缺少 --- 欄位區")
        self.meta = dict((k.strip(), v.strip()) for k, v in (line.split(":", 1) for line in m[1].splitlines() if ":" in line))
        self.body = m[2].strip()

    def __getattr__(self, key: str) -> str:  # r.title、r.status…；沒填就是空字串
        return self.__dict__.get("meta", {}).get(key, "")

    def section(self, name: str) -> str:
        m = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", self.body, re.S | re.M)
        return m[1].strip() if m else ""

    @property
    def key(self) -> str:
        return self.section(KINDS[self.kind][1])

    @property
    def core(self) -> str:
        """重點。這裡改了，引用它的文件就要重新確認。"""
        return "".join(f"{self.status}|{self.reason}|{self.tested}|{self.untested}|{self.key}".split())

    @property
    def facts(self) -> tuple[str, list[str], list[str], list[str]]:
        """狀態、依序出現的編號、數字和判斷詞。這裡變了，就不能說只改用詞。"""
        plain = NAMED.sub(" ", self.core)
        return self.status, NAMED.findall(self.core), [x.rstrip(",.").replace("兩", "二") for x in NUMBER.findall(plain)], JUDGE.findall(plain)

    def refs(self) -> set[str]:
        # decision 是實驗指回決策的欄位，不算「依據」
        return ids(re.sub(r"(?m)^decision:.*$", "", self.text, count=1)) - {self.id}


def gap(r: Record) -> tuple[str, str]:
    """「缺什麼」段落的 (原因, 怎麼補)，沒寫就是空字串。"""
    return tuple(m[1].strip() if (m := re.search(rf"^- {k}：(.+)$", r.section("缺什麼"), re.M)) else "" for k in ("原因", "怎麼補"))


def must_explain(r: Record, recs: dict[str, Record], has_data: set[str], has_toml: set[str]) -> str:
    """別人拿到 repo 會跑不起來或無法重現的理由；沒有就是空字串。"""
    name = r.folder.name if r.folder else ""
    if r.kind == "E" and r.status != "進行中" and not r.special:  # 特殊實驗另外檢查，見 check()
        return "沒有 experiment.toml，不能重跑" if name not in has_toml else "data/ 沒有檔案，數字無法核對" if name not in has_data else ""
    if r.kind == "DS" and r.status != "考題" and name not in has_toml:
        return "沒有 recipe.toml，不能重建"
    if r.kind == "M":
        lack = [i for i in REF.findall(r.dataset) if i in recs and recs[i].missing]
        return "沒有 weights" if not r.weights else f"資料集 {lack[0]} 不完整，不能重練" if lack else ""
    return ""


def ids(text: str) -> set[str]:
    return set(REF.findall(text))


def wanted(name: str) -> bool:
    return name in ("CLAUDE.md", "records/overview.md", BOOK) or any(x.fullmatch(name) for x in (NOTE, EXTRA, TOML, CODE))


def snapshot(tree: str | None = None) -> dict[str, str]:
    """{路徑: 內容}。tree 是 git 的版本；沒給就讀磁碟上的檔案。實驗的 data/ 只列檔名，內容留空。"""
    if tree is None:
        names = [p.relative_to(ROOT).as_posix() for d in ("records", "src", "tools", "utils") for p in sorted((ROOT / d).rglob("*")) if p.is_file()] + ["CLAUDE.md"]
        return {n: "" if EXTRA.fullmatch(n) else (ROOT / n).read_text(encoding="utf-8") for n in names if wanted(n) and (ROOT / n).exists()}
    raw = git("archive", "--format=tar", tree)
    if raw is None:
        raise ValueError(f"讀不到 git 版本 {tree}")
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {m.name: "" if EXTRA.fullmatch(m.name) else t.extractfile(m).read().decode("utf-8").replace("\r\n", "\n")
                for m in t if m.isfile() and wanted(m.name)}


def load_records(files: dict[str, str] | None = None) -> dict[str, Record]:
    """{編號: 紀錄}"""
    out: dict[str, Record] = {}
    for name, text in (snapshot() if files is None else files).items():
        if not NOTE.fullmatch(name):
            continue
        r = Record(ROOT / name, text)
        if r.id in out:
            raise ValueError(f"編號重複：{r.id}")
        if r.kind not in KINDS or KINDS[r.kind][0] != name.split("/")[1]:
            raise ValueError(f"{name} 放錯資料夾")
        out[r.id] = r
    return out


def affected(files: dict[str, str] | None = None) -> dict[str, list[str]]:
    """和上一個 commit 比，回傳 {改過的編號: [引用它、要確認的文件]}。這次才新加的引用不算。"""
    if git("rev-parse", "--verify", "-q", "HEAD") is None:
        return {}
    files, head = snapshot() if files is None else files, snapshot("HEAD")
    new, old = load_records(files), load_records(head)
    links = lambda recs, fs: {**{i: r.refs() for i, r in recs.items()}, "CLAUDE.md": ids(fs.get("CLAUDE.md", ""))}
    now, before = links(new, files), links(old, head)
    out = {}
    for i in sorted(i for i in new if i in old and new[i].core != old[i].core):
        who = [d for d in now if i in now[d] and i in before.get(d, ())]
        if who:
            out[i] = who
    return out


def confirmed() -> tuple[set[str], set[str]]:
    """confirmed.txt：(讀過並確認的文件, 宣告「只改用詞」的紀錄)。一行一個。"""
    rows = [x.split() for x in CONFIRM.read_text(encoding="utf-8-sig").splitlines() if x.strip()] if CONFIRM.exists() else []
    return {r[0] for r in rows if len(r) == 1}, {r[0] for r in rows if r[1:] == [WORDING]}


def reworded(files: dict[str, str] | None = None) -> set[str]:
    """重點改過，但狀態和數字都沒變的紀錄。只有這些可以宣告只改用詞。"""
    new, old = load_records(files or snapshot()), load_records(snapshot("HEAD"))
    return {i for i in new if i in old and new[i].core != old[i].core and new[i].facts == old[i].facts}


def pending(files: dict[str, str] | None = None) -> dict[str, list[str]]:
    """要確認但還沒寫進 confirmed.txt 的。"""
    done, wording = confirmed()
    wording &= reworded(files) if wording else set()
    return {i: left for i, ds in affected(files).items() if i not in wording and (left := [d for d in ds if d not in done])}


def trailers(files: dict[str, str] | None = None) -> list[str]:
    """這次確認了哪些文件、因為誰改過，和哪些紀錄只改用詞，寫在 commit 訊息最後。沒必要確認的不寫。"""
    (done, wording), hit, why = confirmed(), affected(files), {}
    wording &= reworded(files) & set(hit) if wording else set()
    for i, ds in hit.items():
        for d in ds:
            if d in done:
                why.setdefault(d, []).append(i)
    return [f"Confirmed: {d} ({', '.join(why[d])})" for d in sorted(why)] + [f"Wording-only: {i}" for i in sorted(wording)]


def check(recs: dict[str, Record], files: dict[str, str]) -> tuple[list[str], list[str]]:
    """回傳 (錯誤, 提醒)。"""
    errors: list[str] = []
    notes: list[str] = []
    names = {x["名稱"] for x in csv.DictReader(io.StringIO(files.get(BOOK, ""))) if x["SHA256"]}
    has_data = {m[1] for m in map(EXTRA.fullmatch, files) if m}
    has_toml = {m[1] for m in map(TOML.fullmatch, files) if m}
    for name, text in files.items():
        if CODE.fullmatch(name) and (m := HARD.search(text)):
            errors.append(f"{name} 寫死了路徑「{m[0]}」，別人的電腦沒有。改成環境變數、參數或 config.toml")
    for r in recs.values():
        _, section, required, states = KINDS[r.kind]
        errors += [f"{r.id} 缺少欄位 {k}" for k in required if not r.meta.get(k)]
        if r.status and r.status not in states:
            errors.append(f"{r.id} 的狀態「{r.status}」不在 {'／'.join(states)}")
        if not r.key:
            errors.append(f"{r.id} 缺少「## {section}」")
        errors += [f"{r.id} 引用不存在的 {i}" for i in sorted(ids(r.text) - set(recs))]
        if m := VAGUE.search(r.text):
            errors.append(f"{r.id} 寫了「{m[0]}」，別人看不懂是哪一台。寫明是誰的，例如「Bongo 的電腦」")
        if TMP.search(r.text):
            errors.append(f"{r.id} 引用了 tmp/，那裡的東西隨時會被刪")
        for p in sorted(set(PATH.findall(r.text))):
            if p.startswith("weights/"):  # 只看有沒有登記，不要求每個人都下載
                if Path(p).stem not in names:
                    errors.append(f"{r.id} 的 {p} 沒有登記在 records/models/names.csv")
            elif p.startswith(("src/", "tools/", "utils/")):
                if not (ROOT / p.rstrip("/.")).exists():
                    errors.append(f"{r.id} 的路徑不存在：{p}")
            elif DATA.exists() and not (DATA / p.rstrip("/.")).exists():
                notes.append(f"{r.id} 的 {p} 不在你的資料區")
        if r.kind == "D":
            ev = [recs[i] for i in REF.findall(r.evidence) if i in recs]
            if r.status in ("採用", "不採用") and not ev and not r.basis:
                notes.append(f"{r.id} {r.title}：已下結論，但沒有實驗支持")
            if r.status in ("採用", "不採用") and ev and all(e.kind == "E" and e.seeds == "1" for e in ev):
                notes.append(f"{r.id} {r.title}：證據都只有一個 seed")
        if not r.missing and (why := must_explain(r, recs, has_data, has_toml)):
            errors.append(f"{r.id} {why}。補上，或在開頭寫 missing: 缺什麼，並加「## 缺什麼」")
        if r.missing and not all(gap(r)):
            errors.append(f"{r.id} 有 missing，但「## 缺什麼」沒有寫齊「- 原因：」與「- 怎麼補：」")
        if not r.missing and r.section("缺什麼"):
            errors.append(f"{r.id} 寫了「## 缺什麼」，但開頭沒有 missing:")
        if r.kind == "E":
            if r.special and not r.missing and not r.section("指令"):
                errors.append(f"{r.id} 是特殊實驗，要在「## 指令」寫怎麼重現")
            for i in REF.findall(r.decision):
                if i in recs and r.id not in REF.findall(recs[i].evidence):
                    notes.append(f"{r.id} 說自己支持 {i}，但 {i} 沒有把它列進證據")
    guide = files.get("CLAUDE.md", "")
    errors += [f"CLAUDE.md 引用不存在的 {i}" for i in sorted(ids(guide) - set(recs))]
    n = len(guide.splitlines())
    if n > 200:
        errors.append(f"CLAUDE.md 有 {n} 行，上限 200")
    if not DATA.exists():
        notes.append(f"找不到資料區 {DATA}，沒有檢查資料路徑")
    return errors, notes
