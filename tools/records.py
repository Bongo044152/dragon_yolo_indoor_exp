"""讀寫 records/、檢查引用。

引用有沒有過期，是拿現在的內容和上一個 commit 比：重點（狀態、原因、已測、沒測、重點段落）改過的紀錄，
所有引用它的文件都要重新確認，把編號寫進 confirmed.txt 才能 commit。commit 成功後 hook 會清空它。
只比重點，改錯字或補細節不會擋；一次只往外看一層。"""
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 的租用機
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
CONFIG = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
DATA = (ROOT / CONFIG["data"]).resolve()

# 種類：資料夾、重點段落、必填欄位、可用狀態
KINDS = {
    "D": ("decisions", "結論", ("title", "topic", "status", "reason", "tested", "untested"), ("採用", "不採用", "證據不足", "待決定", "擱置")),
    "E": ("experiments", "結論", ("title", "date", "status", "decision", "seeds"), ("有效", "無效", "不明", "進行中", "沒做完")),
    "DS": ("datasets", "內容", ("title", "status", "count", "change"), ("使用中", "舊版", "考題")),
    "M": ("models", "結論", ("title", "status", "dataset", "change"), ("現用", "候選", "舊版", "參考")),
}
REF = re.compile(r"(?<![A-Za-z0-9_-])((?:D|E)-\d+|(?:DS|M)-[a-z0-9_]+(?:\.[0-9]+)*)(?![A-Za-z0-9_])")
PATH = re.compile(r"(?:archive|results|exam|weights|train|src|tools)/[^\s,，、。；`（）()]+")
CONFIRM = ROOT / "confirmed.txt"
TMP = re.compile(r"(?<![\w./])tmp/")


class Record:
    def __init__(self, path, text):
        self.path, self.text = path, text
        self.id = path.stem.split(" ")[0]
        self.kind = self.id.split("-")[0]
        m = re.match(r"---\n(.*?)\n---\n(.*)", self.text, re.S)
        if not m:
            raise ValueError(f"{path.name}：開頭缺少 --- 欄位區")
        self.meta = dict((k.strip(), v.strip()) for k, v in (line.split(":", 1) for line in m[1].splitlines() if ":" in line))
        self.body = m[2].strip()

    def __getattr__(self, key):  # r.title、r.status…；沒填就是空字串
        return self.__dict__.get("meta", {}).get(key, "")

    def section(self, name):
        m = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", self.body, re.S | re.M)
        return m[1].strip() if m else ""

    @property
    def key(self):
        return self.section(KINDS[self.kind][1])

    @property
    def core(self):
        """重點。這裡改了，引用它的文件就要重新確認。"""
        return "".join(f"{self.status}|{self.reason}|{self.tested}|{self.untested}|{self.key}".split())

    def refs(self):
        # decision 是實驗指回決策的欄位，不算「依據」
        return ids(re.sub(r"(?m)^decision:.*$", "", self.text, count=1)) - {self.id}


def ids(text):
    return set(REF.findall(text))


def utf8():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")


def git(*args):
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return p.stdout if p.returncode == 0 else None


def snapshot(tree=None):
    """{路徑: 內容}。tree 是 git 的版本；沒給就讀磁碟上的檔案。"""
    if tree is None:
        files = [*sorted((ROOT / "records").glob("*/*.md")), ROOT / "CLAUDE.md", ROOT / "records/總覽.md"]
        return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in files if p.exists()}
    raw = git("archive", "--format=tar", tree)
    if raw is None:
        raise ValueError(f"讀不到 git 版本 {tree}")
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {m.name: t.extractfile(m).read().decode("utf-8").replace("\r\n", "\n") for m in t
                if m.isfile() and (m.name in ("CLAUDE.md", "records/總覽.md") or re.fullmatch(r"records/[^/]+/[^/]+\.md", m.name))}


def load(files=None):
    out = {}
    for name, text in (snapshot() if files is None else files).items():
        if name.count("/") != 2:
            continue
        r = Record(ROOT / name, text)
        if r.id in out:
            raise ValueError(f"編號重複：{r.id}")
        if r.kind not in KINDS or KINDS[r.kind][0] != r.path.parent.name:
            raise ValueError(f"{r.path.name} 放錯資料夾")
        out[r.id] = r
    return out


def pending(files=None):
    """和上一個 commit 比，回傳 {改過的編號: [還沒確認的文件]}。這次才新加的引用不算。"""
    if git("rev-parse", "--verify", "-q", "HEAD") is None:
        return {}
    files, head = snapshot() if files is None else files, snapshot("HEAD")
    new, old = load(files), load(head)
    links = lambda recs, fs: {**{i: r.refs() for i, r in recs.items()}, "CLAUDE.md": ids(fs.get("CLAUDE.md", ""))}
    now, before = links(new, files), links(old, head)
    done = set(CONFIRM.read_text(encoding="utf-8-sig").split()) if CONFIRM.exists() else set()
    out = {}
    for i in sorted(i for i in new if i in old and new[i].core != old[i].core):
        who = [d for d in now if i in now[d] and i in before.get(d, ()) and d not in done]
        if who:
            out[i] = who
    return out


def real_path(p):
    p = p.rstrip("/.")
    return ROOT / p if p.startswith(("src/", "tools/")) else DATA / p


def check(recs, files):
    """回傳 (錯誤, 提醒)。"""
    errors, notes = [], []
    for r in recs.values():
        _, section, required, states = KINDS[r.kind]
        errors += [f"{r.id} 缺少欄位 {k}" for k in required if not r.meta.get(k)]
        if r.status and r.status not in states:
            errors.append(f"{r.id} 的狀態「{r.status}」不在 {'／'.join(states)}")
        if not r.key:
            errors.append(f"{r.id} 缺少「## {section}」")
        errors += [f"{r.id} 引用不存在的 {i}" for i in sorted(ids(r.text) - set(recs))]
        if TMP.search(r.text):
            errors.append(f"{r.id} 引用了 tmp/，那裡的東西隨時會被刪")
        for p in sorted(set(PATH.findall(r.text))):
            if (p.startswith(("src/", "tools/")) or DATA.exists()) and not real_path(p).exists():
                errors.append(f"{r.id} 的路徑不存在：{p}")
        if r.kind == "D":
            ev = [recs[i] for i in REF.findall(r.evidence) if i in recs]
            if r.status in ("採用", "不採用") and not ev and "使用者" not in r.basis:
                notes.append(f"{r.id} {r.title}：已下結論，但沒有實驗支持")
            if r.status in ("採用", "不採用") and ev and all(e.kind == "E" and e.seeds == "1" for e in ev):
                notes.append(f"{r.id} {r.title}：證據都只有一個 seed")
        if r.kind == "E":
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
