"""執行並登記任務，python tools/status.py 才看得到。

  python tools/run.py val                     成績的完整大表：所有模型、組、指標
  python tools/run.py val E-20                只看這個實驗關心的（experiment.toml 的 views）；--baseline 換對照
  python tools/run.py val 模型 模型 --baseline 模型   跨實驗比較
  python tools/run.py compare 模型            它失敗的是哪幾張圖，最糟的在前面
  python tools/run.py compare A B             B 比 A 變壞、變好的是哪幾張圖
  python tools/run.py video 模型 影片         一個模型的殘影影片與軌跡 csv；--start --count 只跑一段
  python tools/run.py video A B 影片          兩個模型並排；--layout lr 左右、tb 上下
                                             兩者都可加 --smooth sg11、--fill curve；--start --count 只跑一段
  python tools/run.py infer 權重名 影片 輸出  產生殘影影片與軌跡 csv；--start --count 只跑一段
  python tools/run.py train E-20 [組]         照 experiment.toml 訓練，已有權重的跳過；--dry 只看清單與設定，
                                              --preview 檢查標註、畫出模型會收到的圖
  python tools/run.py preview E-20           實驗預覽：各組和對照差在哪、增強加之前與之後
  python tools/run.py check_labels           檢查全部訓練圖的標註
  python tools/run.py [--exp E-xx] [--gpu] 名稱 -- 指令...  其他任務

val、compare 遇到沒跑過的模型會先用 GPU 跑一次（每個約半分鐘）。結果都存成檔案，終端只印路徑。
每個任務一個資料夾：資料區 runs/<時間-名稱>/{run.json,log.txt,lock}。任務活著時會鎖住 lock，
所以就算程式被強制關掉，也看得出已經中斷。"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any

from project import CONFIG, DATA, ROOT, utf8
from record import Record, load_records

SRC = ("val", "compare", "video", "predict", "infer", "train", "check_labels", "preview")
RUNS = DATA / "runs"
ENV = {**os.environ, "DB_DATA": DATA.as_posix(), "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}  # PYTHONPATH：src/ 與實驗的 code/ 才能 import utils


def try_lock(fh: IO[bytes]) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def held(path: Path) -> bool:
    if not path.exists():
        return False
    with open(path, "a+b") as fh:
        return not try_lock(fh)


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        k, code = ctypes.windll.kernel32, ctypes.c_ulong()
        h = k.OpenProcess(0x1000, False, pid)
        ok = bool(h) and bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
        if h:
            k.CloseHandle(h)
        return ok
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8")
    return r.stdout.strip() if r.returncode == 0 else ""


def tail(path: Path, n: int = 1) -> list[str]:
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        fh.seek(max(0, path.stat().st_size - 20000))
        text = fh.read().decode("utf-8", "replace")
    lines = [re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", x).strip() for x in re.split(r"[\r\n]+", text)]
    return [x for x in lines if x][-n:]


def start(cmd: list[str], name: str, exp: str = "", gpu: bool = False) -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")  # 租用機有兩張卡時，一張卡一個任務
    same = lambda x: x["gpu"] and x.get("card", "") == card
    lost = [x for x in listing() if x["state"] == "失聯" and same(x)] if gpu else []
    if lost:
        sys.exit(f"{lost[0]['id']} 失聯但程式可能還在用 GPU（PID {lost[0]['pid']}）。先確認再關掉它")
    gpu_lock = open(RUNS / f".gpu{card}.lock", "a+b")
    if gpu and not try_lock(gpu_lock):
        busy = [x["id"] for x in listing() if x["state"] == "執行中" and same(x)]
        sys.exit(f"GPU 正被 {'、'.join(busy) or '另一個任務'} 占用。先看 python tools/status.py")
    rid = f"{time.strftime('%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)[:40]}"
    d, n = RUNS / rid, 1
    while d.exists():  # 同一秒開了兩個同名任務
        n += 1
        d = RUNS / f"{rid}-{n}"
    rid = d.name
    d.mkdir()
    lock = open(d / "lock", "a+b")
    try_lock(lock)
    env = {**ENV, "PYTHONUNBUFFERED": "1"}
    mark = ROOT / ".commit"  # 租用機沒有 .git，版本由 tools/pod.py push 寫在這裡
    commit, _, state = mark.read_text().partition(" ") if mark.exists() else (git("rev-parse", "--short", "HEAD"), "", "dirty" if git("status", "--porcelain") else "")
    info = dict(id=rid, name=name, exp=exp, gpu=gpu, card=card, cmd=cmd, commit=commit, dirty=state == "dirty", start=time.time(), end=None, code=None)
    save = lambda: (d / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"開始 {rid}，輸出在 {(d / 'log.txt').as_posix()}", flush=True)
    try:
        with open(d / "log.txt", "wb") as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=ROOT)
            info["pid"] = p.pid
            save()
            try:
                info["code"] = p.wait()
            except KeyboardInterrupt:
                p.kill()
                info["code"] = -1
    except OSError as e:
        info["code"] = 127
        (d / "log.txt").write_text(f"無法啟動：{e}", encoding="utf-8")
    info["end"] = time.time()
    save()
    print("\n".join(tail(d / "log.txt", 15 if info["code"] else 8)))
    print(f"{'完成' if info['code'] == 0 else '失敗，代碼 ' + str(info['code'])}，{span(info['end'] - info['start'])}")
    return info["code"]


def listing() -> list[dict[str, Any]]:
    """所有任務的 run.json，加上現在的 state。"""
    out: list[dict[str, Any]] = []
    for f in sorted(RUNS.glob("*/run.json")):
        x = json.loads(f.read_text(encoding="utf-8"))
        x["state"] = "執行中" if held(f.parent / "lock") else ("失聯" if alive(x.get("pid")) else "中斷") if x["end"] is None else "完成" if x["code"] == 0 else "失敗"
        out.append(x)
    return out


def span(s: float) -> str:
    return f"{s:.0f} 秒" if s < 90 else f"{s / 60:.0f} 分" if s < 5400 else f"{s / 3600:.1f} 小時"


def job(recs: dict[str, Record], argv: list[str]) -> int:
    """[--exp E-xx] [--gpu] 名稱 -- 指令"""
    if "--" not in argv:
        sys.exit("用法：python tools/run.py [--exp E-xx] [--gpu] 名稱 -- 指令...")
    k = argv.index("--")
    ap = argparse.ArgumentParser(prog="run.py")
    ap.add_argument("name")
    ap.add_argument("--exp", default="")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args(argv[:k])
    cmd = argv[k + 1:]
    if not cmd:
        sys.exit("-- 後面要有指令")
    if a.exp and a.exp not in recs:
        sys.exit(f"沒有 {a.exp}，先照範本建立")
    if cmd[0] == "python":
        cmd[0] = CONFIG["python"]
    return start(cmd, a.name, a.exp, a.gpu)


def script(recs: dict[str, Record], name: str, args: list[str]) -> int:
    """src/ 裡的程式。不用 GPU 的直接跑；其他登記成任務並占用 GPU。"""
    exp = ""
    if "--exp" in args:
        k = args.index("--exp")
        exp = args[k + 1] if k + 1 < len(args) else ""
        args = args[:k] + args[k + 2:]
        if exp not in recs:
            sys.exit(f"沒有 {exp or '實驗編號'}，先照範本建立")
    src = str(ROOT / "src" / f"{name}.py")
    if name in ("val", "compare", "check_labels", "preview") or {"--dry", "--preview", "-h"} & set(args) or not args:
        return subprocess.run([CONFIG["python"], src, *(args or ([] if name in ("check_labels", "val") else ["-h"]))], env=ENV, cwd=ROOT).returncode
    if name == "train":
        exp = args[0]
        if exp not in recs:
            sys.exit(f"訓練要先有實驗紀錄。沒有 {exp}，先照範本建立")
    label = "-".join(os.path.splitext(os.path.basename(a))[0] if os.path.exists(a) else a for a in args[:3 if name == "video" else 2] if not a.startswith("-"))
    return start([CONFIG["python"], src, *args], f"{name}-{label}", exp, True)


if __name__ == "__main__":
    utf8()
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        recs = load_records()
    except ValueError as e:
        sys.exit(f"錯誤：{e}")
    sys.exit(script(recs, args[0], args[1:]) if args[0] in SRC else job(recs, args))
