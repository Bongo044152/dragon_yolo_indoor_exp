"""現在在跑什麼、占用哪些資源。用法：python tools/status.py（只看得到這台機器）"""
import shutil
import subprocess
import time

from project import DATA, git, utf8
from run import RUNS, listing, span, tail


def gpu_state() -> list[str]:
    try:
        q = "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu"
        o = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["沒有 NVIDIA GPU 或讀不到"]
    return ["{}：使用率 {}%，顯存 {:.1f}/{:.1f} GB，{}°C".format(a, u, int(m) / 1024, int(t) / 1024, c) for a, u, m, t, c in (x.split(", ") for x in o.strip().splitlines())]


def status() -> None:
    if (git("config", "core.hooksPath") or b"").strip() != b".githooks" and git("rev-parse") is not None:
        print("⚠ hook 沒啟用，commit 與 push 都不會檢查。跑 git config core.hooksPath .githooks")
    xs = listing()
    now = time.time()
    live = [x for x in xs if x["state"] == "執行中"]
    print(f"執行中 {len(live)}")
    for x in live:
        print(f"  {x['id']}  {x['exp'] or '—'}  已跑 {span(now - x['start'])}  PID {x.get('pid')}{'  占用 GPU ' + x.get('card', '') if x['gpu'] else ''}")
        print("".join(f"      {t[:150]}\n" for t in tail(RUNS / x["id"] / "log.txt")), end="")
    for x in xs:
        if x["state"] == "失聯":
            print(f"⚠ 失聯  {x['id']}  登記程式已關掉，但 PID {x['pid']} 可能還在跑{'、占用 GPU' if x['gpu'] else ''}")
    print("資源")
    print("".join(f"  {g}\n" for g in gpu_state()), end="")
    print(f"  資料區磁碟剩 {shutil.disk_usage(DATA).free / 1e9:.0f} GB" if DATA.exists() else f"  還沒有資料區 {DATA}，先跑 python tools/data.py pull")
    past = [x for x in xs if x["state"] not in ("執行中", "失聯")][-5:]
    if past:
        print("最近結束")
    for x in reversed(past):
        took = f"，跑了 {span(x['end'] - x['start'])}" if x["end"] else ""
        print(f"  {x['state']}  {x['id']}  {x['exp'] or '—'}{took}")


if __name__ == "__main__":
    utf8()
    status()
