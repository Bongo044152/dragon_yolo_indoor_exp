"""用 ssh 操作遠端 GPU 主機：登記、初始化、上傳、執行、抓結果。

這是 Bongo 租 GPU 時的做法，不是必要流程；用 Colab 或自己的電腦就不需要它。租 GPU 要花錢，先問使用者。

  python tools/pod.py add 名稱 "ssh -p 埠 使用者@位址" [資料夾]    登記；list 看清單，rm 移除
  python tools/pod.py init 名稱                 檢查顯卡與 torch，裝套件，建資料夾
  python tools/pod.py push 名稱 [train] [exam] [權重名]   上傳程式，後面加要傳的資料
  python tools/pod.py do 名稱 [--card 0] run train ...    在遠端跑 tools/ 裡的工具，例如 status；run 會放背景
  python tools/pod.py get 名稱 [路徑...]        抓回 records/val/ 的預測，或指定的資料區路徑，例如 weights

位址存在 pods.json（不進 git）。遠端放在「資料夾」底下的 dragon_boat 與 dragon_boat_data，沒寫就用 config.toml 的 pod_dir。
只比檔案大小決定要不要重傳，分批送，斷線後重跑同一個指令會接著傳。"""
import io
import json
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from project import CONFIG, DATA, ROOT, git, utf8

sys.path.insert(0, str(ROOT))
from utils import models  # noqa: E402

FILE = ROOT / "pods.json"
BATCH = 200 * 2 ** 20
SSH_OPT = ["-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=15", "-o", "ConnectTimeout=20"]

INIT = r"""set -e
mkdir -p {code} {data}/runs {data}/results {data}/weights {data}/train
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "CPU $(nproc) 核，磁碟剩 $(df -h --output=avail {data} | tail -1 | tr -d ' ')"
PY=$(command -v python3); $PY -V
$PY -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "顯卡", torch.cuda.device_count())' \
  || {{ echo "這台沒有能用顯卡的 torch。租用時請選 PyTorch 映像檔"; exit 1; }}
if ! command -v ffmpeg >/dev/null || ! ldconfig -p | grep -q libGL.so.1; then
  if [ "$(id -u)" = 0 ]; then apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 libglib2.0-0 >/dev/null
  else echo "⚠ 缺 ffmpeg 或 libGL，但不是 root，沒有安裝"; fi
fi
export PIP_BREAK_SYSTEM_PACKAGES=1
$PY -m pip install -q ultralytics==8.4.223 albumentations==2.0.8
$PY -c 'import tomllib' 2>/dev/null || $PY -m pip install -q tomli
$PY -c 'import cv2, albumentations; from ultralytics import settings, __version__; settings.update({{"sync": False}}); print("ultralytics", __version__)'
ffmpeg -hide_banner -h full 2>/dev/null | grep -q fps_mode || echo "⚠ 沒有 ffmpeg 或太舊（要 5.1 以上）：可以訓練，不能考試或推論"
printf 'data = "../dragon_boat_data"\npython = "%s"\n' "$PY" > {code}/config.toml
echo 初始化完成"""


def load() -> dict[str, dict[str, Any]]:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


class Pod:
    def __init__(self, name: str) -> None:
        x = load().get(name)
        if not x:
            sys.exit(f"沒有登記 {name}。先 python tools/pod.py add {name} \"ssh -p 埠 使用者@位址\"")
        self.name, self.ssh, self.dir = name, x["ssh"], x["dir"]
        self.code, self.data = f"{self.dir}/dragon_boat", f"{self.dir}/dragon_boat_data"

    def sh(self, script: str) -> int:
        """在遠端跑一段 bash（由 stdin 送進去，不必煩惱引號），輸出直接顯示，回傳代碼。"""
        return subprocess.run([*self.ssh, "bash -s"], input=script.encode()).returncode

    def read(self, script: str) -> str:
        """同 sh，但回傳輸出的文字；失敗就結束程式。"""
        p = subprocess.run([*self.ssh, "bash -s"], input=script.encode(), stdout=subprocess.PIPE)
        if p.returncode:
            sys.exit(f"{self.name} 連線或指令失敗，代碼 {p.returncode}")
        return p.stdout.decode("utf-8", "replace")

    def sizes(self, folder: str) -> dict[str, int]:
        """{相對路徑: 大小}"""
        out = self.read(f"cd {shlex.quote(folder)} 2>/dev/null && find . -type f -printf '%s %P\\n' || true")
        return {n: int(s) for s, n in (x.split(" ", 1) for x in out.splitlines())}

    def send(self, items: list[tuple[str, Path | bytes]], folder: str) -> None:
        """items = [(遠端相對路徑, 本機路徑或 bytes)]"""
        for k in range(5):
            p = subprocess.Popen([*self.ssh, f"tar -xf - -C {shlex.quote(folder)}"], stdin=subprocess.PIPE)
            try:
                with tarfile.open(fileobj=p.stdin, mode="w|") as t:
                    for name, src in items:
                        i = tarfile.TarInfo(name)
                        i.size = len(src) if isinstance(src, bytes) else src.stat().st_size
                        i.mode = 0o644
                        i.mtime = time.time() - 60 if isinstance(src, bytes) else src.stat().st_mtime
                        with io.BytesIO(src) if isinstance(src, bytes) else open(src, "rb") as f:
                            t.addfile(i, f)
                p.stdin.close()
            except OSError:
                pass
            if p.wait() == 0:
                return
            print(f"  傳輸中斷，第 {k + 1} 次重試", flush=True)
            time.sleep(4)
        sys.exit("一直斷線。稍後重跑同一個指令，會從斷掉的地方接著傳")


def push(pod: Pod, what: list[str]) -> int:
    todo: list[Path] = []
    for w in what:
        p = {"train": DATA / "train/hb", "exam": DATA / "exam"}.get(w) or Path(models.weights(DATA.as_posix(), w))
        if not p.exists():
            sys.exit(f"沒有 {w}。可以傳 train、exam 或 weights 裡的權重名")
        todo += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    listed = git("ls-files", "-co", "--exclude-standard", "-z")
    if listed is None:
        sys.exit("這裡不是 git repo，不知道要傳哪些程式")
    names = listed.decode().split("\0")
    code: list[tuple[str, Path | bytes]] = [(n, ROOT / n) for n in names if n and n != "config.toml" and (ROOT / n).is_file()]
    if "有" not in pod.read(f"test -d {shlex.quote(pod.code)} && test -d {shlex.quote(pod.data)} && echo 有 || echo 無"):
        sys.exit(f"{pod.name} 還沒初始化（或重開後被清空）。先 python tools/pod.py init {pod.name}")
    head = (git("rev-parse", "--short", "HEAD") or b"").decode().strip()
    code.append((".commit", f"{head} {'dirty' if git('status', '--porcelain') else 'clean'}".encode()))
    pod.send(code, pod.code)
    print(f"程式與紀錄 {len(code) - 1} 個檔案")
    if not todo:
        return 0
    there = pod.sizes(pod.data)
    items = [(n, f) for f in sorted(todo) if there.get(n := f.relative_to(DATA).as_posix()) != f.stat().st_size]
    total = sum(f.stat().st_size for _, f in items)
    print(f"資料 {len(todo)} 個檔案，已有 {len(todo) - len(items)}，要傳 {len(items)}（{total / 1e6:.0f} MB）", flush=True)
    done, batch, size = 0, [], 0
    for k, (n, f) in enumerate(items):
        batch.append((n, f))
        size += f.stat().st_size
        if size >= BATCH or k == len(items) - 1:
            pod.send(batch, pod.data)
            done, batch, size = done + size, [], 0
            print(f"  {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    there = pod.sizes(pod.data)
    bad = sum(there.get(f.relative_to(DATA).as_posix()) != f.stat().st_size for f in todo)
    print("大小全部核對無誤" if not bad else f"⚠ {bad} 個檔案大小不符，重跑一次")
    return 1 if bad else 0


def get(pod: Pod, paths: list[str]) -> int:
    """抓回本機同一個位置，本機已有就不動。不給路徑就抓 val 的預測，給了就是資料區裡的路徑。"""
    far, near = (pod.data, DATA) if paths else (f"{pod.code}/records/val", ROOT / "records/val")
    there = pod.sizes(far)
    if paths:
        want = [n for n in there if any(n == p or n.startswith(p.rstrip("/") + "/") for p in paths)]
    else:
        want = list(there)
    new = [n for n in want if not (near / n).exists()]
    differ = [n for n in want if (near / n).exists() and (near / n).stat().st_size != there[n]]
    if new:
        lst = f"runs/.get-{time.time_ns()}"
        pod.send([(lst, "\n".join(new).encode())], pod.data)
        cmd = f"cd {shlex.quote(far)} && tar -cf - -T {shlex.quote(pod.data)}/{lst}; rm -f {shlex.quote(pod.data)}/{lst}"
        p = subprocess.Popen([*pod.ssh, cmd], stdout=subprocess.PIPE)
        ok = set(new)
        try:
            with tarfile.open(fileobj=p.stdout, mode="r|") as t:
                for m in t:
                    if m.isfile() and m.name in ok:
                        to = near / m.name
                        to.parent.mkdir(parents=True, exist_ok=True)
                        part = to.with_name(to.name + ".part")
                        with open(part, "wb") as out:
                            src = t.extractfile(m)
                            while b := src.read(2 ** 20):
                                out.write(b)
                        part.replace(to)
        except (tarfile.TarError, OSError) as e:
            print(f"傳輸中斷（{e}），重跑同一個指令會接著抓")
        p.stdout.close()
        p.wait()
    got = sum((near / n).exists() for n in new)
    print(f"抓回 {got}/{len(new)} 個新檔案，本機已有 {len(want) - len(new)}")
    if differ:
        print(f"⚠ {len(differ)} 個檔案兩邊大小不同，保留本機的：" + "、".join(differ[:5]))
    return 0 if got == len(new) else 1


def do(pod: Pod, args: list[str]) -> int:
    card = ""
    if args[:1] == ["--card"]:
        if len(args) < 3 or not args[1].isdigit():
            sys.exit("用法：python tools/pod.py do 名稱 --card 0 run train ...")
        card, args = args[1], args[2:]
    if not args:
        sys.exit("要在遠端跑哪個工具？例如 python tools/pod.py do 名稱 status")
    env = f"export CUDA_VISIBLE_DEVICES={card}\n" if card else ""
    cmd = f"cd {shlex.quote(pod.code)} || exit 1\n{env}"
    call = f"python3 tools/{shlex.quote(args[0])}.py " + " ".join(map(shlex.quote, args[1:]))
    if args[0] == "run" and args[1:2] not in (["val"], ["compare"]) and "--dry" not in args:
        log = f"{shlex.quote(pod.data)}/runs/.launch-{time.time_ns()}"
        return pod.sh(f"{cmd}setsid nohup {call} > {log} 2>&1 < /dev/null &\nsleep 4; cat {log}")
    return pod.sh(cmd + call)


def main(args: list[str]) -> int | None:
    pods = load()
    if not args or args[0] == "list":
        for n, x in pods.items():
            print(f"{n}  {' '.join(a for a in x['ssh'] if a not in SSH_OPT)}  {x['dir']}")
        return print("" if pods else "沒有登記租用機")
    if len(args) < 2:
        sys.exit(__doc__)
    act, name, rest = args[0], args[1], args[2:]
    if act == "add":
        if not rest:
            sys.exit('用法：python tools/pod.py add 名稱 "ssh -p 埠 使用者@位址"')
        ssh = shlex.split(rest[0], posix=True)
        if ssh[0] == "ssh":
            ssh[1:1] = SSH_OPT
        pods[name] = dict(ssh=ssh, dir=rest[1] if len(rest) > 1 else CONFIG["pod_dir"])
    elif act == "rm":
        pods.pop(name, None)
        print("只從清單移除，機器還開著的話仍在計費")
    if act in ("add", "rm"):
        FILE.write_text(json.dumps(pods, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    pod = Pod(name)
    if act == "init":
        return pod.sh(INIT.format(code=shlex.quote(pod.code), data=shlex.quote(pod.data)))
    if act == "push":
        return push(pod, rest)
    if act == "do":
        return do(pod, rest)
    if act == "get":
        return get(pod, rest)
    sys.exit(__doc__)


if __name__ == "__main__":
    utf8()
    sys.exit(main(sys.argv[1:]))
