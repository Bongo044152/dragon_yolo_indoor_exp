"""Dragon Cloud，帳密讀 .env。用法：python tools/cloud.py ls /bongo（其他指令見 python tools/cloud.py --help）

Git Bash 會改寫 / 開頭的路徑：前面加 MSYS_NO_PATHCONV=1，或改用 PowerShell。"""
import os
import subprocess
import sys

from project import ROOT

env = {**os.environ, "PYTHONUTF8": "1"}
f = ROOT / ".env"
if f.exists():
    env.update(x.strip().split("=", 1) for x in f.read_text(encoding="utf-8-sig").splitlines() if "=" in x and not x.lstrip().startswith("#"))
sys.exit(subprocess.run([sys.executable, str(ROOT / "tools" / "dragon"), *sys.argv[1:]], env=env).returncode)
