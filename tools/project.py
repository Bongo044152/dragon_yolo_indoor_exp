"""專案的路徑、設定與環境，tools/ 共用。共用設定在 config.toml，自己電腦不同的寫在 config.local.toml（不進 git）。"""
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 的租用機
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent  # 專案資料夾
CONFIG = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))  # config.toml 的內容
if (LOCAL := ROOT / "config.local.toml").exists():
    CONFIG |= tomllib.loads(LOCAL.read_text(encoding="utf-8"))
DATA = (ROOT / CONFIG["data"]).resolve()  # 資料區


def utf8() -> None:
    """讓終端機正確顯示中文。"""
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")


def git(*args: str) -> bytes | None:
    """在專案裡執行 git，失敗回傳 None。"""
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return p.stdout if p.returncode == 0 else None
