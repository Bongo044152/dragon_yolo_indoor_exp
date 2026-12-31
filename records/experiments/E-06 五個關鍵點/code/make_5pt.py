"""2 點標籤轉 5 點：點序 p1, p2, 1/4, 1/2, 3/4（前兩點不動，評估腳本不用改）。"""
import os; WORK = os.environ["WORK"]  # 當時主機上的資料夾
import glob

D = f"{WORK}/dataset_5pt"
n = 0
for f in glob.glob(f"{D}/labels/*/*.txt"):
    out = []
    for line in open(f).read().strip().splitlines():
        t = line.split()
        assert len(t) == 11, (f, len(t))
        x0, y0, x1, y1 = float(t[5]), float(t[6]), float(t[8]), float(t[9])
        for s in (0.25, 0.5, 0.75):
            t += [f"{x0 + s * (x1 - x0):.6f}", f"{y0 + s * (y1 - y0):.6f}", "2"]
        out.append(" ".join(t))
    open(f, "w").write("\n".join(out) + "\n")
    n += 1

open(f"{D}/data_sigma.yaml", "w").write(
    f"path: {D}\nkpt_shape: [5, 3]\nflip_idx: [0, 1, 2, 3, 4]\nnames:\n  0: paddle\n"
    "train: images/train\nval: images/val\nkpt_oks_sigmas: [0.05, 0.05, 0.05, 0.05, 0.05]\n")
print("converted", n)
