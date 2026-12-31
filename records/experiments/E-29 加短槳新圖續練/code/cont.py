"""接著 hb 續練（租用機）。沿用 hb 的優化器、拼圖、增強；lr 走 hb 最後 9 輪的區間（0.002 → 0.0001），最後 4 輪關拼圖。
用法: python cont.py 名稱 seed 起始權重 [試跑次數]；FT_NEW=0 時不放新短槳圖（對照）；FT_KEEP=mr 只留檔名這些開頭的新圖（m 自動在動、s 自動 t,t,t、r 人工在動、k 人工 t,t,t）；FT_EP=輪數（預設 9）；FT_BW=1 開黑白物體增強（aug_bw.py）
起始權重給 yolo11s-pose.pt = 從頭練，優化器、lr、暖身、關拼圖都和 hb 當初一樣（analysis/auto/train_auto.py），輪數照更新 45,000 次算"""
import os; WORK, VAULT = os.environ["WORK"], os.environ["VAULT"]  # 當時主機上的資料夾
import collections, glob, math, os, shutil, sys, time, torch, albumentations as A
from ultralytics import YOLO
W = f"{WORK}/v14/c"
if __name__ == "__main__":
    name, seed, w = sys.argv[1], int(sys.argv[2]), sys.argv[3]; lim = int(sys.argv[4]) if sys.argv[4:] else 0; new = os.environ.get("FT_NEW", "1") == "1"; tag = "list_" + name; keepc = os.environ.get("FT_KEEP") or "mskr"; ep = int(os.environ.get("FT_EP") or 9)
    b = lambda f: os.path.basename(f); L = [f for f in sorted(glob.glob(W + "/images/train/*.jpg")) for _ in range(3 if b(f)[0] == "h" else 1)]; N = [f for f in sorted(glob.glob(W + "/images/new/*.jpg")) for _ in range(3 if b(f)[0] == "r" else 1) if b(f)[0] in keepc] if new else []
    assert all(os.path.exists(f.replace("/images/", "/labels/")[:-3] + "txt") for f in L + N); print("清單", len(L), collections.Counter(b(f)[0] for f in L), "新", len(N), collections.Counter(b(f)[0] for f in N), flush=True)
    open(f"{W}/{tag}.txt", "w").write("\n".join(L + N) + "\n"); open(f"{W}/{tag}.yaml", "w").write(f"path: {W}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\ntrain: {tag}.txt\nval: {tag}.txt\nkpt_oks_sigmas: [0.05, 0.05]\n")
    bk = f"{VAULT}/backups/auto/{name}"; os.makedirs(bk, exist_ok=True); T = []
    def tick(t):
        T.append(time.time())
        if lim and len(T) == lim: print(f"\nTRIAL 每次 {(T[-1] - T[20]) / (lim - 21):.3f} 秒，{torch.cuda.max_memory_reserved() / 2**30:.1f} GB，每輪 {len(t.train_loader)} 次，{type(t.optimizer).__name__}，lr {[round(g['lr'], 5) for g in t.optimizer.param_groups]}，loss {t.tloss}", flush=True); os._exit(0)
    def keep(t): shutil.copyfile(t.last, f"{bk}/ep{t.epoch + 1}.pt" if not zero or t.epoch + 1 > ep - 3 else f"{bk}/last.pt")
    if os.environ.get("FT_BW") == "1": import aug_bw; aug_bw.install(); print("黑白物體增強 開", flush=True)
    zero = os.path.basename(w) == "yolo11s-pose.pt"; nb = math.ceil(len(L + N) / 16)
    if zero: ep = round(45000 / nb); open(f"{name}.ep", "w").write(str(ep))
    H = dict(epochs=ep, close_mosaic=max(1, round(ep * .1)), warmup_epochs=max(.05, 375 / nb)) if zero else dict(epochs=ep, optimizer="MuSGD", lr0=.002, lrf=.05, warmup_epochs=.05, warmup_bias_lr=0., close_mosaic=4); print("設定", H, flush=True)
    m = YOLO(w); m.add_callback("on_train_batch_end", tick); lim or m.add_callback("on_model_save", keep)
    m.train(data=f"{W}/{tag}.yaml", imgsz=960, batch=16, seed=seed, workers=7, save_period=1, val=False, plots=False, **H, project=f"{WORK}/v14/runs", name=name, exist_ok=True, pose=1.2, flipud=0., hsv_h=0., hsv_s=0., bgr=.5, augmentations=[A.MotionBlur(blur_limit=(7, 21), p=.3)])
    print("CONTOK", name, flush=True)
