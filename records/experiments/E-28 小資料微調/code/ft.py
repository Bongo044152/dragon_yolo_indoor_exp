"""微調。用法: python ft.py 名稱 起始權重 凍結層數 lr 輪數 batch [試跑次數]"""
import os, sys, time, torch, albumentations as A
from ultralytics import YOLO
if __name__ == "__main__":
    name, w, fr, lr, E, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); lim = int(sys.argv[7]) if sys.argv[7:] else 0; H = os.environ["YOLO_EXP"] + "/ft"; T0 = os.environ.get("FT_LIST", "train")   # train＝第一輪（不含 f_ 快速回槳）；train2＝加 f_；train3＝只有舊圖和 f_（對照）；train4＝train2 加 b_ 白環
    if not os.path.exists(f"{H}/{T0}.txt"):
        L = [f"{H}/../data/m15/images/train/{f}" for f in sorted(os.listdir(H + "/../data/m15/images/train"))]; N = [f for f in sorted(os.listdir(H + "/images/train")) if f[0] in {"train": "rks", "train2": "rksf", "train3": "f", "train4": "rksfb", "train5": "rksfm"}[T0]]; L = [os.path.abspath(x) for x in L] + [os.path.abspath(f"{H}/images/train/{f}") for f in N for _ in range(3 if f[0] == "r" else 1)]
        open(f"{H}/{T0}.txt", "w").write("\n".join(L) + "\n"); print("清單", len(L)); open(f"{H}/{T0}.yaml", "w").write(f"path: {H}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\ntrain: {T0}.txt\nval: {T0}.txt\nkpt_oks_sigmas: [0.05, 0.05]\n")
    m = YOLO(w); T = []
    def tick(t):
        T.append(time.time())
        if lim and len(T) == lim:
            torch.cuda.synchronize(); print(f"\nTRIAL batch {b}: 每次 {(T[-1] - T[20]) / (lim - 21):.3f} 秒，顯示記憶體 {torch.cuda.max_memory_reserved() / 2**30:.1f} GB，每輪 {len(t.train_loader)} 次，優化器 {type(t.optimizer).__name__}，lr {[g['lr'] for g in t.optimizer.param_groups]}，loss {t.tloss}", flush=True); os._exit(0)
    m.add_callback("on_train_batch_end", tick)
    m.train(data=f"{H}/{T0}.yaml", imgsz=960, epochs=E, batch=b, seed=2, workers=4, save_period=1, val=False, plots=False, freeze=fr or None, optimizer="SGD", lr0=lr, lrf=.1, warmup_epochs=.5, warmup_bias_lr=0., mosaic=0., project=H + "/runs", name=name, exist_ok=True, pose=1.2, flipud=0., hsv_h=0., hsv_s=0., bgr=.5, augmentations=[A.MotionBlur(blur_limit=(7, 21), p=.3)])
    print("FTOK", name, flush=True)
