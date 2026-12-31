"""微調的新圖（960 三通道灰階 JPEG 97）。r_＝短槳有動；k0_、k1_＝同 38 張不動兩份（雜訊不同）；s_＝hb 的短槳 160 張做成不動。用法: python build.py 輸出目錄"""
import glob, os, sys, cv2, numpy as np
cv2.setNumThreads(1); O = sys.argv[1]; J = [1, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]; n = {}
for d in "images", "labels": os.makedirs(f"{O}/{d}/train", exist_ok=True)
def save(k, im, lab): cv2.imwrite(f"{O}/images/train/{k}.jpg", im, J); open(f"{O}/labels/train/{k}.txt", "w").write(open(lab).read()); n[k[0]] = n.get(k[0], 0) + 1
def still(g, seed): r = np.random.default_rng(seed); return cv2.merge([np.clip(g + r.normal(0, 1.2, g.shape), 0, 255).round().astype(np.uint8) for _ in range(3)])
for i, f in enumerate(sorted(glob.glob("data/still_short_38/images/train/[A-C]*.webp"))):
    s = os.path.basename(f)[:-5]; im = cv2.resize(cv2.imread(f), (960, 540), interpolation=cv2.INTER_LINEAR); l = f"data/still_short_38/labels/train/{s}.txt"; save("r_" + s, im, l); [save(f"k{c}_{s}", still(im[..., 1], [i, c]), l) for c in (0, 1)]
for i, f in enumerate(sorted(glob.glob("data/ft_short/raw/**/a_*.jpg", recursive=True))): save("s_" + os.path.basename(f)[2:-4], still(cv2.imread(f)[..., 1], [i, 9]), f.replace("/images/", "/labels/")[:-4] + ".txt")
print(n)
