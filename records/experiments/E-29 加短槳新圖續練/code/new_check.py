"""新短槳圖的標註有沒有把槳尖標短：標註對沒練過這批圖的模型（hb_s3、co_s2、co_s3）比，並把嫌疑最大的放大出圖。"""
import csv, collections, glob, os, cv2, numpy as np
P = collections.defaultdict(dict); D = "data/ft_short/newpack/"; W = np.array([1920, 1080] * 2); M = ("hb_s3", "co_s2", "co_s3")
for r in csv.DictReader(open("report/finetune/new_lbl.csv")):
    if r["x1"]: P[r["stem"]][r["model"]] = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * W
G = {}
for f in glob.glob(D + "labels/new/*.txt"): a = [float(x) for x in open(f).read().split()]; G[os.path.basename(f)[:-4]] = np.array([a[5], a[6], a[8], a[9]]) * W
print("檔名開頭", collections.Counter(s.split("_")[0] for s in G)); S = []; g = collections.defaultdict(list)
def off(p, q): u = q[2:] - q[:2]; return 100 * float((p[2:] - q[2:]) @ u / (u @ u))          # 正 = 模型的槳尖比標註更外面 = 標註偏短
for s, q in G.items():
    d = [off(P[s][m], q) for m in M if m in P[s]]; g[s.split("_")[0]].append((s, d, off(P[s]["cs_s2"], q) if "cs_s2" in P[s] else np.nan))
for k, A in sorted(g.items()):
    z = np.array([np.median(d) for _, d, _ in A if len(d) == 3]); al = [s for s, d, _ in A if len(d) == 3 and min(d) > 5]; sh = [s for s, d, _ in A if len(d) == 3 and max(d) < -5]
    print(k, len(A), "三模型都有抓到 %d｜槳尖差中位 %+.1f%%｜標註比三個模型都短 >5%%：%d｜都長 >5%%：%d｜cs_s2 對標註中位 %+.1f%%" % (len(z), np.median(z), len(al), len(sh), np.nanmedian([c for *_, c in A]))); print("   漏抓", {m: sum(m not in P[s] for s, *_ in A) for m in M + ("hb_s2",)}, "短的來自", collections.Counter(s.split("_")[1] for s in al).most_common(6))
    S += [(min(d), s) for s, d, _ in A if s in al]
T = []
for v, s in sorted(S, reverse=True)[:20]:
    im = cv2.imread(D + f"images/new/{s}.jpg")[..., 1]; h, w = im.shape; k = np.array([w, h] * 2) / W; q = G[s] * k; r = int(min(max(.8 * np.hypot(*(q[2:] - q[:2])), 45), h // 2 - 1)); c = (q[:2] + q[2:]) / 2; x0, y0 = int(np.clip(c[0] - r, 0, w - 2 * r)), int(np.clip(c[1] - r, 0, h - 2 * r)); a = cv2.cvtColor(cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], (330, 330), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    for p, col in [(q, (0, 255, 0))] + [(P[s][m] * k, c2) for m, c2 in (("hb_s3", (0, 0, 255)), ("co_s2", (0, 255, 255)))]: cv2.circle(a, tuple(int(x) for x in (p[2:] - [x0, y0]) * 165 / r), 7, col, 2, cv2.LINE_AA)
    cv2.putText(a, f"{s} {v:.0f}%", (5, 18), 0, .5, (255, 255, 0), 1, cv2.LINE_AA); T.append(a)
T += [np.zeros((330, 330, 3), np.uint8)] * (-len(T) % 5)
if T: cv2.imwrite("report/finetune/new_check.jpg", np.vstack([np.hstack(T[i:i + 5]) for i in range(0, len(T), 5)]), [1, 90])
