"""從備份 tar 挑出 hb 的訓練圖（人工 h、自動 a、t,t,t s），每張只留一份。用法: python hb_pack.py 輸出.tar"""
import csv, os, re, sys, tarfile
need = {f"{'as'[r['syn'] == '1']}_{r['vid']}_{int(r['t']):06d}" for r in csv.DictReader(open("report/auto/pick.csv")) if r["ext"] == "0"}; n = 0; seen = set()
with tarfile.open("runpod_backup/vault_1224/gz2_32739.tar") as t, tarfile.open(sys.argv[1], "w") as o:
    for m in t:
        if not m.isfile() or "/train/" not in m.name: continue
        b, e = os.path.splitext(os.path.basename(m.name)); k = re.sub(r"_\d$", "", b)
        if (k[0] == "h" or k in need) and (k, e) not in seen: seen.add((k, e)); m.name = f"{'images' if e == '.jpg' else 'labels'}/train/{k}_0{e}"; o.addfile(m, t.extractfile(m)); n += 1
print("PACKDONE", n, flush=True)
