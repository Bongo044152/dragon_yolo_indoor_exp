"""有容忍區的端點誤差。每個端點拆成沿槳 a（正=超出槳外，負=往槳內）與垂直 n，單位 % 參考槳長。
沿槳往內容忍 IN、往外容忍 OUT、垂直容忍 PERP；超出容忍的部分才算誤差，取兩端較大者。
參考槳長 = 該影片標註槳長的 p90（槳朝鏡頭變短時，不讓分母變小而放大誤差）。"""
import numpy as np
IN, OUT, PERP = 4.0, 3.0, 3.0
def parts(P1, P2, G1, G2, Lref):
    u = (G1 - G2) / np.linalg.norm(G1 - G2, axis=1, keepdims=True); n = np.c_[-u[:, 1], u[:, 0]]; k = 100 / Lref
    return ((P1 - G1) * u).sum(1) * k, ((P1 - G1) * n).sum(1) * k, -((P2 - G2) * u).sum(1) * k, ((P2 - G2) * n).sum(1) * k
def excess(a, n): return np.hypot(np.where(a < 0, np.maximum(0, -a - IN), np.maximum(0, a - OUT)), np.maximum(0, np.abs(n) - PERP))
def tol_err(P1, P2, G1, G2, Lref): a1, n1, a2, n2 = parts(P1, P2, G1, G2, Lref); return np.maximum(excess(a1, n1), excess(a2, n2))
def old_err(P1, P2, G1, G2): return np.maximum(np.linalg.norm(P1 - G1, axis=1), np.linalg.norm(P2 - G2, axis=1)) / np.linalg.norm(G1 - G2, axis=1) * 100
