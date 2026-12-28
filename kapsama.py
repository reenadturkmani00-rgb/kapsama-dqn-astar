"""
MKT5082 - Kapsama (Coverage) Yol Planlama
==========================================
Iki tekerlekli, holonomik olmayan (diferansiyel surus) mobil robot icin
2B izgara ortaminda kapsama yol planlama yontemleri ve robot benzetimi.

Robot:  R = 0.1 m (teker yaricapi), L = 0.5 m (tekerlekler arasi mesafe),
        govde yaricapi 0.25 m, 2B LiDAR (72 isin, 360 derece, 3.5 m menzil)
Ortam:  18 x 18 m, 0.6 m'lik kapsama hucreleri (30 x 30), birbirinden ayrik statik engeller

Yontemler
---------
BA*         : Boustrophedon hareketi + A* ile cikmaz sokaktan kacis  [Viet vd. 2013]
STC         : Spiral Spanning Tree Coverage                          [Gabriely & Rimon 2001]
Acgozlu-A*  : En yakin kapsanmamis hucre (ileri-oncelikli) + A*      (taban cizgi)
DQN-A*      : (Onerilen) Derin Q-Agi (Double + Dueling DQN, NumPy ile sifirdan) ile
              ogrenilmis yerel kapsama politikasi + A* global kacis planlayicisi.
              Durum: LiDAR taramasi + yerel kapsama haritasi + aday hareket oznitelikleri.
              Bkz. dqn.py. [Yuan vd. 2026] DQN-A* ve [Shen vd. 2026] C*'dan esinlenmistir.
(Ablasyon)  : CEM ile dogrusal ogretmen politika (plan_rla) ve tablo Q-ogrenme (bolum_kos)

Yalnizca numpy / scipy / matplotlib kullanir (Linux / Windows'ta calisir).
"""
from __future__ import annotations

import heapq
import json
import math
import os
import time
from collections import deque

import numpy as np
from scipy.ndimage import binary_erosion

# ----------------------------------------------------------------- parametreler
P = dict(
    R=0.1, L=0.5,               # robot
    W=18.0, cell=0.6,           # ortam boyutu [m], kapsama hucresi [m]
    rBody=0.25,                 # robot govde yaricapi [m] (hucrede her yanda 5 cm pay)
    vmax=0.5, wmax=1.5, wheelMax=8.0,
    Ld=0.30, kGoal=1.0, dt=0.05, goalTol=0.03,
    rotThr=0.5,                 # |alpha| > 0.5 rad: yerinde don (0.05 rad'a kadar)
    toolR=0.35,                 # kapsama (firca) yaricapi: 0.7 m genislik, ~%17 bindirme
    fine=0.1,                   # kapsama olcum izgarasi [m]
    # 2B LiDAR (ornek: 360 derece tarayan dusuk maliyetli lazer tarayici)
    lidN=72, lidMax=3.5, lidSig=0.01, lidHz=5.0,
    lidStop=0.27,               # on sektorde (+-45 derece) bu mesafeden yakin engel -> acil durus
)
ZORLUK = {"Kolay": 0.10, "Orta": 0.18, "Zor": 0.25}   # hedef engel yogunlugu
YOG = list(ZORLUK.values())

# yonler: 0=Kuzey(+y) 1=Dogu(+x) 2=Guney 3=Bati   (dr, dc)
D4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]
HEAD_ANG = [math.pi / 2, 0.0, -math.pi / 2, math.pi]
D8 = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def n_cells():
    return int(round(P["W"] / P["cell"]))


# ----------------------------------------------------------------- harita
# Engel bicimleri (hucre cinsinden). Hepsi tek parcali ve deliksizdir.
BICIM = [
    ["#"], ["##"], ["###"], ["####"], ["##", "##"], ["###", "###"], ["####", "####"],
    ["#.", "##"], ["#..", "###"], ["#..", "#..", "###"], ["###", ".#."], [".#.", "###", ".#."],
    ["#.#", "###"], ["##.", ".##"], ["###", "###", "###"], ["#...", "####"],
]
BICIM = [np.array([[c == "#" for c in s] for s in b]) for b in BICIM]


def harita_uret(yogunluk: float, seed: int):
    """Birbirinden AYRIK engellerle izgara harita. True = engel.
    Rastgele secilen, dondurulen ve aynalanan engel bicimleri (kare, dikdortgen, duvar,
    L, T, U, Z, arti) yerlestirilir. Her engelin cevresinde (caprazlar dahil) en az bir
    hucre (0.6 m) bosluk birakilir: engeller birbirine ve alan duvarina degmez, birlesmez.
    Engeller deliksiz ve ayrik oldugundan serbest alan her zaman tek parcadir (tumu
    erisilebilir). Hedef yogunluga ulasilamazsa yeni bir alt-tohum denenir."""
    occ = None
    for alt in range(50):
        o = _harita(yogunluk, seed * 50 + alt)
        if occ is None or o.sum() > occ.sum():
            occ = o
        if occ.sum() >= (yogunluk - 0.005) * occ.size:
            break
    return occ


def _harita(yogunluk, seed):
    rng = np.random.default_rng(seed)
    N = n_cells()
    occ = np.zeros((N, N), bool)
    yasak = np.zeros((N, N), bool)          # engel + 1 hucrelik cevresi + duvar kenari
    yasak[[0, -1], :] = yasak[:, [0, -1]] = True
    yasak[:2, :2] = True                    # baslangic
    hedef = int(round(yogunluk * N * N))
    basarisiz = 0
    while occ.sum() < hedef and basarisiz < 400:
        b = BICIM[rng.integers(len(BICIM))]
        b = np.rot90(b, rng.integers(4))
        if rng.random() < 0.5:
            b = b[:, ::-1]
        h, w = b.shape
        if occ.sum() + b.sum() > hedef + 2:
            basarisiz += 1
            continue
        r0, c0 = rng.integers(0, N - h + 1), rng.integers(0, N - w + 1)
        if (yasak[r0:r0 + h, c0:c0 + w] & b).any():
            basarisiz += 1
            continue
        basarisiz = 0
        occ[r0:r0 + h, c0:c0 + w] |= b
        for r, c in zip(*np.nonzero(b)):
            yasak[max(r0 + r - 1, 0):r0 + r + 2, max(c0 + c - 1, 0):c0 + c + 2] = True
    return occ


def rc2xy(r, c):
    return ((c + 0.5) * P["cell"], (r + 0.5) * P["cell"])


# ----------------------------------------------------------------- A* (vize odevindeki ile ayni mantik)
def astar(occ, s, g):
    """8-komsulu, kose kesmesiz, oktil sezgiselli A*. Hucre listesi dondurur."""
    if s == g:
        return [s]
    N = occ.shape[0]
    SQ2 = math.sqrt(2.0)

    def h(r, c):
        dx, dy = abs(c - g[1]), abs(r - g[0])
        return (dx + dy) + (SQ2 - 2) * min(dx, dy)

    gs = {s: 0.0}
    par = {s: None}
    acik = [(h(*s), 0.0, s)]
    kapali = set()
    while acik:
        _, gc, u = heapq.heappop(acik)
        if u in kapali:
            continue
        if u == g:
            break
        kapali.add(u)
        r, c = u
        for dr, dc in D8:
            r2, c2 = r + dr, c + dc
            if not (0 <= r2 < N and 0 <= c2 < N) or occ[r2, c2]:
                continue
            if dr and dc and (occ[r + dr, c] or occ[r, c + dc]):
                continue
            v = (r2, c2)
            ng = gc + (SQ2 if dr and dc else 1.0)
            if ng < gs.get(v, 1e18):
                gs[v] = ng
                par[v] = u
                heapq.heappush(acik, (ng + h(r2, c2), ng, v))
    if g not in par:
        return None
    yol = [g]
    while yol[-1] != s:
        yol.append(par[yol[-1]])
    return yol[::-1]


def en_yakin_kapsanmamis(occ, vis, s):
    """4-komsu BFS ile en yakin kapsanmamis hucre."""
    N = occ.shape[0]
    gor = np.zeros_like(occ)
    gor[s] = True
    q = deque([s])
    while q:
        u = q.popleft()
        if not vis[u]:
            return u
        r, c = u
        for dr, dc in D4:
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < N and 0 <= c2 < N and not occ[r2, c2] and not gor[r2, c2]:
                gor[r2, c2] = True
                q.append((r2, c2))
    return None


def kacis(occ, vis, cur, seq):
    """Cikmaz sokak: en yakin kapsanmamis hucreye A* ile git. Yol uzerindeki
    hucreler de kapsanir. Yeni konumu dondurur (None: is bitti)."""
    hedef = en_yakin_kapsanmamis(occ, vis, cur)
    if hedef is None:
        return None
    yol = astar(occ, cur, hedef)
    for u in yol[1:]:
        seq.append(u)
        vis[u] = True
    return hedef


def bos(occ, r, c):
    N = occ.shape[0]
    return 0 <= r < N and 0 <= c < N and not occ[r, c]


# ----------------------------------------------------------------- 1) BA*
def plan_bastar(occ, start=(0, 0), head0=0):
    """Boustrophedon hareketi (oncelik: K, G, D, B) + A* kacis (BA*)."""
    vis = np.zeros_like(occ)
    vis[start] = True
    seq = [start]
    cur = start
    oncelik = [0, 2, 1, 3]
    while True:
        ilerle = False
        for d in oncelik:
            r2, c2 = cur[0] + D4[d][0], cur[1] + D4[d][1]
            if bos(occ, r2, c2) and not vis[r2, c2]:
                cur = (r2, c2)
                vis[cur] = True
                seq.append(cur)
                ilerle = True
                break
        if not ilerle:
            cur = kacis(occ, vis, cur, seq)
            if cur is None:
                break
    return seq


# ----------------------------------------------------------------- 2) Spiral-STC
def plan_stc(occ, start=(0, 0), head0=0):
    """Gabriely & Rimon STC: 2x2'lik mega hucrelerde DFS kapsayan agac,
    agacin etrafinda dolasan Hamilton cevrimi. Kismen dolu mega hucreler kapsanmaz."""
    N = occ.shape[0]
    M = N // 2
    mfree = ~(occ[0::2, 0::2] | occ[1::2, 0::2] | occ[0::2, 1::2] | occ[1::2, 1::2])
    s = (start[0] // 2, start[1] // 2)
    if not mfree[s]:
        return plan_acgozlu(occ, start, head0)
    # DFS (spiral egilimi icin saat yonu tersine komsu sirasi)
    agac = []
    gor = np.zeros((M, M), bool)
    gor[s] = True
    yigin = [(s, 0)]
    sira = [1, 0, 3, 2]  # D, K, B, G
    while yigin:
        u, k = yigin[-1]
        if k == 4:
            yigin.pop()
            continue
        yigin[-1] = (u, k + 1)
        dr, dc = D4[sira[k]]
        v = (u[0] + dr, u[1] + dc)
        if 0 <= v[0] < M and 0 <= v[1] < M and mfree[v] and not gor[v]:
            gor[v] = True
            agac.append((u, v))
            yigin.append((v, 0))
    # alt hucre cevrimi
    adj = {}

    def ekle(a, b):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    def sil(a, b):
        adj[a].discard(b)
        adj[b].discard(a)

    def alt(m):  # SW, SE, NE, NW
        i, j = m
        return (2 * i, 2 * j), (2 * i, 2 * j + 1), (2 * i + 1, 2 * j + 1), (2 * i + 1, 2 * j)

    for m in zip(*np.nonzero(gor)):
        sw, se, ne, nw = alt(m)
        ekle(sw, se); ekle(se, ne); ekle(ne, nw); ekle(nw, sw)
    for u, v in agac:
        a, b = (u, v) if (v[0] > u[0] or v[1] > u[1]) else (v, u)
        asw, ase, ane, anw = alt(a)
        bsw, bse, bne, bnw = alt(b)
        if b[1] > a[1]:          # b doguda
            sil(ase, ane); sil(bnw, bsw); ekle(ase, bsw); ekle(ane, bnw)
        else:                    # b kuzeyde
            sil(ane, anw); sil(bsw, bse); ekle(anw, bsw); ekle(ane, bse)
    seq = [start]
    onceki, cur = None, start
    while True:
        nb = [x for x in adj[cur] if x != onceki]
        if not nb:
            break
        nxt = nb[0] if onceki is not None else sorted(nb)[0]
        if nxt == start:
            break
        seq.append(nxt)
        onceki, cur = cur, nxt
    # STC'nin kapsayamadigi (kismen dolu mega hucrelerdeki) hucreler A* ile tamamlanir
    vis = np.zeros_like(occ)
    for u in seq:
        vis[u] = True
    h = yon(seq[-2], seq[-1]) if len(seq) > 1 else head0
    return tamamla(occ, vis, seq, h)


# ----------------------------------------------------------------- 3) Acgozlu A*
def tamamla(occ, vis, seq, h):
    """Ileri > sol > sag > geri onceligiyle komsu kapsanmamis hucre; yoksa A* kacis."""
    cur = seq[-1]
    while True:
        ilerle = False
        for rel in (0, 3, 1, 2):          # ileri, sol, sag, geri
            d = (h + rel) % 4
            r2, c2 = cur[0] + D4[d][0], cur[1] + D4[d][1]
            if bos(occ, r2, c2) and not vis[r2, c2]:
                cur, h = (r2, c2), d
                vis[cur] = True
                seq.append(cur)
                ilerle = True
                break
        if not ilerle:
            cur = kacis(occ, vis, cur, seq)
            if cur is None:
                break
            h = yon(seq[-2], seq[-1])
    return seq


def plan_acgozlu(occ, start=(0, 0), head0=0):
    vis = np.zeros_like(occ)
    vis[start] = True
    return tamamla(occ, vis, [start], head0)


def yon(a, b):
    dr, dc = b[0] - a[0], b[1] - a[1]
    return int(round(((math.atan2(dr, dc) * -1 + math.pi / 2) / (math.pi / 2)))) % 4


# ----------------------------------------------------------------- (ablasyon) QL-A*: tablo Q-ogrenme
NS = 2500                   # durum sayisi
REL = (0, 3, 1, 2)          # eylemler: ileri, sol, sag, geri (yon farki)
KOSE_S = 1.2               # kosede yavaslama/hizlanma kaybi [s] (benzetimden olculdu)
DONUS_S = [0.0, (math.pi / 2) / 1.5 + KOSE_S, math.pi / 1.5 + KOSE_S,
           (math.pi / 2) / 1.5 + KOSE_S]  # rel=0,1,2,3 icin donus + kose suresi [s]


def durum(occ, vis, cur, h):
    """Bencil (egocentric) durum: ileri/sol/sag/geri komsularinin her biri icin
    0: engel/sinir, 1: kapsanmis, 2: kapsanmamis ve cep (baska kapsanmamis komsusu yok),
    3: kapsanmamis ve koridor (1 kapsanmamis komsu), 4: kapsanmamis ve acik (>=2);
    ayrica on-sol / on-sag capraz hucrelerin kapsanmamis olup olmadigi (2 bit).
    5^4 x 2^2 = 2500 durum."""
    kod = 0
    for rel in REL:
        d = (h + rel) % 4
        r2, c2 = cur[0] + D4[d][0], cur[1] + D4[d][1]
        if not bos(occ, r2, c2):
            f = 0
        elif vis[r2, c2]:
            f = 1
        else:
            k = 0
            for dr, dc in D4:
                r3, c3 = r2 + dr, c2 + dc
                if (r3, c3) != cur and bos(occ, r3, c3) and not vis[r3, c3]:
                    k += 1
            f = 2 + min(k, 2)
        kod = kod * 5 + f
    # on-sol ve on-sag capraz hucreler kapsanmamis mi? (serit/kenar farkindaligi)
    for rel in (3, 1):
        d = (h + rel) % 4
        r2 = cur[0] + D4[h][0] + D4[d][0]
        c2 = cur[1] + D4[h][1] + D4[d][1]
        kod = kod * 2 + int(bos(occ, r2, c2) and not vis[r2, c2])
    return kod


def gecerli(occ, vis, cur, h):
    m = []
    for a, rel in enumerate(REL):
        d = (h + rel) % 4
        r2, c2 = cur[0] + D4[d][0], cur[1] + D4[d][1]
        m.append(bos(occ, r2, c2) and not vis[r2, c2])
    return m


def yol_suresi(yol):
    """Hucre dizisinin yaklasik gecis suresi (duz 1 s/hucre, donusler wmax ile)."""
    t, hp = 0.0, None
    for a, b in zip(yol[:-1], yol[1:]):
        dr, dc = b[0] - a[0], b[1] - a[1]
        t += math.hypot(dr, dc) * P["cell"] / P["vmax"]
        ang = math.atan2(dr, dc)
        if hp is not None:
            dth = abs((ang - hp + math.pi) % (2 * math.pi) - math.pi)
            if dth > 1e-6:
                t += dth / P["wmax"] + KOSE_S
        hp = ang
    return t


def bolum_kos(occ, Q, start=(0, 0), head0=0, eps=0.0, alfa=0.1, gamma=0.98, rng=None, ogren=False):
    """Tek bolum (episode). ogren=True ise Q-ogrenme guncellemesi yapar."""
    vis = np.zeros_like(occ)
    vis[start] = True
    seq = [start]
    cur, h = start, head0
    toplam_odul = 0.0
    while True:
        m = gecerli(occ, vis, cur, h)
        if not any(m):
            if kacis(occ, vis, cur, seq) is None:
                break
            cur = seq[-1]
            h = yon(seq[-2], seq[-1])
            continue
        s = durum(occ, vis, cur, h)
        idx = [a for a in range(4) if m[a]]
        if ogren and rng.random() < eps:
            a = int(rng.choice(idx))
        else:
            a = max(idx, key=lambda k: Q[s, k])
        d = (h + REL[a]) % 4
        cur = (cur[0] + D4[d][0], cur[1] + D4[d][1])
        vis[cur] = True
        seq.append(cur)
        r = -(1.0 + DONUS_S[REL[a]])
        h = d
        # cikmaz sokaga girildiyse kacisin maliyeti bu karara yansitilir
        m2 = gecerli(occ, vis, cur, h)
        bitti = False
        while not any(m2):                    # (ardisik) A* kaciclari
            n0 = len(seq)
            hedef = kacis(occ, vis, cur, seq)
            if hedef is None:
                bitti = True
                break
            r -= yol_suresi(seq[n0 - 1:])
            cur = seq[-1]
            h = yon(seq[-2], seq[-1])
            m2 = gecerli(occ, vis, cur, h)
        toplam_odul += r
        if ogren:
            if bitti:
                hedefQ = r
            else:
                s2 = durum(occ, vis, cur, h)
                hedefQ = r + gamma * max(Q[s2, k] for k in range(4) if m2[k])
            Q[s, a] += alfa * (hedefQ - Q[s, a])
        if bitti:
            break
    return seq, toplam_odul


def plan_qla(occ, start=(0, 0), head0=0, Q=None):
    seq, _ = bolum_kos(occ, Q, start, head0)
    return seq



# ----------------------------------------------------------------- 4) Ogretmen politika (dogrusal, CEM)
# Dogrusal politika: her aday hareket (kapsanmamis komsu hucre n) icin oznitelik
# vektoru phi(s, a) hesaplanir, puan = w . phi; en yuksek puanli hareket secilir.
# w agirliklari egit.py'de Capraz Entropi Yontemi (CEM) ile, odul = -(tahmini
# kapsama suresi) olacak sekilde, egitim haritalarinda ogrenilir.
OZN_AD = ["dönüş süresi", "kapsanmamış komşu", "engel/sınır komşu",
          "kapsanmış komşu", "şerit uzunluğu", "dikey yön"]
W_RL = np.array([-0.784, -0.732, 1.070, 0.786, 2.147, 0.101])   # yedek deger (egit.py calismadan once)
_wd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "egitim_sonuclari.json")
if os.path.exists(_wd):                                         # egit.py ciktisi
    with open(_wd, encoding="utf-8") as _f:
        W_RL = np.array(json.load(_f)["w"])


def oznitelik(occ, vis, cur, h, d):
    r2, c2 = cur[0] + D4[d][0], cur[1] + D4[d][1]
    rel = (d - h) % 4
    un = bl = vi = 0
    for dr, dc in D4:
        r3, c3 = r2 + dr, c2 + dc
        if (r3, c3) == cur:
            continue
        if not bos(occ, r3, c3):
            bl += 1
        elif vis[r3, c3]:
            vi += 1
        else:
            un += 1
    isin = 0
    r3, c3 = r2, c2
    while True:
        r3, c3 = r3 + D4[d][0], c3 + D4[d][1]
        if bos(occ, r3, c3) and not vis[r3, c3]:
            isin += 1
        else:
            break
    return (DONUS_S[rel], un, bl, vi, min(isin, 10) / 10.0, 1.0 if d % 2 == 0 else 0.0)


def plan_rla(occ, start=(0, 0), head0=0, w=None):
    w = W_RL if w is None else w
    vis = np.zeros_like(occ)
    vis[start] = True
    seq = [start]
    cur, h = start, head0
    while True:
        best, bs = None, -1e18
        for d in (h, (h + 3) % 4, (h + 1) % 4, (h + 2) % 4):
            r2, c2 = cur[0] + D4[d][0], cur[1] + D4[d][1]
            if bos(occ, r2, c2) and not vis[r2, c2]:
                f = oznitelik(occ, vis, cur, h, d)
                sc = sum(a * b for a, b in zip(w, f))
                if sc > bs + 1e-12:
                    bs, best = sc, d
        if best is None:                       # cikmaz sokak -> A*
            if kacis(occ, vis, cur, seq) is None:
                break
            cur = seq[-1]
            h = yon(seq[-2], seq[-1])
            continue
        cur = (cur[0] + D4[best][0], cur[1] + D4[best][1])
        h = best
        vis[cur] = True
        seq.append(cur)
    return seq

# ----------------------------------------------------------------- yol olcutleri
def sikistir(seq):
    """Esdogrusal ara noktalari kaldir -> ara nokta (waypoint) listesi [m]."""
    pts = [rc2xy(*u) for u in seq]
    if len(pts) < 3:
        return np.array(pts)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[i], pts[i + 1]
        d1 = (b[0] - a[0], b[1] - a[1])
        d2 = (c[0] - b[0], c[1] - b[1])
        if abs(d1[0] * d2[1] - d1[1] * d2[0]) > 1e-9 or (d1[0] * d2[0] + d1[1] * d2[1]) < 0:
            out.append(b)
    out.append(pts[-1])
    return np.array(out)


def yol_olcutleri(occ, seq):
    serbest = int((~occ).sum())
    tek = len(set(seq))
    uz = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(seq[:-1], seq[1:])) * P["cell"]
    wp = sikistir(seq)
    don = 0
    for i in range(1, len(wp) - 1):
        don += 1
    return dict(serbest=serbest, hucreKapsama=100.0 * tek / serbest, yolUz=uz,
                tekrar=100.0 * (len(seq) - tek) / tek, donus=don, nWp=len(wp))



# ----------------------------------------------------------------- 2B LiDAR
class Lidar:
    """Isin izleme (ray casting) ile 2B LiDAR modeli. Harita sinirlari da engeldir.
    Her isin 2 cm adimlarla ilerletilir, ilk dolu hucrede durur; olcume
    N(0, lidSig^2) Gauss gurultusu eklenir."""

    def __init__(self, occ, n=None, rmax=None, sig=None, rng=None):
        self.occ = occ
        self.N = occ.shape[0]
        self.c = P["cell"]
        self.n = P["lidN"] if n is None else n
        self.rmax = P["lidMax"] if rmax is None else rmax
        self.sig = P["lidSig"] if sig is None else sig
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.aci = np.arange(self.n) * (2 * np.pi / self.n)      # robota gore acilar
        self.r = np.arange(0.02, self.rmax + 1e-9, 0.02)

    def tara(self, x, y, th):
        a = th + self.aci
        px = x + np.outer(np.cos(a), self.r)
        py = y + np.outer(np.sin(a), self.r)
        j = np.floor(px / self.c).astype(int)
        i = np.floor(py / self.c).astype(int)
        dis = (i < 0) | (i >= self.N) | (j < 0) | (j >= self.N)
        i2, j2 = np.clip(i, 0, self.N - 1), np.clip(j, 0, self.N - 1)
        vur = dis | self.occ[i2, j2]
        var = vur.any(axis=1)
        k = np.argmax(vur, axis=1)
        d = np.where(var, self.r[k] - 0.01, self.rmax)
        if self.sig > 0:
            d = d + self.rng.normal(0, self.sig, self.n)
        return np.clip(d, 0.0, self.rmax)

    def noktalar(self, x, y, th, d):
        a = th + self.aci
        m = d < self.rmax - 1e-6
        return x + d[m] * np.cos(a[m]), y + d[m] * np.sin(a[m])


def lidar_harita(occ, taramalar, f=0.1):
    """LiDAR taramalarindan log-odds doluluk izgarasi (haritalama).
    taramalar: [(x, y, th, d), ...]. Dondurur: olasilik izgarasi (nan = bilinmiyor)."""
    W = P["W"]
    n = int(round(W / f))
    lo = np.zeros((n, n))
    lid = Lidar(occ, sig=0)
    for x, y, th, d in taramalar:
        a = th + lid.aci
        # bos hucreler: isin boyunca ornekler
        rr = np.arange(0.0, lid.rmax, f / 2)
        R = np.minimum(rr[None, :], (d - f)[:, None])
        px = (x + np.cos(a)[:, None] * R).ravel()
        py = (y + np.sin(a)[:, None] * R).ravel()
        ii = np.clip((py / f).astype(int), 0, n - 1)
        jj = np.clip((px / f).astype(int), 0, n - 1)
        bos_h = np.zeros((n, n), bool)
        bos_h[ii, jj] = True
        lo[bos_h] -= 0.4
        m = d < lid.rmax - 1e-6
        hx, hy = x + d[m] * np.cos(a[m]), y + d[m] * np.sin(a[m])
        hi = np.clip((hy / f).astype(int), 0, n - 1)
        hj = np.clip((hx / f).astype(int), 0, n - 1)
        lo[hi, hj] += 0.9
    lo = np.clip(lo, -5, 5)
    p = 1 - 1 / (1 + np.exp(lo))
    p[lo == 0] = np.nan
    return p

# ----------------------------------------------------------------- robot benzetimi
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class KapsamaOlcer:
    """0.1 m'lik ince izgarada firca izini (yaricap toolR) isaretler."""

    def __init__(self, occ):
        f, W = P["fine"], P["W"]
        n = int(round(W / f))
        k = int(round(P["cell"] / f))
        self.n, self.f = n, f
        self.serbest = ~np.kron(occ, np.ones((k, k), bool))
        self.nserbest = int(self.serbest.sum())
        self.kap = np.zeros((n, n), bool)
        rr = int(math.ceil(P["toolR"] / f))
        oy, ox = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        mk = (ox * f) ** 2 + (oy * f) ** 2 <= P["toolR"] ** 2 + 1e-9
        self.oy, self.ox = oy[mk], ox[mk]
        # engellere tam (geometrik) uzaklik icin engel hucrelerinin dikdortgenleri;
        # yalnizca serbest bir hucreye komsu olan engel hucreleri yeterlidir
        c = P["cell"]
        sinir = occ & ~binary_erosion(occ, border_value=1)
        r, cc = np.nonzero(sinir)
        self.x0, self.x1 = cc * c, cc * c + c
        self.y0, self.y1 = r * c, r * c + c
        self.W = W

    def isaretle(self, x, y):
        i0, j0 = int(y / self.f), int(x / self.f)
        I, J = self.oy + i0, self.ox + j0
        m = (I >= 0) & (I < self.n) & (J >= 0) & (J < self.n)
        self.kap[I[m], J[m]] = True

    def oran(self):
        return 100.0 * (self.kap & self.serbest).sum() / self.nserbest

    def aciklik(self, x, y):
        """Robot merkezinden (en yakin engel veya duvar, yalnizca en yakin engel) tam uzakligi [m]."""
        m = min(x, y, self.W - x, self.W - y)
        e = np.inf
        if len(self.x0):
            dx = np.maximum(np.maximum(self.x0 - x, 0), x - self.x1)
            dy = np.maximum(np.maximum(self.y0 - y, 0), y - self.y1)
            e = float(np.sqrt((dx * dx + dy * dy).min()))
        return min(m, e), e


def robot_benzetim(occ, wp, th0, kayit=False, ornek_dt=1.0, lidar=True, seed=0):
    """Diferansiyel surus robotu (R, L) + Pure Pursuit ile ara noktalari takip.
    2B LiDAR lidHz frekansinda tarar; on sektorde (+-45 derece) lidStop'tan yakin
    engel gorulurse robot o adimda durdurulur (guvenlik katmani).
    Kapsama orani-zaman egrisini ve guvenlik olcutlerini dondurur."""
    R, L, dt = P["R"], P["L"], P["dt"]
    olc = KapsamaOlcer(occ)
    lid = Lidar(occ, rng=np.random.default_rng(seed)) if lidar else None
    lid_her = max(1, int(round(1.0 / (P["lidHz"] * dt))))
    on = np.abs(((lid.aci + np.pi) % (2 * np.pi)) - np.pi) <= np.pi / 4 if lidar else None
    lid_min = 1e9
    acil = 0
    dur_flag = False
    taramalar = []
    adim = 0
    segV = np.diff(wp, axis=0)
    segLen = np.linalg.norm(segV, axis=1)
    S = np.concatenate([[0], np.cumsum(segLen)])
    Stot = S[-1]
    nSeg = len(segV)
    wpl = wp.tolist()
    segVl = segV.tolist()
    segLl = segLen.tolist()
    Sl = S.tolist()
    x, y, th = float(wp[0][0]), float(wp[0][1]), float(th0)
    gx, gy = wpl[-1]
    Tmax = 4.0 * (Stot / P["vmax"]) + 120
    seg = 0
    t = 0.0
    olc.isaretle(x, y)
    lx, ly = x, y
    eg_t, eg_k = [0.0], [olc.oran()]
    sonraki = ornek_dt
    minA = 1e9
    engel_pay = []                 # govde ile en yakin engel arasindaki bosluk (duvar haric)
    yol_uz = 0.0
    log = []
    ulasti = False
    donuyor = False
    while t < Tmax:
        # aktif segment: wp[seg] -> wp[seg+1]. Pure Pursuit hedef noktasi segment
        # sonunu gecmez; kosede robot yavaslar, durur, yerinde doner (dur-don-ilerle).
        ax, ay = wpl[seg]
        bx, by = wpl[seg + 1]
        vx, vy = segVl[seg]
        Ls = segLl[seg]
        dEnd = math.hypot(bx - x, by - y)
        if dEnd < P["goalTol"]:
            seg += 1
            if seg == nSeg:
                ulasti = True
                break
            continue
        u = ((x - ax) * vx + (y - ay) * vy) / (Ls * Ls)
        u = 0.0 if u < 0 else (1.0 if u > 1 else u)
        sT = min(u * Ls + P["Ld"], Ls) / Ls
        tx, ty = ax + sT * vx, ay + sT * vy
        alpha = wrap(math.atan2(ty - y, tx - x) - th)
        ld = max(math.hypot(tx - x, ty - y), 1e-6)
        if abs(alpha) > P["rotThr"]:
            donuyor = True
        elif abs(alpha) < 0.05:
            donuyor = False
        if donuyor:                                   # yerinde donus (v = 0)
            v, w = 0.0, 3.0 * alpha
        else:                                         # Pure Pursuit
            v = min(P["vmax"], P["kGoal"] * dEnd + 0.03)
            w = 2 * v * math.sin(alpha) / ld
        w = max(-P["wmax"], min(P["wmax"], w))
        if lidar and adim % lid_her == 0:                            # LiDAR taramasi
            d = lid.tara(x, y, th)
            dm = float(d.min())
            if dm < lid_min:
                lid_min = dm
            dur_flag = bool((d[on] < P["lidStop"]).any())
            if kayit:
                taramalar.append((x, y, th, d))
        adim += 1
        if dur_flag and v > 0:                                       # guvenlik: ileri hareketi kes
            v = 0.0
            acil += 1
        wR, wL = (v + w * L / 2) / R, (v - w * L / 2) / R          # ters kinematik
        sc = max(1.0, max(abs(wR), abs(wL)) / P["wheelMax"])       # tekerlek doyumu
        wR, wL = wR / sc, wL / sc
        v, w = R * (wR + wL) / 2, R * (wR - wL) / L                 # ileri kinematik
        if kayit:
            log.append((t, x, y, th, v, w, wL, wR))
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th = wrap(th + w * dt)
        yol_uz += abs(v) * dt
        t += dt
        if (x - lx) ** 2 + (y - ly) ** 2 > 0.0016:
            olc.isaretle(x, y)
            lx, ly = x, y
        if adim % 2 == 0:
            a, e = olc.aciklik(x, y)
            if a < minA:
                minA = a
            engel_pay.append(e - P["rBody"])
        if t >= sonraki:
            eg_t.append(t)
            eg_k.append(olc.oran())
            sonraki += ornek_dt
    olc.isaretle(x, y)
    eg_t.append(t)
    eg_k.append(olc.oran())
    out = dict(sure=t, kapsama=eg_k[-1], egri_t=np.array(eg_t), egri_k=np.array(eg_k),
               yolUz=yol_uz, engelPayOrt=float(np.mean(engel_pay)),
               yakinYuzde=100.0 * float(np.mean(np.array(engel_pay) < 0.10)), minAciklik=minA, govdePay=minA - P["rBody"],
               carpisma=bool(minA < P["rBody"] - 1e-3), lidarMin=lid_min, acilDurus=acil,
               ulasti=ulasti, olcer=olc)
    # basari: yol sonuna ulasildi, alanin >= %97'si kapsandi, carpisma yok
    out["basari"] = bool(out["ulasti"] and out["kapsama"] >= 97.0 and not out["carpisma"])
    if kayit:
        out["log"] = np.array(log)
        out["taramalar"] = taramalar
    return out


def plan_dqn(occ, start=(0, 0), head0=0):
    import dqn
    return dqn.plan_dqn(occ, start, head0, net=dqn.varsayilan_ag())


PLANLAYICILAR = {
    "BA*": plan_bastar,
    "STC-A*": plan_stc,
    "Açgözlü-A*": plan_acgozlu,
    "DQN-A* (önerilen)": plan_dqn,
}


def planla(ad, occ, Q=None):
    t0 = time.perf_counter()
    if ad.startswith("QL"):
        seq = plan_qla(occ, (0, 0), 0, Q=Q)
    elif ad.startswith("RL") or ad.startswith("CEM"):
        seq = plan_rla(occ, (0, 0), 0, w=Q)
    else:
        seq = PLANLAYICILAR[ad](occ, (0, 0), 0)
    return seq, (time.perf_counter() - t0) * 1000.0
