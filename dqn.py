"""DQN-A*: Derin Q-Agi ile ogrenilmis kapsama politikasi + A* global kacis.

Tamamen NumPy ile (PyTorch/TensorFlow olmadan) gerceklenmistir:
  * Cok katmanli algilayici (MLP), ReLU, He baslatma
  * Dueling mimari:  Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)
  * Double DQN hedefi, n-adimli getiri, Huber kaybi, Adam optimizasyonu
  * Deneyim tekrari (replay buffer) ve yumusak hedef ag guncellemesi
  * Eylem maskeleme: yalnizca kapsanmamis serbest komsu hucreler secilebilir

Durum (gozlem) vektoru, 136 boyut:
  [ 24] LiDAR taramasi (robot yonune gore, 15 derece aralik, /3.5 m)
  [ 81] 9x9 bencil (egocentric) yerel harita: -1 engel/sinir, 0 kapsanmamis, 1 kapsanmis
  [ 24] 4 aday hareket x 6 oznitelik (donus suresi, kapsanmamis/engel/kapsanmis komsu,
        serit uzunlugu, dikey yon) - maskeli eylemler icin 0
  [  4] eylem maskesi
  [  3] kapsanan oran, kalan kapsanmamis alanin agirlik merkezine bencil yon (ileri, sag)

Odul (her karar adimi k icin):
  r_k = lambda_c * N_yeni,k  -  Delta t_k / tau  +  R_bitis * 1[kapsama tamam]  -  R_carp * 1[carpisma]
  N_yeni : bu adimda (ve varsa A* kacisinda) ilk kez kapsanan hucre sayisi
  Delta t: hareket + yerinde donus + kose yavaslama + A* kacis suresi [s]
  tau = c / v_max = 1.2 s (bir hucreyi duz gecme suresi), lambda_c = 1, R_bitis = 5, R_carp = 50
"""
from __future__ import annotations

import math

import numpy as np

import kapsama as K

D4 = K.D4
OBS = 136
NA = 4
TAU = K.P["cell"] / K.P["vmax"]          # 1.2 s
LAM_C, R_BITIS, R_CARP = 1.0, 5.0, 50.0
OLCEK = 0.1                              # odul olcekleme (ag kararliligi icin)
PATCH = 4                                # 9x9 yerel harita

# 9x9 bencil yama ofsetleri (her yon icin): satir = ileri ekseni, sutun = sag ekseni
_OFS = []
for h in range(4):
    f = D4[h]
    sag = D4[(h + 1) % 4]
    dr, dc = [], []
    for i in range(-PATCH, PATCH + 1):          # ileri
        for j in range(-PATCH, PATCH + 1):      # sag
            dr.append(i * f[0] + j * sag[0])
            dc.append(i * f[1] + j * sag[1])
    _OFS.append((np.array(dr), np.array(dc)))


# ----------------------------------------------------------------- ortam
class KapsamaOrtami:
    """Izgara kapsama ortami (MDP). Karar noktalarinda gozlem uretir."""

    def __init__(self, occ, rng=None, lidar_gurultu=0.01):
        self.occ = occ
        self.N = occ.shape[0]
        self.lid = K.Lidar(occ, n=24, sig=lidar_gurultu, rng=rng)
        self.pad = np.ones((self.N + 2 * PATCH, self.N + 2 * PATCH), np.int8) * -1
        self.free = ~occ
        self.nfree = int(self.free.sum())
        rr, cc = np.nonzero(self.free)
        self.fr, self.fc = rr, cc

    def sifirla(self, start=(0, 0), head0=0):
        self.vis = np.zeros_like(self.occ)
        self.vis[start] = True
        self.seq = [start]
        self.cur, self.h = start, head0
        self.nvis = 1
        self.sure = 0.0
        self.bitti = False
        self._kacis_gerekirse()
        return self.gozlem()

    # -- yardimcilar
    def maske(self):
        m = np.zeros(NA, bool)
        for a, rel in enumerate(K.REL):
            d = (self.h + rel) % 4
            r2, c2 = self.cur[0] + D4[d][0], self.cur[1] + D4[d][1]
            m[a] = K.bos(self.occ, r2, c2) and not self.vis[r2, c2]
        return m

    def _gecis(self, yol, h0):
        """Hucre dizisinin suresi (baslangic yonu h0 dahil)."""
        t, hp = 0.0, HEAD[h0]
        for a, b in zip(yol[:-1], yol[1:]):
            dr, dc = b[0] - a[0], b[1] - a[1]
            t += math.hypot(dr, dc) * K.P["cell"] / K.P["vmax"]
            ang = math.atan2(dr, dc)
            dth = abs((ang - hp + math.pi) % (2 * math.pi) - math.pi)
            if dth > 1e-6:
                t += dth / K.P["wmax"] + K.KOSE_S
            hp = ang
        return t

    def _kacis_gerekirse(self):
        """Cikmaz sokakta (ardisik) A* kaciclari. (yeni hucre, sure) dondurur."""
        yeni, sure = 0, 0.0
        while not self.maske().any():
            n0 = len(self.seq)
            nv0 = int(self.vis.sum())
            if K.kacis(self.occ, self.vis, self.cur, self.seq) is None:
                self.bitti = True
                break
            yol = self.seq[n0 - 1:]
            sure += self._gecis(yol, self.h)
            yeni += int(self.vis.sum()) - nv0
            self.cur = self.seq[-1]
            self.h = K.yon(self.seq[-2], self.seq[-1])
        return yeni, sure

    def gozlem(self):
        o = np.zeros(OBS, np.float32)
        r, c = self.cur
        x, y = K.rc2xy(r, c)
        o[0:24] = self.lid.tara(x, y, HEAD[self.h]) / self.lid.rmax
        # yerel harita
        N, p = self.N, PATCH
        pad = self.pad
        pad[p:p + N, p:p + N] = np.where(self.occ, -1, np.where(self.vis, 1, 0))
        dr, dc = _OFS[self.h]
        o[24:105] = pad[r + p + dr, c + p + dc]
        # aday hareket oznitelikleri
        m = self.maske()
        for a, rel in enumerate(K.REL):
            if m[a]:
                d = (self.h + rel) % 4
                f = K.oznitelik(self.occ, self.vis, self.cur, self.h, d)
                o[105 + 6 * a:111 + 6 * a] = (f[0] / 5.0, f[1] / 3.0, f[2] / 3.0, f[3] / 3.0, f[4], f[5])
        o[129:133] = m
        # kalan alanin agirlik merkezi (bencil)
        kal = ~self.vis[self.fr, self.fc]
        o[133] = self.nvis / self.nfree
        if kal.any():
            gr, gc = self.fr[kal].mean() - r, self.fc[kal].mean() - c
            f, s = D4[self.h], D4[(self.h + 1) % 4]
            o[134] = (gr * f[0] + gc * f[1]) / N
            o[135] = (gr * s[0] + gc * s[1]) / N
        return o

    def adim(self, a):
        """Eylem a (0 ileri, 1 sol, 2 sag, 3 geri). (gozlem, odul, bitti) dondurur."""
        d = (self.h + K.REL[a]) % 4
        nxt = (self.cur[0] + D4[d][0], self.cur[1] + D4[d][1])
        dt = TAU + K.DONUS_S[K.REL[a]]
        self.cur, self.h = nxt, d
        self.vis[nxt] = True
        self.seq.append(nxt)
        yeni = 1
        y2, t2 = self._kacis_gerekirse()
        yeni += y2
        dt += t2
        self.sure += dt
        self.nvis = int(self.vis.sum())
        carp = 0  # eylem maskeleme nedeniyle carpisma olusamaz
        r = LAM_C * yeni - dt / TAU - R_CARP * carp + (R_BITIS if self.bitti else 0.0)
        return (None if self.bitti else self.gozlem()), r, self.bitti


HEAD = K.HEAD_ANG


# ----------------------------------------------------------------- sinir agi (NumPy)
class DuelingMLP:
    def __init__(self, n_in=OBS, h1=128, h2=128, n_out=NA, seed=0):
        rng = np.random.default_rng(seed)
        he = lambda a, b: (rng.standard_normal((a, b)) * math.sqrt(2.0 / a)).astype(np.float32)
        self.p = dict(W1=he(n_in, h1), b1=np.zeros(h1, np.float32),
                      W2=he(h1, h2), b2=np.zeros(h2, np.float32),
                      Wv=he(h2, 1) * 0.1, bv=np.zeros(1, np.float32),
                      Wa=he(h2, n_out) * 0.1, ba=np.zeros(n_out, np.float32))
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def ileri(self, X, cache=False):
        p = self.p
        z1 = X @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0)
        V = a2 @ p["Wv"] + p["bv"]
        A = a2 @ p["Wa"] + p["ba"]
        Q = V + A - A.mean(axis=1, keepdims=True)
        if cache:
            return Q, (X, z1, a1, z2, a2)
        return Q

    def geri(self, cache, dQ):
        X, z1, a1, z2, a2 = cache
        p = self.p
        dV = dQ.sum(axis=1, keepdims=True)
        dA = dQ - dQ.mean(axis=1, keepdims=True)
        g = {}
        g["Wv"] = a2.T @ dV
        g["bv"] = dV.sum(0)
        g["Wa"] = a2.T @ dA
        g["ba"] = dA.sum(0)
        da2 = dV @ p["Wv"].T + dA @ p["Wa"].T
        dz2 = da2 * (z2 > 0)
        g["W2"] = a1.T @ dz2
        g["b2"] = dz2.sum(0)
        da1 = dz2 @ p["W2"].T
        dz1 = da1 * (z1 > 0)
        g["W1"] = X.T @ dz1
        g["b1"] = dz1.sum(0)
        return g

    def adam(self, g, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8, clip=10.0):
        # global norm kirpma
        nrm = math.sqrt(sum(float((v * v).sum()) for v in g.values()))
        sc = min(1.0, clip / (nrm + 1e-12))
        self.t += 1
        for k in self.p:
            gk = g[k] * sc
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
        return nrm

    def kopya_al(self, diger, tau=1.0):
        for k in self.p:
            self.p[k] = (1 - tau) * self.p[k] + tau * diger.p[k]

    def kaydet(self, yol):
        np.savez(yol, **self.p)

    def yukle(self, yol):
        d = np.load(yol)
        for k in self.p:
            self.p[k] = d[k].astype(np.float32)


def eylem_sec(net, o, maske, eps=0.0, rng=None):
    if rng is not None and eps > 0 and rng.random() < eps:
        return int(rng.choice(np.flatnonzero(maske)))
    q = net.ileri(o[None, :])[0]
    q = np.where(maske, q, -1e9)
    return int(np.argmax(q))


def plan_dqn(occ, start=(0, 0), head0=0, net=None):
    """Egitilmis ag ile kapsama yolu (aclgozlu politika, eps = 0)."""
    env = KapsamaOrtami(occ, rng=np.random.default_rng(1))
    o = env.sifirla(start, head0)
    while not env.bitti:
        a = eylem_sec(net, o, env.maske())
        o, _, _ = env.adim(a)
    return env.seq


_AG = None


def varsayilan_ag(yol="dqn_agirliklar.npz"):
    global _AG
    if _AG is None:
        import os
        _AG = DuelingMLP()
        _AG.yukle(os.path.join(os.path.dirname(os.path.abspath(__file__)), yol))
    return _AG
