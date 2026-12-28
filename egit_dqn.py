"""Sifirdan DQN egitimi (ablasyon, NumPy).  Kullanim:  python3 egit_dqn.py [bolum_sayisi] [tohum]

Egitim haritalari her bolumde yeniden uretilir (tohum 3 000 000 + bolum), uc zorluk
sirayla. Belirli araliklarla 60 dogrulama haritasinda (tohum 900 000+) acgozlu politika
degerlendirilir; en iyi agirliklar ablasyon/dqn_sifirdan_s<tohum>.npz olarak saklanir.
Test haritalari (tohum 0-99) egitimde hic kullanilmaz.
"""
import json
import sys
import time

import numpy as np

import dqn as Dq
import kapsama as K

HP = dict(gamma=0.98, nstep=3, lr=3e-4, batch=64, buf=150_000, isinma=3000,
          eps0=0.5, eps1=0.03, eps_adim=250_000, tau=0.005, egit_her=1,
          deger_her=50)


class Tampon:
    def __init__(self, n):
        self.n = n
        self.o = np.zeros((n, Dq.OBS), np.float32)
        self.o2 = np.zeros((n, Dq.OBS), np.float32)
        self.a = np.zeros(n, np.int64)
        self.r = np.zeros(n, np.float32)
        self.g = np.zeros(n, np.float32)       # gamma^k (bitti ise 0)
        self.m2 = np.zeros((n, Dq.NA), bool)
        self.i = 0
        self.dolu = 0

    def ekle(self, o, a, r, o2, g, m2):
        i = self.i
        self.o[i], self.a[i], self.r[i], self.g[i] = o, a, r, g
        if o2 is not None:
            self.o2[i], self.m2[i] = o2, m2
        else:
            self.m2[i] = True
        self.i = (i + 1) % self.n
        self.dolu = min(self.dolu + 1, self.n)

    def ornek(self, b, rng):
        j = rng.integers(0, self.dolu, b)
        return self.o[j], self.a[j], self.r[j], self.o2[j], self.g[j], self.m2[j]


def egitim_adimi(net, hedef, tb, rng):
    o, a, r, o2, g, m2 = tb.ornek(HP["batch"], rng)
    # Double DQN: eylemi cevrimici ag secer, hedef ag degerlendirir
    q2_on = net.ileri(o2)
    q2_on = np.where(m2, q2_on, -1e9)
    a2 = q2_on.argmax(1)
    q2_t = hedef.ileri(o2)[np.arange(len(a2)), a2]
    y = r + g * q2_t
    Q, cache = net.ileri(o, cache=True)
    qa = Q[np.arange(len(a)), a]
    e = qa - y
    # Huber kaybi turevi
    de = np.clip(e, -1.0, 1.0) / len(a)
    dQ = np.zeros_like(Q)
    dQ[np.arange(len(a)), a] = de
    gr = net.geri(cache, dQ)
    net.adam(gr, lr=HP["lr"])
    hedef.kopya_al(net, HP["tau"])
    return float(np.mean(np.where(np.abs(e) < 1, 0.5 * e * e, np.abs(e) - 0.5)))


DOGRU = [K.harita_uret(d, 900000 + i) for i, d in enumerate(K.YOG * 20)]


def degerlendir(net, haritalar=DOGRU):
    return float(np.mean([K.yol_suresi(Dq.plan_dqn(o, net=net)) for o in haritalar]))


def main(n_bolum=800, tohum=0, cikti="dqn_agirliklar.npz", log="dqn_egitim.json"):
    rng = np.random.default_rng(tohum)
    net = Dq.DuelingMLP(seed=tohum)
    hedef = Dq.DuelingMLP(seed=tohum)
    hedef.kopya_al(net)
    tb = Tampon(HP["buf"])
    adim = 0
    gec = dict(hp=HP, bolum=[], dogrulama=[], kayip=[], getiri=[])
    en_iyi = 1e9
    t0 = time.time()
    kay = []
    for ep in range(1, n_bolum + 1):
        occ = K.harita_uret(K.YOG[ep % 3], 3_000_000 + tohum * 100_000 + ep)
        env = Dq.KapsamaOrtami(occ, rng=rng)
        o = env.sifirla()
        iz = []          # n-adim icin (o, a, r)
        G = 0.0
        while True:
            eps = max(HP["eps1"], HP["eps0"] - (HP["eps0"] - HP["eps1"]) * adim / HP["eps_adim"])
            m = env.maske()
            a = Dq.eylem_sec(net, o, m, eps, rng)
            o2, r, bitti = env.adim(a)
            r *= Dq.OLCEK
            G += r
            iz.append((o, a, r))
            if len(iz) >= HP["nstep"] or bitti:
                while iz and (len(iz) >= HP["nstep"] or bitti):
                    R = sum((HP["gamma"] ** k) * iz[k][2] for k in range(len(iz)))
                    g = 0.0 if bitti else HP["gamma"] ** len(iz)
                    tb.ekle(iz[0][0], iz[0][1], R, o2, g, env.maske() if not bitti else None)
                    iz.pop(0)
                    if not bitti:
                        break
            adim += 1
            if tb.dolu >= HP["isinma"] and adim % HP["egit_her"] == 0:
                kay.append(egitim_adimi(net, hedef, tb, rng))
            if bitti:
                break
            o = o2
        gec["getiri"].append(G)
        if ep % HP["deger_her"] == 0:
            v = degerlendir(net)
            gec["bolum"].append(ep)
            gec["dogrulama"].append(v)
            gec["kayip"].append(float(np.mean(kay[-2000:])) if kay else None)
            if v < en_iyi:
                en_iyi = v
                net.kaydet(cikti)
            print(f"bolum {ep:5d} adim {adim:7d} eps {eps:.3f} kayip {gec['kayip'][-1]} "
                  f"getiri {np.mean(gec['getiri'][-100:]):.2f}  dogrulama {v:.1f} s (en iyi {en_iyi:.1f})  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
            gec["en_iyi"] = en_iyi
            json.dump(gec, open(log, "w", encoding="utf-8"))
    return en_iyi


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(n, s, cikti=f"ablasyon/dqn_sifirdan_s{s}.npz", log=f"ablasyon/dqn_sifirdan_s{s}.json")
