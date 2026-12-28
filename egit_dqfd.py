"""DQN-A* egitimi: gosterimlerle on-egitim (DQfD) + cevrimici DQN ince ayari.

Asama 1 - Gosterim toplama: ogretmen politika (CEM ile bulunmus dogrusal politika,
          kapsama.plan_rla) egitim haritalarinda calistirilir; gecisler kalici
          gosterim tamponuna yazilir.
Asama 2 - On-egitim: yalnizca gosterim tamponundan; kayip = n-adim Double-DQN TD kaybi
          + lambda_E * buyuk-marjli siniflandirma kaybi (Hester vd. 2018, DQfD).
Asama 3 - Ince ayar: ajan kendi deneyimiyle (eps-acgozlu) ogrenir; her mini-yigininin
          %25'i gosterim tamponundan gelir. Dogrulamada en iyi agirliklar saklanir.
Kullanim: python3 egit_dqfd.py [ince_ayar_bolum] [tohum]
"""
import json
import sys
import time

import numpy as np

import dqn as Dq
import kapsama as K
from egit_dqn import DOGRU, Tampon, degerlendir

HP = dict(gamma=0.98, nstep=3, lr_on=5e-4, lr_ince=1e-4, batch=64, demo_harita=450,
          on_adim=40_000, marj=0.10, lam_E=1.0, demo_oran=0.25, buf=150_000,
          eps0=0.10, eps1=0.01, eps_adim=200_000, tau=0.005, deger_her=50, on_deger_her=5000)


def ogretmen_eylemi(env, w=None):
    """CEM dogrusal politikasinin bu durumdaki secimi (eylem indeksi)."""
    w = K.W_RL if w is None else w
    best, bs = None, -1e18
    for a, rel in enumerate(K.REL):
        d = (env.h + rel) % 4
        r2, c2 = env.cur[0] + K.D4[d][0], env.cur[1] + K.D4[d][1]
        if K.bos(env.occ, r2, c2) and not env.vis[r2, c2]:
            f = K.oznitelik(env.occ, env.vis, env.cur, env.h, d)
            sc = sum(x * y for x, y in zip(w, f))
            if sc > bs + 1e-12:
                bs, best = sc, a
    return best


def bolum_oyna(env, secici, tb, rng=None, gamma=0.98, nstep=3):
    o = env.sifirla()
    iz = []
    G = 0.0
    n = 0
    while True:
        a = secici(env, o)
        o2, r, bitti = env.adim(a)
        r *= Dq.OLCEK
        G += r
        n += 1
        iz.append((o, a, r))
        if len(iz) >= nstep or bitti:
            while iz and (len(iz) >= nstep or bitti):
                R = sum((gamma ** k) * iz[k][2] for k in range(len(iz)))
                g = 0.0 if bitti else gamma ** len(iz)
                tb.ekle(iz[0][0], iz[0][1], R, o2, g, env.maske() if not bitti else None)
                iz.pop(0)
                if not bitti:
                    break
        if bitti:
            return G, n
        o = o2


def adim(net, hedef, tbs, rng, lr, demo_oran, lam_E):
    """Karma mini-yigin: TD (tum ornekler) + marj kaybi (gosterim ornekleri)."""
    tb_d, tb_a = tbs
    B = HP["batch"]
    nd = B if tb_a is None or tb_a.dolu == 0 else int(round(B * demo_oran))
    parca = [tb_d.ornek(nd, rng)]
    if nd < B:
        parca.append(tb_a.ornek(B - nd, rng))
    o, a, r, o2, g, m2 = [np.concatenate([p_[i] for p_ in parca]) for i in range(6)]
    demo = np.zeros(B, bool); demo[:nd] = True
    q2 = np.where(m2, net.ileri(o2), -1e9)
    a2 = q2.argmax(1)
    y = r + g * hedef.ileri(o2)[np.arange(B), a2]
    Q, cache = net.ileri(o, cache=True)
    idx = np.arange(B)
    e = Q[idx, a] - y
    dQ = np.zeros_like(Q)
    dQ[idx, a] += np.clip(e, -1, 1) / B
    # buyuk marjli siniflandirma kaybi: max_a [Q(s,a) + l(a_E,a)] - Q(s,a_E)
    m = o[:, 129:133] > 0.5
    lm = np.where(m, Q + HP["marj"], -1e9)
    lm[idx, a] = Q[idx, a]
    a_s = lm.argmax(1)
    marj_kaybi = (lm[idx, a_s] - Q[idx, a])
    aktif = demo & (a_s != a)
    if lam_E > 0 and aktif.any():
        dQ[idx[aktif], a_s[aktif]] += lam_E / max(nd, 1)
        dQ[idx[aktif], a[aktif]] -= lam_E / max(nd, 1)
    gr = net.geri(cache, dQ)
    net.adam(gr, lr=lr)
    hedef.kopya_al(net, HP["tau"])
    td = float(np.mean(np.where(np.abs(e) < 1, 0.5 * e * e, np.abs(e) - 0.5)))
    return td, float(marj_kaybi[demo].mean())


def main(n_ince=700, tohum=0):
    rng = np.random.default_rng(100 + tohum)
    net = Dq.DuelingMLP(seed=tohum)
    hedef = Dq.DuelingMLP(seed=tohum)
    hedef.kopya_al(net)
    gec = dict(hp=HP, on=dict(adim=[], dogrulama=[], td=[], marj=[]),
               ince=dict(bolum=[], dogrulama=[], td=[], getiri=[]))
    t0 = time.time()
    # ---- Asama 1: gosterimler
    tb_d = Tampon(350_000)
    for i in range(HP["demo_harita"]):
        occ = K.harita_uret(K.YOG[i % 3], 5_000_000 + tohum * 100_000 + i)
        env = Dq.KapsamaOrtami(occ, rng=rng)
        bolum_oyna(env, lambda e, o: ogretmen_eylemi(e), tb_d, gamma=HP["gamma"], nstep=HP["nstep"])
    print(f"gosterim: {HP['demo_harita']} harita, {tb_d.dolu} gecis  [{time.time() - t0:.0f} s]", flush=True)
    ogr = degerlendir_ogretmen()
    gec["ogretmen_dogrulama"] = ogr
    # ---- Asama 2: on-egitim
    en_iyi = 1e9
    ad = f"dqn_agirliklar_s{tohum}.npz"
    tds, mjs = [], []
    for k in range(1, HP["on_adim"] + 1):
        td, mj = adim(net, hedef, (tb_d, None), rng, HP["lr_on"], 1.0, HP["lam_E"])
        tds.append(td); mjs.append(mj)
        if k % HP["on_deger_her"] == 0:
            v = degerlendir(net)
            gec["on"]["adim"].append(k); gec["on"]["dogrulama"].append(v)
            gec["on"]["td"].append(float(np.mean(tds[-2000:]))); gec["on"]["marj"].append(float(np.mean(mjs[-2000:])))
            if v < en_iyi:
                en_iyi = v; net.kaydet(ad)
            print(f"on-egitim {k:6d}: td {gec['on']['td'][-1]:.4f} marj {gec['on']['marj'][-1]:.4f} "
                  f"dogrulama {v:.1f} (ogretmen {ogr:.1f})  [{time.time() - t0:.0f} s]", flush=True)
    gec["on_en_iyi"] = en_iyi
    # ---- Asama 3: ince ayar
    tb_a = Tampon(HP["buf"])
    top = 0
    for ep in range(1, n_ince + 1):
        occ = K.harita_uret(K.YOG[ep % 3], 3_000_000 + tohum * 100_000 + ep)
        env = Dq.KapsamaOrtami(occ, rng=rng)
        eps = max(HP["eps1"], HP["eps0"] - (HP["eps0"] - HP["eps1"]) * top / HP["eps_adim"])

        def sec(e, o):
            return Dq.eylem_sec(net, o, e.maske(), eps, rng)

        # ajan bolumu oynarken her adimda bir egitim adimi
        o = env.sifirla(); iz = []; G = 0.0
        while True:
            a = sec(env, o)
            o2, r, bitti = env.adim(a)
            r *= Dq.OLCEK; G += r
            iz.append((o, a, r))
            if len(iz) >= HP["nstep"] or bitti:
                while iz and (len(iz) >= HP["nstep"] or bitti):
                    R = sum((HP["gamma"] ** q) * iz[q][2] for q in range(len(iz)))
                    g = 0.0 if bitti else HP["gamma"] ** len(iz)
                    tb_a.ekle(iz[0][0], iz[0][1], R, o2, g, env.maske() if not bitti else None)
                    iz.pop(0)
                    if not bitti:
                        break
            top += 1
            if tb_a.dolu > 1000:
                td, _ = adim(net, hedef, (tb_d, tb_a), rng, HP["lr_ince"], HP["demo_oran"], 0.3 * HP["lam_E"])
                tds.append(td)
            if bitti:
                break
            o = o2
        gec["ince"]["getiri"].append(G)
        if ep % HP["deger_her"] == 0:
            v = degerlendir(net)
            gec["ince"]["bolum"].append(ep); gec["ince"]["dogrulama"].append(v)
            gec["ince"]["td"].append(float(np.mean(tds[-2000:])))
            if v < en_iyi:
                en_iyi = v; net.kaydet(ad)
            print(f"ince ayar bolum {ep:5d} eps {eps:.3f} td {gec['ince']['td'][-1]:.4f} "
                  f"getiri {np.mean(gec['ince']['getiri'][-100:]):.2f} dogrulama {v:.1f} (en iyi {en_iyi:.1f})  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
            gec["en_iyi"] = en_iyi
            json.dump(gec, open(f"dqn_egitim_s{tohum}.json", "w", encoding="utf-8"))
    gec["en_iyi"] = en_iyi
    json.dump(gec, open(f"dqn_egitim_s{tohum}.json", "w", encoding="utf-8"))


def degerlendir_ogretmen():
    return float(np.mean([K.yol_suresi(K.plan_rla(o)) for o in DOGRU]))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 700
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(n, s)
