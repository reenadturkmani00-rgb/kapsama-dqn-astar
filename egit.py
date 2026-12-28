"""Ogretmen (dogrusal) politikanin egitimi (Capraz Entropi Yontemi - CEM ile politika aramasi)
ve tablo tabanli Q-ogrenme ablasyonu.

Odul (bolum basina): J(w) = -(tahmini kapsama suresi) ; tahmini sure duz hareket,
yerinde donus ve kosede yavaslama surelerini icerir (kapsama.yol_suresi).

Haritalar:  egitim  seed 100000+i  (60 harita, 3 zorluk)
            dogrulama seed 900000+i (60 harita)
            test (deney.py) seed 0..99 -> egitimde HIC kullanilmaz.
Kullanim:   python egit.py
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import kapsama as K

EGITIM = [K.harita_uret(d, 100000 + i) for i, d in enumerate(K.YOG * 20)]
DOGRU = [K.harita_uret(d, 900000 + i) for i, d in enumerate(K.YOG * 20)]


def J(w, haritalar=None):
    haritalar = EGITIM if haritalar is None else haritalar
    return float(np.mean([K.yol_suresi(K.plan_rla(o, w=w)) for o in haritalar]))


def Jd(w):
    return J(w, DOGRU)


def cem(n_iter=30, pop=30, elit=6, seed=3):
    rng = np.random.default_rng(seed)
    w0 = np.array([-1.0, 0, 0, 0, 0, 0])          # = ileri-oncelikli acgozlu politika
    mu, sd = w0.copy(), np.array([0.5, 1, 1, 1, 1, 1.0])
    gec = []
    with Pool(2) as havuz:
        j0, v0 = J(w0), Jd(w0)
        gec.append(dict(it=0, egitim_min=j0, egitim_ort=j0, dogrulama=v0))
        en_iyi = (v0, w0.copy())
        print(f"it 0: egitim={j0:.1f}  dogrulama={v0:.1f}", flush=True)
        t0 = time.time()
        for it in range(1, n_iter + 1):
            Wp = mu + sd * rng.standard_normal((pop, len(mu)))
            sk = np.array(havuz.map(J, list(Wp)))
            el = Wp[np.argsort(sk)[:elit]]
            mu, sd = el.mean(0), el.std(0) + 0.05
            vd = Jd(mu)
            if vd < en_iyi[0]:
                en_iyi = (vd, mu.copy())
            gec.append(dict(it=it, egitim_min=float(sk.min()), egitim_ort=float(sk.mean()), dogrulama=vd))
            print(f"it {it}: egitim min={sk.min():.1f} ort={sk.mean():.1f}  dogrulama(mu)={vd:.1f}  "
                  f"w={np.round(mu, 2)}  ({time.time() - t0:.0f} s)", flush=True)
    return en_iyi, gec


def q_ablasyon(n_bolum=30000, alfa=0.05, seed=7):
    """Tablo tabanli Q-ogrenme (2500 durum x 4 eylem), acgozlu politika ile baslatilir."""
    rng = np.random.default_rng(seed)
    Q = np.tile(-np.array([0, 0.5, 1.0, 1.5]), (K.NS, 1))
    ev = lambda Q: float(np.mean([K.yol_suresi(K.bolum_kos(o, Q)[0]) for o in DOGRU]))
    gec = [dict(bolum=0, dogrulama=ev(Q))]
    for ep in range(1, n_bolum + 1):
        occ = K.harita_uret(K.YOG[ep % 3], 2000000 + ep)
        eps = max(0.02, 0.2 * (1 - ep / (0.7 * n_bolum)))
        K.bolum_kos(occ, Q, eps=eps, alfa=alfa, gamma=0.98, rng=rng, ogren=True)
        if ep % 1500 == 0:
            gec.append(dict(bolum=ep, dogrulama=ev(Q)))
            print(f"Q-ogrenme bolum {ep}: dogrulama={gec[-1]['dogrulama']:.1f}", flush=True)
    return gec


if __name__ == "__main__":
    (vbest, wbest), gec = cem()
    print("En iyi w:", np.round(wbest, 3), " dogrulama:", round(vbest, 1))
    qg = q_ablasyon() if "--qtablo" in sys.argv else None      # istege bagli ablasyon
    json.dump(dict(w=wbest.tolist(), dogrulama=vbest, cem=gec, qlearning=qg,
                   acgozlu_dogrulama=gec[0]["dogrulama"],
                   bastar_dogrulama=float(np.mean([K.yol_suresi(K.plan_bastar(o)) for o in DOGRU])),
                   stc_dogrulama=float(np.mean([K.yol_suresi(K.plan_stc(o)) for o in DOGRU]))),
              open("egitim_sonuclari.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
