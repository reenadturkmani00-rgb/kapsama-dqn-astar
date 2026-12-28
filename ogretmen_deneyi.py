"""Ablasyon: gosterimleri ureten dogrusal ogretmen politika (kapsama.plan_rla), deney.py ile
ayni 300 test haritasinda ve ayni robot benzetiminde calistirilir ve DQN-A* ile karsilastirilir.
Once deney.py calistirilmis olmalidir (sonuclar.csv).
Cikti: ogretmen_test.csv          Kullanim: python3 ogretmen_deneyi.py"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import kapsama as K


def tek(arg):
    zad, seed = arg
    occ = K.harita_uret(K.ZORLUK[zad], seed)
    t0 = time.perf_counter()
    seq = K.plan_rla(occ)
    ms = 1000 * (time.perf_counter() - t0)
    M = K.yol_olcutleri(occ, seq)
    r = K.robot_benzetim(occ, K.sikistir(seq), np.pi / 2, seed=seed)
    return dict(zorluk=zad, seed=seed, yontem="Öğretmen (CEM)", islem_ms=round(ms, 3),
                yol_m=round(M["yolUz"], 2), donus=M["donus"], tekrar_yuzde=round(M["tekrar"], 2),
                sure_s=round(r["sure"], 2), kapsama_yuzde=round(r["kapsama"], 3), engel_pay_ort_m=round(r["engelPayOrt"], 4),
                carpisma=int(r["carpisma"]), basari=int(r["basari"]))


if __name__ == "__main__":
    with Pool(2) as havuz:
        t = pd.DataFrame(havuz.map(tek, [(z, s) for z in K.ZORLUK for s in range(100)]))
    t.to_csv("ogretmen_test.csv", index=False)
    d = pd.read_csv("sonuclar.csv")
    d = d[d.yontem.str.startswith("DQN")]
    for z in K.ZORLUK:
        a = d[d.zorluk == z].sort_values("seed").sure_s.values
        b = t[t.zorluk == z].sort_values("seed").sure_s.values
        print(f"{z}: DQN-A* {a.mean():.1f} s, ogretmen {b.mean():.1f} s, "
              f"p = {wilcoxon(a, b).pvalue:.3g}, DQN daha iyi: {(a < b).sum()}/100")
