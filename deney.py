"""100 tekrarli deneyler: 3 zorluk x 100 rastgele harita x 4 yontem.
Her calistirmada: planlama (islem suresi olculur) -> LiDAR'li diferansiyel surus robotu
ile Pure Pursuit takibi -> kapsama orani-zaman egrisi, guvenlik ve basari olcutleri.
Cikti: sonuclar.csv, egriler.pkl          Kullanim: python3 deney.py [tekrar_sayisi]
"""
import csv
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

import kapsama as K

YONTEMLER = list(K.PLANLAYICILAR)


def tek(arg):
    zad, seed = arg
    import dqn
    dqn.varsayilan_ag()          # agirliklari onceden yukle (islem suresine katilmasin)
    occ = K.harita_uret(K.ZORLUK[zad], seed)
    satirlar, egriler = [], {}
    for ad in YONTEMLER:
        seq, t_ms = K.planla(ad, occ)
        M = K.yol_olcutleri(occ, seq)
        wp = K.sikistir(seq)
        sim = K.robot_benzetim(occ, wp, np.pi / 2, seed=seed)
        ek, et = sim["egri_k"], sim["egri_t"]
        t90 = float(et[np.argmax(ek >= 90.0)]) if (ek >= 90.0).any() else np.nan
        satirlar.append(dict(
            zorluk=zad, seed=seed, yontem=ad, yogunluk=round(100 * occ.mean(), 2),
            serbest_hucre=M["serbest"], islem_ms=round(t_ms, 3), yol_m=round(M["yolUz"], 2),
            donus=M["donus"], tekrar_yuzde=round(M["tekrar"], 2), hucre_kapsama=round(M["hucreKapsama"], 2),
            sure_s=round(sim["sure"], 2), kapsama_yuzde=round(sim["kapsama"], 3), t90_s=round(t90, 2),
            yurunen_m=round(sim["yolUz"], 2), govde_pay_m=round(sim["govdePay"], 4),
            engel_pay_ort_m=round(sim["engelPayOrt"], 4), yakin_yuzde=round(sim["yakinYuzde"], 2),
            lidar_min_m=round(sim["lidarMin"], 4), acil_durus=sim["acilDurus"],
            carpisma=int(sim["carpisma"]), ulasti=int(sim["ulasti"]), basari=int(sim["basari"])))
        egriler[ad] = ek.astype(np.float32)
    return satirlar, (zad, seed, egriler)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    isler = [(z, s) for z in K.ZORLUK for s in range(n)]
    t0 = time.time()
    with Pool(2) as havuz:
        out = havuz.map(tek, isler, chunksize=4)
    satir = [r for o in out for r in o[0]]
    with open("sonuclar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0]))
        w.writeheader()
        w.writerows(satir)
    pickle.dump([o[1] for o in out], open("egriler.pkl", "wb"))
    print(f"{len(satir)} calistirma, {time.time() - t0:.0f} s")
