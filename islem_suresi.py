"""Planlama islem surelerini TEK surecte (baska is calismazken) olcer ve sonuclar.csv'deki
islem_ms sutununu gunceller. deney.py iki surec calistirdigi icin orada olculen sureler sisebilir.
Kullanim: python3 islem_suresi.py"""
import numpy as np
import pandas as pd

import dqn
import kapsama as K

d = pd.read_csv("sonuclar.csv").set_index(["zorluk", "seed", "yontem"])
dqn.varsayilan_ag()
occ0 = K.harita_uret(0.1, 1)
for ad in K.PLANLAYICILAR:                       # isinma
    K.planla(ad, occ0)
for z, y in K.ZORLUK.items():
    for s in range(d.index.get_level_values("seed").max() + 1):
        occ = K.harita_uret(y, s)
        for ad in K.PLANLAYICILAR:
            d.loc[(z, s, ad), "islem_ms"] = round(float(np.median([K.planla(ad, occ)[1] for _ in range(3)])), 3)
d.reset_index().to_csv("sonuclar.csv", index=False)
print(d.groupby(["zorluk", "yontem"]).islem_ms.agg(["mean", "std"]).round(1))
