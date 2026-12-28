"""Tum hatti bastan calistirir: ogretmen (CEM) -> DQfD (2 tohum) -> sifirdan DQN ablasyonu (2 tohum)
-> en iyi tohumun secimi (dogrulama setinde) -> 1200 test kosusu -> ogretmen karsilastirmasi
-> grafikler.
Kullanim: python3 hepsi.py     (2 cekirdekte yaklasik 1-1.5 saat)"""
import json
import os
import shutil
import subprocess
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.makedirs("ablasyon", exist_ok=True)


def kos(*isler):
    pr = [subprocess.Popen([sys.executable, "-u", *i]) for i in isler]
    for p in pr:
        if p.wait():
            sys.exit(f"hata: {p.args}")


kos(["egit.py"])
kos(["egit_dqfd.py", "700", "0"], ["egit_dqfd.py", "700", "1"])
kos(["egit_dqn.py", "800", "0"], ["egit_dqn.py", "800", "1"])
L = [json.load(open(f"dqn_egitim_s{i}.json", encoding="utf-8")) for i in (0, 1)]
s = min((0, 1), key=lambda i: L[i]["en_iyi"])
shutil.copy(f"dqn_agirliklar_s{s}.npz", "dqn_agirliklar.npz")
C = json.load(open("egitim_sonuclari.json", encoding="utf-8"))
json.dump(dict(secilen_tohum=s, dogrulama={
    "BA*": C["bastar_dogrulama"], "STC-A*": C["stc_dogrulama"], "Açgözlü-A*": C["acgozlu_dogrulama"],
    "CEM-doğrusal": L[0]["ogretmen_dogrulama"], "DQN-A*": L[s]["en_iyi"]}),
    open("egitim_ozet.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
kos(["deney.py", "100"])
kos(["islem_suresi.py"])
kos(["ogretmen_deneyi.py"])
kos(["grafikler.py"])
print("HEPSI TAMAM")
