"""Rapor grafikleri. Once hepsi.py (egitim + deneyler) calistirilmalidir.
Kutu grafikleri (100 tekrar), cubuk grafikleri (zaman, islem suresi), kapsama orani-zaman,
ornek yollar, DQN egitim egrileri, LiDAR simulasyon goruntuleri, LiDAR haritasi,
basari/guvenlik olcutleri, robot yorungesi ve animasyon (GIF)."""
import glob
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.stats import wilcoxon

import kapsama as K

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
# Sekiller rapordaki gercek genisliklerinde cizilir: tam sayfa 7.09 inc, tek sutun 3.46 inc
GEN, SUT = 7.09, 3.46
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": "#8a8a8a", "legend.frameon": False})
ONER = "DQN-A* (önerilen)"
YONT = ["BA*", "STC-A*", "Açgözlü-A*", ONER]
RENK = {ONER: "#257de0", "BA*": "#f47230", "STC-A*": "#00b894", "Açgözlü-A*": "#f2a600"}
ZOR = ["Kolay", "Orta", "Zor"]
T_BUTCE = 1200.0
W = K.P["W"]
# Harita gorunumu: LiDAR doluluk haritasi stili (beyaz: serbest, gri: engel ici, siyah: engel yuzeyi)
GRI, SIYAH, KAPLI = "#8c8c8c", "#0a0a0a", "#cce3fd"
CM = ListedColormap(["#ffffff", KAPLI, GRI, SIYAH])
leg = [Patch(facecolor=RENK[a], label=a) for a in YONT]


def kaydet(fig, ad, rect=None):
    if rect:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, ad + ".png"), dpi=300)
    plt.close(fig)


def stil(occ, kap=None):
    """0: serbest, 1: kapsanmis, 2: engel ici, 3: engel yuzeyi (0.1 m'lik izgara)."""
    k = int(round(K.P["cell"] / K.P["fine"]))
    e = np.kron(occ, np.ones((k, k), bool))
    im = np.zeros(e.shape, int)
    if kap is not None:
        im[kap & ~e] = 1
    im[e] = 2
    im[e & ~binary_erosion(e, np.ones((3, 3)), border_value=1)] = 3
    return im


def eksen(ax):
    ax.set_xlim(0, W); ax.set_ylim(0, W); ax.set_aspect("equal"); ax.grid(False)
    ax.set_xticks([0, 6, 12, 18]); ax.set_yticks([0, 6, 12, 18])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(SIYAH); s.set_linewidth(1.2)


def harita(ax, occ, kap=None):
    ax.imshow(stil(occ, kap), origin="lower", cmap=CM, vmin=0, vmax=3, extent=[0, W, 0, W],
              interpolation="nearest")
    eksen(ax)


d = pd.read_csv("sonuclar.csv")
eg = pickle.load(open("egriler.pkl", "rb"))
kb = {}
for zad, seed, e in eg:
    for ad, k in e.items():
        i = int(T_BUTCE)
        kb[(zad, seed, ad)] = float(k[i]) if i < len(k) else float(k[-1])

d["kapsama_butce"] = [kb[(z, s, y)] for z, s, y in zip(d.zorluk, d.seed, d.yontem)]
d.to_csv("sonuclar.csv", index=False)


# ---------------------------------------------------------------- 1) kutu grafikleri
def kutu(ax, kolon, baslik, birim, log=False, hline=None, kisa=False):
    w = 0.18
    for j, ad in enumerate(YONT):
        veri = [d[(d.zorluk == z) & (d.yontem == ad)][kolon].values for z in ZOR]
        poz = np.arange(3) + (j - 1.5) * (w + 0.03)
        bp = ax.boxplot(veri, positions=poz, widths=w, patch_artist=True, showfliers=True,
                        medianprops=dict(color="#1a1a1a", lw=1.2),
                        whiskerprops=dict(color="#6b6b6b", lw=0.9), capprops=dict(color="#6b6b6b", lw=0.9),
                        flierprops=dict(marker="o", ms=2.5, mfc=RENK[ad], mec="none", alpha=0.6))
        for b in bp["boxes"]:
            b.set_facecolor(RENK[ad]); b.set_edgecolor("white"); b.set_linewidth(1.0); b.set_alpha(0.9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(ZOR if kisa else [f"{z}\n(%{d[d.zorluk == z].yogunluk.mean():.0f} engel)" for z in ZOR])
    ax.set_title(baslik); ax.set_ylabel(birim)
    if log:
        ax.set_yscale("log")
    if hline is not None:
        for y, et, ls in hline:
            ax.axhline(y, color="#555", lw=0.9, ls=ls)
            ax.text(2.55, y, et, fontsize=7.5, va="bottom", ha="right", color="#333")
    ax.grid(axis="x", visible=False)


fig, axs = plt.subplots(2, 2, figsize=(GEN, 5.4))
kutu(axs[0, 0], "sure_s", "Kapsama tamamlanma süresi", "Süre [s]")
kutu(axs[0, 1], "yol_m", "Planlanan yol uzunluğu", "Uzunluk [m]")
kutu(axs[1, 0], "tekrar_yuzde", "Tekrar (üst üste geçme) oranı", "Tekrar [%]")
kutu(axs[1, 1], "kapsama_butce", f"t = {T_BUTCE:.0f} s'deki kapsama oranı", "Kapsama [%]")
fig.legend(handles=leg, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
kaydet(fig, "fig_kutu", rect=(0, 0, 1, 0.95))

fig, ax = plt.subplots(figsize=(SUT, 2.9))
kutu(ax, "islem_ms", "Planlama işlem süresi (100 harita)", "İşlem süresi [ms] (log)", log=True)
ax.legend(handles=leg, loc="upper center", ncol=2, bbox_to_anchor=(0.45, -0.2))
kaydet(fig, "fig_kutu_islem")

# ---------------------------------------------------------------- 2) cubuk grafikleri
g = d.groupby(["zorluk", "yontem"])
fig, axs = plt.subplots(1, 2, figsize=(GEN, 2.9))
for ax, kol, bas, bir in [(axs[0], "sure_s", "Ortalama kapsama süresi (± std)", "Süre [s]"),
                          (axs[1], "islem_ms", "Ortalama planlama işlem süresi (± std)", "İşlem süresi [ms]")]:
    w = 0.19
    ust = 0
    for j, ad in enumerate(YONT):
        m = [g.get_group((z, ad))[kol].mean() for z in ZOR]
        s = [g.get_group((z, ad))[kol].std() for z in ZOR]
        ust = max(ust, max(np.add(m, s)))
        x = np.arange(3) + (j - 1.5) * (w + 0.02)
        ax.bar(x, m, w, yerr=s, color=RENK[ad], edgecolor="white", linewidth=1.0, label=ad,
               error_kw=dict(ecolor="#555555", lw=0.8, capsize=2))
    ax.set_ylim(0, ust * 1.05)
    ax.set_xticks(range(3)); ax.set_xticklabels(ZOR); ax.set_title(bas); ax.set_ylabel(bir)
    ax.grid(axis="x", visible=False)
fig.legend(handles=leg, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
kaydet(fig, "fig_cubuk", rect=(0, 0.07, 1, 1))

# ---------------------------------------------------------------- 3) kapsama orani - zaman
fig, axs = plt.subplots(1, 3, figsize=(GEN, 2.9), sharey=True)
tmax = 0
for ax, z in zip(axs, ZOR):
    for ad in YONT:
        e = [x[2][ad] for x in eg if x[0] == z]
        T = max(len(v) for v in e)
        tmax = max(tmax, T)
        A = np.array([np.pad(v, (0, T - len(v)), constant_values=v[-1]) for v in e])
        t = np.arange(T)
        m, s = A.mean(0), A.std(0)
        ax.plot(t, m, color=RENK[ad], lw=2, label=ad)
        ax.fill_between(t, m - s, np.minimum(m + s, 100), color=RENK[ad], alpha=0.12, lw=0)
        ins = getattr(ax, "_ins", None)
        if ins is None:
            ins = ax.inset_axes([0.5, 0.2, 0.48, 0.4]); ax._ins = ins
        ins.plot(t, m, color=RENK[ad], lw=1.5)
    ax._ins.set_xlim(1100, 2100); ax._ins.set_ylim(75, 100.5); ax._ins.set_xticks([1200, 1600, 2000]); ax._ins.tick_params(labelsize=7)
    ax.set_title(f"{z} ortam"); ax.set_xlabel("Zaman [s]"); ax.set_ylim(0, 102)
    ax.axhline(90, color="#9a9a9a", lw=0.8, ls=":")
for ax in axs:
    ax.set_xlim(0, min(tmax, 2300))
axs[0].set_ylabel("Kapsama oranı [%]")
fig.legend(handles=leg, loc="lower center", ncol=4)
kaydet(fig, "fig_kapsama_zaman", rect=(0, 0.08, 1, 1))

# ---------------------------------------------------------------- 4) haritalar ve yollar
fig, axs = plt.subplots(1, 3, figsize=(GEN, 2.75))
for ax, z in zip(axs, ZOR):
    occ = K.harita_uret(K.ZORLUK[z], 0)
    harita(ax, occ)
    ax.plot(0.3, 0.3, "o", color="#00b894", mec="k", ms=5, clip_on=False, zorder=5)
    n = label(occ, np.ones((3, 3)))[1]
    ax.set_title(f"{z}: %{100 * occ.mean():.0f} engel, {n} ayrık engel")
    ax.set_xlabel("x [m]")
axs[0].set_ylabel("y [m]")
kaydet(fig, "fig_haritalar")

for z in ["Orta", "Zor"]:
    occ = K.harita_uret(K.ZORLUK[z], 0)
    fig, axs = plt.subplots(2, 2, figsize=(GEN, 7.5))
    for ax, ad in zip(axs.flat, YONT):
        seq, _ = K.planla(ad, occ)
        wp = K.sikistir(seq)
        M = K.yol_olcutleri(occ, seq)
        harita(ax, occ)
        ax.plot(wp[:, 0], wp[:, 1], "-", color=RENK[ad], lw=1.3)
        vis = set()
        for a, b in zip(seq[:-1], seq[1:]):
            vis.add(a)
            if b in vis:
                (x1, y1), (x2, y2) = K.rc2xy(*a), K.rc2xy(*b)
                ax.plot([x1, x2], [y1, y2], color="#d1242f", lw=1.0, ls=(0, (2, 1.2)))
        ax.plot(*wp[0], "o", color="#00b894", mec="k", ms=6, zorder=5)
        ax.plot(*wp[-1], "s", color="#d1242f", mec="k", ms=6, zorder=5)
        ax.set_title(f"{ad}\nL = {M['yolUz']:.0f} m, dönüş = {M['donus']}, tekrar = %{M['tekrar']:.1f}")
    kaydet(fig, f"fig_yollar_{z}")

# ---------------------------------------------------------------- 5) DQN egitim egrileri
E = json.load(open("egitim_ozet.json", encoding="utf-8"))
fig, axs = plt.subplots(1, 3, figsize=(GEN, 3.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
koyu, acik = ["#257de0", "#0e3d7e"], ["#8794a3", "#b5bec9"]
for i in (0, 1):
    A = json.load(open(f"ablasyon/dqn_sifirdan_s{i}.json", encoding="utf-8"))
    L = json.load(open(f"dqn_egitim_s{i}.json", encoding="utf-8"))
    axs[0].plot(A["bolum"], A["dogrulama"], lw=1.2, color=acik[i], ls=["-", "--"][i], label=f"Sıfırdan DQN (tohum {i})")
    xs = list(np.linspace(-250, 0, len(L["on"]["dogrulama"]))) + L["ince"]["bolum"]
    axs[0].plot(xs, L["on"]["dogrulama"] + L["ince"]["dogrulama"], lw=1.6, color=koyu[i], ls=["-", "--"][i],
                label=f"DQfD (tohum {i})")
    for J, r_, lw, et in ((L["ince"]["getiri"], koyu, 1.4, "DQfD"), (A["getiri"], acik, 1.1, "Sıfırdan DQN")):
        mv = np.convolve(J, np.ones(50) / 50, mode="valid")
        axs[1].plot(np.arange(len(mv)) + 50, mv, lw=lw, color=r_[i], ls=["-", "--"][i])
    axs[2].plot(L["on"]["adim"], L["on"]["td"], lw=1.4, color=koyu[i], ls=["-", "--"][i], marker="o", ms=3, label=f"TD (tohum {i})")
    axs[2].plot(L["on"]["adim"], L["on"]["marj"], lw=1.4, color=["#f47230", "#a8450f"][i], ls=["-", "--"][i], marker="s", ms=3, label=f"Marj (tohum {i})")
axs[0].axvline(0, color="#999", lw=0.8)
for ad, ls in [("Açgözlü-A*", ":"), ("BA*", (0, (5, 2))), ("STC-A*", "-.")]:
    axs[0].axhline(E["dogrulama"][ad], color=RENK[ad], lw=1.3, ls=ls, label=ad)
axs[0].axhline(E["dogrulama"]["CEM-doğrusal"], color="#7a3fc2", lw=1.3, ls=(0, (1, 1)), label="Öğretmen")
axs[0].set_xlabel("Bölüm (negatif: ön-eğitim)"); axs[0].set_ylabel("Tahmini kapsama süresi [s]")
axs[0].set_title("Doğrulama (düşük daha iyi)")
axs[1].set_xlabel("Bölüm"); axs[1].set_ylabel("Bölüm getirisi (ölçekli)")
axs[1].set_title("Getiri (50 bölüm ort.)")
axs[2].set_xlabel("Ön-eğitim adımı (bin)"); axs[2].set_ylabel("Kayıp"); axs[2].set_title("Ön-eğitim kayıpları")
axs[2].set_xticks([10000, 20000, 30000, 40000]); axs[2].set_xticklabels([10, 20, 30, 40])
axs[2].legend(loc="best")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=4)
kaydet(fig, "fig_egitim", rect=(0, 0.13, 1, 1))

# ---------------------------------------------------------------- 6) LiDAR simulasyonu (ornek kosu)
occ = K.harita_uret(K.ZORLUK["Orta"], 0)
seq, _ = K.planla(ONER, occ)
wp = K.sikistir(seq)
sim = K.robot_benzetim(occ, wp, np.pi / 2, kayit=True, seed=0)
LG = sim["log"]
TR = sim["taramalar"]
lid = K.Lidar(occ, sig=0)


def kapsama_izi(k):
    """log indeksine kadar taranan alan (ince izgara)."""
    o = K.KapsamaOlcer(occ)
    for x, y in LG[:k + 1:3, 1:3]:
        o.isaretle(x, y)
    return o


fig, axs = plt.subplots(2, 2, figsize=(GEN, 7.3))
for ax, fr in zip(axs.flat, [0.08, 0.35, 0.65, 0.999]):
    k = int(fr * (len(LG) - 1))
    o = kapsama_izi(k)
    harita(ax, occ, o.kap)
    x, y, th = LG[k, 1:4]
    dd = lid.tara(x, y, th)
    a = th + lid.aci
    for ai, di in zip(a[::2], dd[::2]):
        ax.plot([x, x + di * np.cos(ai)], [y, y + di * np.sin(ai)], color="#d1242f", lw=0.5, alpha=0.6)
    hx, hy = lid.noktalar(x, y, th, dd)
    ax.plot(hx, hy, ".", color="#d1242f", ms=2.2)
    ax.add_patch(Circle((x, y), K.P["rBody"], fc="white", ec="#1a1a1a", lw=1.1, zorder=5))
    ax.plot([x, x + 0.3 * np.cos(th)], [y, y + 0.3 * np.sin(th)], color="#1a1a1a", lw=1.5, zorder=6)
    ax.set_title(f"t = {LG[k, 0]:.0f} s, kapsama %{o.oran():.0f}")
kaydet(fig, "fig_lidar_anlik")

# LiDAR ile haritalama
p = K.lidar_harita(occ, TR, f=0.1)
gercek = ~K.KapsamaOlcer(occ).serbest
bil = ~np.isnan(p)
tahmin_dolu = bil & (p > 0.5)
tahmin_bos = bil & (p < 0.5)
dogru = ((tahmin_dolu & gercek) | (tahmin_bos & ~gercek)).sum() / max(bil.sum(), 1)
# engel sinir hucrelerinin algilanma orani
serbest_f = ~gercek
sinir = gercek & binary_dilation(serbest_f)
algi = (tahmin_dolu & sinir).sum() / sinir.sum()
fig, axs = plt.subplots(1, 2, figsize=(GEN, 3.75))
harita(axs[0], occ)
axs[0].set_title("Gerçek harita\n")
im = np.full(p.shape, 0.5); im[bil] = p[bil]
axs[1].imshow(im, origin="lower", extent=[0, W, 0, W], cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
axs[1].plot(LG[::20, 1], LG[::20, 2], color="#257de0", lw=0.6, alpha=0.6)
eksen(axs[1])
axs[1].set_title(f"LiDAR ile oluşturulan harita\n(doğruluk %{100 * dogru:.1f}, yüzey algılama %{100 * algi:.1f})")
kaydet(fig, "fig_lidar_harita")
json.dump(dict(dogruluk=float(dogru), algilama=float(algi), bilinen=float(bil.mean()),
               tarama_sayisi=len(TR)), open("lidar_harita_ozet.json", "w", encoding="utf-8"))

# robot yorungesi + tekerlek hizlari + LiDAR min mesafe
fig, axs = plt.subplots(1, 3, figsize=(GEN, 2.75))
ax = axs[0]
o = sim["olcer"]
harita(ax, occ, o.kap)
ax.plot(LG[:, 1], LG[:, 2], "-", color="#1757ac", lw=0.8)
for k in np.linspace(0, len(LG) - 1, 7).astype(int):
    x, y, th = LG[k, 1:4]
    ax.add_patch(Circle((x, y), K.P["rBody"], fill=False, ec="#1a1a1a", lw=1))
    ax.plot([x, x + 0.3 * np.cos(th)], [y, y + 0.3 * np.sin(th)], color="#d1242f", lw=1.5)
ax.set_title(f"Kapsama %{sim['kapsama']:.1f}, T = {sim['sure']:.0f} s")
ax = axs[1]
m = (LG[:, 0] >= 600) & (LG[:, 0] <= 660)
ax.plot(LG[m, 0], LG[m, 7], color="#257de0", lw=1.5, label=r"$\omega_R$ (sağ)")
ax.plot(LG[m, 0], LG[m, 6], color="#f47230", lw=1.5, ls="--", label=r"$\omega_L$ (sol)")
ax.axhline(K.P["wheelMax"], color="#8a8a8a", ls=":", lw=0.8); ax.axhline(-K.P["wheelMax"], color="#8a8a8a", ls=":", lw=0.8)
ax.set_xlabel("Zaman [s]"); ax.set_ylabel("Açısal hız [rad/s]")
ax.set_title("Tekerlek hızları (600–660 s)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
ax = axs[2]
tt = np.arange(len(TR)) / K.P["lidHz"]
dm = np.array([t[3].min() for t in TR])
ax.plot(tt, dm, color="#257de0", lw=0.4)
ax.axhline(K.P["rBody"], color="#d1242f", lw=1, ls="--"); ax.text(0.02, 0.03, "kesikli: gövde yarıçapı 0,25 m", transform=ax.transAxes, fontsize=7, color="#a01820")
ax.set_xlabel("Zaman [s]"); ax.set_ylabel("Mesafe [m]"); ax.set_ylim(0, 1.6)
ax.set_title("En yakın LiDAR ölçümü")
kaydet(fig, "fig_robot")

# ---------------------------------------------------------------- 7) basari ve guvenlik
fig, axs = plt.subplots(1, 3, figsize=(GEN, 3.4), gridspec_kw=dict(width_ratios=[1, 1.25, 0.9]))
kutu(axs[0], "kapsama_yuzde", "Son kapsama oranı", "Kapsama [%]", kisa=True)
d["pay_cm"] = 100 * d.engel_pay_ort_m
kutu(axs[1], "pay_cm", "Gövde–engel ortalama boşluğu", "Boşluk [cm] (log)", log=True, kisa=True)
axs[1].set_yticks([15, 20, 30, 50, 70, 100]); axs[1].set_yticklabels([15, 20, 30, 50, 70, 100])
axs[1].yaxis.set_minor_formatter(plt.NullFormatter()); axs[1].tick_params(axis="y", which="minor", length=0)
axs[1].set_ylim(d.pay_cm.min() * 0.92, d.pay_cm.max() * 1.08)
w = 0.19
for j, ad in enumerate(YONT):
    br = [100 * d[(d.zorluk == z) & (d.yontem == ad)].basari.mean() for z in ZOR]
    x = np.arange(3) + (j - 1.5) * (w + 0.02)
    axs[2].bar(x, br, w, color=RENK[ad], edgecolor="white")
axs[2].set_ylim(0, 105); axs[2].set_xticks(range(3)); axs[2].set_xticklabels(ZOR)
axs[2].set_title("Görev başarısı"); axs[2].set_ylabel("Başarılı koşu [%]"); axs[2].grid(axis="x", visible=False)
fig.legend(handles=leg, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
kaydet(fig, "fig_basari", rect=(0, 0.08, 1, 1))

# ---------------------------------------------------------------- 8) istatistik ve ozet
satir = []
for z in ZOR:
    rl = d[(d.zorluk == z) & (d.yontem == ONER)].sort_values("seed")
    for ad in YONT[:3]:
        b = d[(d.zorluk == z) & (d.yontem == ad)].sort_values("seed")
        p_ = wilcoxon(rl.sure_s.values, b.sure_s.values).pvalue
        kaz = 100 * (b.sure_s.values - rl.sure_s.values).mean() / b.sure_s.values.mean()
        satir.append(dict(zorluk=z, karsi=ad, kazanc_yuzde=round(kaz, 2), p=p_,
                          dqn_daha_iyi=int((rl.sure_s.values < b.sure_s.values).sum())))
pd.DataFrame(satir).to_csv("wilcoxon.csv", index=False)
ozet = d.groupby(["zorluk", "yontem"]).agg(
    sure_ort=("sure_s", "mean"), sure_std=("sure_s", "std"), islem_ort=("islem_ms", "mean"),
    islem_std=("islem_ms", "std"), yol_ort=("yol_m", "mean"), donus_ort=("donus", "mean"),
    tekrar_ort=("tekrar_yuzde", "mean"), kapsama_ort=("kapsama_yuzde", "mean"),
    kapsama_min=("kapsama_yuzde", "min"), kapsama_butce=("kapsama_butce", "mean"),
    t90=("t90_s", "mean"), pay_ort=("engel_pay_ort_m", "mean"), pay_min=("govde_pay_m", "min"), lidar_min=("lidar_min_m", "min"),
    acil=("acil_durus", "sum"), carpisma=("carpisma", "sum"), basari=("basari", "mean"))
ozet.round(4).to_csv("ozet.csv")
print(ozet.round(2).to_string())
print(pd.DataFrame(satir).to_string())

# ---------------------------------------------------------------- 9) animasyon (LiDAR isinlari ile)
from matplotlib.animation import FuncAnimation, PillowWriter
fig, ax = plt.subplots(figsize=(4.8, 5.0))
harita(ax, occ)
iz, = ax.plot([], [], color="#257de0", lw=5.5, alpha=0.3, solid_capstyle="round")
isin, = ax.plot([], [], color="#d1242f", lw=0.4, alpha=0.6)
nok, = ax.plot([], [], ".", color="#d1242f", ms=2.5)
govde = Circle((0, 0), K.P["rBody"], fc="#ffffff", ec="#1a1a1a", lw=1.2, zorder=5)
ax.add_patch(govde)
yonc, = ax.plot([], [], color="#1a1a1a", lw=2, zorder=6)
bas = ax.set_title("")
adim = 80
kare = list(range(0, len(LG), adim)) + [len(LG) - 1]


def ciz(i):
    k = kare[i]
    iz.set_data(LG[:k + 1, 1], LG[:k + 1, 2])
    x, y, th = LG[k, 1:4]
    dd = lid.tara(x, y, th)
    a = th + lid.aci
    xs, ys = [], []
    for ai, di in zip(a[::2], dd[::2]):
        xs += [x, x + di * np.cos(ai), np.nan]; ys += [y, y + di * np.sin(ai), np.nan]
    isin.set_data(xs, ys)
    hx, hy = lid.noktalar(x, y, th, dd)
    nok.set_data(hx, hy)
    govde.center = (x, y)
    yonc.set_data([x, x + 0.3 * np.cos(th)], [y, y + 0.3 * np.sin(th)])
    bas.set_text(f"DQN-A* + LiDAR   t = {LG[k, 0]:.0f} s")
    return iz, isin, nok, govde, yonc, bas


an = FuncAnimation(fig, ciz, frames=len(kare), blit=False)
an.save(os.path.join(OUT, "animasyon_DQN_LiDAR_Orta.gif"), writer=PillowWriter(fps=20), dpi=75)
plt.close(fig)
print("grafikler tamam")
