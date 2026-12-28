# DQN-A*: 2B LiDAR'lı mobil robot için kapsama yol planlaması

MKT5082 Mobil Robotlar ve Uygulamaları – final ödevi, Bursa Teknik Üniversitesi, 2026/2027 Güz.

Diferansiyel sürüşlü bir robot (R = 0.1 m, L = 0.5 m), birbirinden ayrık statik engeller içeren 18 × 18 m'lik
bir alanın tamamını tarar. Bir sonraki hücreyi bir Double/Dueling DQN seçer; çıkmaz sokaklarda A* devreye girer.
Ağ, gösterimlerle eğitilmiştir (DQfD) ve tamamen NumPy ile yazılmıştır.

![DQN-A* ve LiDAR benzetimi](figures/animasyon_DQN_LiDAR_Orta.gif)

## Haritalar

Üç zorluk seviyesi vardır: %10, %18 ve %25 engel. Engeller 16 farklı biçimdedir (kare, dikdörtgen, duvar, L, T, U,
Z, artı). Aralarında ve duvarla aralarında her zaman en az 0.6 m boşluk vardır, yani hiçbir engel birleşmez.

![Haritalar](figures/fig_haritalar.png)

## Sonuçlar

Ortalama kapsama süresi [s], her zorlukta 100 test haritası. Tüm koşular başarılı ve çarpışmasızdır.

| Ortam | BA* | STC-A* | Açgözlü-A* | **DQN-A*** | Öğretmen (doğrusal, CEM) |
|---|---|---|---|---|---|
| Kolay | 1680.1 | 1851.2 | 1676.6 | **1615.8** | 1614.7 |
| Orta | 1912.9 | 1889.2 | 1827.6 | **1766.4** | 1766.8 |
| Zor | 2029.7 | 1918.2 | 1897.7 | **1850.7** | 1848.7 |

DQN-A* üç klasik yöntemden de hızlıdır (Wilcoxon, p < 1e-10). Gösterimleri üreten öğretmen politikayla arasında
anlamlı fark yoktur (p ≥ 0.49). Testlerde ön-eğitimin 35 000. adımındaki ağırlıklar (tohum 1) kullanılmıştır;
çevrimiçi ince ayar bu tohumda ek kazanç sağlamamıştır.

Not: STC-A*'da kapsayan ağaç çevrimi serbest hücrelerin ortalama %83'ünü (Kolay), %22'sini (Orta) ve %4'ünü (Zor)
kapsar; kalan hücreler Açgözlü-A* kuralıyla tamamlanır.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt

# Hazır ağırlıklarla sonuçları yeniden üretme
python3 deney.py 100           # 1200 koşu -> sonuclar.csv, egriler.pkl
python3 islem_suresi.py        # planlama sürelerini tek süreçte ölçer
python3 ogretmen_deneyi.py     # öğretmen karşılaştırması -> ogretmen_test.csv
python3 grafikler.py           # figures/, ozet.csv, wilcoxon.csv

# (İsteğe bağlı) her şeyi baştan eğitip çalıştırma, 2 çekirdekte yaklaşık 1.5 saat
python3 hepsi.py
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `kapsama.py` | Harita üretimi, A*, BA*, STC-A*, Açgözlü-A*, LiDAR modeli, robot kinematiği, Pure Pursuit, güvenlik katmanı |
| `dqn.py` | Kapsama ortamı (MDP), ödül fonksiyonu, 136 boyutlu gözlem, Dueling MLP, Adam |
| `egit.py` | Öğretmen politikanın CEM ile eğitimi |
| `egit_dqfd.py` | Asıl eğitim: gösterim toplama, ön-eğitim, ince ayar |
| `egit_dqn.py` | Sıfırdan DQN eğitimi (ablasyon; sonuçları `ablasyon/`) |
| `deney.py`, `islem_suresi.py`, `ogretmen_deneyi.py` | Test deneyleri |
| `grafikler.py` | Şekiller ve istatistikler |
