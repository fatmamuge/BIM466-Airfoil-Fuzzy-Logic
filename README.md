# BIM466 — Airfoil Fuzzy Logic

Airfoil Self-Noise veri kümesini kullanarak kanat profillerinin ürettiği ses basınç seviyesini bulanık çıkarım sistemleriyle tahmin eden BIM466 projesi. Mamdani ve Sugeno modelleri uygulanır; ayrıca birinci dereceden Sugeno modeli ve modelleri karşılaştırmaya yönelik araçlar bulunur.

## Problem ve veri

Modelin hedefi `Sound_pressure_level` (ses basınç seviyesi, dB) değerini tahmin etmektir. Kullanılan üç girdi:

- `Frequency` — frekans
- `Angle_of_attack` — hücum açısı
- `Free_stream_velocity` — serbest akış hızı

Ham veri `data/raw/airfoil_self_noise.dat` dosyasındadır. Ön işleme betiği yinelenen satırları temizler, veriyi sabit `42` tohumuyla eğitim (%70) ve test (%30) kümelerine ayırır ve üyelik fonksiyonları için konfigürasyon üretir.

## Depo yapısı

```text
.
├── data/
│   ├── raw/                 # Ham Airfoil Self-Noise verisi
│   └── processed/           # Eğitim/test CSV'leri ve üyelik fonksiyonu ayarları
├── figures/                 # Veri inceleme ve model grafikleri
├── report/                  # Proje raporu dosyaları için
└── src/
    ├── data/                # Veri ön işleme
    ├── mamdani/              # Mamdani modeli, kurallar ve değerlendirme
    ├── sugeno/               # Sugeno modelleri, doğrulama ve değerlendirme
    ├── sugeno_first_order/   # Birinci dereceden Sugeno modeli
    └── comparison/           # Model karşılaştırma araçları
```

## Kurulum

Python 3 ve `pip` gereklidir. Depo kök dizininde sanal ortam oluşturup gerekli paketleri yükleyin:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install numpy pandas scikit-learn matplotlib seaborn
```

## Çalıştırma

Komutları depo kök dizininden çalıştırın. Önce veriyi hazırlayın:

```bash
python src/data/preprocess.py
```

Bu adım `data/processed/train.csv`, `data/processed/test.csv` ve `data/processed/mf_config.json` dosyalarını ve `figures/` altındaki veri görsellerini üretir.

Mamdani modelinin kurallarını oluşturup test kümesinde değerlendirin:

```bash
python src/mamdani/build_rules.py
python src/mamdani/mamdani_evaluate.py
```

Sugeno modelinin kurallarını üretip çapraz doğrulama sürecini çalıştırın:

```bash
python src/sugeno/build_sugeno_rules.py
python src/sugeno/sugeno_validation.py
```

Birinci dereceden Sugeno modeli için eğitim ve değerlendirme betikleri `src/sugeno_first_order/` altındadır. Değerlendirme betiği, model eğitildikten sonra `--final` seçeneğiyle çalıştırılır:

```bash
python src/sugeno_first_order/first_order_train.py
python src/sugeno_first_order/first_order_evaluation.py --final
```

Model tahminleri, metrikler ve grafikler ilgili model klasörlerine veya `figures/` altına kaydedilir. Modelleri karşılaştırma betiği, Mamdani ve Sugeno test tahmin dosyalarının önceden üretilmiş olmasını bekler:

```bash
python src/comparison/compare_systems.py
```

## Değerlendirme

Modellerin başarımı test kümesinde MAE, RMSE ve R² metrikleriyle incelenir. Değerlendirme betikleri ayrıca tahmin sürelerini ve tahmin artıklarını raporlar; karşılaştırma betiği ortak test örneklerini kullanarak sonuç tabloları oluşturur.
