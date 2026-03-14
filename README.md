# Takım Ömrü Tahmin Projesi (Machine Learning)

Bu proje, üretim süreçlerinde **kesici takım ömrünü (dakika)** tahmin etmek için başlangıç seviyesinde bir machine learning akışı sunar.

## Proje hedefi
- Girdi üretim parametrelerinden takım ömrünü tahmin etmek
- Temel bir model (Random Forest Regressor) ile hızlı baseline oluşturmak
- Eğitim çıktısı ve metrikleri dosyaya kaydetmek

## Özellikler
- Sentetik veri üretimi (`src/data.py`)
- Ön işleme + model pipeline (`src/model.py`)
- Uçtan uca eğitim scripti (`src/train.py`)
- Modelin `artifacts/` klasörüne kaydı

## Kurulum
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Eğitim
```bash
python -m src.train --samples 1500 --model-out artifacts/model.joblib --metrics-out artifacts/metrics.json
```

Örnek çıktı:
- `artifacts/model.joblib`
- `artifacts/metrics.json`

## Kullanılan özellikler
- `cutting_speed_m_min` (kesme hızı)
- `feed_mm_rev` (ilerleme)
- `depth_of_cut_mm` (talaş derinliği)
- `material_hardness_hb` (malzeme sertliği)
- `coolant_type` (kuru / emülsiyon / yağ)
- `tool_material` (HSS / carbide / ceramic)

## Sonraki adımlar
1. Sentetik veri yerine gerçek üretim verisi bağlayın.
2. Zaman temelli validasyon ve drift takibi ekleyin.
3. Hiperparametre optimizasyonu yapın (`Optuna` / `GridSearchCV`).
4. API katmanı (FastAPI) ile online tahmin servisi ekleyin.
