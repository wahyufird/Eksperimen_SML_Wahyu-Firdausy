# Eksperimen_SML_Wahyu-Firdausy

Kriteria 1 - Eksperimen & Automasi Preprocessing (proyek Membangun Sistem Machine Learning).

## Dataset
Breast Cancer Wisconsin (Diagnostic) - 569 sampel, 30 fitur, klasifikasi biner.

## Struktur
- `breastcancer_raw.csv` — dataset mentah.
- `preprocessing/Eksperimen_Wahyu-Firdausy.ipynb` — notebook eksperimen (data loading, EDA, preprocessing).
- `preprocessing/automate_Wahyu-Firdausy.py` — skrip otomatisasi preprocessing.
- `preprocessing/breastcancer_preprocessing/` — dataset hasil preprocessing (siap dilatih).
- `.github/workflows/preprocess.yml` — GitHub Actions untuk menjalankan preprocessing otomatis.

## Menjalankan preprocessing lokal
```bash
cd preprocessing
python "automate_Wahyu-Firdausy.py" --input ../breastcancer_raw.csv --output breastcancer_preprocessing/breastcancer_preprocessing.csv
```
