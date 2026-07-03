"""
automate_Wahyu-Firdausy.py
==========================
Automasi data preprocessing untuk proyek "Membangun Sistem Machine Learning".

Skrip ini merupakan hasil konversi dari langkah-langkah eksperimen pada
notebook `Eksperimen_Wahyu-Firdausy.ipynb`. Fungsinya membaca dataset mentah
(raw), melakukan pembersihan + transformasi, lalu mengembalikan / menyimpan
dataset yang sudah siap dilatih.

Cara pakai (CLI):
    python automate_Wahyu-Firdausy.py \
        --input ../breastcancer_raw.csv \
        --output diabetes_preprocessing/breastcancer_preprocessing.csv

Atau import sebagai modul:
    from automate_Wahyu_Firdausy import preprocess_data
    df_clean = preprocess_data("breastcancer_raw.csv")
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "target"
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data: hapus duplikat, tangani missing value, buang outlier ekstrem."""
    df = df.copy()

    # 1) Hapus baris duplikat
    df = df.drop_duplicates().reset_index(drop=True)

    # 2) Tangani missing value (isi dengan median tiap kolom numerik)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # 3) Penanganan outlier pada fitur (metode IQR capping / winsorizing)
    feature_cols = [c for c in numeric_cols if c != TARGET_COLUMN]
    for col in feature_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def scale_features(df: pd.DataFrame):
    """Standarisasi fitur numerik (mean=0, std=1). Target tidak di-scale."""
    df = df.copy()
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df, scaler


def preprocess_data(input_path: str, save_path: str | None = None) -> pd.DataFrame:
    """
    Pipeline preprocessing lengkap (loading -> cleaning -> scaling).

    Parameters
    ----------
    input_path : str
        Lokasi file CSV mentah.
    save_path : str, optional
        Jika diisi, dataset hasil preprocessing disimpan ke path tersebut.

    Returns
    -------
    pandas.DataFrame
        Dataset yang sudah bersih dan siap dilatih.
    """
    df = load_data(input_path)
    df = clean_data(df)
    df, _ = scale_features(df)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        df.to_csv(save_path, index=False)
        print(f"[OK] Dataset hasil preprocessing disimpan ke: {save_path}")
        print(f"     Shape akhir: {df.shape}")

    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Membagi dataset menjadi train dan test set (opsional, dipakai saat modelling)."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def main():
    parser = argparse.ArgumentParser(description="Automasi preprocessing dataset MSML.")
    parser.add_argument(
        "--input",
        default="../breastcancer_raw.csv",
        help="Path file CSV mentah.",
    )
    parser.add_argument(
        "--output",
        default="breastcancer_preprocessing/breastcancer_preprocessing.csv",
        help="Path penyimpanan dataset hasil preprocessing.",
    )
    args = parser.parse_args()

    df_clean = preprocess_data(args.input, save_path=args.output)
    print(df_clean.head())


if __name__ == "__main__":
    main()
