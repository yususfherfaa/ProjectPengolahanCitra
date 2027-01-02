"""Eksperimen terkontrol segmentasi, fitur, embun, dan K."""
import argparse
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_utils import baca_gambar, kelompok_duplikat, miniatur_abu
from water_core import KELAS, ekstrak_fitur, pilih_fitur, proses, tambah_kondensasi

SEED = 42


def muat_gambar(dataset_dir="dataset"):
    citra, label = [], []
    for kelas in KELAS:
        for path in sorted(glob.glob(os.path.join(dataset_dir, kelas, "*"))):
            if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                img = baca_gambar(path)
                if img is not None:
                    citra.append(img)
                    label.append(kelas)
    return citra, np.asarray(label)


def evaluasi_konfigurasi(X, y, groups, k=7, n_ulang=5):
    akurasi, f1 = [], []
    recall = {kelas: [] for kelas in KELAS}
    for ulangan in range(n_ulang):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + ulangan)
        for idx_latih, idx_uji in cv.split(X, y, groups=groups):
            model = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean"),
            )
            model.fit(X[idx_latih], y[idx_latih])
            pred = model.predict(X[idx_uji])
            akurasi.append(float(np.mean(pred == y[idx_uji])))
            f1.append(float(f1_score(y[idx_uji], pred, labels=KELAS, average="macro", zero_division=0)))
            for kelas in KELAS:
                mask = y[idx_uji] == kelas
                recall[kelas].append(float(np.mean(pred[mask] == kelas)) if mask.any() else 0.0)
    return (
        float(np.mean(akurasi)), float(np.std(akurasi)), float(np.mean(f1)),
        {kelas: float(np.mean(nilai)) for kelas, nilai in recall.items()},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulang", type=int, default=20)
    parser.add_argument("--cepat", action="store_true")
    args = parser.parse_args()
    n_ulang = 5 if args.cepat else args.ulang

    citra, y = muat_gambar()
    mini = [miniatur_abu(img) for img in citra]
    grup = kelompok_duplikat(mini, 0.5)
    groups = np.empty(len(citra), dtype=int)
    for nomor, anggota in enumerate(grup):
        groups[anggota] = nomor

    hasil = []
    fitur_nama = ["semua17", "tanpa_sobel", "rgb6", "hsv6", "rgb_hsv12", "tambahan3"]
    segmentasi = {"otsu": ("otsu", None), "roi50": ("roi", None), "penuh": ("penuh", None)}
    for mode_nama, (mode, roi) in segmentasi.items():
        X17 = np.asarray([
            ekstrak_fitur(proses(img, mode=mode, roi_persen=50 if mode == "roi" else 50))
            for img in citra
        ])
        for nama in fitur_nama:
            X = pilih_fitur(X17, nama)
            acc, std, f1, recall = evaluasi_konfigurasi(X, y, groups, k=7, n_ulang=n_ulang)
            hasil.append({
                "kelompok": "segmentasi-fitur", "varian": f"{mode_nama}-{nama}",
                "n_foto": len(y), "akurasi_mean": acc, "akurasi_std": std,
                "f1_macro": f1, "recall_jernih": recall["jernih"],
                "recall_agak_keruh": recall["agak_keruh"], "recall_keruh": recall["keruh"],
            })

    X17 = np.asarray([ekstrak_fitur(proses(img)) for img in citra])
    for fallback in (0.95, 0.90, 0.85):
        X17_fallback = np.asarray([
            ekstrak_fitur(proses(img, fallback_max=fallback)) for img in citra
        ])
        acc, std, f1, recall = evaluasi_konfigurasi(X17_fallback, y, groups, k=7, n_ulang=n_ulang)
        hasil.append({
            "kelompok": "fallback", "varian": f"fallback_max={fallback}",
            "n_foto": len(y), "akurasi_mean": acc, "akurasi_std": std,
            "f1_macro": f1, "recall_jernih": recall["jernih"],
            "recall_agak_keruh": recall["agak_keruh"], "recall_keruh": recall["keruh"],
        })

    for k in (1, 3, 5, 7, 9, 11):
        acc, std, f1, recall = evaluasi_konfigurasi(X17, y, groups, k=k, n_ulang=n_ulang)
        hasil.append({
            "kelompok": "K", "varian": f"K={k}", "n_foto": len(y),
            "akurasi_mean": acc, "akurasi_std": std, "f1_macro": f1,
            "recall_jernih": recall["jernih"], "recall_agak_keruh": recall["agak_keruh"],
            "recall_keruh": recall["keruh"],
        })

    df = pd.DataFrame(hasil)
    baseline = df[df["varian"] == "otsu-semua17"]["f1_macro"].iloc[0]
    std_baseline = df[df["varian"] == "otsu-semua17"]["akurasi_std"].iloc[0]
    df["selisih_terhadap_baseline_stds"] = (
        (df["f1_macro"] - baseline) / max(std_baseline, 1e-9)
    )
    df.to_csv("hasil_eksperimen.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(df)), df["f1_macro"], yerr=df["akurasi_std"], capsize=3)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["varian"], rotation=75, ha="right", fontsize=8)
    ax.set_ylabel("F1 macro")
    ax.set_title("Hasil eksperimen terkontrol")
    fig.tight_layout()
    fig.savefig("hasil_eksperimen.png", dpi=150)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
