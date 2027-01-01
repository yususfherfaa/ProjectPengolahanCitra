"""Melatih model KNN untuk klasifikasi tingkat kekeruhan air.

Kelompok 17 - Pengolahan Citra

Jalankan:
    python train.py            (foto asli dari dataset/)
    python train.py --sintetis (mode demo tanpa foto)
"""
import argparse
import glob
import os
import time

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from water_core import KELAS, buat_sintetis, ekstrak_fitur, proses, tambah_kondensasi

MODEL_PATH = "model_kekeruhan.pkl"
SEED = 42


def muat_foto_asli(data_dir):
    """Muat foto asli dari subfolder dataset/<kelas>/*.

    Returns
    -------
    tuple[list, np.ndarray]
        List gambar BGR dan numpy array label.
    """
    citra, label = [], []
    for k in KELAS:
        folder = os.path.join(data_dir, k)
        if not os.path.isdir(folder):
            continue
        pola = os.path.join(folder, "*")
        for p in sorted(glob.glob(pola)):
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                im = cv2.imread(p)
                if im is not None:
                    citra.append(im)
                    label.append(k)
    return citra, np.array(label)


def muat_sintetis(n=150):
    """Buat data sintetis realistis untuk demo mandiri (150 per kelas).

    Returns
    -------
    tuple[list, np.ndarray]
        List gambar BGR dan numpy array label.
    """
    rng = np.random.default_rng(SEED)
    citra, label = [], []
    for k in KELAS:
        for _ in range(n):
            citra.append(buat_sintetis(k, rng))
            label.append(k)
    return citra, np.array(label)


def latih(data_dir="dataset", sintetis=False, out=MODEL_PATH):
    """Latih model KNN dengan fitur warna, kontras, dan ketajaman.

    Parameters
    ----------
    data_dir : str
        Direktori dataset foto asli.
    sintetis : bool
        True jika ingin menggunakan data sintetis untuk demo.
    out : str
        Path penyimpanan file model (.pkl).

    Returns
    -------
    dict
        Metadata evaluasi model.
    """
    if sintetis:
        citra, label = muat_sintetis()
        sumber = "sintetis"
    else:
        citra, label = muat_foto_asli(data_dir)
        sumber = "asli"
        if len(label) == 0:
            raise ValueError(
                f"Folder '{data_dir}' masih kosong. "
                "Tambahkan foto ke dataset/jernih, dataset/agak_keruh, dan dataset/keruh, "
                "atau gunakan opsi --sintetis untuk demo."
            )
        kurang = [k for k in KELAS if (label == k).sum() < 5]
        if kurang:
            raise ValueError(
                f"Foto pada kelas {kurang} kurang dari 5 di folder '{data_dir}'. "
                "Tambahkan foto terlebih dahulu atau pakai --sintetis."
            )

    # Ekstraksi fitur untuk semua citra
    X = np.array([ekstrak_fitur(proses(c)) for c in citra])

    # Pembagian data latih (80%) dan data uji (20%)
    indeks_latih, indeks_uji = train_test_split(
        np.arange(len(label)), test_size=0.2, stratify=label, random_state=SEED
    )
    X_tr_asli, X_te = X[indeks_latih], X[indeks_uji]
    y_tr_asli, y_te = label[indeks_latih], label[indeks_uji]

    # Tambahkan embun hanya pada data latih agar foto uji tetap independen.
    rng_embun = np.random.default_rng(SEED + 1)
    fitur_latih = [*X_tr_asli]
    label_latih = list(y_tr_asli)
    grup_latih = list(range(len(y_tr_asli)))
    indeks_jernih_latih = [
        i for i, kelas in enumerate(y_tr_asli) if kelas == "jernih"
    ]
    for i in indeks_jernih_latih:
        foto_embun = tambah_kondensasi(citra[indeks_latih[i]], rng_embun)
        fitur_latih.append(ekstrak_fitur(proses(foto_embun)))
        label_latih.append("jernih")
        grup_latih.append(i)

    X_tr = np.asarray(fitur_latih)
    y_tr = np.asarray(label_latih)
    grup_latih = np.asarray(grup_latih)

    # Cross-validation adaptif untuk mencari nilai K terbaik
    n_min = int(min((y_tr_asli == k).sum() for k in KELAS))
    n_folds = min(5, max(2, n_min))
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    lipatan = list(cv.split(X_tr, y_tr, groups=grup_latih))
    n_min_lipatan = min(len(indeks) for indeks, _ in lipatan)

    k_calon = [k for k in [1, 3, 5, 7, 9, 11] if k <= n_min_lipatan]
    if not k_calon:
        k_calon = [1]

    skor = {}
    for k in k_calon:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance"))
        skor[k] = float(cross_val_score(m, X_tr, y_tr, cv=lipatan).mean())

    k_best = max(skor, key=skor.get)

    # Latih model final dengan K terbaik
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k_best, weights="distance", metric="euclidean"),
    )
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    indeks_jernih_uji = [
        i for i, kelas in enumerate(y_te) if kelas == "jernih"
    ]
    X_uji_embun = np.asarray([
        ekstrak_fitur(
            proses(tambah_kondensasi(citra[indeks_uji[i]], rng_embun))
        )
        for i in indeks_jernih_uji
    ])
    prediksi_embun = model.predict(X_uji_embun)
    akurasi_embun_jernih = float(np.mean(prediksi_embun == "jernih"))

    meta = dict(
        sumber=sumber,
        k=k_best,
        n_latih=len(X_tr),
        n_uji=len(X_te),
        akurasi=float(accuracy_score(y_te, pred)),
        akurasi_embun_jernih=akurasi_embun_jernih,
        n_uji_embun=len(X_uji_embun),
        cm=confusion_matrix(y_te, pred, labels=KELAS).tolist(),
        laporan=classification_report(y_te, pred, labels=KELAS, digits=3, zero_division=0),
        waktu=time.strftime("%Y-%m-%d %H:%M:%S"),
    )

    joblib.dump({"model": model, "meta": meta}, out)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Latih model KNN deteksi kekeruhan air.")
    ap.add_argument("--sintetis", action="store_true", help="Gunakan data sintetis untuk demo")
    ap.add_argument("--data", default="dataset", help="Path direktori dataset foto")
    a = ap.parse_args()

    meta = latih(data_dir=a.data, sintetis=a.sintetis)
    print(f"Sumber data : {meta['sumber']}")
    print(f"K terbaik   : {meta['k']}")
    print(f"Akurasi uji : {meta['akurasi'] * 100:.2f}%")
    print(f"Air jernih berembun terdeteksi jernih: {meta['akurasi_embun_jernih'] * 100:.2f}%")
    print(f"Data latih  : {meta['n_latih']} | Data uji: {meta['n_uji']}")
    print()
    print(meta["laporan"])
    print("Model berhasil disimpan ke:", MODEL_PATH)
