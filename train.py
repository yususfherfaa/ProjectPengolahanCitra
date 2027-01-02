"""Melatih model KNN untuk klasifikasi tingkat kekeruhan air.

Kelompok 17 - Pengolahan Citra

Jalankan:
    python train.py            (foto asli dari dataset/)
    python train.py --sintetis (mode demo tanpa foto)
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from water_core import KELAS, buat_sintetis, ekstrak_fitur, proses, tambah_kondensasi
from dataset_utils import daftar_foto, baca_gambar, hash_dataset, kelompok_duplikat, miniatur_abu
from water_core import pilih_fitur
from config import MODE_SEGMENTASI, SUBSET_FITUR, FALLBACK_MAX, K_KANDIDAT_ASLI

MODEL_PATH = "model_kekeruhan.pkl"
SEED = 42


def skor_f1_macro(estimator, X, y):
    """Skor macro-F1 lintas versi scikit-learn."""
    prediksi = estimator.predict(X)
    return float(f1_score(y, prediksi, labels=KELAS, average="macro", zero_division=0))


def muat_foto_asli(data_dir, info=None):
    """Muat foto asli dari subfolder dataset/<kelas>/*.

    Returns
    -------
    tuple[list, np.ndarray]
        List gambar BGR dan numpy array label.
    """
    citra, label = [], []
    gagal = []
    dibaca = {k: 0 for k in KELAS}
    for item in daftar_foto(data_dir, hanya_aktif=True):
        k = item["kelas"]
        p = item["path"]
        im = baca_gambar(p)
        if im is not None:
            citra.append(im)
            label.append(k)
            dibaca[k] += 1
        else:
            gagal.append({"kelas": k, "file": os.path.basename(p)})
    if info is not None:
        info["gagal"] = gagal
        info["dibaca"] = dibaca
    if gagal:
        for info in gagal:
            print(f"Peringatan: gagal membaca {info['kelas']}/{info['file']}")
    for k in KELAS:
        print(f"{k}: {dibaca[k]} dibaca, {sum(1 for g in gagal if g['kelas'] == k)} gagal")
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


def cadangkan_model(path):
    """Cadangkan model lama ke backup_model dan pertahankan maksimal 10 file."""
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return None
    folder = os.path.join(os.path.dirname(path), "backup_model")
    os.makedirs(folder, exist_ok=True)
    sumber = "sumber"
    try:
        paket = joblib.load(path)
        sumber = str(paket.get("meta", {}).get("sumber", "sumber"))
    except Exception:
        sumber = "gagal-dibaca"
    nama = f"model_kekeruhan_{time.strftime('%Y%m%d_%H%M%S')}_{sumber}.pkl"
    tujuan = os.path.join(folder, nama)
    import shutil
    shutil.copy2(path, tujuan)
    backup = sorted(
        glob.glob(os.path.join(folder, "model_kekeruhan_*.pkl")),
        key=os.path.getmtime,
        reverse=True,
    )
    for lama in backup[10:]:
        os.remove(lama)
    return tujuan


def evaluasi_cv(X, y, groups, cfg, n_splits=5, n_ulang=20, embun=False):
    """Evaluasi repeated stratified-group K-Fold dengan pemilihan K di lapisan dalam."""
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    kandidat = list(cfg.get("k_kandidat", [3, 5, 7, 9, 11]))
    akurasi, f1 = [], []
    recall = {k: [] for k in KELAS}
    cm_total = np.zeros((len(KELAS), len(KELAS)), dtype=int)
    hitungan = {}

    for ulangan in range(n_ulang):
        cv_luar = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=SEED + ulangan
        )
        lipatan_luar = list(cv_luar.split(X, y, groups=groups))
        for indeks_latih, indeks_uji in lipatan_luar:
            X_latih, X_uji = X[indeks_latih], X[indeks_uji]
            y_latih, y_uji = y[indeks_latih], y[indeks_uji]
            g_latih = groups[indeks_latih]

            if embun:
                rng_embun = np.random.default_rng(SEED + ulangan)
                citra_sumber = cfg.get("citra")
                if citra_sumber is not None:
                    tambah_x = []
                    tambah_y = []
                    tambah_g = []
                    for posisi_asli, kelas in zip(indeks_latih, y_latih):
                        if kelas == "jernih":
                            foto_embun = tambah_kondensasi(citra_sumber[posisi_asli], rng_embun)
                            fitur_embun = ekstrak_fitur(proses(foto_embun)).reshape(1, -1)
                            subset = cfg.get("fitur")
                            if subset:
                                from water_core import pilih_fitur
                                fitur_embun = pilih_fitur(fitur_embun, subset)
                            tambah_x.append(fitur_embun[0])
                            tambah_y.append("jernih")
                            tambah_g.append(groups[posisi_asli])
                    if tambah_x:
                        X_latih = np.vstack([X_latih, np.asarray(tambah_x)])
                        y_latih = np.concatenate([y_latih, np.asarray(tambah_y)])
                        g_latih = np.concatenate([g_latih, np.asarray(tambah_g)])

            grup_kelas_terkecil = min(
                (np.sum(y_latih == k) for k in KELAS),
                default=1,
            )
            n_dalam = min(3, max(2, int(grup_kelas_terkecil)))
            cv_dalam = StratifiedGroupKFold(
                n_splits=n_dalam, shuffle=True, random_state=SEED + ulangan
            )
            lipatan_dalam = list(cv_dalam.split(X_latih, y_latih, groups=g_latih))
            skor_k = {}
            for k in [x for x in kandidat if x <= len(X_latih)]:
                model_k = make_pipeline(
                    StandardScaler(),
                    KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean"),
                )
                skor = cross_val_score(
                    model_k, X_latih, y_latih, cv=lipatan_dalam,
                    scoring=skor_f1_macro,
                )
                skor_k[k] = float(skor.mean())
            if not skor_k:
                skor_k = {1: 0.0}
            maksimum = max(skor_k.values())
            k = max(k for k, skor in skor_k.items() if skor == maksimum)
            hitungan[str(k)] = hitungan.get(str(k), 0) + 1

            model = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean"),
            )
            model.fit(X_latih, y_latih)
            pred = model.predict(X_uji)
            akurasi.append(float(np.mean(pred == y_uji)))
            f1.append(float(f1_score(y_uji, pred, labels=KELAS, average="macro", zero_division=0)))
            for i, kelas in enumerate(KELAS):
                mask = y_uji == kelas
                recall[kelas].append(float(np.mean(pred[mask] == kelas)) if mask.any() else 0.0)
                for j, pred_kelas in enumerate(KELAS):
                    cm_total[i, j] += int(np.sum(mask & (pred == pred_kelas)))

    mayoritas = float(max(np.mean(y == k) for k in KELAS))
    return {
        "akurasi_mean": float(np.mean(akurasi)),
        "akurasi_std": float(np.std(akurasi)),
        "f1_macro_mean": float(np.mean(f1)),
        "recall_per_kelas": {k: float(np.mean(v)) for k, v in recall.items()},
        "confusion_matrix_total": cm_total.tolist(),
        "k_terpilih_hitungan": hitungan,
        "baseline_mayoritas": mayoritas,
        "n_foto": int(len(y)),
        "n_grup": int(len(np.unique(groups))),
        "n_ulang": n_ulang,
    }


def latih(data_dir="dataset", sintetis=False, out=MODEL_PATH, cv=False, ulang=20, embun=True):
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
        groups = np.arange(len(label))
    else:
        info_baca = {}
        citra, label = muat_foto_asli(data_dir, info_baca)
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
        mini = [miniatur_abu(c) for c in citra]
        grup_citra = kelompok_duplikat(mini, ambang=0.5)
        groups = np.empty(len(citra), dtype=int)
        for nomor, grup in enumerate(grup_citra):
            groups[grup] = nomor

    # Ekstraksi fitur untuk semua citra
    X = np.array([ekstrak_fitur(proses(c)) for c in citra])
    if not sintetis:
        X = pilih_fitur(X, SUBSET_FITUR)

    # Pembagian data latih/uji sadar-grup; grup duplikat tidak boleh terpisah.
    if sintetis:
        from sklearn.model_selection import train_test_split
        indeks_latih, indeks_uji = train_test_split(
            np.arange(len(label)), test_size=0.2, stratify=label, random_state=SEED
        )
    else:
        cv_holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        lipatan_holdout = list(cv_holdout.split(X, label, groups=groups))
        indeks_latih, indeks_uji = lipatan_holdout[0]
        assert set(groups[indeks_latih]).isdisjoint(set(groups[indeks_uji]))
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
        fitur_embun = ekstrak_fitur(proses(foto_embun))
        if not sintetis:
            fitur_embun = pilih_fitur(fitur_embun.reshape(1, -1), SUBSET_FITUR)[0]
        fitur_latih.append(fitur_embun)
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

    k_daftar = [1, 3, 5, 7, 9, 11] if sintetis else K_KANDIDAT_ASLI
    k_calon = [k for k in k_daftar if k <= n_min_lipatan]
    if not k_calon:
        k_calon = [1]

    skor = {}
    for k in k_calon:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance"))
        skor[k] = float(cross_val_score(m, X_tr, y_tr, cv=lipatan).mean())

    maksimum_skor = max(skor.values())
    k_best = max(k for k, nilai in skor.items() if nilai == maksimum_skor)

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
        (pilih_fitur(
            ekstrak_fitur(proses(tambah_kondensasi(citra[indeks_uji[i]], rng_embun))).reshape(1, -1),
            SUBSET_FITUR,
        )[0] if not sintetis else ekstrak_fitur(
            proses(tambah_kondensasi(citra[indeks_uji[i]], rng_embun))
        ))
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
    import cv2
    import sklearn
    try:
        import streamlit
        versi_streamlit = streamlit.__version__
    except Exception:
        versi_streamlit = None
    meta["versi"] = {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "streamlit": versi_streamlit,
    }
    daftar_aktif = daftar_foto(data_dir, hanya_aktif=True) if not sintetis else []
    meta["n_foto"] = len(daftar_aktif)
    meta["n_per_kelas"] = {
        k: sum(1 for item in daftar_aktif if item["kelas"] == k)
        for k in KELAS
    } if daftar_aktif else {k: int((label == k).sum()) for k in KELAS}
    meta["hash_dataset"] = hash_dataset(daftar_aktif) if daftar_aktif else None
    meta["mode_segmentasi"] = "otsu" if not sintetis else "sintetis"
    meta["fitur"] = SUBSET_FITUR if not sintetis else "semua17"
    meta["k_kandidat"] = k_daftar
    try:
        meta["dibuat_dengan_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        meta["dibuat_dengan_commit"] = None
    if cv and not sintetis:
        ringkasan_cv = evaluasi_cv(
            X, label, groups, {
                "k_kandidat": k_daftar,
                "citra": citra,
                "fitur": None if sintetis else SUBSET_FITUR,
            },
            n_ulang=ulang, embun=embun,
        )
        meta["cv"] = ringkasan_cv
        with open("hasil_cv.json", "w", encoding="utf-8") as f:
            json.dump(ringkasan_cv, f, ensure_ascii=False, indent=2)

    cadangan = cadangkan_model(out)
    meta["lokasi_backup"] = cadangan
    joblib.dump({"model": model, "meta": meta}, out)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Latih model KNN deteksi kekeruhan air.")
    ap.add_argument("--sintetis", action="store_true", help="Gunakan data sintetis untuk demo")
    ap.add_argument("--data", default="dataset", help="Path direktori dataset foto")
    ap.add_argument("--cv", action="store_true", help="Jalankan repeated nested CV untuk foto asli")
    ap.add_argument("--ulang", type=int, default=20, help="Jumlah repeat repeated CV")
    embun_group = ap.add_mutually_exclusive_group()
    embun_group.add_argument("--embun", dest="embun", action="store_true", help="Aktifkan evaluasi embun")
    embun_group.add_argument("--tanpa-embun", dest="embun", action="store_false", help="Tanpa evaluasi embun")
    ap.set_defaults(embun=True)
    a = ap.parse_args()

    meta = latih(
        data_dir=a.data, sintetis=a.sintetis,
        cv=a.cv or not a.sintetis, ulang=a.ulang, embun=a.embun,
    )
    print(f"Sumber data : {meta['sumber']}")
    print(f"K terbaik   : {meta['k']}")
    print(f"Akurasi uji : {meta['akurasi'] * 100:.2f}%")
    print(f"Air jernih berembun terdeteksi jernih: {meta['akurasi_embun_jernih'] * 100:.2f}%")
    print(f"Data latih  : {meta['n_latih']} | Data uji: {meta['n_uji']}")
    print()
    print(meta["laporan"])
    print("Model berhasil disimpan ke:", MODEL_PATH)
