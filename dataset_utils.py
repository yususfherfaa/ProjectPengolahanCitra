"""Utilitas dataset non-destruktif dan aman untuk path Windows."""
import csv
import glob
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from water_core import KELAS

METADATA_COL = [
    "file", "kelas", "asal", "diambil_sendiri",
    "sumber_atau_atribusi", "lisensi", "gunakan", "catatan",
]


def baca_gambar(path):
    """Baca gambar dari path Windows, termasuk path dengan karakter non-ASCII."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def asal_foto(nama):
    return "zenodo" if "zenodo" in str(nama).lower() else "lokal"


def metadata_path(dataset_dir="dataset"):
    return os.path.join(dataset_dir, "metadata.csv")


def pastikan_metadata(dataset_dir="dataset"):
    """Buat metadata dasar bila belum ada; tidak menebak sumber atau atribusi lokal."""
    path = metadata_path(dataset_dir)
    if os.path.exists(path):
        return path
    os.makedirs(dataset_dir, exist_ok=True)
    rows = []
    for kelas in KELAS:
        for nama in sorted(glob.glob(os.path.join(dataset_dir, kelas, "*"))):
            if nama.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                file = os.path.basename(nama)
                asal = asal_foto(file)
                rows.append({
                    "file": file,
                    "kelas": kelas,
                    "asal": asal,
                    "diambil_sendiri": "",
                    "sumber_atau_atribusi": "Zenodo (lihat dataset/ATTRIBUTION.md)" if asal == "zenodo" else "",
                    "lisensi": "CC BY 4.0" if asal == "zenodo" else "",
                    "gunakan": "ya",
                    "catatan": "",
                })
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COL)
        writer.writeheader()
        writer.writerows(rows)
    return path


def daftar_foto(dataset_dir="dataset", hanya_aktif=True):
    """Daftar foto beserta status penggunaan metadata."""
    pastikan_metadata(dataset_dir)
    path = metadata_path(dataset_dir)
    metadata = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            metadata[(row["kelas"], row["file"])] = row

    daftar = []
    for kelas in KELAS:
        folder = os.path.join(dataset_dir, kelas)
        if not os.path.isdir(folder):
            continue
        for nama in sorted(glob.glob(os.path.join(folder, "*"))):
            if not nama.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            file = os.path.basename(nama)
            row = metadata.get((kelas, file))
            if row is None:
                print(f"Peringatan: foto tanpa metadata dianggap gunakan='ya': {file}")
                gunakan = "ya"
                asal = asal_foto(file)
            else:
                gunakan = str(row.get("gunakan", "ya")).strip().lower()
                asal = row.get("asal", asal_foto(file))
            if hanya_aktif and gunakan == "tidak":
                continue
            daftar.append({
                "path": nama, "kelas": kelas, "file": file,
                "asal": asal, "gunakan": gunakan,
            })
    return daftar


def miniatur_abu(bgr):
    """Ubah citra menjadi miniatur grayscale float32 64x64."""
    abu = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    abu = cv2.resize(abu, (64, 64), interpolation=cv2.INTER_AREA)
    return abu.astype(np.float32)


def kelompok_duplikat(miniaturs, ambang=0.5):
    """Kelompokkan miniatur dengan union-find bila rata-rata selisih < ambang."""
    n = len(miniaturs)
    parent = list(range(n))

    def cari(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def gabung(i, j):
        a, b = cari(i), cari(j)
        if a != b:
            parent[b] = a

    for i in range(n):
        for j in range(i):
            selisih = float(np.mean(np.abs(miniaturs[i] - miniaturs[j])))
            if selisih < ambang:
                gabung(i, j)

    grup = {}
    for i in range(n):
        grup.setdefault(cari(i), []).append(i)
    return np.asarray([np.asarray(v, dtype=int) for v in grup.values()], dtype=object)


def cari_duplikat(bgr, dataset_dir="dataset", ambang=0.5):
    """Cari foto yang sama dengan citra baru terhadap semua kelas aktif."""
    mini = miniatur_abu(bgr)
    hasil = []
    for item in daftar_foto(dataset_dir, hanya_aktif=True):
        lama = baca_gambar(item["path"])
        if lama is None:
            continue
        selisih = float(np.mean(np.abs(mini - miniatur_abu(lama))))
        if selisih < ambang:
            hasil.append((item["path"], selisih))
    return hasil


def simpan_foto(bgr, kelas, dataset_dir="dataset", sumber="aplikasi"):
    """Simpan JPEG aman Windows dan tambahkan baris metadata."""
    if kelas not in KELAS:
        raise ValueError("Label kelas tidak valid")
    duplikat = cari_duplikat(bgr, dataset_dir)
    if duplikat:
        nama = os.path.basename(duplikat[0][0])
        raise ValueError(f"Foto duplikat ditolak; sudah ada sebagai: {nama}")

    folder = os.path.join(dataset_dir, kelas)
    os.makedirs(folder, exist_ok=True)
    nama_file = f"foto_{hashlib.md5(bgr.tobytes()).hexdigest()[:12]}_{len(os.listdir(folder)) + 1}.jpg"
    path = os.path.join(folder, nama_file)
    ok, encoded = cv2.imencode(".jpg", bgr)
    if not ok:
        raise IOError("Gagal meng-encode foto sebagai JPEG")
    encoded.tofile(path)

    path_meta = pastikan_metadata(dataset_dir)
    row = {
        "file": nama_file, "kelas": kelas, "asal": "lokal",
        "diambil_sendiri": "", "sumber_atau_atribusi": sumber,
        "lisensi": "", "gunakan": "ya", "catatan": "",
    }
    with open(path_meta, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=METADATA_COL).writerow(row)
    return path


def hash_dataset(daftar):
    """Buat MD5 dari kelas/nama/ukuran foto aktif."""
    teks = []
    for item in sorted(daftar, key=lambda x: (x["kelas"], x["file"])):
        ukuran = os.path.getsize(item["path"])
        teks.append(f"{item['kelas']}/{item['file']}:{ukuran}")
    return hashlib.md5("\n".join(teks).encode("utf-8")).hexdigest()
