"""Audit dataset non-destruktif."""
import argparse
import csv
import hashlib
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_utils import asal_foto, baca_gambar, daftar_foto, kelompok_duplikat, miniatur_abu
from water_core import KELAS, proses


def buat_grid(items, kelas):
    thumbnails = []
    for nomor, item in enumerate(items, 1):
        img = baca_gambar(item["path"])
        if img is None:
            continue
        p = proses(img)
        thumb_asli = cv2.resize(img, (240, 240), interpolation=cv2.INTER_AREA)
        mask_240 = cv2.resize(p["mask"], (240, 240), interpolation=cv2.INTER_NEAREST)
        mask_rgb = cv2.cvtColor(mask_240, cv2.COLOR_GRAY2BGR)
        gabung = np.hstack([thumb_asli, mask_rgb])
        label = f"{nomor}: {item['file']}"
        cv2.putText(gabung, label[:48], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        thumbnails.append(gabung)
    if not thumbnails:
        return
    lebar = 480
    rows = [np.hstack(thumbnails[i:i + 2]) for i in range(0, len(thumbnails), 2)]
    width = max(row.shape[1] for row in rows)
    padded = [cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT) for row in rows]
    grid = np.vstack(padded)
    encoded = cv2.imencode(".jpg", grid)[1]
    encoded.tofile(os.path.join("dataset", f"audit_kontak_{kelas}.jpg"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pindahkan-duplikat", action="store_true")
    parser.add_argument("--ya", action="store_true")
    args = parser.parse_args()

    items = daftar_foto("dataset", hanya_aktif=True)
    mini = [miniatur_abu(baca_gambar(item["path"])) for item in items]
    grup = kelompok_duplikat(mini, ambang=0.5)
    grup_map = {}
    for nomor, anggota in enumerate(grup):
        for i in anggota:
            grup_map[i] = nomor

    rows = []
    count = {k: 0 for k in KELAS}
    asal_count = {"zenodo": 0, "lokal": 0}
    ragu = []
    for i, item in enumerate(items):
        img = baca_gambar(item["path"])
        h, w = img.shape[:2]
        md5 = hashlib.md5(open(item["path"], "rb").read()).hexdigest()
        p = proses(img)
        count[item["kelas"]] += 1
        asal_count[item["asal"]] += 1
        if p["kualitas"] == "ragu":
            ragu.append(item["path"])
        rows.append({
            "kelas": item["kelas"], "file": item["file"], "asal": item["asal"],
            "lebar": w, "tinggi": h, "ukuran_kb": round(os.path.getsize(item["path"]) / 1024, 1),
            "md5": md5, "grup_duplikat": grup_map[i],
            "luas_mask": round(p["luas_mask"], 4), "fallback": p["fallback"],
            "kualitas_segmentasi": p["kualitas"], "gunakan": item["gunakan"],
        })

    with open(os.path.join("dataset", "AUDIT.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "kelas", "file", "asal", "lebar", "tinggi", "ukuran_kb", "md5",
            "grup_duplikat", "luas_mask", "fallback", "kualitas_segmentasi", "gunakan",
        ])
        writer.writeheader()
        writer.writerows(rows)

    for kelas in KELAS:
        buat_grid([item for item in items if item["kelas"] == kelas], kelas)

    duplikat_grup = [g for g in grup if len(g) > 1]
    print("Jumlah per kelas:", count)
    print("Jumlah asal:", asal_count)
    print("Kelompok duplikat:", len(duplikat_grup))
    print("Foto segmentasi ragu:", len(ragu))
    if args.pindahkan_duplikat and args.ya:
        karantina = os.path.join("dataset_karantina", "duplikat")
        os.makedirs(karantina, exist_ok=True)
        for g in duplikat_grup:
            for i in g[1:]:
                tujuan = os.path.join(karantina, os.path.basename(items[i]["path"]))
                shutil.move(items[i]["path"], tujuan)
        print("Duplikat dipindahkan ke:", karantina)
    else:
        print("Tidak ada file dipindahkan.")


if __name__ == "__main__":
    main()
