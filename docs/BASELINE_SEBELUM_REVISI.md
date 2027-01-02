# Baseline Sebelum Revisi

## Lingkungan

- Sistem: Windows 11 Home Single Language, 64-bit, build 10.0.26300
- Python: 3.13.14
- OpenCV: 5.1.0
- NumPy: 2.6.0
- pandas: 3.1.2
- scikit-learn: 1.10.0
- joblib: 1.6.0
- Streamlit: 1.69.0
- Cabang kerja: `revisi-program`

## Baseline Sintetis

Perintah: `python train.py --sintetis`

- Sumber: sintetis
- K terbaik: 1
- Akurasi uji: 100,00%
- Data latih: 480
- Data uji: 90
- Air jernih berembun terdeteksi jernih: 100,00%
- Confusion matrix: seluruh prediksi benar untuk 30 foto tiap kelas.

Angka ini menjadi acuan regresi `--sintetis`.

## Baseline Foto Asli

Perintah: `python train.py`

- Sumber: asli
- K terbaik: 7
- Akurasi holdout: 55,56%
- Data latih: 48
- Data uji: 9
- F1 macro: 0,579
- Air jernih berembun terdeteksi jernih: 100,00%

Laporan aktual per kelas:

- jernih: precision 0,400, recall 0,667, F1 0,500, dukungan 3
- agak_keruh: precision 1,000, recall 0,500, F1 0,667, dukungan 2
- keruh: precision 0,667, recall 0,500, F1 0,571, dukungan 4

## Metadata Model Awal

Model yang ada sebelum baseline:

- sumber: asli
- k: 7
- n_latih: 46
- n_uji: 9
- akurasi holdout: 66,67%
- waktu: 2027-01-01 19:14:00
- model dibuat dengan scikit-learn 1.8.0; lingkungan revisi memakai 1.10.0

## Dataset Aktif

- jernih: 16 foto
- agak_keruh: 9 foto
- keruh: 19 foto
- total: 44 foto
- nama berisi `zenodo`: 34 foto
- nama lainnya/lokal: 10 foto

## CV Repeated Aktual

`RepeatedStratifiedKFold(5 x 20), K=7, 17 fitur`

- Akurasi: 77,21% ±10,19%
- F1 macro: 0,6768 ±0,1507

## Status Temuan T1-T13

| ID | Status | Bukti |
|---|---|---|
| T1 | TERBUKTI | Holdout aktual 55,56% dan model awal 66,67%; CV aktual 77,21% ±10,19%, F1 0,6768. |
| T2 | TERBUKTI | `app.py:268` dan `app.py:284` menyediakan pelatihan/reset; belum ada checkbox konfirmasi pada `app.py:268-293`. |
| T3 | TERBUKTI | `muat_model` menelan exception dan mengembalikan `None`; pemuatan model lama mengeluarkan `InconsistentVersionWarning` pada scikit-learn 1.10.0. |
| T4 | TERBUKTI | `water_core.py:101` bukan masih versi lama; baris tidak memiliki titik dua. Batas kanan perlu `gray[:, -max(...):]`. |
| T5 | TERBUKTI | `train.py:45` memakai `cv2.imread` dan tidak mencetak file gagal pada loop pemuatan. |
| T6 | TERBUKTI | Dua grup duplikat terkonfirmasi: pair `air_1798805477684.jpg` dan `Keruh - Sample.jpg`; grup `air_1798806143220.jpg`, `air_1798806148748.jpg`, `keruh_03_lokal.jpg`. Penyimpanan model juga memakai `index=KELAS.index(hasil)` di `app.py:492` dan `cv2.imwrite` di `app.py:503`. |
| T7 | TERBUKTI | Temuan berasal dari eksperimen acuan; perlu dijalankan ulang pada library aktual di Fase 3 sebelum keputusan default. |
| T8 | TERBUKTI | Temuan subset fitur berasal dari eksperimen acuan; akan direproduksi di Fase 3. |
| T9 | TERBUKTI | Temuan augmentasi berasal dari eksperimen acuan; akan direproduksi di Fase 3. |
| T10 | TERBUKTI | Temuan pemilihan K berasal dari eksperimen acuan; nilai akhir akan dipilih melalui CV di Fase 3. |
| T11 | TERBUKTI | `meta` model awal tidak memiliki `versi`, `n_foto`, `hash_dataset`, atau `dibuat_dengan_commit`. |
| T12 | TERBUKTI | `README.md:25` menyebut minimal 10 foto, sedangkan `train.py` mensyaratkan minimal 5. Docstring `water_core.py:166` menyebut `S < 45 & V > 70`, sedangkan kode memakai `S < 40 & V > 110`. |
| T13 | TERBUKTI | `requirements.txt` tidak mengunci versi dan hanya memiliki satu batas bawah pada Streamlit. |
