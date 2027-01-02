# Catatan Perubahan Program

## Ringkasan Angka

| Konfigurasi | Sebelum | Sesudah |
|---|---:|---:|
| Holdout foto asli lama | 55,56% (9 uji) | 55,56% (9 uji) |
| CV repeated lama tanpa grup | 77,21% ±10,19% | 63,76% ±17,88% dengan nested CV sadar-grup |
| Sintetis | K=1, akurasi 100,00% | K=1, akurasi 100,00% |
| Duplikat aktif | 44 foto, 2 kelompok duplikat | 44 foto, metadata non-destruktif; 41 grup unik |

## Keputusan Pengguna Fase 3

- Segmentasi: `otsu`
- Fitur: `rgb_hsv12`
- Fallback maksimum: `0,95`
- Kandidat K foto asli: `3, 5, 7, 9, 11`

## Eksperimen Real

Eksperimen 44 foto × 20 repeat dengan duplicate-aware split menghasilkan:

- Otsu + semua17: akurasi 62,31% ±16,93%, F1 0,5371
- Otsu + RGB+HSV12: akurasi 64,24% ±17,14%, F1 0,5433
- ROI50 + semua17: akurasi 72,93% ±15,68%, F1 0,6699
- Penuh + semua17: akurasi 81,69% ±10,94%, F1 0,7374
- Penuh + tambahan3: akurasi 83,18% ±13,43%, F1 0,8089
- Fallback 0,95/0,90: sama pada data saat ini
- K=1 menghasilkan 61,24%; K=3–11 berkisar 60,29–63,00%

Konfigurasi awal tetap dipertahankan sesuai keputusan pengguna meskipun eksperimen menunjukkan F1 tinggi pada konfigurasi lain; perbedaan itu tidak dipakai untuk mengganti pilihan pengguna secara diam-diam.

## Perubahan Kode

| ID | File | Perubahan | Kategori |
|---|---|---|---|
| T2 | app.py, app_desktop.py | Konfirmasi dan backup sebelum pelatihan ulang | A |
| T3 | app.py | Status model tidak ada/gagal/berhasil dipisahkan | A |
| T4 | water_core.py | Slice kanan menggunakan titik dua dan lebih dari satu kolom | B |
| T5 | train.py | Pembacaan Windows-safe dan pelaporan file gagal | A |
| T6 | dataset_utils.py, app.py | Deteksi duplikat, label tidak ada default, simpan JPEG aman | A |
| T11 | train.py | Versi library, dataset hash, commit, mode, fitur, CV | B |
| T12 | README.md, water_core.py | Koreksi syarat foto dan docstring fitur | A |
| T13 | requirements*.txt | Lock dependency dan file dependency pengembangan | A |
