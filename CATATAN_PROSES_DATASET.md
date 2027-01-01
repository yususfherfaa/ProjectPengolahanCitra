# Catatan proses dataset dan training

Status terakhir: model sudah dilatih satu kali dari foto nyata dan empat kesalahan prediksi sudah ditinjau. Belum ada perubahan label atau training ulang.

## Urutan proses

1. **Samakan alur aplikasi.** Antarmuka dibuat upload-only tanpa webcam; aplikasi dan training memakai segmentasi otomatis yang sama.
2. **Audit dataset awal.** Tiga puluh foto ditinjau secara visual. Foto yang disetujui untuk pindah kelas dipindahkan, sedangkan foto HOLD atau di luar target disimpan di `dataset_tinjau`, bukan dihapus.
3. **Perbarui sampel lokal.** Foto lokal ditambah dan ditata ulang. Tepat sebelum data Zenodo dimasukkan, jumlah aktif yang diverifikasi adalah 3 jernih, 1 agak keruh, dan 3 keruh.
4. **Tinjau dan pilih data eksternal.** Dataset Zenodo berlisensi CC BY 4.0 diperiksa. Satu frame tengah dipilih untuk setiap ID M0–M33. Pemetaan yang disetujui: kelas sumber 1–2 ke `jernih`, kelas 3 ke `agak_keruh`, kelas 4–5 ke `keruh`. Arsip berisi 34 ID meskipun deskripsi Zenodo menyebut 33 campuran; catatan atribusi ada di [dataset/ATTRIBUTION.md](dataset/ATTRIBUTION.md).
5. **Rapikan nama.** Foto aktif dinamai dengan kelas, nomor urut, dan asal (`lokal` atau ID `zenodo_M...`). Jumlah aktif menjadi 16 jernih, 9 agak keruh, dan 16 keruh.
6. **Training pertama dari foto nyata.** `python train.py` dijalankan setelah persetujuan. Model disimpan ke `model_kekeruhan.pkl`; K terpilih 9, ada 44 data latih (termasuk augmentasi embun) dan 9 foto uji.
7. **Tinjau hasil uji.** Akurasi holdout 5/9 (55,56%). Kelas `agak_keruh` benar 0/2. Uji embun 4/4 (100%) memakai foto simulasi, bukan embun nyata.
8. **Tinjau visual kesalahan.** Botol lokal tetap tampak jernih; dua foto Zenodo kelas 3 tampak agak keruh tetapi dekat batas jernih; foto Zenodo M29 tampak cokelat/keruh. Keempat label dipertahankan karena kesalahan prediksi saja bukan bukti labelnya salah.
9. **Uji aplikasi dengan sampel bertanda.** Aplikasi Streamlit yang sudah berjalan diuji dengan `Jernih - Sample.jpg`, `Agak Keruh - Sample.jpg`, dan `Keruh - Sample.jpg`. Ketiganya menampilkan kelas sesuai label pada folder, probabilitas 100%, pratinjau segmentasi, dan panel tahapan pengolahan citra.
10. **Uji aplikasi dengan foto holdout.** Satu foto per kelas dari set uji juga diunggah. `jernih_03_lokal.png` diprediksi `keruh`; `agak_keruh_04_zenodo_M15.jpg` diprediksi `jernih` (59,4%, dibanding 40,6% `agak_keruh`); `keruh_01_lokal.jpg` diprediksi `keruh`. Hasil ini mencerminkan keterbatasan yang sama dengan evaluasi holdout, bukan training baru.

## Kesalahan pada holdout

| File | Label folder | Prediksi |
| --- | --- | --- |
| `jernih_03_lokal.png` | jernih | keruh |
| `agak_keruh_04_zenodo_M15.jpg` | agak_keruh | jernih |
| `agak_keruh_05_zenodo_M16.jpg` | agak_keruh | jernih |
| `keruh_12_zenodo_M29.jpg` | keruh | agak_keruh |

Hasil ini belum menunjukkan akurasi yang kuat: set uji kecil, perbedaan visual beberapa kelas sumber tipis, dan foto lokal berbeda kondisi dari sampel lab Zenodo. Keempat foto salah prediksi tidak memakai fallback segmentasi; ini tidak membuktikan area air tersegmentasi dengan benar.

Ketiga sampel bertanda tersebut juga termasuk dalam dataset yang dipakai untuk training. Karena itu, hasil 100% pada sampel tersebut adalah pemeriksaan alur aplikasi, bukan evaluasi independen; ukuran performa yang lebih jujur tetap hasil holdout 5/9.

## Berikutnya

Bahas apakah format foto lab Zenodo cukup mewakili foto yang akan diunggah, dan apakah batas `jernih` vs `agak_keruh` sudah sesuai. Jangan memindahkan foto atau melatih ulang sampai keputusan dibahas dan disetujui.
