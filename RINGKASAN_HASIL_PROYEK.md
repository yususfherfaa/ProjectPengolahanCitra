# Ringkasan Hasil Proyek Pengolahan Citra

Dokumen ini merangkum hasil pengembangan aplikasi klasifikasi visual kejernihan air, materi pengolahan citra yang diterapkan, alur program, dan evaluasi model yang tersimpan saat dokumen ini dibuat.

## Ringkasan pekerjaan yang sudah dilakukan

- Antarmuka deteksi disederhanakan menjadi unggah foto tanpa pengambilan gambar lewat webcam.
- Dataset ditinjau, ditata ke kelas jernih/agak keruh/keruh, dan nama file dirapikan. Foto sumber Zenodo dipilih, dipetakan ke kelas proyek, dan diberi catatan atribusi.
- Model dilatih dari foto dataset dan hasilnya diperiksa pada sampel serta foto holdout. Prediksi yang salah tidak otomatis dijadikan alasan untuk mengganti label.
- Website dirapikan dengan tema air biru-teal, penjelasan setiap bagian, serta animasi halus yang mendukung preferensi reduced motion.
- Hubungan antara implementasi program dan materi kuliah ditinjau agar presentasi menjelaskan metode yang memang ada di kode.

## 1. Tujuan dan ruang lingkup

Program menerima satu foto air yang diunggah pengguna, mengolah citra tersebut, lalu mengklasifikasikannya ke salah satu kelas:

- Jernih
- Agak Keruh
- Keruh

Aplikasi menggunakan foto unggahan; tidak menggunakan webcam. Hasilnya adalah klasifikasi visual berdasarkan dataset proyek, bukan pengukuran kekeruhan laboratorium dan bukan nilai NTU.

## 2. Alur program

1. Pengguna mengunggah foto.
2. Aplikasi membaca citra, menyeragamkan ukuran menjadi 300 × 300 piksel, lalu menerapkan Gaussian blur 5 × 5 untuk mengurangi noise halus.
3. Citra dikonversi ke HSV untuk fitur warna dan grayscale untuk segmentasi berbasis intensitas.
4. Threshold Otsu global menentukan ambang intensitas. Sistem memilih polaritas foreground berdasarkan kondisi tepi dan bagian tengah gambar.
5. Operasi morfologi opening dan closing merapikan mask, kemudian kontur kecil disisihkan. Jika mask utama tidak memadai, sistem menggunakan fallback.
6. Mask menentukan piksel area yang digunakan untuk menghitung 17 fitur.
7. `StandardScaler` menstandarkan fitur dan model KNN memprediksi kelas.
8. Aplikasi menampilkan kelas, voting per kelas, indeks internal, pratinjau segmentasi, tahapan pengolahan, serta nilai dan penjelasan fitur.

Kode utama proses dan fitur ada di [water_core.py](./water_core.py), alur antarmuka di [app.py](./app.py), dan pelatihan model di [train.py](./train.py).

## 3. Materi kuliah yang diterapkan

| Materi | Penerapan pada proyek | Catatan |
| --- | --- | --- |
| Model warna | Konversi BGR ke HSV; mean dan standar deviasi H, S, V menjadi enam fitur. | Relevan dengan materi Model Warna. |
| Spatial filtering | Gaussian blur mengurangi noise; gradien Sobel dihitung sebagai fitur ketajaman. | Sobel di sini menjadi fitur, bukan metode utama segmentasi. |
| Segmentasi citra | Otsu global menghasilkan kandidat foreground; mask dan kontur memilih area untuk analisis. | Pemilihan polaritas melihat karakter tepi dan pusat gambar. |
| Morfologi citra | Opening mengurangi bintik kecil dan closing menutup celah pada mask. | Membantu merapikan hasil segmentasi. |
| Klasifikasi | Fitur distandarkan, lalu KNN mengelompokkan foto menjadi tiga kelas. | Bagian klasifikasi dilakukan setelah pengolahan citra. |

Rujukan materi terdapat di [RPS mata kuliah](./PENGOLAHAN%20CITRA%20%28MATERI%20MATKUL%29/RPS/RPS_0093_1500.pdf), slide [Spatial Filtering](./PENGOLAHAN%20CITRA%20%28MATERI%20MATKUL%29/SLIDE/0093-P02.pdf), [Model Warna](./PENGOLAHAN%20CITRA%20%28MATERI%20MATKUL%29/SLIDE/0093-P04.pdf), [Segmentasi Citra](./PENGOLAHAN%20CITRA%20%28MATERI%20MATKUL%29/SLIDE/0093-P07.pdf), dan [Morfologi Citra](./PENGOLAHAN%20CITRA%20%28MATERI%20MATKUL%29/SLIDE/0093-P10.pdf).

### Materi yang belum diterapkan sebagai fitur proyek

Proyek ini tidak menjalankan transformasi Fourier, pemugaran/restorasi citra formal, atau pemampatan citra. Gaussian blur adalah preprocessing sederhana; jangan menyebutnya sebagai penerapan lengkap materi restorasi atau peningkatan kualitas citra.

## 4. HSV dan 17 fitur

HSV memisahkan tiga komponen warna:

- **H (Hue):** rona atau jenis warna.
- **S (Saturation):** tingkat kejenuhan/intensitas warna.
- **V (Value):** tingkat kecerahan.

Pada OpenCV, H direpresentasikan pada rentang 0–179 dan S serta V pada rentang 0–255. Model tidak mengklasifikasikan air hanya dari HSV; ia memakai gabungan 17 fitur:

- 6 fitur RGB: mean dan standar deviasi R, G, B.
- 6 fitur HSV: mean dan standar deviasi H, S, V.
- 2 fitur grayscale: mean dan standar deviasi.
- 3 fitur tambahan: rasio saturasi relatif, indeks kejernihan relatif, dan magnitudo gradien Sobel.

Indeks kejernihan adalah heuristik berbasis proporsi piksel mask dengan S < 40 dan V > 110. Rasio saturasi dan indeks ini bukan ukuran kekeruhan standar. Semua fitur dapat terpengaruh pencahayaan, kamera, latar, dan kualitas segmentasi.

## 5. Dataset dan sumber

Jumlah foto yang terbaca saat dokumen ini dibuat:

| Kelas | Foto |
| --- | ---: |
| Jernih | 16 |
| Agak Keruh | 9 |
| Keruh | 17 |
| **Total** | **42** |

Dataset memuat foto lokal serta 34 foto dari ID M0–M33 pada dataset Zenodo. Pemetaan kelas sumber Zenodo ke kelas proyek merupakan pengelompokan khusus proyek, bukan kesetaraan label resmi dari sumber. Rincian sumber dan lisensi CC BY 4.0 ada di [dataset/ATTRIBUTION.md](./dataset/ATTRIBUTION.md).

## 6. Evaluasi model terbaru

Metadata model tersimpan saat dokumen ini dibuat menunjukkan:

- Sumber: foto dataset (`asli`)
- KNN: K = 7
- Data latih: 46 sampel, termasuk augmentasi embun sintetis
- Data uji holdout: 9 foto
- Akurasi holdout: 6 dari 9 foto (66,7%)
- Macro F1: 0,639
- Uji tambahan embun sintetis pada 3 foto jernih: 3 dari 3 (100%); ini bukan tiga foto embun nyata dan bukan bagian dari akurasi holdout

Metadata tersebut mencatat training pada `2027-01-01 19:14:00`.

Matriks kebingungan di bawah memakai urutan kelas **Jernih, Agak Keruh, Keruh** untuk baris label sebenarnya dan kolom prediksi:

| Sebenarnya \\ Prediksi | Jernih | Agak Keruh | Keruh |
| --- | ---: | ---: | ---: |
| Jernih | 2 | 0 | 1 |
| Agak Keruh | 1 | 1 | 0 |
| Keruh | 0 | 1 | 3 |

Set uji berisi hanya 9 foto, sehingga satu foto mengubah akurasi sekitar 11,1 poin persentase. Angka ini merupakan evaluasi terbatas dan belum cukup untuk menyatakan model akurat secara umum. Foto sampel bertanda yang dipakai dalam demonstrasi termasuk dataset, sehingga hasilnya bukan uji independen.

**Catatan sinkronisasi:** [CATATAN_PROSES_DATASET.md](./CATATAN_PROSES_DATASET.md) mencatat training pertama (K = 9, 55,56%, 44 data latih). Metadata model yang lebih baru mencatat K = 7 dan 66,7%; samakan catatan kronologis sebelum angka final dimasukkan ke laporan.

## 7. Tampilan aplikasi

Antarmuka menggunakan tema gelap biru-teal, panel hasil, penjelasan tahapan dan fitur, serta animasi gelembung/latar yang halus dan efek hover. Animasi menghormati preferensi `prefers-reduced-motion`. Konfigurasi tema ada di [.streamlit/config.toml](./.streamlit/config.toml).

Foto hanya masuk ke dataset jika pengguna memilih label dan menekan tombol simpan. Foto baru digunakan dalam model setelah pelatihan dijalankan secara manual.

## 8. Narasi singkat untuk presentasi

> “Program kami mengklasifikasikan kejernihan air dari foto yang diunggah. Foto diseragamkan dan dikurangi noise, lalu dikonversi ke HSV dan grayscale. Otsu membantu membentuk kandidat area air, sedangkan morfologi merapikan mask. Dari area tersebut program menghitung 17 fitur warna, intensitas, dan gradien. Setelah fitur distandarkan, KNN memprediksi kelas jernih, agak keruh, atau keruh. Hasil ini adalah klasifikasi visual berbasis dataset proyek, bukan pengukuran NTU.”

## 9. Catatan teknis sebelum presentasi

- Sebut metode threshold sebagai **Otsu global dengan pemilihan polaritas**, bukan adaptive threshold lokal.
- Jelaskan indeks 0–100 sebagai indeks internal berbobot kelas, bukan NTU.
- Komentar dokumentasi fitur indeks kejernihan di `water_core.py` masih menyebut ambang lama (S < 45 dan V > 70); implementasi aktual memakai S < 40 dan V > 110.
- Jangan mengklaim semua materi kuliah sudah diterapkan. Fokuskan penjelasan pada HSV, filtering, segmentasi, morfologi, dan alur klasifikasi yang benar-benar ada.
