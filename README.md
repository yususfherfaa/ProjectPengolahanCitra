# Aplikasi Deteksi & Klasifikasi Tingkat Kekeruhan Air

Kelompok 17 - Pengolahan Citra (0093)
Yusuf Herfa A (15240075) | Yusuf Mansur (15240047) | Rizqi Nuzul F (15240116)

## Menjalankan
```
pip install -r requirements.txt
python train.py --sintetis      # model demo (tanpa foto)
streamlit run app.py
```
Browser terbuka otomatis (http://localhost:8501). Upload file foto untuk dianalisis; aplikasi tidak mengakses kamera secara langsung.

## Memakai foto asli
1. Susun folder:
   ```
   dataset/jernih/       (foto air jernih)
   dataset/agak_keruh/   (foto air agak keruh)
   dataset/keruh/        (foto air keruh)
   ```
   Atribusi dan pemetaan foto sumber eksternal tercatat di [dataset/ATTRIBUTION.md](dataset/ATTRIBUTION.md).
   Urutan proses dan hasil training terakhir tercatat di [CATATAN_PROSES_DATASET.md](CATATAN_PROSES_DATASET.md).
   Foto juga bisa dikumpulkan dari aplikasi lewat panel "Simpan ke dataset".
2. `python train.py` atau tombol "Latih ulang model" di sidebar.
3. Minimal 5 foto per kelas untuk eksekusi kode (disarankan 30-50), wadah, jarak, dan cahaya konsisten.
4. Saat melatih, foto berlabel **jernih** mendapat variasi simulasi embun di permukaan luar wadah. Varian hanya masuk data latih; aplikasi menampilkan hasil uji simulasi embun terpisah. Hasil simulasi bukan pengganti pengujian dengan foto embun nyata.

## Alur pengolahan citra
Resize 300x300 -> Gaussian blur -> RGB ke HSV & grayscale -> Otsu adaptif (deteksi polaritas latar)
-> opening & closing -> 17 fitur (mean/std R,G,B,H,S,V + mean/std gray + saturasi relatif + indeks kejernihan + gradien Sobel)
-> StandardScaler -> KNN (Euclidean) -> probabilitas kelas dan indeks kekeruhan.

Indeks kekeruhan (%) = P(jernih)*0 + P(agak keruh)*50 + P(keruh)*100. Ini estimasi dari
probabilitas klasifikasi, bukan satuan NTU hasil pengukuran alat.

## File
- water_core.py : pengolahan citra & ekstraksi fitur
- train.py      : pelatihan & evaluasi KNN
- app.py        : antarmuka Streamlit

## Versi desktop (tanpa browser)
Kalau Streamlit bermasalah di komputer, pakai aplikasi desktop (Tkinter, sudah termasuk di Python Windows):
```
python train.py --sintetis
python app_desktop.py
```
