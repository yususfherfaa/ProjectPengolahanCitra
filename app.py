"""Aplikasi Deteksi & Klasifikasi Tingkat Kekeruhan Air (Streamlit).

Pengolahan Citra - Kelompok 17:
Yusuf Herfa A (15240075) | Yusuf Mansur (15240047) | Rizqi Nuzul F (15240116)

Jalankan dengan:  streamlit run app.py
"""
import os
import time

# Core libraries
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train import MODEL_PATH, latih, cadangkan_model
from water_core import BOBOT_KEKERUHAN, KELAS, LABEL_TAMPIL, NAMA_FITUR, ekstrak_fitur, proses, pilih_fitur
from dataset_utils import daftar_foto, hash_dataset, simpan_foto

st.set_page_config(
    page_title="Deteksi Kekeruhan Air - Kelompok 17",
    page_icon="💧",
    layout="wide",
)

st.markdown(
    """
    <style>
    @keyframes water-drift {
        from { background-position: 0% 45%, 100% 55%; }
        to { background-position: 100% 55%, 0% 45%; }
    }

    @keyframes bubbles-rise {
        from { transform: translate3d(0, 0, 0); }
        to { transform: translate3d(2vw, -115vh, 0); }
    }

    @keyframes soft-arrive {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    [data-testid="stAppViewContainer"] {
        background-image:
            radial-gradient(ellipse at 18% 20%, rgba(19, 139, 131, 0.15), transparent 38%),
            radial-gradient(ellipse at 85% 70%, rgba(70, 159, 190, 0.10), transparent 42%);
        background-size: 180% 180%, 170% 170%;
        animation: water-drift 28s ease-in-out infinite alternate;
    }

    [data-testid="stAppViewContainer"]::before,
    [data-testid="stAppViewContainer"]::after {
        content: "";
        position: fixed;
        bottom: -24px;
        width: 9px;
        height: 9px;
        border: 1px solid rgba(99, 207, 194, 0.28);
        border-radius: 50%;
        opacity: 0.42;
        pointer-events: none;
        z-index: 0;
        animation: bubbles-rise 23s linear infinite;
    }

    [data-testid="stAppViewContainer"]::before {
        left: 11%;
        box-shadow:
            12vw -18vh 0 -2px rgba(99, 207, 194, 0.27),
            31vw -42vh 0 1px rgba(99, 207, 194, 0.20),
            54vw -24vh 0 -1px rgba(99, 207, 194, 0.24);
    }

    [data-testid="stAppViewContainer"]::after {
        left: 72%;
        width: 14px;
        height: 14px;
        animation-delay: -12s;
        animation-duration: 29s;
        box-shadow:
            -18vw -31vh 0 -4px rgba(102, 168, 232, 0.25),
            9vw -53vh 0 -2px rgba(99, 207, 194, 0.23);
    }

    [data-testid="stMainBlockContainer"],
    [data-testid="stSidebar"] {
        position: relative;
        z-index: 1;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        animation: soft-arrive 650ms ease-out both;
        transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 28px rgba(19, 139, 131, 0.14);
    }

    [data-testid="stButton"] > button {
        transition: transform 180ms ease, box-shadow 180ms ease;
    }

    [data-testid="stButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 16px rgba(19, 139, 131, 0.22);
    }

    [data-testid="stProgressBar"] [role="progressbar"] > div {
        transition: width 900ms cubic-bezier(0.2, 0.8, 0.2, 1);
    }

    @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

EKSTENSI_CITRA = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DESKRIPSI_FITUR = {
    "mean_R": "Rata-rata intensitas merah pada area air (rentang 0–255).",
    "std_R": "Variasi intensitas merah; nilai tinggi menandakan warna lebih beragam.",
    "mean_G": "Rata-rata intensitas hijau pada area air (rentang 0–255).",
    "std_G": "Variasi intensitas hijau pada area air.",
    "mean_B": "Rata-rata intensitas biru pada area air (rentang 0–255).",
    "std_B": "Variasi intensitas biru pada area air.",
    "mean_H": "Rata-rata rona warna (Hue); pada OpenCV rentangnya 0–179.",
    "std_H": "Variasi rona warna pada area air.",
    "mean_S": "Rata-rata saturasi warna HSV (rentang 0–255).",
    "std_S": "Variasi saturasi warna pada area air.",
    "mean_V": "Rata-rata kecerahan HSV (rentang 0–255).",
    "std_V": "Variasi kecerahan HSV pada area air.",
    "mean_gray": "Rata-rata intensitas grayscale (rentang 0–255).",
    "std_gray": "Sebaran intensitas grayscale; dapat menggambarkan variasi kontras.",
    "saturasi_rel": "Rata-rata saturasi dibagi rata-rata kecerahan; nilai relatif tanpa satuan.",
    "indeks_kejernihan": "Proporsi piksel mask dengan S < 40 dan V > 110; rentang 0–1.",
    "gradien_tajam": "Rata-rata magnitudo gradien Sobel grayscale; bukan pengukuran kekeruhan langsung.",
}


@st.cache_resource
def muat_model(timestamp):
    """Muat model terlatih dari disk (cache di-refresh jika timestamp file berubah)."""
    if os.path.exists(MODEL_PATH):
        try:
            paket = joblib.load(MODEL_PATH)
            return {"status": "berhasil", "paket": paket, "error": None}
        except Exception as exc:
            return {"status": "gagal", "paket": None, "error": exc}
    return {"status": "tidak_ada", "paket": None, "error": None}


def stamp():
    """Ambil mtime model_kekeruhan.pkl."""
    if os.path.exists(MODEL_PATH):
        return os.path.getmtime(MODEL_PATH)
    return 0


def ke_rgb(img):
    """Konversi format BGR OpenCV ke RGB untuk rendering web."""
    if img is None:
        return None
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────────────────────
# Sidebar: Status Model, Dataset, dan Pelatihan
# ─────────────────────────────────────────────────────────────
st.sidebar.title("Panel Kendali")
st.sidebar.caption("Status model, ringkasan dataset, dan tindakan pelatihan.")
status_model = muat_model(stamp())
paket = status_model["paket"]

if status_model["status"] == "tidak_ada":
    st.sidebar.error("Model belum tersedia.")
    if st.sidebar.button(
        "Buat Model Demo",
        width="stretch",
        help="Membuat model demonstrasi dari gambar sintetis. Ini bukan pengganti model yang dilatih dengan foto dataset.",
    ):
        with st.spinner("Sedang melatih model demo..."):
            latih(sintetis=True)
        st.cache_resource.clear()
        st.success("Model demo berhasil dibuat!")
        time.sleep(0.5)
        st.rerun()
elif status_model["status"] == "gagal":
    exc = status_model["error"]
    st.sidebar.error(
        f"Model ada tetapi gagal dimuat: {type(exc).__name__}: {str(exc)[:180]}"
    )
    st.sidebar.caption('Saran: jalankan "python train.py" untuk membuat model baru.')
else:
    meta = paket["meta"]
    st.sidebar.success(
        "Model demo sintetis aktif." if meta["sumber"] == "sintetis" else "Model foto dataset aktif."
    )
    import sklearn
    versi_model = meta.get("versi", {}).get("sklearn")
    if versi_model and versi_model != sklearn.__version__:
        st.sidebar.warning(
            f"Versi scikit-learn model {versi_model} berbeda dari versi terpasang "
            f"{sklearn.__version__}. Pertimbangkan melatih ulang model."
        )
    if meta.get("cv"):
        cv_meta = meta["cv"]
        st.sidebar.metric(
            "Estimasi CV",
            f"{cv_meta['akurasi_mean'] * 100:.1f}% ± {cv_meta['akurasi_std'] * 100:.1f}%",
            help=f"{cv_meta['n_ulang']} repeat × 5 fold, {cv_meta['n_foto']} foto, sadar-duplikat.",
        )
    daftar_sekarang = daftar_foto("dataset", hanya_aktif=True)
    hash_sekarang = hash_dataset(daftar_sekarang)
    if meta.get("hash_dataset") and meta["hash_dataset"] != hash_sekarang:
        st.sidebar.warning(
            f"Dataset berubah sejak model dilatih ({meta.get('n_foto', '?')} foto → "
            f"{len(daftar_sekarang)} foto). Latih ulang."
        )
    st.sidebar.metric(
        "Akurasi holdout (ilustrasi)",
        f"{meta['akurasi'] * 100:.1f}%",
        help=(
            "Skor pada foto holdout yang tidak dipakai melatih model. "
            "Jumlah dan keragaman foto uji terbatas, jadi skor ini bukan jaminan akurasi pada semua kondisi."
        ),
    )
    st.sidebar.caption(
        f"KNN, K={meta['k']} · Data latih: {meta['n_latih']} · Data uji: {meta['n_uji']}"
    )
    if "akurasi_embun_jernih" in meta:
        st.sidebar.caption(
            "Uji simulasi embun pada air jernih (bukan foto uji tambahan): "
            f"{meta['akurasi_embun_jernih'] * 100:.1f}%"
        )

    if meta["sumber"] == "sintetis":
        st.sidebar.info(
            "Model demo memakai data sintetis. Hasilnya hanya untuk demonstrasi, "
            "bukan evaluasi performa pada foto air nyata."
        )

    with st.sidebar.expander("Matriks dan laporan evaluasi"):
        st.caption(
            "Baris pada matriks = kelas sebenarnya; kolom = kelas prediksi. "
            "Nilai diagonal menunjukkan prediksi yang tepat."
        )
        cm_df = pd.DataFrame(
            meta["cm"],
            index=[f"Asli: {LABEL_TAMPIL[k]}" for k in KELAS],
            columns=[f"Pred: {LABEL_TAMPIL[k]}" for k in KELAS],
        )
        st.dataframe(cm_df, width="stretch")
        st.code(meta["laporan"])

st.sidebar.divider()
st.sidebar.subheader("Dataset dan pelatihan")
st.sidebar.caption(
    "Jumlah foto berlabel yang tersedia per folder. Pelatihan foto asli memakai "
    "`dataset/<kelas>/` dan hanya berjalan saat tombol pelatihan ditekan."
)

# Hitung jumlah file citra dataset per kelas
jml = {}
for k in KELAS:
    folder = os.path.join("dataset", k)
    if os.path.isdir(folder):
        file_list = [
            f for f in os.listdir(folder)
            if not f.startswith(".") and f.lower().endswith(EKSTENSI_CITRA)
        ]
        jml[k] = len(file_list)
    else:
        jml[k] = 0

for k in KELAS:
    st.sidebar.markdown(f"**{LABEL_TAMPIL[k]}** · {jml[k]} foto")

col_tr1, col_tr2 = st.sidebar.columns(2)
konfirmasi_ganti = st.sidebar.checkbox(
    "Saya mengerti model saat ini akan diganti (backup dibuat otomatis)."
)
with col_tr1:
    if st.button(
        "Latih Foto Asli",
        disabled=not konfirmasi_ganti,
        width="stretch",
        help="Latih ulang KNN dari foto di folder dataset. Evaluasi akan memakai pembagian data latih dan data uji.",
    ):
        try:
            with st.spinner("Melatih dari dataset foto asli..."):
                m = latih("dataset", sintetis=False)
            st.cache_resource.clear()
            st.sidebar.success(f"Selesai! Akurasi uji: {m['akurasi'] * 100:.1f}%")
            if m.get("lokasi_backup"):
                st.sidebar.caption(f"Backup model lama: `{m['lokasi_backup']}`")
            time.sleep(1)
            st.rerun()
        except ValueError as e:
            st.sidebar.error(str(e))

with col_tr2:
    if st.button(
        "Reset Demo",
        disabled=not konfirmasi_ganti,
        width="stretch",
        help="Ganti model aktif dengan model demo yang dilatih dari data sintetis.",
    ):
        with st.spinner("Membuat ulang model demo..."):
            m_demo = latih(sintetis=True)
        st.cache_resource.clear()
        st.sidebar.success("Model demo diperbarui!")
        if m_demo.get("lokasi_backup"):
            st.sidebar.caption(f"Backup model lama: `{m_demo['lokasi_backup']}`")
        time.sleep(0.5)
        st.rerun()


# ─────────────────────────────────────────────────────────────
# Halaman Utama
# ─────────────────────────────────────────────────────────────
st.title("Laboratorium Kekeruhan Air")
st.caption(
    "Analisis visual tingkat kejernihan air dengan pengolahan citra digital dan "
    "K-Nearest Neighbors (KNN) · Kelompok 17"
)

with st.container(border=True):
    st.markdown("**Alur penggunaan**")
    alur = st.columns(3)
    for kolom, judul, keterangan in zip(
        alur,
        ("1 · Unggah foto", "2 · Olah citra", "3 · Baca hasil"),
        (
            "Pilih satu foto air dari perangkat; aplikasi tidak memakai webcam.",
            "Foto distandarkan, disegmentasi, lalu diringkas menjadi 17 fitur.",
            "Model KNN memperkirakan kelas dan menampilkan ringkasan nilai.",
        ),
    ):
        with kolom:
            st.markdown(f"**{judul}**")
            st.caption(keterangan)

if paket is None:
    st.info(
        "Model klasifikasi belum tersedia. Gunakan **Buat Model Demo** di panel kiri "
        "untuk membuat model demonstrasi, atau siapkan dataset terlebih dahulu."
    )
    st.stop()

st.subheader("Foto sampel")
st.caption(
    "Untuk hasil yang lebih konsisten, gunakan foto yang fokus pada air, pencahayaan merata, "
    "dan minim pantulan atau objek lain."
)
berkas = st.file_uploader(
    "Unggah foto air",
    type=list(EKSTENSI_CITRA),
    help="Format yang didukung: JPG, JPEG, PNG, BMP, dan WEBP. Foto diproses di aplikasi ini.",
)

if berkas is not None:
    # Decode gambar
    data = np.frombuffer(berkas.getvalue(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if bgr is None:
        st.error("File foto tidak dapat diproses. Coba pilih file citra lain.")
        st.stop()

    # Pipeline Pengolahan Citra
    p = proses(bgr)
    fitur_lengkap = ekstrak_fitur(p).reshape(1, -1)
    fitur_model = fitur_lengkap
    meta_model = paket["meta"] if paket is not None else {}
    subset = meta_model.get("fitur")
    if subset and subset != "semua17":
        fitur_model = pilih_fitur(fitur_model, subset)

    # Prediksi Model KNN
    model = paket["model"]
    proba_raw = model.predict_proba(fitur_model)[0]
    proba = {k: 0.0 for k in KELAS}
    for cls, val in zip(model.classes_, proba_raw):
        proba[str(cls)] = float(val)

    hasil = max(proba, key=proba.get)
    indeks = sum(proba[k] * BOBOT_KEKERUHAN[k] for k in KELAS)

    # Tampilan foto dan hasil
    col_kiri, col_kanan = st.columns([1, 1])

    with col_kiri:
        with st.container(border=True):
            st.subheader("Foto dan segmentasi")
            st.caption(
                "Foto diseragamkan menjadi 300 × 300 piksel. Segmentasi menyorot area "
                "yang dipakai untuk menghitung fitur."
            )
            st.image(
                ke_rgb(p["img"]),
                caption="Foto input setelah resize",
                width="stretch",
                alt="Foto air yang sudah diseragamkan ukurannya",
            )
            st.image(
                ke_rgb(p["hasil"]),
                caption="Area air terpilih oleh mask",
                width="stretch",
                alt="Hasil segmentasi area yang dipakai dalam analisis",
            )

    with col_kanan:
        with st.container(border=True):
            st.subheader("Hasil klasifikasi")
            st.markdown(f"### {LABEL_TAMPIL[hasil]}")
            st.caption("Kelas dengan nilai voting tertinggi dari model KNN.")

            st.metric(
                label="Indeks kekeruhan internal",
                value=f"{indeks:.0f} / 100",
                help=(
                    "Rata-rata berbobot dari voting kelas: Jernih = 0, Agak Keruh = 50, "
                    "Keruh = 100. Ini indeks relatif untuk demonstrasi, bukan satuan NTU "
                    "atau hasil pengukuran laboratorium."
                ),
            )

            indeks_int = max(0, min(100, int(round(indeks))))
            st.progress(indeks_int, text="0 (Jernih) ━━━━━━━━━━━━━━ 100 (Keruh)")

            st.markdown("**Voting model per kelas**")
            st.caption(
                "Nilai berikut berasal dari voting tetangga KNN dan tidak dikalibrasi "
                "sebagai probabilitas kepastian ilmiah."
            )
            for k in KELAS:
                p_val = max(0.0, min(1.0, proba[k]))
                st.progress(p_val, text=f"{LABEL_TAMPIL[k]}: {p_val * 100:.1f}%")

        # Catatan peringatan kondisi khusus
        if proba[hasil] < 0.60:
            st.warning(
                "Voting untuk kelas teratas masih di bawah 60%. Coba gunakan foto yang "
                "lebih fokus dan berpencahayaan merata; angka ini bukan ukuran kepastian terkalibrasi."
            )
        if p["fallback"]:
            st.info(
                "Mask utama tidak cukup meyakinkan, sehingga sistem memakai area fallback "
                "di sekitar bagian tengah foto. Periksa pratinjau segmentasi sebelum menafsirkan hasil."
            )
        elif p["luas_mask"] < 0.08:
            st.warning("Area yang terpilih kurang dari 8% foto; pastikan air terlihat cukup besar.")
        if p.get("kualitas") == "ragu":
            st.warning(
                f"Segmentasi kurang yakin. Luas mask: {p['luas_mask'] * 100:.1f}% "
                f"dari foto; sentuh tepi: {p['sentuh_tepi'] * 100:.1f}%."
            )

    # Expander 1: Tahapan Pengolahan Citra
    with st.expander("Tahapan pengolahan citra"):
        st.write(
            "Tahapan ini menyiapkan area air sebelum model menerima data. "
            "Metode threshold yang digunakan adalah Otsu global dengan pemilihan polaritas "
            "berdasarkan kondisi tepi dan bagian tengah gambar; bukan adaptive threshold lokal."
        )
        st.markdown(
            "1. **Resize** — semua input diseragamkan ke 300 × 300 piksel agar ukuran fitur konsisten.\n"
            "2. **Gaussian blur 5 × 5** — mengurangi noise halus sebelum segmentasi.\n"
            "3. **Konversi ruang warna** — citra diubah ke grayscale untuk ambang intensitas dan HSV untuk fitur warna.\n"
            f"4. **Threshold Otsu** — ambang otomatis dipilih (T = {p['otsu_t']:.0f}); sistem memilih area terang atau gelap sebagai kandidat berdasarkan tepi dan pusat foto.\n"
            "5. **Opening, closing, dan kontur** — opening mengurangi bintik kecil, closing menutup celah, lalu kontur kecil disisihkan.\n"
            "6. **Masking** — hanya piksel terpilih dipakai dalam perhitungan; piksel di luar mask diabaikan."
        )
        if p["fallback"]:
            st.caption(
                "Catatan untuk foto ini: proses segmentasi memakai fallback karena mask awal "
                "terlalu kecil/besar atau tidak menemukan area yang cukup."
            )
        else:
            st.caption(f"Luas mask yang dipakai: {p['luas_mask'] * 100:.1f}% dari foto.")

        tahapan = [
            ("1 · Resize", ke_rgb(p["img"]), "Ukuran standar 300 × 300."),
            ("2 · Gaussian blur", ke_rgb(p["blur"]), "Reduksi noise dengan kernel 5 × 5."),
            ("3 · Grayscale", p["gray"], "Dasar penghitungan ambang intensitas."),
            (f"4 · Mask Otsu (T={p['otsu_t']:.0f})", p["mask_awal"], "Kandidat area berdasarkan ambang otomatis."),
            ("5 · Mask bersih", p["mask"], "Hasil morfologi dan penyaringan kontur."),
            ("6 · Area terpilih", ke_rgb(p["hasil"]), "Piksel di luar area terpilih dibuat hitam."),
        ]
        for awal in range(0, len(tahapan), 3):
            cols = st.columns(3)
            for c, (judul, gbr, keterangan) in zip(cols, tahapan[awal:awal + 3]):
                c.image(gbr, caption=judul, width="stretch", alt=keterangan)
                c.caption(keterangan)

    # Expander 2: Nilai 17 Fitur
    with st.expander("17 fitur yang diekstraksi"):
        st.write(
            "Fitur merangkum warna, kecerahan, variasi intensitas, kejernihan relatif, "
            "dan ketajaman pada area mask. Kolom nilai menunjukkan hasil hitung untuk foto ini."
        )
        df_fitur = pd.DataFrame(
            {
                "Fitur": NAMA_FITUR,
                "Nilai": np.round(fitur_lengkap[0], 3),
                "Penjelasan": [DESKRIPSI_FITUR[nama] for nama in NAMA_FITUR],
            }
        )
        st.dataframe(df_fitur, hide_index=True, width="stretch")
        st.caption(
            "Nilai fitur dipengaruhi pencahayaan, kamera, latar, dan kualitas segmentasi. "
            "Fitur ini adalah masukan model, bukan pengukuran NTU."
        )

    # Expander 3: Simpan ke Dataset
    with st.expander("Simpan foto ke dataset"):
        st.warning(
            "Simpan hanya foto air dalam wadah. Jangan simpan minuman berwarna, "
            "pemandangan, gambar berwatermark, atau foto yang bukan milik tim."
        )
        st.write(
            "Gunakan fitur ini hanya jika label foto sudah diperiksa. Foto disimpan ke folder "
            "kelas yang dipilih dan baru digunakan saat **Latih Foto Asli** dijalankan."
        )
        pilih_kelas = st.selectbox(
            "Pilih label sebenarnya untuk foto ini",
            ["— pilih label —", *KELAS],
            index=0,
            format_func=lambda k: k if k == "— pilih label —" else LABEL_TAMPIL[k],
            help="Pilih berdasarkan label yang sudah ditinjau, bukan sekadar mengikuti prediksi model.",
        )
        if st.button(
            "Simpan foto",
            disabled=pilih_kelas == "— pilih label —",
            help="Menulis salinan foto ke folder dataset kelas yang dipilih.",
        ):
            try:
                nama_file = simpan_foto(bgr, pilih_kelas, "dataset", sumber="aplikasi")
                st.success(f"Foto berhasil disimpan ke: `{nama_file}`")
                time.sleep(0.5)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
