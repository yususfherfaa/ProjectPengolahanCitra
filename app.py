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

from train import MODEL_PATH, latih
from water_core import BOBOT_KEKERUHAN, KELAS, LABEL_TAMPIL, NAMA_FITUR, ekstrak_fitur, proses

st.set_page_config(
    page_title="Deteksi Kekeruhan Air - Kelompok 17",
    page_icon="💧",
    layout="wide",
)

WARNA = {"jernih": "🟦", "agak_keruh": "🟨", "keruh": "🟫"}


@st.cache_resource
def muat_model(timestamp):
    """Muat model terlatih dari disk (cache di-refresh jika timestamp file berubah)."""
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None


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
# Sidebar: Pengaturan & Manajemen Model
# ─────────────────────────────────────────────────────────────
st.sidebar.title("💧 Pengaturan")
paket = muat_model(stamp())

if paket is None:
    st.sidebar.error("Model belum tersedia.")
    if st.sidebar.button("Buat Model Demo (Data Sintetis)", use_container_width=True):
        with st.spinner("Sedang melatih model demo..."):
            latih(sintetis=True)
        st.cache_resource.clear()
        st.success("Model demo berhasil dibuat!")
        time.sleep(0.5)
        st.rerun()
else:
    meta = paket["meta"]
    st.sidebar.success(f"Model: KNN (K={meta['k']})")
    st.sidebar.metric("Akurasi Data Uji", f"{meta['akurasi'] * 100:.1f}%")
    st.sidebar.caption(f"Data latih: {meta['n_latih']} | Data uji: {meta['n_uji']}")
    if "akurasi_embun_jernih" in meta:
        st.sidebar.caption(
            "Uji simulasi embun pada air jernih: "
            f"{meta['akurasi_embun_jernih'] * 100:.1f}%"
        )

    if meta["sumber"] == "sintetis":
        st.sidebar.info(
            "ℹ️ Menggunakan **Model Demo** (data sintetis). "
            "Anda dapat melatih ulang dengan foto asli kapan saja."
        )

    with st.sidebar.expander("Detail Evaluasi"):
        cm_df = pd.DataFrame(
            meta["cm"],
            index=[f"Asli: {LABEL_TAMPIL[k]}" for k in KELAS],
            columns=[f"Pred: {LABEL_TAMPIL[k]}" for k in KELAS],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.code(meta["laporan"])

st.sidebar.divider()
st.sidebar.subheader("Latih Ulang Model")
st.sidebar.caption("Kumpulkan foto pada direktori `dataset/<kelas>/`, lalu latih model.")

# Hitung jumlah foto dataset per kelas
jml = {}
for k in KELAS:
    folder = os.path.join("dataset", k)
    if os.path.isdir(folder):
        file_list = [f for f in os.listdir(folder) if not f.startswith(".")]
        jml[k] = len(file_list)
    else:
        jml[k] = 0

st.sidebar.write({LABEL_TAMPIL[k]: f"{v} foto" for k, v in jml.items()})

col_tr1, col_tr2 = st.sidebar.columns(2)
with col_tr1:
    if st.button("Latih Foto Asli", use_container_width=True):
        try:
            with st.spinner("Melatih dari dataset foto asli..."):
                m = latih("dataset", sintetis=False)
            st.cache_resource.clear()
            st.sidebar.success(f"Selesai! Akurasi uji: {m['akurasi'] * 100:.1f}%")
            time.sleep(1)
            st.rerun()
        except ValueError as e:
            st.sidebar.error(str(e))

with col_tr2:
    if st.button("Reset Demo", use_container_width=True):
        with st.spinner("Membuat ulang model demo..."):
            latih(sintetis=True)
        st.cache_resource.clear()
        st.sidebar.success("Model demo diperbarui!")
        time.sleep(0.5)
        st.rerun()


# ─────────────────────────────────────────────────────────────
# Halaman Utama
# ─────────────────────────────────────────────────────────────
st.title("Deteksi & Klasifikasi Tingkat Kekeruhan Air")
st.caption(
    "Pengolahan Citra Digital (Preprocessing, Otsu Adaptif, Morfologi, Ekstraksi 17 Fitur) "
    "+ K-Nearest Neighbor | Kelompok 17"
)

if paket is None:
    st.info("Model klasifikasi belum dibuat. Silakan klik tombol **'Buat Model Demo'** di panel sebelah kiri.")
    st.stop()

# Pilihan input citra
sumber = st.radio("Sumber Foto", ["📷 Ambil Foto (Kamera)", "🖼️ Upload Foto"], horizontal=True)
st.caption("Tips: Masukkan foto air dalam wadah transparan atau close-up air yang jelas.")

col_opt1, col_opt2 = st.columns([1.6, 1.4])
with col_opt1:
    mode_roi = st.radio(
        "Mode Analisis Area Air:",
        ["🎯 Fokus Kotak Tengah (ROI) - Sangat Dianjurkan", "🌐 Segmentasi Otomatis (Full Image)"],
        index=0,
        horizontal=True,
        help="Mode Kotak ROI mengabaikan wajah, pakaian, dan ruangan sehingga analisis hanya fokus ke gelas cairan.",
    )
gunakan_roi = mode_roi.startswith("🎯")

with col_opt2:
    if gunakan_roi:
        roi_persen = st.slider(
            "Ukuran Kotak Target (% bidang foto):",
            min_value=25,
            max_value=85,
            value=50,
            step=5,
            help="Sesuaikan ukuran kotak agar pas melingkupi cairan di dalam gelas.",
        )
    else:
        roi_persen = 50
        st.caption("Mode otomatis memindai seluruh bidang foto dengan threshold adaptif.")

berkas = None
if sumber.startswith("📷"):
    berkas = st.camera_input("Arahkan kamera ke sampel air")
else:
    berkas = st.file_uploader("Pilih file foto air", type=["jpg", "jpeg", "png", "bmp", "webp"])

if berkas is not None:
    # Decode gambar
    data = np.frombuffer(berkas.getvalue(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if bgr is None:
        st.error("File foto tidak dapat diproses. Coba pilih file citra lain.")
        st.stop()

    # Pipeline Pengolahan Citra
    p = proses(bgr, gunakan_roi=gunakan_roi, roi_persen=roi_persen)
    fitur = ekstrak_fitur(p).reshape(1, -1)

    # Prediksi Model KNN
    model = paket["model"]
    proba_raw = model.predict_proba(fitur)[0]
    proba = {k: 0.0 for k in KELAS}
    for cls, val in zip(model.classes_, proba_raw):
        proba[str(cls)] = float(val)

    hasil = max(proba, key=proba.get)
    indeks = sum(proba[k] * BOBOT_KEKERUHAN[k] for k in KELAS)

    # Tampilan Hasil 2 Kolom
    col_kiri, col_kanan = st.columns([1, 1])

    with col_kiri:
        if gunakan_roi:
            st.image(
                ke_rgb(p["img_roi"]),
                caption="Foto Input + Kotak Bidik ROI (Diresize 300x300)",
                use_container_width=True,
            )
            st.image(
                ke_rgb(p["hasil"]),
                caption="Area Air di Dalam Kotak ROI yang Dianalisis",
                use_container_width=True,
            )
        else:
            st.image(
                ke_rgb(p["img"]),
                caption="Foto Input (Diresize 300x300)",
                use_container_width=True,
            )
            st.image(
                ke_rgb(p["hasil"]),
                caption="Area Air Hasil Segmentasi Adaptif",
                use_container_width=True,
            )

    with col_kanan:
        st.subheader(f"{WARNA[hasil]} Hasil Klasifikasi: **{LABEL_TAMPIL[hasil]}**")

        st.metric(
            label="Estimasi Indeks Kekeruhan",
            value=f"{indeks:.0f}%",
            help="Perhitungan berbobot dari probabilitas kelas (0% = sangat jernih, 100% = sangat keruh).",
        )

        indeks_int = max(0, min(100, int(round(indeks))))
        st.progress(indeks_int, text="0% (Jernih) ━━━━━━━━━━━━━━ 100% (Keruh)")

        st.markdown("##### Probabilitas Tiap Kelas:")
        for k in KELAS:
            p_val = max(0.0, min(1.0, proba[k]))
            st.progress(p_val, text=f"{LABEL_TAMPIL[k]}: {p_val * 100:.1f}%")

        # Catatan peringatan kondisi khusus
        if proba[hasil] < 0.60:
            st.warning(
                "⚠️ Keyakinan model di bawah 60%. "
                "Disarankan memotret dengan pencahayaan yang lebih merata atau melatih model dengan foto asli."
            )
        if p["fallback"]:
            st.info(
                "ℹ️ Segmentasi mendeteksi foto close-up atau latar belakang khusus, "
                "seluruh area fokus air digunakan untuk ekstraksi fitur."
            )
        elif p["luas_mask"] < 0.08:
            st.warning("⚠️ Area air yang terdeteksi relatif kecil terhadap bidang foto.")

    # Expander 1: Tahapan Pengolahan Citra
    with st.expander("🔍 Lihat Detail Tahapan Pengolahan Citra"):
        st.markdown(
            "Alur: **Resize & Gaussian Blur** ➜ **Grayscale** ➜ **Otsu Adaptif** "
            "➜ **Morfologi (Opening & Closing)** ➜ **Masking Area Air**"
        )
        tahapan = [
            ("1. Blur (5x5)", ke_rgb(p["blur"])),
            ("2. Grayscale", p["gray"]),
            (f"3. Otsu (T={p['otsu_t']:.0f})", p["mask_awal"]),
            ("4. Morfologi", p["mask"]),
            ("5. Area Air Terpilih", ke_rgb(p["hasil"])),
        ]
        cols = st.columns(5)
        for c, (judul, gbr) in zip(cols, tahapan):
            c.image(gbr, caption=judul, use_container_width=True)

    # Expander 2: Nilai 17 Fitur
    with st.expander("📊 Nilai 17 Fitur yang Diekstraksi"):
        df_fitur = pd.DataFrame(fitur, columns=NAMA_FITUR)
        st.dataframe(df_fitur.round(3).T.rename(columns={0: "Nilai Fitur"}), use_container_width=True)

    # Expander 3: Simpan ke Dataset
    with st.expander("💾 Simpan Foto ini ke Dataset untuk Melatih Ulang"):
        st.write("Jika hasil sudah benar atau Anda ingin mengoreksi label, simpan foto ini untuk memperkaya dataset.")
        pilih_kelas = st.selectbox(
            "Pilih label sebenarnya untuk foto ini:",
            KELAS,
            index=KELAS.index(hasil),
            format_func=lambda k: LABEL_TAMPIL[k],
        )
        if st.button("Simpan Foto ke Dataset"):
            tujuan = os.path.join("dataset", pilih_kelas)
            os.makedirs(tujuan, exist_ok=True)
            nama_file = os.path.join(tujuan, f"air_{int(time.time() * 1000)}.jpg")
            cv2.imwrite(nama_file, bgr)
            st.success(f"Foto berhasil disimpan ke: `{nama_file}`")
            time.sleep(0.5)
            st.rerun()
