"""Aplikasi desktop (Tkinter) deteksi & klasifikasi tingkat kekeruhan air.
Tanpa browser dan tanpa Streamlit. Jalankan:  python app_desktop.py
"""
import base64
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np

from train import MODEL_PATH, latih
from water_core import BOBOT_KEKERUHAN, KELAS, LABEL_TAMPIL, ekstrak_fitur, proses

WARNA = {"jernih": "#1f77b4", "agak_keruh": "#d4a017", "keruh": "#8b5a2b"}


def baca_gambar(path):
    """Baca gambar (aman untuk path yang mengandung spasi/karakter khusus)."""
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def ke_tk(img, maks=(320, 320)):
    """Ubah array OpenCV menjadi PhotoImage Tk (tanpa Pillow)."""
    if img is None or img.size == 0:
        return None
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = min(maks[0] / max(w, 1), maks[1] / max(h, 1))
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return None
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))


class Aplikasi:
    def __init__(self, root):
        self.root = root
        root.title("Deteksi Tingkat Kekeruhan Air - Kelompok 17")
        root.geometry("1100x760")
        self.bgr = None
        self.paket = self.muat_model()
        self.foto = []  # simpan referensi PhotoImage agar tidak dihapus GC
        self.bangun_ui()
        self.perbarui_info_model()

    # ---------- model ----------
    def muat_model(self):
        if not os.path.exists(MODEL_PATH):
            if messagebox.askyesno("Model belum ada", "Buat model demo (data sintetis) sekarang?"):
                self.root.config(cursor="watch")
                self.root.update()
                latih(sintetis=True)
                self.root.config(cursor="")
            else:
                return None
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None

    def perbarui_info_model(self):
        if self.paket is None:
            self.lbl_model.config(text="Model: belum ada", fg="red")
            return
        m = self.paket["meta"]
        teks = f"Model KNN (K={m['k']}) | akurasi uji {m['akurasi']*100:.1f}%"
        if "akurasi_embun_jernih" in m:
            teks += f" | uji simulasi embun {m['akurasi_embun_jernih']*100:.1f}%"
        teks += f" | data: {m['sumber']}"
        self.lbl_model.config(text=teks, fg="#b00020" if m["sumber"] == "sintetis" else "#1b5e20")
        self.lbl_demo.config(
            text="MODEL DEMO (data sintetis): latih ulang dengan foto asli untuk hasil nyata."
            if m["sumber"] == "sintetis"
            else ""
        )

    # ---------- UI ----------
    def bangun_ui(self):
        r = self.root
        atas = tk.Frame(r, padx=10, pady=8)
        atas.pack(fill="x")
        tk.Label(atas, text="Deteksi & Klasifikasi Tingkat Kekeruhan Air", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(atas, text="Pengolahan Citra + K-Nearest Neighbor (17 Fitur) | Kelompok 17", fg="gray").pack(anchor="w")
        self.lbl_model = tk.Label(atas, anchor="w")
        self.lbl_model.pack(fill="x")
        self.lbl_demo = tk.Label(atas, anchor="w", fg="#b00020")
        self.lbl_demo.pack(fill="x")

        tombol = tk.Frame(r, padx=10)
        tombol.pack(fill="x")
        ttk.Button(tombol, text="📁 Pilih Foto", command=self.pilih_foto).pack(side="left", padx=3)
        ttk.Button(tombol, text="📷 Ambil dari Kamera", command=self.buka_kamera).pack(side="left", padx=3)
        self.var_roi = tk.BooleanVar(value=True)
        ttk.Checkbutton(tombol, text="🎯 Fokus Kotak Tengah (ROI)", variable=self.var_roi).pack(side="left", padx=12)
        ttk.Button(tombol, text="🔁 Latih Ulang Model", command=self.latih_ulang).pack(side="right", padx=3)
        self.var_label = tk.StringVar(value=KELAS[0])
        ttk.Button(tombol, text="💾 Simpan ke dataset", command=self.simpan_dataset).pack(side="right", padx=3)
        ttk.Combobox(tombol, textvariable=self.var_label, values=KELAS, width=12, state="readonly").pack(side="right")
        tk.Label(tombol, text="Label:").pack(side="right")

        tengah = tk.Frame(r, padx=10, pady=8)
        tengah.pack(fill="both", expand=True)
        kiri = tk.LabelFrame(tengah, text="Foto")
        kiri.pack(side="left", fill="both", expand=True, padx=4)
        self.img_asli = tk.Label(kiri, text="Belum ada foto", width=40, height=16)
        self.img_asli.pack(side="left", padx=4, pady=4)
        self.img_hasil = tk.Label(kiri, text="Area air", width=40, height=16)
        self.img_hasil.pack(side="left", padx=4, pady=4)

        kanan = tk.LabelFrame(tengah, text="Hasil", width=330)
        kanan.pack(side="right", fill="y", padx=4)
        kanan.pack_propagate(False)
        self.lbl_hasil = tk.Label(kanan, text="-", font=("Segoe UI", 22, "bold"))
        self.lbl_hasil.pack(pady=(14, 2))
        self.lbl_indeks = tk.Label(kanan, text="Indeks kekeruhan: -", font=("Segoe UI", 12))
        self.lbl_indeks.pack()
        self.bar_indeks = ttk.Progressbar(kanan, maximum=100, length=280)
        self.bar_indeks.pack(pady=4)
        tk.Label(kanan, text="0% = jernih   |   100% = sangat keruh", fg="gray").pack()
        tk.Label(kanan, text="Probabilitas tiap kelas", font=("Segoe UI", 10, "bold")).pack(pady=(14, 2))
        self.bar, self.lbl_p = {}, {}
        for k in KELAS:
            self.lbl_p[k] = tk.Label(kanan, text=f"{LABEL_TAMPIL[k]}: -")
            self.lbl_p[k].pack(anchor="w", padx=18)
            self.bar[k] = ttk.Progressbar(kanan, maximum=100, length=280)
            self.bar[k].pack(padx=18, pady=(0, 4))
        self.lbl_info = tk.Label(kanan, text="", fg="#b00020", wraplength=290, justify="left")
        self.lbl_info.pack(padx=10, pady=10, anchor="w")

        bawah = tk.LabelFrame(r, text="Tahapan pengolahan citra")
        bawah.pack(fill="x", padx=10, pady=6)
        self.tahap = []
        for jd in ["Resize + blur", "Grayscale", "Otsu", "Morfologi", "Area air"]:
            f = tk.Frame(bawah)
            f.pack(side="left", expand=True, padx=4, pady=4)
            l = tk.Label(f)
            l.pack()
            tk.Label(f, text=jd, fg="gray").pack()
            self.tahap.append(l)

    # ---------- input ----------
    def pilih_foto(self):
        path = filedialog.askopenfilename(
            title="Pilih foto air",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua", "*.*")],
        )
        if not path:
            return
        img = baca_gambar(path)
        if img is None:
            messagebox.showerror("Error", "Foto tidak dapat dibaca.")
            return
        self.analisis(img)

    def buka_kamera(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Kamera", "Kamera tidak ditemukan. Gunakan 'Pilih Foto'.")
            return
        win = tk.Toplevel(self.root)
        win.title("Kamera")
        lbl = tk.Label(win)
        lbl.pack()
        state = {"frame": None, "jalan": True}

        def loop():
            if not state["jalan"]:
                return
            ok, fr = cap.read()
            if ok:
                state["frame"] = fr
                self.prev = ke_tk(fr, (560, 420))
                lbl.config(image=self.prev)
            win.after(30, loop)

        def tutup():
            state["jalan"] = False
            cap.release()
            win.destroy()

        def ambil():
            fr = state["frame"]
            tutup()
            if fr is not None:
                self.analisis(fr)

        ttk.Button(win, text="📸 Ambil Foto", command=ambil).pack(pady=6)
        win.protocol("WM_DELETE_WINDOW", tutup)
        loop()

    # ---------- analisis ----------
    def analisis(self, bgr):
        if self.paket is None:
            messagebox.showwarning("Model", "Model belum ada. Klik 'Latih Ulang Model'.")
            return
        self.bgr = bgr
        pakai_roi = self.var_roi.get()
        p = proses(bgr, gunakan_roi=pakai_roi)
        fitur = ekstrak_fitur(p).reshape(1, -1)
        model = self.paket["model"]
        proba_raw = model.predict_proba(fitur)[0]
        proba = {k: 0.0 for k in KELAS}
        for cls, val in zip(model.classes_, proba_raw):
            proba[str(cls)] = float(val)

        hasil = max(proba, key=proba.get)
        indeks = sum(proba[k] * BOBOT_KEKERUHAN[k] for k in KELAS)

        gbr_kiri = p["img_roi"] if pakai_roi else p["img"]
        self.foto = [ke_tk(gbr_kiri), ke_tk(p["hasil"])]
        self.img_asli.config(image=self.foto[0], text="", width=0, height=0)
        self.img_hasil.config(image=self.foto[1], text="", width=0, height=0)
        self.lbl_hasil.config(text=LABEL_TAMPIL[hasil], fg=WARNA[hasil])
        self.lbl_indeks.config(text=f"Indeks kekeruhan: {indeks:.0f}%")
        self.bar_indeks["value"] = max(0, min(100, indeks))
        for k in KELAS:
            self.lbl_p[k].config(text=f"{LABEL_TAMPIL[k]}: {proba[k]*100:.1f}%")
            self.bar[k]["value"] = max(0, min(100, proba[k] * 100))

        catatan = []
        if proba[hasil] < 0.6:
            catatan.append("Keyakinan model rendah. Foto ulang dengan cahaya dan posisi lebih baik.")
        if p["fallback"]:
            catatan.append("Segmentasi menggunakan area fokus penuh.")
        if p["luas_mask"] < 0.08:
            catatan.append("Area air terdeteksi sangat kecil.")
        self.lbl_info.config(text="\n".join(catatan))

        tahap = [p["blur"], p["gray"], p["mask_awal"], p["mask"], p["hasil"]]
        self.thumb = [ke_tk(t, (150, 150)) for t in tahap]
        for l, t in zip(self.tahap, self.thumb):
            l.config(image=t)

    # ---------- dataset & latih ----------
    def simpan_dataset(self):
        if self.bgr is None:
            messagebox.showinfo("Info", "Belum ada foto untuk disimpan.")
            return
        k = self.var_label.get()
        folder = os.path.join("dataset", k)
        os.makedirs(folder, exist_ok=True)
        nama = os.path.join(folder, f"foto_{int(time.time()*1000)}.jpg")
        cv2.imwrite(nama, self.bgr)
        messagebox.showinfo("Tersimpan", f"Foto disimpan ke {nama}")

    def latih_ulang(self):
        try:
            self.root.config(cursor="watch")
            self.root.update()
            m = latih("dataset")
            self.paket = joblib.load(MODEL_PATH)
            self.perbarui_info_model()
            messagebox.showinfo(
                "Selesai",
                f"Model dilatih ulang.\nAkurasi uji: {m['akurasi']*100:.1f}%\n\n{m['laporan']}",
            )
        except ValueError as e:
            messagebox.showerror("Gagal melatih", str(e))
        finally:
            self.root.config(cursor="")


if __name__ == "__main__":
    root = tk.Tk()
    Aplikasi(root)
    root.mainloop()
