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
from water_core import BOBOT_KEKERUHAN, KELAS, LABEL_TAMPIL, ekstrak_fitur, proses, pilih_fitur
from dataset_utils import simpan_foto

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
        lebar = min(1100, root.winfo_screenwidth() - 40)
        tinggi = min(760, root.winfo_screenheight() - 80)
        root.geometry(f"{lebar}x{tinggi}")
        root.minsize(900, 600)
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
                try:
                    latih(sintetis=True)
                except Exception as exc:
                    messagebox.showerror("Gagal membuat model demo", str(exc))
                    return None
                finally:
                    self.root.config(cursor="")
                try:
                    return joblib.load(MODEL_PATH)
                except Exception as exc:
                    messagebox.showerror(
                        "Gagal memuat model",
                        f"Model baru gagal dimuat: {type(exc).__name__}: {str(exc)[:180]}",
                    )
                    return None
            else:
                return None
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror(
                "Model gagal dimuat",
                f"{type(exc).__name__}: {str(exc)[:180]}\n\n"
                "Jalankan python train.py untuk membuat model baru.",
            )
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
        ttk.Button(tombol, text="🔁 Latih Ulang Model", command=self.latih_ulang).pack(side="right", padx=3)
        self.var_label = tk.StringVar(value="— pilih label —")
        ttk.Button(tombol, text="💾 Simpan ke dataset", command=self.simpan_dataset).pack(side="right", padx=3)
        ttk.Combobox(tombol, textvariable=self.var_label, values=["— pilih label —", *KELAS], width=16, state="readonly").pack(side="right")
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

    # ---------- analisis ----------
    def analisis(self, bgr):
        try:
            if self.paket is None:
                messagebox.showwarning("Model", "Model belum ada. Klik 'Latih Ulang Model'.")
                return
            self.bgr = bgr
            p = proses(bgr)
            fitur = ekstrak_fitur(p).reshape(1, -1)
            subset = self.paket.get("meta", {}).get("fitur")
            if subset and subset != "semua17":
                fitur = pilih_fitur(fitur, subset)
            model = self.paket["model"]
            proba_raw = model.predict_proba(fitur)[0]
        except Exception as exc:
            messagebox.showerror("Gagal menganalisis", str(exc))
            return
        proba = {k: 0.0 for k in KELAS}
        for cls, val in zip(model.classes_, proba_raw):
            proba[str(cls)] = float(val)

        hasil = max(proba, key=proba.get)
        indeks = sum(proba[k] * BOBOT_KEKERUHAN[k] for k in KELAS)

        self.foto = [ke_tk(p["img"]), ke_tk(p["hasil"])]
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
        if p.get("kualitas") == "ragu":
            catatan.append(
                f"Segmentasi kurang yakin (luas mask {p['luas_mask']*100:.1f}%, "
                f"sentuh tepi {p['sentuh_tepi']*100:.1f}%)."
            )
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
        if k == "— pilih label —":
            messagebox.showwarning("Label belum dipilih", "Pilih label sebenarnya sebelum menyimpan.")
            return
        try:
            nama = simpan_foto(self.bgr, k, "dataset", sumber="aplikasi")
            messagebox.showinfo("Tersimpan", f"Foto disimpan ke {nama}")
        except ValueError as exc:
            messagebox.showerror("Foto ditolak", str(exc))
        except Exception as exc:
            messagebox.showerror("Gagal menyimpan", str(exc))

    def latih_ulang(self):
        if not messagebox.askyesno("Konfirmasi", "Model saat ini akan diganti. Backup dibuat otomatis?"):
            return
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
        except Exception as exc:
            messagebox.showerror(
                "Gagal melatih",
                f"{type(exc).__name__}: {str(exc)[:180]}",
            )
        finally:
            self.root.config(cursor="")


if __name__ == "__main__":
    root = tk.Tk()
    Aplikasi(root)
    root.mainloop()
