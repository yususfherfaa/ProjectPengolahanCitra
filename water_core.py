"""Inti pengolahan citra: preprocessing, segmentasi adaptif, morfologi, ekstraksi fitur.

Kelompok 17 - Pengolahan Citra
"""
import cv2
import numpy as np

UKURAN = (300, 300)
KELAS = ["jernih", "agak_keruh", "keruh"]
LABEL_TAMPIL = {"jernih": "Jernih", "agak_keruh": "Agak Keruh", "keruh": "Keruh"}
BOBOT_KEKERUHAN = {"jernih": 0.0, "agak_keruh": 50.0, "keruh": 100.0}

NAMA_FITUR = [
    "mean_R", "std_R",
    "mean_G", "std_G",
    "mean_B", "std_B",
    "mean_H", "std_H",
    "mean_S", "std_S",
    "mean_V", "std_V",
    "mean_gray", "std_gray",
    "saturasi_rel",
    "indeks_kejernihan",
    "gradien_tajam",
]

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
RASIO_FALLBACK_MIN = 0.05
RASIO_FALLBACK_MAX = 0.95

KELOMPOK_FITUR = {
    "semua17": list(NAMA_FITUR),
    "tanpa_sobel": [nama for nama in NAMA_FITUR if nama != "gradien_tajam"],
    "rgb6": [nama for nama in NAMA_FITUR[:6]],
    "hsv6": [nama for nama in NAMA_FITUR[6:12]],
    "rgb_hsv12": [nama for nama in NAMA_FITUR[:12]],
    "tambahan3": [nama for nama in NAMA_FITUR[13:]],
}


def pilih_fitur(X, nama_kelompok):
    """Pilih subset kolom fitur berdasarkan nama kelompok yang terdaftar."""
    if nama_kelompok not in KELOMPOK_FITUR:
        raise ValueError(f"Kelompok fitur tidak dikenal: {nama_kelompok}")
    nama_pilih = KELOMPOK_FITUR[nama_kelompok]
    indeks = [NAMA_FITUR.index(nama) for nama in nama_pilih]
    return np.asarray(X)[:, indeks]


def proses(bgr, gunakan_roi=False, roi_persen=50, mode=None, fallback_max=None):
    """Jalankan seluruh tahapan pengolahan citra dengan opsi ROI atau segmentasi adaptif.

    Tahapan:
    1. Validasi input & konversi channel
    2. Resize standar (300x300) & Gaussian Blur (5x5)
    3. Konversi ruang warna: BGR -> HSV & BGR -> Grayscale
    4. Penentuan Area Masking:
       - Mode ROI: Kotak bidik tengah langsung mengekstrak cairan di dalam gelas (bebas noise background)
       - Mode Otomatis: Deteksi polaritas latar (border vs center) + Otsu + Morfologi
    5. Filter kontur & mask area air
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("Gambar input kosong atau tidak valid.")

    # Normalisasi format channel
    if len(bgr.shape) == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    # 1. Resize & Blur
    img = cv2.resize(bgr, UKURAN)
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. Ruang Warna
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Siapkan bounding box ROI
    persen = float(np.clip(roi_persen, 15, 95)) / 100.0
    h_box = int(h * persen)
    w_box = int(w * persen)
    x1 = (w - w_box) // 2
    y1 = (h - h_box) // 2
    x2 = x1 + w_box
    y2 = y1 + h_box
    roi_box = (x1, y1, w_box, h_box)

    # Buat preview dengan kotak bidik ROI modern
    img_roi = img.copy()
    warna_box = (0, 255, 128)
    cv2.rectangle(img_roi, (x1, y1), (x2, y2), warna_box, 2)
    len_corner = max(10, int(min(w_box, h_box) * 0.15))
    th = 3
    # Aksen sudut
    cv2.line(img_roi, (x1, y1), (x1 + len_corner, y1), warna_box, th)
    cv2.line(img_roi, (x1, y1), (x1, y1 + len_corner), warna_box, th)
    cv2.line(img_roi, (x2, y1), (x2 - len_corner, y1), warna_box, th)
    cv2.line(img_roi, (x2, y1), (x2, y1 + len_corner), warna_box, th)
    cv2.line(img_roi, (x1, y2), (x1 + len_corner, y2), warna_box, th)
    cv2.line(img_roi, (x1, y2), (x1, y2 - len_corner), warna_box, th)
    cv2.line(img_roi, (x2, y2), (x2 - len_corner, y2), warna_box, th)
    cv2.line(img_roi, (x2, y2), (x2, y2 - len_corner), warna_box, th)
    cv2.putText(
        img_roi, "TARGET AIR (ROI)", (x1 + 6, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, warna_box, 1, cv2.LINE_AA
    )

    if mode is None:
        mode = "roi" if gunakan_roi else "otsu"
    if mode not in {"otsu", "roi", "penuh"}:
        raise ValueError("mode harus 'otsu', 'roi', atau 'penuh'")
    if fallback_max is None:
        fallback_max = RASIO_FALLBACK_MAX

    if mode == "penuh":
        mask = np.full_like(gray, 255)
        mask_awal = mask.copy()
        fallback = False
        t = 0.0
        rasio_awal = 1.0
    elif mode == "roi":
        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255
        mask_awal = mask.copy()
        fallback = False
        t = 0.0
        rasio_awal = float(mask_awal.mean() / 255.0)
    else:
        # 3. Deteksi Polaritas Latar Belakang (Border vs Center)
        border_px = np.concatenate([
            gray[:max(1, int(h * 0.06)), :].ravel(),
            gray[-max(1, int(h * 0.06)):, :].ravel(),
            gray[:, :max(1, int(w * 0.06))].ravel(),
            gray[:, -max(1, int(w * 0.06)):].ravel(),
        ])
        border_mean = float(border_px.mean())
        border_std = float(border_px.std())
        t_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = float(t_val)

        center_px = gray[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
        center_mean = float(center_px.mean())

        # Jika background tidak seragam (misal ruangan webcam dengan baju/atap),
        # tentukan polaritas berdasarkan posisi objek tengah vs threshold Otsu
        if border_std > 35.0:
            if center_mean < t:
                _, mask_awal = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            else:
                _, mask_awal = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif border_mean > t:
            _, mask_awal = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, mask_awal = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        rasio = float(mask_awal.mean() / 255.0)
        rasio_awal = rasio
        fallback = (rasio < RASIO_FALLBACK_MIN or rasio > fallback_max)
        if fallback:
            # Fallback ke area tengah gambar
            mask_awal = np.zeros_like(gray)
            mask_awal[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = 255

        # 4. Morfologi: Opening & Closing
        buka = cv2.morphologyEx(mask_awal, cv2.MORPH_OPEN, KERNEL)
        tutup = cv2.morphologyEx(buka, cv2.MORPH_CLOSE, KERNEL)

        # 5. Filter Kontur: pertahankan area air yang signifikan
        kont, _ = cv2.findContours(tutup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(tutup)
        min_area = 0.005 * UKURAN[0] * UKURAN[1]  # 0.5% area
        ada_kontur = False

        for c in kont:
            if cv2.contourArea(c) >= min_area:
                cv2.drawContours(mask, [c], -1, 255, -1)
                ada_kontur = True

        if not ada_kontur or (mask.mean() / 255.0 < 0.05):
            mask = tutup if (tutup.mean() / 255.0 >= 0.05) else np.full_like(gray, 255)
            fallback = True

    hasil = cv2.bitwise_and(blur, blur, mask=mask)
    luas_mask = float(mask.mean() / 255.0)
    tepi = np.concatenate([
        mask[:max(1, int(h * 0.06)), :].ravel(),
        mask[-max(1, int(h * 0.06)):, :].ravel(),
        mask[:, :max(1, int(w * 0.06))].ravel(),
        mask[:, -max(1, int(w * 0.06)):].ravel(),
    ])
    sentuh_tepi = float(np.mean(tepi == 255))
    kualitas = "ragu" if fallback or luas_mask > 0.85 or sentuh_tepi > 0.50 else "baik"
    return dict(
        img=img, blur=blur, hsv=hsv, gray=gray, otsu_t=float(t),
        mask_awal=mask_awal, mask=mask, hasil=hasil,
        fallback=fallback, luas_mask=luas_mask,
        rasio_awal=rasio_awal, sentuh_tepi=sentuh_tepi, kualitas=kualitas,
        gunakan_roi=gunakan_roi, roi_box=roi_box, img_roi=img_roi
    )


def ekstrak_fitur(p):
    """Ekstrak 17 fitur statistik dan pengolahan citra dari area air.

    Fitur:
    - 1-6   : mean & std deviasi R, G, B
    - 7-12  : mean & std deviasi H, S, V
    - 13-14 : mean & std deviasi Grayscale (kontras)
    - 15    : rasio saturasi relatif S / (V + 1e-6)
    - 16    : indeks kejernihan (persentase piksel netral transparan S < 40 & V > 110)
    - 17    : rata-rata magnitudo gradien Sobel (ketajaman refleksi/tepi air)
    """
    rgb = cv2.cvtColor(p["blur"], cv2.COLOR_BGR2RGB)
    hsv = p["hsv"]
    mask = p["mask"]
    fitur = []

    # 12 Fitur Warna (RGB & HSV)
    for citra in (rgb, hsv):
        for c in range(3):
            m, s = cv2.meanStdDev(citra[:, :, c], mask=mask)
            fitur.append(float(m[0][0]))
            fitur.append(float(s[0][0]))

    # Fitur 13 & 14: Grayscale (Mean & Kontras/Std)
    m_gray, s_gray = cv2.meanStdDev(p["gray"], mask=mask)
    fitur.append(float(m_gray[0][0]))
    fitur.append(float(s_gray[0][0]))

    # Fitur 15: Saturasi Relatif
    mean_s = cv2.mean(hsv[:, :, 1], mask=mask)[0]
    mean_v = cv2.mean(hsv[:, :, 2], mask=mask)[0]
    fitur.append(float(mean_s / (mean_v + 1e-6)))

    # Fitur 16: Indeks Kejernihan (Achromatic specular highlight/transparency)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]
    netral = (s_channel < 40) & (v_channel > 110) & (mask == 255)
    total_mask = max(1, int((mask == 255).sum()))
    fitur.append(float(netral.sum() / total_mask))

    # Fitur 17: Ketajaman Gradien Sobel (Refleksi specular air jernih vs air keruh baur)
    sobelx = cv2.Sobel(p["gray"], cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(p["gray"], cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobelx**2 + sobely**2)
    m_grad = cv2.mean(grad_mag, mask=mask)[0]
    fitur.append(float(m_grad))

    return np.array(fitur, dtype=np.float64)


def buat_sintetis(kelas, rng):
    """Buat gambar sintetis realistis dari berbagai skenario (latar putih, gelap, dan netral)."""
    scenario = int(rng.integers(3))  # 0: latar putih, 1: latar gelap/splash, 2: close-up/netral

    if scenario == 0:
        # Latar putih (gelas laboratorium standar)
        bg_col = (int(rng.integers(240, 255)), int(rng.integers(240, 255)), int(rng.integers(240, 255)))
        img = np.full((400, 400, 3), bg_col, np.uint8)
        gx0 = int(rng.integers(80, 120))
        gy0 = int(rng.integers(70, 100))
        gw = int(rng.integers(180, 220))
        gh = int(rng.integers(210, 250))

        if kelas == "jernih":
            # Air jernih transparan: hampir senada latar putih, kebiruan muda, saturasi sangat rendah
            air_col = (int(rng.integers(220, 245)), int(rng.integers(225, 248)), int(rng.integers(230, 250)))
            noise = rng.normal(0, 4, (gh, gw, 3))
        elif kelas == "agak_keruh":
            # Air agak keruh: sedikit kekuningan/keputihan baur (milky), opasitas sedang
            air_col = (int(rng.integers(170, 205)), int(rng.integers(180, 215)), int(rng.integers(175, 210)))
            noise = rng.normal(0, 6, (gh, gw, 3))
        else:  # keruh
            # Air keruh: pekat kecoklatan (lumpur) ATAU hitam/gelap pekat (limbah/kopi/teh pekat)
            if rng.random() < 0.5:
                air_col = (int(rng.integers(50, 100)), int(rng.integers(80, 130)), int(rng.integers(110, 160)))
            else:
                air_col = (int(rng.integers(15, 60)), int(rng.integers(15, 60)), int(rng.integers(15, 60)))
            noise = rng.normal(0, 8, (gh, gw, 3))

        patch = np.clip(np.array(air_col) + noise, 0, 255).astype(np.uint8)
        img[gy0:gy0 + gh, gx0:gx0 + gw] = patch
        if rng.random() < 0.7:
            cv2.line(img, (gx0 + 20, gy0 + 10), (gx0 + 35, gy0 + gh - 15), (230, 235, 240), int(rng.integers(2, 5)))
        cv2.rectangle(img, (gx0, gy0), (gx0 + gw, gy0 + gh), (180, 180, 180), 2)

    elif scenario == 1:
        # Latar gelap / hitam (percikan air / wadah di latar gelap)
        bg_col = (int(rng.integers(10, 35)), int(rng.integers(10, 35)), int(rng.integers(10, 35)))
        img = np.full((400, 400, 3), bg_col, np.uint8)

        if kelas == "jernih":
            # Percikan jernih: specular highlights putih/terang, saturasi sangat rendah, tepi tajam
            for _ in range(int(rng.integers(60, 120))):
                cx = int(rng.integers(40, 360))
                cy = int(rng.integers(40, 360))
                r = int(rng.integers(3, 18))
                v = int(rng.integers(150, 255))
                col = (v - int(rng.integers(0, 10)), v, v + int(rng.integers(0, 15)))
                cv2.circle(img, (cx, cy), r, col, -1)
            pts = np.array([[int(rng.integers(50, 350)), int(rng.integers(50, 350))] for _ in range(6)], np.int32)
            cv2.polylines(img, [pts], False, (220, 230, 240), int(rng.integers(4, 12)))
        elif kelas == "agak_keruh":
            # Cairan agak keruh di latar gelap: baur merata, kekuningan
            cx, cy = 200, 200
            for r in range(120, 20, -10):
                cv2.circle(
                    img, (cx, cy), r,
                    (int(rng.integers(100, 140)), int(rng.integers(120, 160)), int(rng.integers(120, 150))),
                    -1,
                )
        else:  # keruh
            # Cairan keruh di latar gelap: pekat lumpur kecoklatan atau hitam pekat
            cx, cy = 200, 200
            if rng.random() < 0.5:
                col = (int(rng.integers(40, 80)), int(rng.integers(70, 110)), int(rng.integers(100, 140)))
            else:
                col = (int(rng.integers(15, 55)), int(rng.integers(15, 55)), int(rng.integers(15, 55)))
            cv2.circle(img, (cx, cy), int(rng.integers(90, 140)), col, -1)

    else:
        # Close-up air / wadah di latar netral (meja abu-abu/kayu terang)
        bg_val = int(rng.integers(130, 180))
        img = np.full((400, 400, 3), bg_val, np.uint8)
        gx0 = int(rng.integers(40, 80))
        gy0 = int(rng.integers(40, 80))
        gw = int(rng.integers(240, 300))
        gh = int(rng.integers(240, 300))

        if kelas == "jernih":
            air_col = (int(rng.integers(190, 230)), int(rng.integers(200, 235)), int(rng.integers(210, 245)))
            noise = rng.normal(0, 5, (gh, gw, 3))
        elif kelas == "agak_keruh":
            air_col = (int(rng.integers(140, 180)), int(rng.integers(155, 195)), int(rng.integers(150, 190)))
            noise = rng.normal(0, 8, (gh, gw, 3))
        else:  # keruh
            if rng.random() < 0.5:
                air_col = (int(rng.integers(50, 95)), int(rng.integers(75, 120)), int(rng.integers(95, 145)))
            else:
                air_col = (int(rng.integers(15, 55)), int(rng.integers(15, 55)), int(rng.integers(15, 55)))
            noise = rng.normal(0, 10, (gh, gw, 3))

        patch = np.clip(np.array(air_col) + noise, 0, 255).astype(np.uint8)
        img[gy0:gy0 + gh, gx0:gx0 + gw] = patch
        if rng.random() < 0.7:
            cv2.line(img, (gx0 + 20, gy0 + 10), (gx0 + 35, gy0 + gh - 15), (230, 235, 240), int(rng.integers(2, 5)))

    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def tambah_kondensasi(bgr, rng):
    """Simulasikan embun tipis di permukaan luar kaca tanpa mengubah label air."""
    h, w = bgr.shape[:2]
    alpha = float(rng.uniform(0.06, 0.20))
    warna_kabut = int(rng.integers(185, 241))
    kabut = np.full_like(bgr, warna_kabut)
    hasil = cv2.addWeighted(bgr, 1.0 - alpha, kabut, alpha, 0)

    lapisan = hasil.copy()
    jumlah_tetes = max(18, int(h * w / 1800))
    for _ in range(jumlah_tetes):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        rx = max(2, int(rng.integers(2, max(3, w // 45))))
        ry = max(2, int(rx * rng.uniform(0.65, 1.35)))
        warna = int(rng.integers(175, 256))
        cv2.ellipse(lapisan, (x, y), (rx, ry), int(rng.integers(0, 180)), 0, 360, (warna,) * 3, -1)
        cv2.ellipse(
            lapisan,
            (x - max(1, rx // 3), y - max(1, ry // 3)),
            (max(1, rx // 3), max(1, ry // 3)),
            0,
            180,
            330,
            (255, 255, 255),
            1,
        )

    hasil = cv2.addWeighted(hasil, 0.78, lapisan, 0.22, 0)
    ukuran_blur = int(rng.choice([3, 5, 7]))
    return cv2.GaussianBlur(hasil, (ukuran_blur, ukuran_blur), 0)
