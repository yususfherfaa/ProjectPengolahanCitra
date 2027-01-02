import numpy as np

from water_core import NAMA_FITUR, buat_sintetis, ekstrak_fitur, proses


def test_fitur_penuh_dan_kunci_baru():
    rng = np.random.default_rng(42)
    img = buat_sintetis("jernih", rng)
    p = proses(img)
    fitur = ekstrak_fitur(p)
    assert len(fitur) == 17
    assert len(NAMA_FITUR) == 17
    assert np.isfinite(fitur).all()
    assert {"rasio_awal", "sentuh_tepi", "kualitas"} <= p.keys()


def test_mode_penuh_dan_citra_putih():
    img = np.full((300, 300, 3), 255, np.uint8)
    p = proses(img)
    assert p["fallback"] is True
    assert proses(img, mode="penuh")["mask"].mean() == 255
