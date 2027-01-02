import cv2
import numpy as np

from dataset_utils import kelompok_duplikat, miniatur_abu


def test_duplikat_dan_foto_berbeda():
    satu = np.full((100, 100, 3), 120, np.uint8)
    dua = satu.copy()
    beda = np.full((100, 100, 3), 220, np.uint8)
    grup = kelompok_duplikat([miniatur_abu(satu), miniatur_abu(dua), miniatur_abu(beda)], ambang=0.5)
    gabungan = [set(map(int, g)) for g in grup]
    assert {0, 1} in [set(g) for g in gabungan]
    assert set(gabungan[0]) != {0, 1, 2}
