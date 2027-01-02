import numpy as np
import cv2
import csv

from train import cadangkan_model, evaluasi_cv, muat_foto_asli
from dataset_utils import METADATA_COL


def test_evaluasi_cv_kunci():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 17))
    y = np.asarray(["jernih"] * 10 + ["agak_keruh"] * 10 + ["keruh"] * 10)
    groups = np.arange(30)
    hasil = evaluasi_cv(X, y, groups, {"k_kandidat": [3, 5]}, n_splits=3, n_ulang=2)
    assert 0 <= hasil["akurasi_mean"] <= 1
    for key in (
        "akurasi_mean", "akurasi_std", "f1_macro_mean", "recall_per_kelas",
        "confusion_matrix_total", "k_terpilih_hitungan", "baseline_mayoritas",
        "n_foto", "n_grup", "n_ulang",
    ):
        assert key in hasil


def test_metadata_tidak_mengaktifkan_foto(tmp_path):
    for kelas in ("jernih", "agak_keruh", "keruh"):
        folder = tmp_path / "dataset" / kelas
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / f"{kelas}.jpg"), np.full((50, 50, 3), 100, np.uint8))
    metadata = tmp_path / "dataset" / "metadata.csv"
    rows = []
    for kelas in ("jernih", "agak_keruh", "keruh"):
        rows.append({
            "file": f"{kelas}.jpg", "kelas": kelas, "asal": "lokal",
            "diambil_sendiri": "", "sumber_atau_atribusi": "",
            "lisensi": "", "gunakan": "tidak" if kelas == "jernih" else "ya",
            "catatan": "",
        })
    with open(metadata, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COL)
        writer.writeheader()
        writer.writerows(rows)
    citra, label = muat_foto_asli(str(tmp_path / "dataset"))
    assert len(citra) == 2
    assert "jernih" not in label
