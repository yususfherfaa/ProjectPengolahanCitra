import numpy as np

from train import cadangkan_model, evaluasi_cv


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
