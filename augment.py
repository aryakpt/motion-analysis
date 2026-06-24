"""
augment.py
----------
Utilitas augmentasi data TRAINING untuk fitur biomekanik jalan cepat.
Augmentasi diterapkan HANYA pada training set (setelah train/test split).

Dua teknik yang digunakan:

1. Gaussian Noise
   Tambah noise acak ke setiap fitur, besarnya proporsional terhadap
   standar deviasi masing-masing fitur (alpha * std). Ini mensimulasikan:
   - Jitter / ketidakakuratan pose estimation MediaPipe
   - Variasi kecil postur antar pengulangan gerakan
   - Perbedaan ukuran tubuh atlet
   Noise kecil (alpha=0.02) → perubahan ~2% dari variasi normal fitur,
   sehingga nilai tetap biomechanically valid dan label tidak berubah makna.

2. SMOTE (Synthetic Minority Over-sampling Technique)
   Untuk kelas yang jumlahnya sangat sedikit (4S=53, 3S=74 frame),
   SMOTE membuat sample sintetis dengan interpolasi linier antara
   dua sample asli yang berdekatan di ruang fitur.
   Ini mengurangi bias model terhadap kelas mayoritas.

Penggunaan:
    from augment import augment_classical, augment_dl_noise
    X_tr, y_tr = augment_classical(X_tr, y_tr, random_state=42)  # classical ML
    X_tr, y_tr = augment_dl_noise(X_tr, y_tr, random_state=42)   # DL (ANN/LSTM/Transformer)
"""

import numpy as np
from imblearn.over_sampling import SMOTE


# ---------------------------------------------------------------------------
# Gaussian Noise
# ---------------------------------------------------------------------------

def gaussian_noise(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.02,
    copies: int = 1,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Duplikat setiap sample training dengan noise Gaussian proporsional
    terhadap std tiap fitur.

    Args:
        X        : fitur training (n_samples, n_features)
        y        : label (n_samples,)
        alpha    : faktor noise = alpha * std_per_feature (default 0.02 = 2%)
        copies   : jumlah salinan noisy per sample asli (default 1 → dataset 2x)
        random_state: seed reproducibility

    Returns:
        X_aug, y_aug : data asli + salinan noisy digabung & diacak
    """
    rng = np.random.default_rng(random_state)
    feature_std = X.std(axis=0)
    noise_scale = alpha * feature_std

    X_noisy_list = [X]
    y_noisy_list = [y]
    for _ in range(copies):
        noise = rng.normal(0.0, noise_scale, size=X.shape)
        X_noisy_list.append(X + noise)
        y_noisy_list.append(y)

    X_aug = np.vstack(X_noisy_list)
    y_aug = np.concatenate(y_noisy_list)

    # Acak urutan supaya batch tidak selalu [asli, noisy, asli, noisy, ...]
    idx = rng.permutation(len(X_aug))
    return X_aug[idx], y_aug[idx]


# ---------------------------------------------------------------------------
# SMOTE
# ---------------------------------------------------------------------------

def smote_oversample(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Terapkan SMOTE untuk menyeimbangkan kelas minoritas.
    k_neighbors otomatis dikurangi jika kelas terlalu sedikit.

    Returns:
        X_res, y_res : setelah SMOTE (lebih banyak sample untuk kelas minor)
    """
    # Tentukan k_neighbors aman: min(5, min_class_count - 1)
    from collections import Counter
    min_count = min(Counter(y).values())
    k = min(5, min_count - 1)
    if k < 1:
        # Kelas terlalu sedikit untuk SMOTE, skip
        return X, y

    sm = SMOTE(k_neighbors=k, random_state=random_state)
    X_res, y_res = sm.fit_resample(X, y)
    return X_res, y_res


# ---------------------------------------------------------------------------
# Pipeline gabungan
# ---------------------------------------------------------------------------

def augment_classical(
    X: np.ndarray,
    y: np.ndarray,
    noise_alpha: float = 0.02,
    noise_copies: int = 1,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pipeline untuk Classical ML:
      1. Gaussian Noise (copies=1 → 2x data)
      2. SMOTE (seimbangkan kelas minoritas)

    Urutan: noise dulu → SMOTE, supaya SMOTE juga bisa
    menginterpolasi sample noisy (lebih bervariasi).
    """
    X_aug, y_aug = gaussian_noise(X, y, alpha=noise_alpha, copies=noise_copies, random_state=random_state)
    X_aug, y_aug = smote_oversample(X_aug, y_aug, random_state=random_state)
    return X_aug, y_aug


def augment_dl_noise(
    X: np.ndarray,
    y: np.ndarray,
    noise_alpha: float = 0.02,
    noise_copies: int = 1,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pipeline untuk Deep Learning (ANN, LSTM, Transformer):
      Gaussian Noise saja — SMOTE tidak dipakai karena untuk data sekuensial
      interpolasi antar sequence bisa merusak pola temporal.
    """
    return gaussian_noise(X, y, alpha=noise_alpha, copies=noise_copies, random_state=random_state)


# ---------------------------------------------------------------------------
# Info ringkas untuk dicetak saat training
# ---------------------------------------------------------------------------

def print_augmentation_info(y_before: np.ndarray, y_after: np.ndarray, method: str):
    from collections import Counter
    before = Counter(y_before)
    after  = Counter(y_after)
    print(f"\n[Augmentasi: {method}]")
    print(f"  Jumlah sample : {len(y_before)} → {len(y_after)}")
    print(f"  Distribusi kelas setelah augmentasi:")
    for cls in sorted(after.keys()):
        b = before.get(cls, 0)
        a = after[cls]
        tag = f"+{a-b}" if a > b else ""
        print(f"    {cls}: {b} → {a} {tag}")
    print()
