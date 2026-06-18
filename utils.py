"""
utils.py
--------
Fungsi & konstanta yang dipakai di semua step.
"""

import numpy as np

# -----------------------------------------------------------------------------
# Index landmark MediaPipe Pose (total 33 titik).
# Untuk jalan cepat kita fokus ke badan bagian bawah + bahu (acuan sudut pinggul).
# -----------------------------------------------------------------------------
LM = {
    "shoulder_L": 11, "shoulder_R": 12,
    "hip_L": 23,      "hip_R": 24,
    "knee_L": 25,     "knee_R": 26,
    "ankle_L": 27,    "ankle_R": 28,
    "heel_L": 29,     "heel_R": 30,
    "foot_L": 31,     "foot_R": 32,
}

# Semua 33 landmark akan disimpan, tapi ini yang dipakai untuk fitur.
N_LANDMARKS = 33


def calculate_angle(a, b, c):
    """
    Hitung sudut (derajat) di titik b, dibentuk oleh tiga titik a-b-c.
    Bekerja di 3D (pakai world landmark x,y,z).
    Contoh: calculate_angle(hip, knee, ankle) -> sudut lutut.
            ~180 derajat = lurus, makin kecil = makin menekuk.
    """
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def get_point(row, name):
    """Ambil koordinat 3D (x,y,z) sebuah landmark dari satu baris dataframe."""
    i = LM[name]
    return np.array([row[f"lm{i}_x"], row[f"lm{i}_y"], row[f"lm{i}_z"]])


def landmark_columns():
    """Nama kolom untuk menyimpan 33 landmark x,y,z,visibility."""
    cols = []
    for i in range(N_LANDMARKS):
        cols += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_vis"]
    return cols
