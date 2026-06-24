"""
step2_features.py
-----------------
LANGKAH 2: Landmark -> fitur biomekanik + gabung label.

Perubahan berdasarkan PDF "Race Walking Predictive Modeling and Violation Detection":
  1. Normalisasi koordinat ke pelvis (midpoint hip_L & hip_R) sebagai root joint.
  2. Butterworth low-pass filter 6 Hz (per video, pakai fps asli) menggantikan
     moving average — lebih tepat secara biomechanik untuk pose estimation.
  3. Sudut ankle dihitung dengan heel (bukan foot_index) sesuai formula PDF:
     vektor knee→ankle dan heel→ankle.
  4. Tambah fitur koordinat relatif (x, y) hip, knee, ankle per sisi terhadap
     pelvis — fitur spasial penting untuk klasifikasi fase langkah.

Fitur output (30 fitur per frame):
  Sudut (6)        : knee_L/R, hip_L/R, ankle_L/R
  Kecepatan (6)    : d_knee_L/R, d_hip_L/R, d_ankle_L/R
  Posisi vertical (4): ankleY_L/R, heelY_L/R  (relatif ke pelvis)
  Jarak kaki (2)   : foot_sep, foot_forward
  Koordinat rel (12): rel_hip_Lx/y, rel_hip_Rx/y,
                      rel_knee_Lx/y, rel_knee_Rx/y,
                      rel_ank_Lx/y, rel_ank_Rx/y

Input : outputs/landmarks.csv  (dari step 1)
        data/labels.csv         (video,frame,label — dipisah titik koma)
        data/videos/            (untuk membaca fps tiap video)
Output: outputs/features/features.csv
        outputs/features/curve_<video>.png

Jalankan: python step2_features.py
"""

import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from utils import get_point, calculate_angle

LABELS_CSV    = "data/labels.csv"
LANDMARKS_CSV = "outputs/landmarks.csv"
VIDEO_DIR     = "data/videos"
OUTPUT_CSV    = "outputs/features/features.csv"

BUTTERWORTH_CUTOFF_HZ = 6.0   # cutoff sesuai rekomendasi PDF
BUTTERWORTH_ORDER     = 4


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------

def butter_lowpass(series: np.ndarray, fps: float, cutoff: float = BUTTERWORTH_CUTOFF_HZ, order: int = BUTTERWORTH_ORDER) -> np.ndarray:
    """Terapkan Butterworth low-pass filter pada satu kolom."""
    nyq = fps / 2.0
    if cutoff >= nyq or len(series) < (order * 3 + 1):
        return series
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, series)


def smooth_butterworth(df: pd.DataFrame, cols: list, fps_map: dict) -> pd.DataFrame:
    """Filter per video dengan fps masing-masing."""
    for video, grp in df.groupby("video"):
        fps = fps_map.get(video, 30.0)
        idx = grp.index
        for col in cols:
            df.loc[idx, col] = butter_lowpass(grp[col].values, fps)
    return df


def get_fps_map(video_dir: str, video_names) -> dict:
    """Baca fps dari file video asli."""
    fps_map = {}
    for name in video_names:
        path = os.path.join(video_dir, name)
        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            fps_map[name] = fps if fps > 0 else 30.0
        else:
            fps_map[name] = 30.0
    return fps_map


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def compute_frame_features(row):
    """Hitung fitur biomekanik satu frame. Koordinat sudah relatif ke pelvis."""
    hipL  = get_point(row, "hip_L")
    hipR  = get_point(row, "hip_R")
    kneeL = get_point(row, "knee_L")
    kneeR = get_point(row, "knee_R")
    ankL  = get_point(row, "ankle_L")
    ankR  = get_point(row, "ankle_R")
    shL   = get_point(row, "shoulder_L")
    shR   = get_point(row, "shoulder_R")
    heelL = get_point(row, "heel_L")
    heelR = get_point(row, "heel_R")

    # Pelvis = midpoint kedua hip
    pelvis = (hipL + hipR) / 2.0

    # Normalisasi: semua titik dikurangi pelvis
    hipL_r  = hipL  - pelvis
    hipR_r  = hipR  - pelvis
    kneeL_r = kneeL - pelvis
    kneeR_r = kneeR - pelvis
    ankL_r  = ankL  - pelvis
    ankR_r  = ankR  - pelvis
    shL_r   = shL   - pelvis
    shR_r   = shR   - pelvis
    heelL_r = heelL - pelvis
    heelR_r = heelR - pelvis

    return {
        # --- Sudut lutut: ~180 lurus (benar saat menumpu), kecil = menekuk ---
        "knee_L": calculate_angle(hipL_r, kneeL_r, ankL_r),
        "knee_R": calculate_angle(hipR_r, kneeR_r, ankR_r),

        # --- Sudut pinggul ---
        "hip_L": calculate_angle(shL_r, hipL_r, kneeL_r),
        "hip_R": calculate_angle(shR_r, hipR_r, kneeR_r),

        # --- Sudut ankle: gunakan HEEL sesuai PDF (bukan foot_index) ---
        # vektor: knee→ankle dan heel→ankle
        "ankle_L": calculate_angle(kneeL_r, ankL_r, heelL_r),
        "ankle_R": calculate_angle(kneeR_r, ankR_r, heelR_r),

        # --- Jarak horizontal antar pergelangan kaki ---
        "foot_sep": float(np.hypot(ankL_r[0] - ankR_r[0], ankL_r[2] - ankR_r[2])),

        # --- Kaki mana yang di depan (selisih z, axis jalan) ---
        "foot_forward": float(ankL_r[2] - ankR_r[2]),

        # --- Posisi vertikal relatif pelvis (y): deteksi loss of contact ---
        "ankleY_L": float(ankL_r[1]),
        "ankleY_R": float(ankR_r[1]),
        "heelY_L":  float(heelL_r[1]),
        "heelY_R":  float(heelR_r[1]),

        # --- Koordinat relatif (x, y) terhadap pelvis: fitur spasial PDF ---
        "rel_hip_Lx":  float(hipL_r[0]),
        "rel_hip_Ly":  float(hipL_r[1]),
        "rel_hip_Rx":  float(hipR_r[0]),
        "rel_hip_Ry":  float(hipR_r[1]),
        "rel_knee_Lx": float(kneeL_r[0]),
        "rel_knee_Ly": float(kneeL_r[1]),
        "rel_knee_Rx": float(kneeR_r[0]),
        "rel_knee_Ry": float(kneeR_r[1]),
        "rel_ank_Lx":  float(ankL_r[0]),
        "rel_ank_Ly":  float(ankL_r[1]),
        "rel_ank_Rx":  float(ankR_r[0]),
        "rel_ank_Ry":  float(ankR_r[1]),
    }


def add_temporal_features(df: pd.DataFrame, angle_cols: list) -> pd.DataFrame:
    """Kecepatan sudut (turunan antar frame) dihitung per video."""
    for col in angle_cols:
        df[f"d_{col}"] = df.groupby("video")[col].diff().fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------

def plot_curves(df: pd.DataFrame):
    for video, g in df.groupby("video"):
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

        axes[0].plot(g["frame"], g["knee_L"], label="lutut kiri")
        axes[0].plot(g["frame"], g["knee_R"], label="lutut kanan")
        axes[0].axhline(177, ls="--", c="grey", lw=1, label="ambang lurus (177°)")
        axes[0].set_ylabel("sudut lutut (°)")
        axes[0].legend(loc="lower right", fontsize=8)
        axes[0].set_title(f"Kurva sudut - {video}")

        axes[1].plot(g["frame"], g["hip_L"], label="pinggul kiri")
        axes[1].plot(g["frame"], g["hip_R"], label="pinggul kanan")
        axes[1].set_ylabel("sudut pinggul (°)")
        axes[1].legend(loc="lower right", fontsize=8)

        axes[2].plot(g["frame"], g["ankle_L"], label="ankle kiri")
        axes[2].plot(g["frame"], g["ankle_R"], label="ankle kanan")
        axes[2].axhline(103, ls="--", c="C0", lw=1, alpha=0.6, label="IC dorsiflexion ~103°")
        axes[2].axhline(123, ls="--", c="C1", lw=1, alpha=0.6, label="TO plantarflexion ~123°")
        axes[2].set_ylabel("sudut ankle (°)")
        axes[2].set_xlabel("frame")
        axes[2].legend(loc="lower right", fontsize=8)

        fig.tight_layout()
        safe = os.path.splitext(video)[0].replace(os.sep, "_")
        fig.savefig(f"outputs/features/curve_{safe}.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not os.path.exists(LANDMARKS_CSV):
        print(f"Tidak ada {LANDMARKS_CSV}. Jalankan step1 dulu.")
        return

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    lm = pd.read_csv(LANDMARKS_CSV)
    print(f"Landmark dimuat: {len(lm)} frame dari {lm['video'].nunique()} video")

    lm = lm[lm["detected"] == 1].reset_index(drop=True)

    # Baca fps tiap video untuk Butterworth filter
    fps_map = get_fps_map(VIDEO_DIR, lm["video"].unique())
    print("FPS per video:", {k: round(v, 1) for k, v in fps_map.items()})

    # Hitung fitur per frame
    feats = lm.apply(compute_frame_features, axis=1, result_type="expand")
    df = pd.concat([lm[["video", "frame"]], feats], axis=1)

    # Kolom yang akan di-filter Butterworth
    angle_cols = ["knee_L", "knee_R", "hip_L", "hip_R", "ankle_L", "ankle_R"]
    smooth_cols = angle_cols + [
        "foot_sep", "foot_forward",
        "ankleY_L", "ankleY_R", "heelY_L", "heelY_R",
        "rel_hip_Lx", "rel_hip_Ly", "rel_hip_Rx", "rel_hip_Ry",
        "rel_knee_Lx", "rel_knee_Ly", "rel_knee_Rx", "rel_knee_Ry",
        "rel_ank_Lx", "rel_ank_Ly", "rel_ank_Rx", "rel_ank_Ry",
    ]

    df = smooth_butterworth(df, smooth_cols, fps_map)
    df = add_temporal_features(df, angle_cols)

    plot_curves(df)
    print("Kurva sudut tersimpan: outputs/features/curve_*.png")

    # Gabung label
    if os.path.exists(LABELS_CSV):
        labels = pd.read_csv(LABELS_CSV, sep=";")
        df = df.merge(labels, on=["video", "frame"], how="left")
        n_label = df["label"].notna().sum()
        print(f"Label tergabung: {n_label} frame berlabel dari {len(df)} frame")
        df.dropna(subset=["label"]).to_csv(OUTPUT_CSV, index=False)
    else:
        print(f"[!] {LABELS_CSV} belum ada. File fitur disimpan TANPA label.")
        df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSelesai. Fitur tersimpan di {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
