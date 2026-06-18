"""
step2_features.py
-----------------
LANGKAH 2: Landmark -> fitur biomekanik ("kurva") + gabung label.

Inilah bagian yang dimaksud dosen: gerakan badan bawah diubah jadi KURVA.
Kurva = sudut sendi yang berubah sepanjang frame (sudut lutut, pinggul, dst).

Yang dihitung:
  - Sudut lutut kiri & kanan   (hip-knee-ankle)   -> aturan "lutut harus lurus"
  - Sudut pinggul kiri & kanan (shoulder-hip-knee) -> panjang/fase langkah
  - Sudut pergelangan kaki kiri & kanan
  - Jarak horizontal antar pergelangan kaki        -> bantu pisahkan fase
  - Posisi vertikal tumit/ankle                     -> aturan "kontak tanah"
  - Kaki mana yang di depan
  - Kecepatan sudut (turunan terhadap waktu)        -> fitur TEMPORAL,
        membedakan lutut sedang menekuk vs meluruskan pada sudut yang sama.

Input : outputs/landmarks.csv  (dari step 1)
        data/labels.csv         (kamu yang siapkan: video,frame,label)
Output: outputs/features/features.csv          (siap untuk training)
        outputs/features/curve_<video>.png     (visualisasi kurva sudut)

Jalankan: python step2_features.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import get_point, calculate_angle

LABELS_CSV = "data/labels.csv"
LANDMARKS_CSV = "outputs/landmarks.csv"
OUTPUT_CSV = "outputs/features/features.csv"
SMOOTH_WINDOW = 5          # smoothing kurva (moving average). 1 = tanpa smoothing.


def compute_frame_features(row):
    """Hitung sudut & jarak untuk satu frame."""
    hipL, kneeL, ankL = get_point(row, "hip_L"), get_point(row, "knee_L"), get_point(row, "ankle_L")
    hipR, kneeR, ankR = get_point(row, "hip_R"), get_point(row, "knee_R"), get_point(row, "ankle_R")
    shL, shR = get_point(row, "shoulder_L"), get_point(row, "shoulder_R")
    heelL, heelR = get_point(row, "heel_L"), get_point(row, "heel_R")
    footL, footR = get_point(row, "foot_L"), get_point(row, "foot_R")

    return {
        # --- sudut lutut: ~180 lurus (benar saat menumpu), kecil = menekuk (salah) ---
        "knee_L": calculate_angle(hipL, kneeL, ankL),
        "knee_R": calculate_angle(hipR, kneeR, ankR),
        # --- sudut pinggul ---
        "hip_L": calculate_angle(shL, hipL, kneeL),
        "hip_R": calculate_angle(shR, hipR, kneeR),
        # --- sudut pergelangan kaki ---
        "ankle_L": calculate_angle(kneeL, ankL, footL),
        "ankle_R": calculate_angle(kneeR, ankR, footR),
        # --- jarak horizontal antar pergelangan kaki (bidang x-z, lihat dari atas) ---
        "foot_sep": float(np.hypot(ankL[0] - ankR[0], ankL[2] - ankR[2])),
        # --- posisi vertikal (y): untuk deteksi kontak tanah / loss of contact ---
        # di world coords MediaPipe, y makin kecil = makin ke atas
        "ankleY_L": float(ankL[1]),
        "ankleY_R": float(ankR[1]),
        "heelY_L": float(heelL[1]),
        "heelY_R": float(heelR[1]),
        # --- kaki mana yang di depan (selisih sumbu jalan, pakai z) ---
        "foot_forward": float(ankL[2] - ankR[2]),
    }


def add_temporal_features(df, angle_cols):
    """
    Tambah kecepatan sudut = selisih antar frame, DIHITUNG PER VIDEO
    (jangan sampai turunan melompat di batas antar video).
    """
    for col in angle_cols:
        df[f"d_{col}"] = df.groupby("video")[col].diff().fillna(0.0)
    return df


def smooth_per_video(df, cols, window):
    """Smoothing moving-average per video supaya kurva tidak terlalu noisy."""
    if window <= 1:
        return df
    for col in cols:
        df[col] = (
            df.groupby("video")[col]
            .transform(lambda s: s.rolling(window, center=True, min_periods=1).mean())
        )
    return df


def plot_curves(df):
    """Simpan grafik kurva sudut lutut/pinggul per video (untuk laporan skripsi)."""
    for video, g in df.groupby("video"):
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(g["frame"], g["knee_L"], label="lutut kiri")
        ax[0].plot(g["frame"], g["knee_R"], label="lutut kanan")
        ax[0].axhline(170, ls="--", c="grey", lw=1, label="ambang ~lurus")
        ax[0].set_ylabel("sudut lutut (deg)")
        ax[0].legend(loc="lower right", fontsize=8)
        ax[0].set_title(f"Kurva sudut - {video}")

        ax[1].plot(g["frame"], g["hip_L"], label="pinggul kiri")
        ax[1].plot(g["frame"], g["hip_R"], label="pinggul kanan")
        ax[1].set_ylabel("sudut pinggul (deg)")
        ax[1].set_xlabel("frame")
        ax[1].legend(loc="lower right", fontsize=8)

        fig.tight_layout()
        safe = os.path.splitext(video)[0].replace(os.sep, "_")
        fig.savefig(f"outputs/features/curve_{safe}.png", dpi=110)
        plt.close(fig)


def main():
    if not os.path.exists(LANDMARKS_CSV):
        print(f"Tidak ada {LANDMARKS_CSV}. Jalankan step1 dulu.")
        return

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    lm = pd.read_csv(LANDMARKS_CSV)
    print(f"Landmark dimuat: {len(lm)} frame dari {lm['video'].nunique()} video")

    # Hanya proses frame yang terdeteksi pose-nya
    lm = lm[lm["detected"] == 1].reset_index(drop=True)

    # Hitung fitur per frame
    feats = lm.apply(compute_frame_features, axis=1, result_type="expand")
    df = pd.concat([lm[["video", "frame"]], feats], axis=1)

    # Kurva dasar (sudut). Smoothing -> turunan (temporal)
    angle_cols = ["knee_L", "knee_R", "hip_L", "hip_R", "ankle_L", "ankle_R"]
    df = smooth_per_video(df, angle_cols + ["foot_sep", "foot_forward"], SMOOTH_WINDOW)
    df = add_temporal_features(df, angle_cols)

    # Visualisasi kurva
    plot_curves(df)
    print("Kurva sudut tersimpan: outputs/curve_*.png")

    # Gabung label
    if os.path.exists(LABELS_CSV):
        labels = pd.read_csv(LABELS_CSV)            # kolom: video, frame, label
        df = df.merge(labels, on=["video", "frame"], how="left")
        n_label = df["label"].notna().sum()
        print(f"Label tergabung: {n_label} frame berlabel dari {len(df)} frame")
        # Untuk training, buang frame tanpa label
        df_labeled = df.dropna(subset=["label"]).copy()
        df_labeled.to_csv(OUTPUT_CSV, index=False)
    else:
        print(f"[!] {LABELS_CSV} belum ada. File fitur disimpan TANPA label.")
        df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSelesai. Fitur tersimpan di {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
