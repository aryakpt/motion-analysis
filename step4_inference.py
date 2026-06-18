"""
step4_inference.py
------------------
LANGKAH 4 (INFERENCE): Prediksi label untuk VIDEO BARU memakai model terlatih.

Alur sama persis dengan pipeline training, tapi untuk satu video:
  video baru -> MediaPipe -> sudut/kurva (fitur identik step2) -> model -> prediksi.

PENTING: fitur dihitung dengan fungsi yang DIIMPOR dari step2_features, supaya
definisinya identik dengan saat training. Kalau cara hitung fitur berbeda sedikit
saja, prediksi jadi tidak valid.

Output:
  outputs/inferences/pred_<video>.csv     -> frame, label_pred, confidence, (label_smooth)
  outputs/inferences/pred_curve_<video>.png -> kurva sudut + warna prediksi per frame
  outputs/inferences/annotated_<video>.mp4  -> (opsional) video dengan label tertempel

Contoh pakai:
  python step4_inference.py --video data/videos_baru/test01.mp4
  python step4_inference.py --video data/videos_baru/test01.mp4 --annotate
  python step4_inference.py --video test01.mp4 --model outputs/results/model.joblib --smooth 7
"""

import os
import argparse

import cv2
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp

from utils import N_LANDMARKS
# Fungsi fitur diimpor dari step2 -> JAMINAN konsisten dengan training
from step2_features import (
    compute_frame_features,
    add_temporal_features,
    smooth_per_video,
    SMOOTH_WINDOW,
)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

NO_POSE = "NO_POSE"   # penanda frame yang pose-nya tidak terdeteksi


# -----------------------------------------------------------------------------
# 1. Ekstraksi landmark dari satu video (sama logikanya dengan step1)
# -----------------------------------------------------------------------------
def extract_landmarks(video_path):
    name = os.path.basename(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Tidak bisa membuka video: {video_path}")

    rows = []
    frame_idx = 0
    with mp_pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            row = {"video": name, "frame": frame_idx}
            if res.pose_world_landmarks:
                row["detected"] = 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    row[f"lm{i}_x"], row[f"lm{i}_y"] = lm.x, lm.y
                    row[f"lm{i}_z"], row[f"lm{i}_vis"] = lm.z, lm.visibility
            else:
                row["detected"] = 0
                for i in range(N_LANDMARKS):
                    row[f"lm{i}_x"] = row[f"lm{i}_y"] = 0.0
                    row[f"lm{i}_z"] = row[f"lm{i}_vis"] = 0.0
            rows.append(row)
            frame_idx += 1
    cap.release()
    print(f"  {name}: {frame_idx} frame, terdeteksi {sum(r['detected'] for r in rows)}")
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 2. Bangun fitur (identik step2, tanpa label)
# -----------------------------------------------------------------------------
def build_features(lm_df):
    det = lm_df[lm_df["detected"] == 1].reset_index(drop=True)
    if det.empty:
        return pd.DataFrame()
    feats = det.apply(compute_frame_features, axis=1, result_type="expand")
    df = pd.concat([det[["video", "frame"]], feats], axis=1)
    angle_cols = ["knee_L", "knee_R", "hip_L", "hip_R", "ankle_L", "ankle_R"]
    df = smooth_per_video(df, angle_cols + ["foot_sep", "foot_forward"], SMOOTH_WINDOW)
    df = add_temporal_features(df, angle_cols)
    return df


# -----------------------------------------------------------------------------
# 3. Penghalusan prediksi (mode filter) — kurangi loncatan label antar frame
# -----------------------------------------------------------------------------
def smooth_predictions(labels, window):
    if window <= 1:
        return labels
    s = pd.Series(labels)
    half = window // 2
    out = []
    for i in range(len(s)):
        seg = s.iloc[max(0, i - half): i + half + 1]
        out.append(seg.mode().iloc[0])   # label terbanyak di jendela
    return out


# -----------------------------------------------------------------------------
# 4. Visualisasi kurva + prediksi
# -----------------------------------------------------------------------------
def plot_prediction(feat_df, pred_col, video, outpath):
    classes = sorted(feat_df[pred_col].unique())
    cmap = {c: plt.cm.tab10(i % 10) for i, c in enumerate(classes)}
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(feat_df["frame"], feat_df["knee_L"], label="lutut kiri", lw=1)
    ax[0].plot(feat_df["frame"], feat_df["knee_R"], label="lutut kanan", lw=1)
    ax[0].set_ylabel("sudut lutut (deg)")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set_title(f"Prediksi - {video}")
    # pita warna prediksi
    for _, r in feat_df.iterrows():
        ax[1].axvspan(r["frame"] - 0.5, r["frame"] + 0.5,
                      color=cmap[r[pred_col]], lw=0)
    ax[1].set_yticks([])
    ax[1].set_xlabel("frame")
    handles = [plt.Line2D([0], [0], color=cmap[c], lw=6) for c in classes]
    ax[1].legend(handles, classes, ncol=len(classes), fontsize=7,
                 loc="upper center", bbox_to_anchor=(0.5, -0.4))
    fig.tight_layout()
    fig.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 5. (Opsional) tempel label ke video
# -----------------------------------------------------------------------------
def annotate_video(video_path, pred_map, conf_map, outpath):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(outpath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    idx = 0
    with mp_pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_style.get_default_pose_landmarks_style(),
                )
            label = pred_map.get(idx, NO_POSE)
            conf = conf_map.get(idx)
            color = (0, 180, 0) if label.endswith("B") else (0, 0, 220)
            if label == NO_POSE:
                color = (150, 150, 150)
            text = f"{label}  ({conf*100:.0f}%)" if conf is not None else label
            cv2.rectangle(frame, (0, 0), (w, 46), (0, 0, 0), -1)
            cv2.putText(frame, text, (12, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
            writer.write(frame)
            idx += 1
    cap.release()
    writer.release()


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path video baru")
    ap.add_argument("--model", default="outputs/results/model.joblib")
    ap.add_argument("--smooth", type=int, default=5,
                    help="jendela penghalusan prediksi (1 = tanpa penghalusan)")
    ap.add_argument("--annotate", action="store_true",
                    help="hasilkan video dengan label tertempel")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"Model {args.model} tidak ada. Jalankan step3 dulu untuk melatih model.")
        return
    bundle = joblib.load(args.model)
    clf, feat_cols = bundle["model"], bundle["features"]

    os.makedirs("outputs/inferences", exist_ok=True)
    name = os.path.basename(args.video)
    base = os.path.splitext(name)[0]

    print("Ekstraksi landmark...")
    lm_df = extract_landmarks(args.video)

    print("Hitung fitur...")
    feat = build_features(lm_df)
    if feat.empty:
        print("Tidak ada frame dengan pose terdeteksi. Inference dibatalkan.")
        return

    print("Prediksi...")
    X = feat[feat_cols].values
    pred = clf.predict(X)
    proba = clf.predict_proba(X).max(axis=1)
    feat = feat.copy()
    feat["label_pred"] = pred
    feat["confidence"] = proba.round(3)
    feat["label_smooth"] = smooth_predictions(pred, args.smooth)

    # Gabung kembali ke SEMUA frame (frame tanpa pose -> NO_POSE)
    full = lm_df[["frame"]].copy()
    full = full.merge(
        feat[["frame", "label_pred", "confidence", "label_smooth"]],
        on="frame", how="left",
    )
    full["label_pred"] = full["label_pred"].fillna(NO_POSE)
    full["label_smooth"] = full["label_smooth"].fillna(NO_POSE)

    pred_csv = f"outputs/inferences/pred_{base}.csv"
    full.to_csv(pred_csv, index=False)

    # Ringkasan
    print("\n=== Ringkasan prediksi (label_smooth) ===")
    print(full["label_smooth"].value_counts().sort_index().to_string())
    n_benar = full["label_smooth"].str.endswith("B").sum()
    n_salah = full["label_smooth"].str.endswith("S").sum()
    total_valid = n_benar + n_salah
    if total_valid:
        print(f"\nFrame BENAR : {n_benar} ({100*n_benar/total_valid:.1f}%)")
        print(f"Frame SALAH : {n_salah} ({100*n_salah/total_valid:.1f}%)")

    # Kurva
    plot_prediction(feat, "label_smooth", name, f"outputs/inferences/pred_curve_{base}.png")
    print(f"\nPrediksi  : {pred_csv}")
    print(f"Kurva     : outputs/inferences/pred_curve_{base}.png")

    if args.annotate:
        print("Membuat video beranotasi...")
        pred_map = dict(zip(full["frame"], full["label_smooth"]))
        conf_map = dict(zip(full["frame"], full["confidence"]))
        annotate_video(args.video, pred_map, conf_map, f"outputs/inferences/annotated_{base}.mp4")
        print(f"Video     : outputs/inferences/annotated_{base}.mp4")


if __name__ == "__main__":
    main()
