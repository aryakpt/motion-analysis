"""
step1_extract_landmarks.py
--------------------------
LANGKAH 1: Video -> frame -> MediaPipe -> koordinat landmark (CSV).

Input : semua video di folder data/videos/
Output: outputs/landmarks.csv
        kolom: video, frame, detected, lm0_x..lm32_vis (world landmarks 3D)

Catatan:
- Kita pakai pose_world_landmarks (satuan meter, titik nol = tengah pinggul),
  BUKAN pose_landmarks (normalisasi gambar). Tujuannya supaya sudut tidak
  terpengaruh jarak / posisi kamera.
- Frame yang tidak terdeteksi pose-nya tetap dicatat (detected=0) supaya
  index frame tidak bergeser saat digabung dengan label.

Jalankan: python step1_extract_landmarks.py
"""

import os
import glob
import csv

import cv2
import mediapipe as mp

from utils import landmark_columns, N_LANDMARKS

VIDEO_DIR = "data/videos"
OUTPUT_CSV = "outputs/landmarks.csv"
SAVE_FRAMES = False          # set True kalau mau menyimpan potongan frame ke disk
FRAME_DIR = "data/frames"

mp_pose = mp.solutions.pose


def extract_from_video(video_path, pose, writer, save_frames=False):
    name = os.path.basename(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [!] gagal membuka {name}")
        return 0

    frame_idx = 0
    detected_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # (opsional) simpan frame ke disk
        if save_frames:
            sub = os.path.join(FRAME_DIR, os.path.splitext(name)[0])
            os.makedirs(sub, exist_ok=True)
            cv2.imwrite(os.path.join(sub, f"frame_{frame_idx:05d}.jpg"), frame)

        # MediaPipe butuh RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        row = {"video": name, "frame": frame_idx}

        if results.pose_world_landmarks:
            detected_count += 1
            row["detected"] = 1
            for i, lm in enumerate(results.pose_world_landmarks.landmark):
                row[f"lm{i}_x"] = lm.x
                row[f"lm{i}_y"] = lm.y
                row[f"lm{i}_z"] = lm.z
                row[f"lm{i}_vis"] = lm.visibility
        else:
            row["detected"] = 0
            for i in range(N_LANDMARKS):
                row[f"lm{i}_x"] = 0.0
                row[f"lm{i}_y"] = 0.0
                row[f"lm{i}_z"] = 0.0
                row[f"lm{i}_vis"] = 0.0

        writer.writerow(row)
        frame_idx += 1

    cap.release()
    print(f"  {name}: {frame_idx} frame, terdeteksi {detected_count}")
    return frame_idx


def main():
    os.makedirs("outputs", exist_ok=True)
    videos = sorted(
        glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))
        + glob.glob(os.path.join(VIDEO_DIR, "*.mov"))
        + glob.glob(os.path.join(VIDEO_DIR, "*.avi"))
    )
    if not videos:
        print(f"Tidak ada video di {VIDEO_DIR}/ . Taruh video di sana dulu.")
        return

    fieldnames = ["video", "frame", "detected"] + landmark_columns()

    # model_complexity=2 = paling akurat (lebih lambat). Pakai 1 kalau mau cepat.
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose, open(OUTPUT_CSV, "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"Memproses {len(videos)} video...")
        for v in videos:
            extract_from_video(v, pose, writer, SAVE_FRAMES)

    print(f"\nSelesai. Landmark tersimpan di {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
