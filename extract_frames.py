"""
extract_frames.py
-----------------
Extract, annotate with MediaPipe skeleton, crop, dan simpan 4 frame representatif
per grup (B dan S) untuk keperluan paper.

Output: outputs/extracted_frames/
"""

import os
import cv2
import numpy as np
import mediapipe as mp

OUT_DIR = "outputs/extracted_frames"
DATA_DIR = "data/videos"

# Koneksi skeleton MediaPipe Pose (subset yang relevan untuk tubuh)
POSE_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso
    (23, 24),            # hips
    (23, 25), (25, 27), (27, 29), (29, 31),  # left leg
    (24, 26), (26, 28), (28, 30), (30, 32),  # right leg
]

# Warna skeleton
COLOR_JOINT = (0, 255, 0)     # hijau
COLOR_BONE = (255, 255, 0)    # kuning
COLOR_LABEL = (255, 255, 255) # putih

# Frame yang dipilih per grup
GROUPS = {
    "B": {
        "video": "gerak_benar_1.mp4",
        "frames": [
            (0,   "F1B"),
            (3,   "F2B"),
            (11,  "F3B"),
            (18,  "F4B"),
        ],
    },
    "S": {
        "video": "gerak_salah_1.mp4",
        "frames": [
            (100, "F1S"),
            (108, "F2S"),
            (117, "F3S"),
            (127, "F4S"),
        ],
    },
}


def get_frame(cap, frame_idx: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError(f"Gagal membaca frame {frame_idx}")
    return frame


def detect_pose(image_bgr, pose):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    return results


def draw_skeleton(image, landmarks, h, w):
    if landmarks is None:
        return image

    pts = {}
    for idx, lm in enumerate(landmarks.landmark):
        cx, cy = int(lm.x * w), int(lm.y * h)
        pts[idx] = (cx, cy)

    for (a, b) in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(image, pts[a], pts[b], COLOR_BONE, 3, cv2.LINE_AA)

    for idx, (cx, cy) in pts.items():
        cv2.circle(image, (cx, cy), 5, COLOR_JOINT, -1, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), 5, (0, 0, 0), 1, cv2.LINE_AA)

    return image


def compute_bbox(landmarks, h, w, margin=0.15):
    """Bounding box dari semua landmark pose dengan margin."""
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]

    x_min = max(0.0, min(xs) - margin)
    x_max = min(1.0, max(xs) + margin)
    y_min = max(0.0, min(ys) - margin)
    y_max = min(1.0, max(ys) + margin)

    return (int(x_min * w), int(y_min * h),
            int(x_max * w), int(y_max * h))


def add_label_bar(image, label: str):
    """Tambahkan label di bagian bawah gambar dengan background hitam."""
    bar_h = 36
    bar = np.zeros((bar_h, image.shape[1], 3), dtype=np.uint8)
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.85, 2)[0]
    tx = (bar.shape[1] - text_size[0]) // 2
    ty = (bar_h + text_size[1]) // 2
    cv2.putText(bar, label, (tx, ty), cv2.FONT_HERSHEY_DUPLEX,
                0.85, COLOR_LABEL, 2, cv2.LINE_AA)
    return np.vstack([image, bar])


def process_group(group_name: str, video_file: str, frame_specs: list, pose):
    video_path = os.path.join(DATA_DIR, video_file)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka {video_path}")

    h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    # Tahap 1: deteksi semua pose dulu untuk mendapatkan unified crop box
    raw_frames = {}
    all_landmarks = {}
    for frame_idx, label in frame_specs:
        img = get_frame(cap, frame_idx)
        results = detect_pose(img, pose)
        raw_frames[label] = img
        all_landmarks[label] = results.pose_landmarks if results.pose_landmarks else None

    cap.release()

    # Hitung unified bounding box dari semua frame (konsisten)
    all_x, all_y = [], []
    for lm_obj in all_landmarks.values():
        if lm_obj is None:
            continue
        for lm in lm_obj.landmark:
            all_x.append(lm.x)
            all_y.append(lm.y)

    margin = 0.12
    x_min = max(0.0, min(all_x) - margin)
    x_max = min(1.0, max(all_x) + margin)
    y_min = max(0.0, min(all_y) - margin)
    y_max = min(1.0, max(all_y) + margin)

    cx1 = int(x_min * w_vid)
    cy1 = int(y_min * h_vid)
    cx2 = int(x_max * w_vid)
    cy2 = int(y_max * h_vid)

    # Pastikan aspect ratio kotak (opsional: square crop)
    cw, ch = cx2 - cx1, cy2 - cy1
    side = max(cw, ch)
    pad_x = (side - cw) // 2
    pad_y = (side - ch) // 2
    cx1 = max(0, cx1 - pad_x)
    cy1 = max(0, cy1 - pad_y)
    cx2 = min(w_vid, cx1 + side)
    cy2 = min(h_vid, cy1 + side)

    print(f"[{group_name}] Crop box: ({cx1},{cy1}) → ({cx2},{cy2})")

    # Tahap 2: gambar skeleton → crop → simpan
    results_imgs = []
    for frame_idx, label in frame_specs:
        img = raw_frames[label].copy()
        lm_obj = all_landmarks[label]
        img = draw_skeleton(img, lm_obj, h_vid, w_vid)
        crop = img[cy1:cy2, cx1:cx2]
        crop = add_label_bar(crop, label)
        out_path = os.path.join(OUT_DIR, f"{label}_frame{frame_idx}.png")
        cv2.imwrite(out_path, crop)
        print(f"  Tersimpan: {out_path}")
        results_imgs.append(crop)

    # Buat panel horizontal semua 4 frame
    target_h = max(img.shape[0] for img in results_imgs)
    panels = []
    for img in results_imgs:
        if img.shape[0] < target_h:
            pad = np.zeros((target_h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
            img = np.vstack([img, pad])
        panels.append(img)

    separator = np.zeros((target_h, 4, 3), dtype=np.uint8)
    combined = panels[0]
    for p in panels[1:]:
        combined = np.hstack([combined, separator, p])

    panel_path = os.path.join(OUT_DIR, f"panel_{group_name}.png")
    cv2.imwrite(panel_path, combined)
    print(f"  Panel: {panel_path}\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    mp_pose = mp.solutions.pose
    with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                      min_detection_confidence=0.5) as pose:
        for group_name, spec in GROUPS.items():
            print(f"\n=== Grup {group_name} | {spec['video']} ===")
            process_group(group_name, spec["video"], spec["frames"], pose)

    print("Selesai. Cek folder outputs/extracted_frames/")


if __name__ == "__main__":
    main()
