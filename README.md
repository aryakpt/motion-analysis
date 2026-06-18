# Deteksi Gerakan Jalan Cepat (Race Walking) — Decision Tree

Pipeline analisis gerak (motion analysis) untuk mengklasifikasi gerakan jalan cepat
per frame ke dalam **8 kelas**:

```
F1B F1S  F2B F2S  F3B F3S  F4B F4S
```

- **F1–F4** = fase langkah: 1 Tumpuan Kaki, 2 Tarikan, 3 Relaksasi, 4 Dorongan
- **B** = Benar, **S** = Salah

Alur: **Video -> Landmark (MediaPipe) -> Sudut/Kurva -> Decision Tree -> Prediksi.**

---

## Instalasi

```bash
pip install -r requirements.txt
```

> MediaPipe paling stabil di Python 3.9-3.11.

---

## Struktur & urutan langkah

| Langkah | File                           | Fungsi                                                        |
| ------- | ------------------------------ | ------------------------------------------------------------- |
| 0       | `utils.py`                     | Konstanta landmark + fungsi hitung sudut (dipakai semua step) |
| 1       | `step1_extract_landmarks.py`   | Video -> koordinat landmark per frame                         |
| 2       | `step2_features.py`            | Landmark -> fitur sudut/kurva + gabung label                  |
| 3       | `step3_train_decision_tree.py` | Latih & evaluasi model                                        |
| 4       | `step4_inference.py`           | Prediksi video baru (batch) -> CSV, kurva, video anotasi      |
| 5       | `step5_realtime.py`            | Prediksi langsung dari webcam/video (live)                    |

---

## TRAINING (langkah 1-3)

### 1. Siapkan data

- Taruh video latih di `data/videos/` (`.mp4`, `.mov`, `.avi`).
- Buat `data/labels.csv` dengan kolom `video,frame,label` (lihat `labels_contoh.csv`).
  - `video` harus **persis** sama dengan nama file videonya (termasuk `.mp4`).
  - `frame` mulai dari **0**, mengikuti urutan frame di video.

### 2. Jalankan berurutan

```bash
python step1_extract_landmarks.py     # -> outputs/landmarks.csv
python step2_features.py              # -> outputs/features.csv + curve_*.png
python step3_train_decision_tree.py   # -> outputs/model.joblib + evaluasi
```

### Output training di `outputs/`

| File                                   | Isi                                                  |
| -------------------------------------- | ---------------------------------------------------- |
| `landmarks.csv`                        | koordinat 33 landmark per frame (world landmarks 3D) |
| `features.csv`                         | 18 fitur per frame + label                           |
| `curve_*.png`                          | kurva sudut lutut & pinggul per video                |
| `confusion_matrix.png`                 | matriks kebingungan test set                         |
| `feature_importance.png`               | fitur paling berpengaruh                             |
| `decision_tree.png` / `tree_rules.txt` | pohon keputusan (untuk skripsi)                      |
| `model.joblib`                         | model terlatih (dipakai step 4 & 5)                  |

---

## INFERENCE VIDEO BARU - Batch (langkah 4)

Untuk **menganalisis** video baru dan menghasilkan data prediksi yang bisa
dievaluasi. Tidak butuh layar; bisa dijalankan untuk banyak video.

```bash
python step4_inference.py --video data/inference/inference.mp4 --annotate
python step4_inference.py --video inference.mp4 --annotate
python step4_inference.py --video inference.mp4 --smooth 7
```

Output:
| File | Isi |
|------|-----|
| `pred_<video>.csv` | `frame, label_pred, confidence, label_smooth` (frame tanpa pose -> `NO_POSE`) |
| `pred_curve_<video>.png` | kurva sudut + pita warna prediksi |
| `annotated_<video>.mp4` | (opsi `--annotate`) video dengan label tertempel |

Memakai `model_complexity=2` (sama seperti saat training) -> ekstraksi paling akurat.

---

## Fitur yang dipakai model

Model dilatih dari **angka penyusun kurva**, BUKAN dari gambar kurvanya. Kurva PNG
hanya visualisasi. Tiap frame = satu baris berisi **18 fitur**:

**Sudut (6) - nilai-Y kurva:** `knee_L knee_R hip_L hip_R ankle_L ankle_R`
**Kecepatan sudut (6) - kemiringan kurva:** `d_knee_L d_knee_R d_hip_L d_hip_R d_ankle_L d_ankle_R`
**Posisi & jarak (6):** `foot_sep foot_forward ankleY_L ankleY_R heelY_L heelY_R`

- **Sumbu kurva:** X = nomor frame (waktu diskret), Y = sudut (derajat).
- **Titik pusat sudut:** sendi yang dianalisis adalah vertex-nya, mis. lutut adalah
  pusat untuk `calculate_angle(hip, knee, ankle)`. Sudut invarian terhadap posisi,
  jadi tidak terpengaruh letak orang di frame.
- **Pusat koordinat:** `pose_world_landmarks` MediaPipe sudah berpusat di titik
  tengah pinggul, sehingga fitur posisi otomatis relatif ke pusat tubuh.

Decision tree menilai **satu frame sekaligus** (tidak membaca bentuk kurva utuh);
fitur `d_` menitipkan informasi gerak lokal. Untuk membaca kurva sepanjang waktu,
gunakan model temporal (LSTM / 1D-CNN).

---

## Logika biomekanik

- **Sudut lutut** (hip-knee-ankle): aturan jalan cepat menuntut lutut **lurus** saat
  menumpu; menekuk -> indikasi **salah**.
- **Posisi vertikal kaki**: indikasi kontak tanah (_loss of contact_).
- **Sudut & jarak kaki**: membantu memisahkan **fase** langkah.
- **Kecepatan sudut**: membedakan lutut menekuk vs meluruskan pada sudut yang sama.

## Hal yang sengaja dijaga (sebut di metodologi)

1. **Split per video** (`GroupShuffleSplit`/`GroupKFold`) -> cegah kebocoran antar frame.
2. **`class_weight="balanced"`** + lapor **F1 per kelas** -> tangani kelas tak seimbang.
3. **World landmarks** (pusat di pinggul) -> sudut tak terpengaruh kamera.
4. **Fitur inference = fitur training** -> step 4 & 5 mengimpor fungsi dari step 2.

## Catatan data saat ini

- 4 video (2 benar, 2 salah). Kelas "salah" jauh lebih sedikit (rasio +-6:1).
- Video `gerak_benar_2` mendominasi jumlah frame -> `GroupKFold` penting.
- 51 frame bertanda `X` (di luar fase) dibuang, tidak ikut training.
- Untuk hasil lebih kuat: **tambah video, terutama gerakan salah.**

## Langkah lanjut

- Ganti ke **Random Forest** (kode hampir sama) untuk akurasi lebih tinggi.
- Naik ke model **temporal** (1D-CNN / LSTM) di atas kurva sudut.
- Pertimbangkan **dua tahap**: (1) prediksi fase 1-4, (2) prediksi benar/salah.
