# Deteksi Gerakan Jalan Cepat (Race Walking) — Multi-Model

Pipeline analisis gerak (motion analysis) untuk mengklasifikasi gerakan jalan cepat
per frame ke dalam **8 kelas**:

```
F1B  F1S  F2B  F2S  F3B  F3S  F4B  F4S
```

- **F1–F4** = fase langkah: 1 Tumpuan Kaki, 2 Tarikan, 3 Relaksasi, 4 Dorongan
- **B** = Benar, **S** = Salah

Alur: **Video → Landmark (MediaPipe) → Fitur Sudut/Kurva → Model → Prediksi**

---

## Instalasi

```bash
pip install -r requirements.txt
```

> MediaPipe paling stabil di Python 3.9–3.11.
> Untuk model Deep Learning (ANN, LSTM, Transformer), pastikan TensorFlow sudah terinstal.

---

## Struktur & urutan langkah

| Langkah | File                              | Fungsi                                                        |
| ------- | --------------------------------- | ------------------------------------------------------------- |
| 0       | `utils.py`                        | Konstanta landmark + fungsi hitung sudut (dipakai semua step) |
| 1       | `step1_extract_landmarks.py`      | Video → koordinat landmark per frame                          |
| 2       | `step2_features.py`               | Landmark → fitur sudut/kurva + gabung label                   |
| 3a      | `step3_train_decision_tree.py`    | Latih & evaluasi Decision Tree                                |
| 3b      | `step3_train_svm.py`              | Latih & evaluasi SVM                                          |
| 3c      | `step3_train_random_forest.py`    | Latih & evaluasi Random Forest                                |
| 3d      | `step3_train_xgboost.py`          | Latih & evaluasi XGBoost                                      |
| 3e      | `step3_train_ensemble.py`         | Latih & evaluasi Ensemble (SVM + RF + XGBoost)                |
| 3f      | `step3_train_ann.py`              | Latih & evaluasi ANN (MLP)                                    |
| 3g      | `step3_train_lstm.py`             | Latih & evaluasi LSTM                                         |
| 3h      | `step3_train_transformer.py`      | Latih & evaluasi Transformer                                  |
| 4       | `step4_inference.py`              | Prediksi video baru (batch) → CSV, kurva, video anotasi       |
| 5       | `step5_realtime.py`               | Prediksi langsung dari webcam/video (live)                    |

---

## TRAINING (langkah 1–3)

### 1. Siapkan data

- Taruh video latih di `data/videos/` (`.mp4`, `.mov`, `.avi`).
- Buat `data/labels.csv` dengan kolom `video,frame,label`.
  - `video` harus **persis** sama dengan nama file videonya (termasuk `.mp4`).
  - `frame` mulai dari **0**, mengikuti urutan frame di video.

### 2. Ekstraksi landmark & fitur

```bash
python step1_extract_landmarks.py     # -> outputs/landmarks.csv
python step2_features.py              # -> outputs/features/features.csv + curve_*.png
```

### 3. Pilih dan jalankan model

**Classical ML** — split 80:20 (train:test)

```bash
python step3_train_decision_tree.py   # -> outputs/results_decision_tree/
python step3_train_svm.py             # -> outputs/results_svm/
python step3_train_random_forest.py   # -> outputs/results_random_forest/
python step3_train_xgboost.py         # -> outputs/results_xgboost/
python step3_train_ensemble.py        # -> outputs/results_ensemble/
```

**Deep Learning** — split 70:15:15 (train:val:test)

```bash
python step3_train_ann.py             # -> outputs/results_ann/
python step3_train_lstm.py            # -> outputs/results_lstm/
python step3_train_transformer.py     # -> outputs/results_transformer/
```

---

## Struktur output per model

Setiap model menyimpan hasilnya di folder terpisah `outputs/results_[model]/`.

### Classical ML (`decision_tree`, `svm`, `random_forest`, `xgboost`, `ensemble`)

```
outputs/results_[model]/
├── config.json                  # hyperparameter yang digunakan
├── model.joblib                 # model terlatih (+ scaler/encoder jika ada)
├── classification_report.txt    # precision, recall, F1 per kelas
├── confusion_matrix.png         # matriks konfusi pada test set
└── feature_importance.png       # feature importance / permutation importance
```

> `results_decision_tree` juga memiliki `decision_tree.png` dan `tree_rules.txt`.
> `results_ensemble` tidak memiliki `feature_importance.png`.

### Deep Learning (`ann`, `lstm`, `transformer`)

```
outputs/results_[model]/
├── config.json                  # hyperparameter yang digunakan
├── model.keras                  # model terlatih (format Keras)
├── preprocessor.joblib          # scaler + label encoder + metadata
├── classification_report.txt    # precision, recall, F1 per kelas
├── confusion_matrix.png         # matriks konfusi pada test set
├── learning_curve_loss.png      # kurva loss train vs val per epoch
└── learning_curve_accuracy.png  # kurva akurasi train vs val per epoch
```

### Isi `config.json` (contoh Decision Tree)

```json
{
  "model": "DecisionTreeClassifier",
  "max_depth": 8,
  "min_samples_leaf": 20,
  "class_weight": "balanced",
  "random_state": 42,
  "split_ratio": { "train": 0.80, "test": 0.20 }
}
```

---

## INFERENCE VIDEO BARU - Batch (langkah 4)

```bash
python step4_inference.py --video data/inference/inference.mp4 --annotate
python step4_inference.py --video inference.mp4 --smooth 7
```

Output disimpan di `outputs/inferences/`:

| File | Isi |
|------|-----|
| `pred_<video>.csv` | `frame, label_pred, confidence, label_smooth` |
| `pred_curve_<video>.png` | kurva sudut + pita warna prediksi |
| `annotated_<video>.mp4` | (opsi `--annotate`) video dengan label tertempel |

---

## Fitur yang dipakai model

Tiap frame = satu baris berisi **18 fitur**:

| Grup | Fitur |
|------|-------|
| Sudut sendi (6) | `knee_L` `knee_R` `hip_L` `hip_R` `ankle_L` `ankle_R` |
| Kecepatan sudut (6) | `d_knee_L` `d_knee_R` `d_hip_L` `d_hip_R` `d_ankle_L` `d_ankle_R` |
| Posisi & jarak (6) | `foot_sep` `foot_forward` `ankleY_L` `ankleY_R` `heelY_L` `heelY_R` |

- Koordinat dari `pose_world_landmarks` MediaPipe (berpusat di titik tengah pinggul).
- LSTM dan Transformer menggunakan **sliding window** (default: 10 frame) untuk membaca pola temporal.

---

## Logika biomekanik

- **Sudut lutut** (hip-knee-ankle): lutut harus **lurus** saat menumpu; menekuk → indikasi **salah**.
- **Posisi vertikal kaki**: indikasi kontak tanah (*loss of contact*).
- **Sudut & jarak kaki**: membantu memisahkan **fase** langkah.
- **Kecepatan sudut**: membedakan lutut menekuk vs meluruskan pada sudut yang sama.

---

## Catatan data saat ini

- 4 video (2 benar, 2 salah). Kelas "salah" jauh lebih sedikit (rasio ≈6:1).
- Untuk hasil lebih kuat: **tambah video, terutama gerakan salah.**

## Langkah lanjut

- Bandingkan semua model dari `classification_report.txt` masing-masing folder.
- Pertimbangkan **dua tahap**: (1) prediksi fase 1–4, (2) prediksi benar/salah.
- Gunakan model terbaik untuk `step4_inference.py`.
