"""
step3_train_transformer.py
--------------------------
Latih Transformer (Time-Series Classifier) dengan PyTorch untuk memprediksi 8 kelas.
Data diubah menjadi sekuens sliding window antar frame.
Split: 70% train / 15% val / 15% test (stratified per sequence).
Best model diambil dari val loss terkecil; early stopping patience=5.

Arsitektur: Linear projection -> Positional Encoding -> Transformer Encoder -> GlobalAvgPool -> Dense

Input : outputs/features/features.csv
Output: outputs/results_transformer/
        ├── config.json
        ├── model.pt
        ├── preprocessor.joblib
        ├── classification_report.txt
        ├── confusion_matrix.png
        ├── learning_curve_loss.png
        └── learning_curve_accuracy.png

Jalankan: python step3_train_transformer.py
"""

import json
import math
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from augment import augment_dl_noise, print_augmentation_info

FEATURES_CSV = "outputs/features/features.csv"
OUT_DIR = "outputs/results_transformer"
RANDOM_STATE = 42

FEATURE_COLS = [
    "knee_L", "knee_R", "hip_L", "hip_R", "ankle_L", "ankle_R",
    "foot_sep", "foot_forward",
    "ankleY_L", "ankleY_R", "heelY_L", "heelY_R",
    "d_knee_L", "d_knee_R", "d_hip_L", "d_hip_R", "d_ankle_L", "d_ankle_R",
    "rel_hip_Lx", "rel_hip_Ly", "rel_hip_Rx", "rel_hip_Ry",
    "rel_knee_Lx", "rel_knee_Ly", "rel_knee_Rx", "rel_knee_Ry",
    "rel_ank_Lx", "rel_ank_Ly", "rel_ank_Rx", "rel_ank_Ry",
]

HYPERPARAMS = {
    "model": "Transformer (Time-Series) - PyTorch",
    "window_size": 10,
    "d_model": 64,
    "num_heads": 4,
    "ff_dim": 128,
    "num_transformer_blocks": 2,
    "dropout": 0.2,
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 50,
    "early_stopping_patience": 5,
    "lr_scheduler": "ReduceLROnPlateau (factor=0.5, patience=8)",
    "scaler": "StandardScaler",
    "split_ratio": {"train": 0.70, "val": 0.15, "test": 0.15},
}

DEVICE = (
    torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available()
    else torch.device("cpu")
)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerModel(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        d_model = HYPERPARAMS["d_model"]
        self.proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=HYPERPARAMS["dropout"])
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=HYPERPARAMS["num_heads"],
            dim_feedforward=HYPERPARAMS["ff_dim"],
            dropout=HYPERPARAMS["dropout"],
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=HYPERPARAMS["num_transformer_blocks"])
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.pos_enc(self.proj(x))
        x = self.encoder(x)
        x = x.mean(dim=1)          # Global average pooling along sequence
        return self.head(x)


def make_sequences(X: np.ndarray, y: np.ndarray, window: int):
    Xs, ys = [], []
    for i in range(len(X) - window + 1):
        Xs.append(X[i: i + window])
        ys.append(y[i + window - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y_batch)
            correct += (logits.argmax(1) == y_batch).sum().item()
            total += len(y_batch)
    return total_loss / total, correct / total


def plot_learning_curve(history: dict, out_dir: str):
    epochs = range(1, len(history["train_loss"]) + 1)
    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(epochs, history[f"train_{metric}"], label=f"Train {metric.capitalize()}")
        ax.plot(epochs, history[f"val_{metric}"], label=f"Val {metric.capitalize()}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"Learning Curve - {metric.capitalize()} (Transformer)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{out_dir}/learning_curve_{metric}.png", dpi=120)
        plt.close(fig)


def main():
    if not os.path.exists(FEATURES_CSV):
        print(f"Tidak ada {FEATURES_CSV}. Jalankan step2 dulu.")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    print(f"Device: {DEVICE}\n")

    df = pd.read_csv(FEATURES_CSV)
    if "label" not in df.columns or df["label"].isna().all():
        print("File fitur belum punya label.")
        return
    df = df.dropna(subset=["label"]).reset_index(drop=True)

    X_raw = df[FEATURE_COLS].values
    y_raw = df["label"].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    num_classes = len(le.classes_)

    print("Distribusi kelas (frame level):")
    print(df["label"].value_counts().sort_index(), "\n")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw).astype(np.float32)

    window = HYPERPARAMS["window_size"]
    X_seq, y_seq = make_sequences(X_scaled, y_enc, window)
    print(f"Jumlah sequence: {len(X_seq)} (window={window})\n")

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_seq, y_seq, test_size=0.30, random_state=RANDOM_STATE, stratify=y_seq)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_tmp)
    print(f"Train: {len(X_tr)} | Val: {len(X_val)} | Test: {len(X_te)}\n")

    # Augmentasi hanya pada training set (Gaussian Noise pada sequence)
    _win, _feat = X_tr.shape[1], X_tr.shape[2]
    y_tr_before = y_tr.copy()
    X_tr_2d = X_tr.reshape(len(X_tr), -1)
    X_tr_2d, y_tr = augment_dl_noise(X_tr_2d, y_tr, random_state=RANDOM_STATE)
    X_tr = X_tr_2d.reshape(len(X_tr_2d), _win, _feat)
    print_augmentation_info(y_tr_before, y_tr, "Gaussian Noise (sequence)")

    bs = HYPERPARAMS["batch_size"]
    train_loader = make_loader(X_tr, y_tr, bs, shuffle=True)
    val_loader = make_loader(X_val, y_val, bs, shuffle=False)
    test_loader = make_loader(X_te, y_te, bs, shuffle=False)

    model = TransformerModel(len(FEATURE_COLS), num_classes).to(DEVICE)
    print(model, "\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=HYPERPARAMS["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(1, HYPERPARAMS["epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)

        history["train_loss"].append(tr_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"Epoch {epoch:3d} | train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= HYPERPARAMS["early_stopping_patience"]:
                print(f"\nEarly stopping di epoch {epoch} (patience={HYPERPARAMS['early_stopping_patience']})")
                break

    model.load_state_dict(best_state)
    plot_learning_curve(history, OUT_DIR)

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch.to(DEVICE))
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y_batch.numpy())

    y_pred_labels = le.inverse_transform(all_preds)
    y_te_labels = le.inverse_transform(all_labels)

    report = classification_report(y_te_labels, y_pred_labels, zero_division=0)
    print("\n=== Laporan klasifikasi (Transformer) ===")
    print(report)
    with open(f"{OUT_DIR}/classification_report.txt", "w") as f:
        f.write("=== Laporan klasifikasi (Transformer, test set) ===\n\n")
        f.write(report)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_te_labels, y_pred_labels, ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix - Transformer (test)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close(fig)

    torch.save({"model_state": best_state, "input_dim": len(FEATURE_COLS), "num_classes": num_classes, "window_size": window}, f"{OUT_DIR}/model.pt")
    joblib.dump({"scaler": scaler, "label_encoder": le, "features": FEATURE_COLS, "window_size": window}, f"{OUT_DIR}/preprocessor.joblib")

    with open(f"{OUT_DIR}/config.json", "w") as f:
        json.dump(HYPERPARAMS, f, indent=2)

    print(f"Selesai. Cek folder {OUT_DIR}/")


if __name__ == "__main__":
    main()
