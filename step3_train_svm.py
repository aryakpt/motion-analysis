"""
step3_train_svm.py
------------------
Latih Support Vector Machine (SVM) untuk memprediksi 8 kelas gerakan jalan cepat.
Split: 80% train / 20% test (stratified).

Input : outputs/features/features.csv
Output: outputs/results_svm/
        ├── config.json
        ├── model.joblib
        ├── classification_report.txt
        ├── confusion_matrix.png
        └── feature_importance.png   (koefisien linear SVM / permutation importance)

Jalankan: python step3_train_svm.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from augment import augment_classical, print_augmentation_info

FEATURES_CSV = "outputs/features/features.csv"
OUT_DIR = "outputs/results_svm"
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
    "model": "SVC",
    "kernel": "rbf",
    "C": 10.0,
    "gamma": "scale",
    "class_weight": "balanced",
    "probability": True,
    "random_state": RANDOM_STATE,
    "scaler": "StandardScaler",
    "split_ratio": {"train": 0.80, "test": 0.20},
}


def main():
    if not os.path.exists(FEATURES_CSV):
        print(f"Tidak ada {FEATURES_CSV}. Jalankan step2 dulu.")
        return

    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(FEATURES_CSV)
    if "label" not in df.columns or df["label"].isna().all():
        print("File fitur belum punya label.")
        return
    df = df.dropna(subset=["label"]).reset_index(drop=True)

    X = df[FEATURE_COLS].values
    y = df["label"].values
    print("Distribusi kelas:")
    print(df["label"].value_counts().sort_index(), "\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_tr)} | Test: {len(X_te)}\n")

    # Augmentasi hanya pada training set
    y_tr_before = y_tr.copy()
    X_tr, y_tr = augment_classical(X_tr, y_tr, random_state=RANDOM_STATE)
    print_augmentation_info(y_tr_before, y_tr, "Gaussian Noise + SMOTE")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    clf = SVC(
        kernel=HYPERPARAMS["kernel"],
        C=HYPERPARAMS["C"],
        gamma=HYPERPARAMS["gamma"],
        class_weight=HYPERPARAMS["class_weight"],
        probability=HYPERPARAMS["probability"],
        random_state=HYPERPARAMS["random_state"],
    )
    clf.fit(X_tr_sc, y_tr)

    y_pred = clf.predict(X_te_sc)
    report = classification_report(y_te, y_pred, zero_division=0)
    print("=== Laporan klasifikasi (SVM) ===")
    print(report)
    with open(f"{OUT_DIR}/classification_report.txt", "w") as f:
        f.write("=== Laporan klasifikasi (SVM, test set) ===\n\n")
        f.write(report)

    class_counts = pd.Series(y).value_counts()
    k = min(5, int(class_counts.min()))
    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
        X_sc = scaler.fit_transform(X)
        scores = cross_val_score(clf, X_sc, y, cv=skf, scoring="f1_macro")
        print(f"StratifiedKFold (k={k}) F1-macro: {scores.mean():.3f} +/- {scores.std():.3f}\n")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix - SVM (test)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close(fig)

    perm = permutation_importance(clf, X_te_sc, y_te, n_repeats=10, random_state=RANDOM_STATE, scoring="f1_macro")
    imp = pd.Series(perm.importances_mean, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax)
    ax.set_title("Permutation Importance - SVM")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
    plt.close(fig)
    print("Fitur paling berpengaruh (permutation):")
    print(imp.sort_values(ascending=False).head(6), "\n")

    joblib.dump({"model": clf, "scaler": scaler, "features": FEATURE_COLS}, f"{OUT_DIR}/model.joblib")

    with open(f"{OUT_DIR}/config.json", "w") as f:
        json.dump(HYPERPARAMS, f, indent=2)

    print(f"Selesai. Cek folder {OUT_DIR}/")


if __name__ == "__main__":
    main()
