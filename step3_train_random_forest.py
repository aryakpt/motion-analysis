"""
step3_train_random_forest.py
----------------------------
Latih Random Forest untuk memprediksi 8 kelas gerakan jalan cepat.
Split: 80% train / 20% test (stratified).

Input : outputs/features/features.csv
Output: outputs/results_random_forest/
        ├── config.json
        ├── model.joblib
        ├── classification_report.txt
        ├── confusion_matrix.png
        └── feature_importance.png

Jalankan: python step3_train_random_forest.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from augment import augment_classical, print_augmentation_info

FEATURES_CSV = "outputs/features/features.csv"
OUT_DIR = "outputs/results_random_forest"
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
    "model": "RandomForestClassifier",
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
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

    clf = RandomForestClassifier(
        n_estimators=HYPERPARAMS["n_estimators"],
        max_depth=HYPERPARAMS["max_depth"],
        min_samples_leaf=HYPERPARAMS["min_samples_leaf"],
        max_features=HYPERPARAMS["max_features"],
        class_weight=HYPERPARAMS["class_weight"],
        random_state=HYPERPARAMS["random_state"],
        n_jobs=HYPERPARAMS["n_jobs"],
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)
    report = classification_report(y_te, y_pred, zero_division=0)
    print("=== Laporan klasifikasi (Random Forest) ===")
    print(report)
    with open(f"{OUT_DIR}/classification_report.txt", "w") as f:
        f.write("=== Laporan klasifikasi (Random Forest, test set) ===\n\n")
        f.write(report)

    class_counts = pd.Series(y).value_counts()
    k = min(5, int(class_counts.min()))
    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(clf, X, y, cv=skf, scoring="f1_macro")
        print(f"StratifiedKFold (k={k}) F1-macro: {scores.mean():.3f} +/- {scores.std():.3f}\n")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix - Random Forest (test)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close(fig)

    imp = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax)
    ax.set_title("Feature Importance - Random Forest")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
    plt.close(fig)
    print("Fitur paling berpengaruh:")
    print(imp.sort_values(ascending=False).head(6), "\n")

    joblib.dump({"model": clf, "features": FEATURE_COLS}, f"{OUT_DIR}/model.joblib")

    with open(f"{OUT_DIR}/config.json", "w") as f:
        json.dump(HYPERPARAMS, f, indent=2)

    print(f"Selesai. Cek folder {OUT_DIR}/")


if __name__ == "__main__":
    main()
