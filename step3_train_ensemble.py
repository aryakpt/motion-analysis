"""
step3_train_ensemble.py
-----------------------
Latih Ensemble (Voting Classifier: SVM + Random Forest + XGBoost) untuk
memprediksi 8 kelas gerakan jalan cepat.
Split: 80% train / 20% test (stratified).

Catatan: jalankan step ini SETELAH step3_train_svm, step3_train_random_forest,
dan step3_train_xgboost agar bisa dibandingkan. Ensemble ini melatih ulang
dari data, bukan memuat model lama.

Input : outputs/features/features.csv
Output: outputs/results_ensemble/
        ├── config.json
        ├── model.joblib
        ├── classification_report.txt
        └── confusion_matrix.png

Jalankan: python step3_train_ensemble.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from augment import augment_classical, print_augmentation_info

FEATURES_CSV = "outputs/features/features.csv"
OUT_DIR = "outputs/results_ensemble"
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
    "model": "VotingClassifier (soft)",
    "voting": "soft",
    "estimators": {
        "svm": {"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": "balanced", "probability": True},
        "random_forest": {"n_estimators": 300, "min_samples_leaf": 5, "max_features": "sqrt", "class_weight": "balanced"},
        "xgboost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8},
    },
    "random_state": RANDOM_STATE,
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
    y_raw = df["label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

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

    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced",
                    probability=True, random_state=RANDOM_STATE)),
    ])
    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, max_features="sqrt",
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )

    ensemble = VotingClassifier(
        estimators=[("svm", svm_pipe), ("rf", rf), ("xgb", xgb)],
        voting="soft",
        n_jobs=-1,
    )
    ensemble.fit(X_tr, y_tr)

    y_pred = ensemble.predict(X_te)
    y_pred_labels = le.inverse_transform(y_pred)
    y_te_labels = le.inverse_transform(y_te)

    report = classification_report(y_te_labels, y_pred_labels, zero_division=0)
    print("=== Laporan klasifikasi (Ensemble) ===")
    print(report)
    with open(f"{OUT_DIR}/classification_report.txt", "w") as f:
        f.write("=== Laporan klasifikasi (Ensemble VotingClassifier, test set) ===\n\n")
        f.write(report)

    class_counts = pd.Series(y).value_counts()
    k = min(5, int(class_counts.min()))
    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(ensemble, X, y, cv=skf, scoring="f1_macro", n_jobs=-1)
        print(f"StratifiedKFold (k={k}) F1-macro: {scores.mean():.3f} +/- {scores.std():.3f}\n")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_te_labels, y_pred_labels, ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix - Ensemble (test)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close(fig)

    joblib.dump({"model": ensemble, "label_encoder": le, "features": FEATURE_COLS}, f"{OUT_DIR}/model.joblib")

    with open(f"{OUT_DIR}/config.json", "w") as f:
        json.dump(HYPERPARAMS, f, indent=2)

    print(f"Selesai. Cek folder {OUT_DIR}/")


if __name__ == "__main__":
    main()
