"""
step3_train_decision_tree.py
----------------------------
LANGKAH 3: Latih Decision Tree untuk memprediksi 8 kelas
           (F1B, F1S, F2B, F2S, F3B, F3S, F4B, F4S).

Penting:
    - Split dilakukan per gambar/frame hasil ekstraksi yang sudah berlabel,
        lalu dibuat stratified supaya proporsi kelas train/test tetap seimbang.
    - Kelas tidak seimbang -> class_weight="balanced" + lihat F1 per kelas,
        bukan cuma akurasi.

Input : outputs/features/features.csv  (dari step 2, harus sudah ada kolom 'label')
Output: outputs/results_decision_tree/
        ├── config.json
        ├── model.joblib
        ├── classification_report.txt
        ├── confusion_matrix.png
        ├── decision_tree.png
        ├── feature_importance.png
        └── tree_rules.txt

Jalankan: python step3_train_decision_tree.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from augment import augment_classical, print_augmentation_info

FEATURES_CSV = "outputs/features/features.csv"
OUT_DIR = "outputs/results_decision_tree"
RANDOM_STATE = 42

HYPERPARAMS = {
    "model": "DecisionTreeClassifier",
    "max_depth": 8,
    "min_samples_leaf": 20,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "split_ratio": {"train": 0.80, "test": 0.20},
}

FEATURE_COLS = [
    "knee_L", "knee_R", "hip_L", "hip_R", "ankle_L", "ankle_R",
    "foot_sep", "foot_forward",
    "ankleY_L", "ankleY_R", "heelY_L", "heelY_R",
    "d_knee_L", "d_knee_R", "d_hip_L", "d_hip_R", "d_ankle_L", "d_ankle_R",
    "rel_hip_Lx", "rel_hip_Ly", "rel_hip_Rx", "rel_hip_Ry",
    "rel_knee_Lx", "rel_knee_Ly", "rel_knee_Rx", "rel_knee_Ry",
    "rel_ank_Lx", "rel_ank_Ly", "rel_ank_Rx", "rel_ank_Ry",
]


def main():
    if not os.path.exists(FEATURES_CSV):
        print(f"Tidak ada {FEATURES_CSV}. Jalankan step2 dulu.")
        return

    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(FEATURES_CSV)
    if "label" not in df.columns or df["label"].isna().all():
        print("File fitur belum punya label. Lengkapi data/labels.csv lalu ulang step2.")
        return

    df = df.dropna(subset=["label"]).reset_index(drop=True)

    X = df[FEATURE_COLS].values
    y = df["label"].values
    print("Distribusi kelas:")
    print(df["label"].value_counts().sort_index(), "\n")
    print(f"Jumlah gambar/frame berlabel: {len(df)}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    print(f"Train: {len(X_tr)} frame | Test: {len(X_te)} frame\n")

    # Augmentasi hanya pada training set
    y_tr_before = y_tr.copy()
    X_tr, y_tr = augment_classical(X_tr, y_tr, random_state=RANDOM_STATE)
    print_augmentation_info(y_tr_before, y_tr, "Gaussian Noise + SMOTE")

    clf = DecisionTreeClassifier(
        max_depth=HYPERPARAMS["max_depth"],
        min_samples_leaf=HYPERPARAMS["min_samples_leaf"],
        class_weight=HYPERPARAMS["class_weight"],
        random_state=HYPERPARAMS["random_state"],
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)
    report = classification_report(y_te, y_pred, zero_division=0)
    print("=== Laporan klasifikasi (Decision Tree) ===")
    print(report)
    with open(f"{OUT_DIR}/classification_report.txt", "w") as f:
        f.write("=== Laporan klasifikasi (Decision Tree, test set) ===\n\n")
        f.write(report)

    class_counts = pd.Series(y).value_counts()
    min_class_count = int(class_counts.min())
    if min_class_count >= 2:
        k = min(5, min_class_count)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(clf, X, y, cv=skf, scoring="f1_macro")
        print(f"StratifiedKFold (k={k}) F1-macro: {scores.mean():.3f} +/- {scores.std():.3f}\n")
    else:
        print("(Ada kelas dengan jumlah < 2, lewati cross-validation.)\n")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix - Decision Tree (test)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
    plt.close(fig)

    imp = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax)
    ax.set_title("Feature Importance - Decision Tree")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
    plt.close(fig)
    print("Fitur paling berpengaruh:")
    print(imp.sort_values(ascending=False).head(6), "\n")

    rules = export_text(clf, feature_names=FEATURE_COLS)
    with open(f"{OUT_DIR}/tree_rules.txt", "w") as f:
        f.write(rules)

    fig, ax = plt.subplots(figsize=(22, 12))
    plot_tree(clf, feature_names=FEATURE_COLS, class_names=clf.classes_,
              filled=True, rounded=True, fontsize=7, ax=ax)
    fig.savefig(f"{OUT_DIR}/decision_tree.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    joblib.dump({"model": clf, "features": FEATURE_COLS}, f"{OUT_DIR}/model.joblib")

    with open(f"{OUT_DIR}/config.json", "w") as f:
        json.dump(HYPERPARAMS, f, indent=2)

    print(f"Selesai. Cek folder {OUT_DIR}/")


if __name__ == "__main__":
    main()
