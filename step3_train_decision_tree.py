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
Output: outputs/results/tree_rules.txt          (aturan pohon, enak buat skripsi)
        outputs/results/decision_tree.png        (visualisasi pohon)
        outputs/results/confusion_matrix.png
        outputs/results/feature_importance.png
        outputs/results/model.joblib             (model tersimpan)

Jalankan: python step3_train_decision_tree.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

FEATURES_CSV = "outputs/features/features.csv"
RANDOM_STATE = 42
MAX_DEPTH = 8                 # batasi kedalaman supaya pohon tidak overfit & terbaca

FEATURE_COLS = [
    "knee_L", "knee_R", "hip_L", "hip_R", "ankle_L", "ankle_R",
    "foot_sep", "foot_forward",
    "ankleY_L", "ankleY_R", "heelY_L", "heelY_R",
    "d_knee_L", "d_knee_R", "d_hip_L", "d_hip_R", "d_ankle_L", "d_ankle_R",
]


def main():
    if not os.path.exists(FEATURES_CSV):
        print(f"Tidak ada {FEATURES_CSV}. Jalankan step2 dulu.")
        return

    os.makedirs("outputs/results", exist_ok=True)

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

    # --- Split per gambar/frame yang sudah terekstrak dan berlabel ---
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Train: {len(X_tr)} frame | Test: {len(X_te)} frame\n")

    # --- Model ---
    clf = DecisionTreeClassifier(
        max_depth=MAX_DEPTH,
        min_samples_leaf=20,        # cegah daun terlalu kecil (anti-overfit)
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    clf.fit(X_tr, y_tr)

    # --- Evaluasi pada test ---
    y_pred = clf.predict(X_te)
    report = classification_report(y_te, y_pred, zero_division=0)
    print("=== Laporan klasifikasi (test set, stratified per-frame) ===")
    print(report)
    with open("outputs/results/classification_report.txt", "w") as f:
        f.write("=== Laporan klasifikasi (test set, stratified per-frame) ===\n\n")
        f.write(report)

    # --- Cross-validation stratified per frame ---
    class_counts = pd.Series(y).value_counts()
    min_class_count = int(class_counts.min())
    if min_class_count >= 2:
        k = min(5, min_class_count)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(clf, X, y, cv=skf, scoring="f1_macro")
        print(f"StratifiedKFold (k={k}) F1-macro: "
              f"{scores.mean():.3f} +/- {scores.std():.3f}\n")
    else:
        print("(Ada kelas dengan jumlah < 2, lewati cross-validation.)\n")

    # --- Confusion matrix ---
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_te, y_pred, ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title("Confusion Matrix (test)")
    fig.tight_layout()
    fig.savefig("outputs/results/confusion_matrix.png", dpi=120)
    plt.close(fig)

    # --- Feature importance ---
    imp = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax)
    ax.set_title("Pentingnya fitur (Decision Tree)")
    fig.tight_layout()
    fig.savefig("outputs/results/feature_importance.png", dpi=120)
    plt.close(fig)
    print("Fitur paling berpengaruh:")
    print(imp.sort_values(ascending=False).head(6), "\n")

    # --- Aturan pohon (teks) -> bagus untuk dibahas di skripsi ---
    rules = export_text(clf, feature_names=FEATURE_COLS)
    with open("outputs/results/tree_rules.txt", "w") as f:
        f.write(rules)

    # --- Visualisasi pohon ---
    fig, ax = plt.subplots(figsize=(22, 12))
    plot_tree(
        clf, feature_names=FEATURE_COLS, class_names=clf.classes_,
        filled=True, rounded=True, fontsize=7, ax=ax,
    )
    fig.savefig("outputs/results/decision_tree.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # --- Simpan model ---
    joblib.dump({"model": clf, "features": FEATURE_COLS}, "outputs/results/model.joblib")

    print("Selesai. Cek folder outputs/results/: confusion_matrix.png, decision_tree.png,")
    print("feature_importance.png, tree_rules.txt, model.joblib")


if __name__ == "__main__":
    main()
