# ============================================================
# UAS MACHINE LEARNING B7
# VISUALISASI ADABOOST CLASSIFICATION
# DATASET: DRY BEAN
# VERSI: TRAINING 70%, VALIDATION 15%, TESTING 15%
# ============================================================

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. MENENTUKAN LOKASI FILE DAN FOLDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "assets" / "classification"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "dry_bean_clean.csv"

MODEL_PATH = MODEL_DIR / "adaboost_model.pkl"
SCALER_PATH = MODEL_DIR / "adaboost_scaler.pkl"

TEST_INDEX_PATH = MODEL_DIR / "adaboost_test_indices.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "adaboost_feature_names.pkl"

EVALUATION_PATH = DATA_DIR / "classification_evaluation.csv"
TEST_METRICS_PATH = DATA_DIR / "classification_test_metrics.csv"
PREDICTION_PATH = DATA_DIR / "dry_bean_predictions.csv"


# ============================================================
# 2. PENGATURAN TAMPILAN GRAFIK
# ============================================================

sns.set_theme(
    style="whitegrid",
    palette="pastel"
)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10


# ============================================================
# 3. MEMBACA DATA, MODEL, DAN HASIL EVALUASI
# ============================================================

print("=" * 65)
print("VISUALISASI ADABOOST CLASSIFICATION")
print("DRY BEAN DATASET")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

test_indices = joblib.load(TEST_INDEX_PATH)
feature_names = joblib.load(FEATURE_NAMES_PATH)

evaluation_df = pd.read_csv(EVALUATION_PATH)
test_metrics_df = pd.read_csv(TEST_METRICS_PATH)
saved_predictions = pd.read_csv(PREDICTION_PATH)

print("\nDataset berhasil dibaca")
print("Ukuran dataset :", df.shape)

print("\nModel dan scaler berhasil dimuat")
print("Estimator terbaik :", model.n_estimators)


# ============================================================
# 4. MENGAMBIL DATA TESTING YANG SAMA DENGAN TRAINING
# ============================================================

X = df.drop(columns=["Class"])
y = df["Class"]

# Mengambil data testing berdasarkan indeks
# yang disimpan oleh classification.py

X_test = X.loc[test_indices]
y_test = y.loc[test_indices]

# Memastikan urutan fitur sesuai model
X_test = X_test[feature_names]

# Transformasi menggunakan scaler hasil training
X_test_scaled = scaler.transform(X_test)

# Melakukan prediksi ulang untuk verifikasi
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

print("\nVerifikasi data testing")
print("Jumlah data testing :", len(X_test))
print("Jumlah fitur        :", X_test.shape[1])
print(f"Accuracy testing    : {accuracy:.4f}")


# ============================================================
# 5. MEMERIKSA KESESUAIAN HASIL PREDIKSI
# ============================================================

actual_matches = (
    y_test.to_numpy() == saved_predictions["Actual"].to_numpy()
).all()

prediction_matches = (
    y_pred == saved_predictions["Prediction"].to_numpy()
).all()

if not actual_matches or not prediction_matches:

    raise ValueError(
        "Hasil prediksi tidak sesuai dengan classification.py. "
        "Jalankan kembali classification.py sebelum visualisasi."
    )

print("Hasil prediksi sesuai dengan classification.py")

# Mengambil seluruh nama kelas
class_names = model.classes_


# ============================================================
# 6. VISUALISASI CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 65)
print("MEMBUAT VISUALISASI")
print("=" * 65)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5,
    linecolor="white"
)

plt.title(
    "Confusion Matrix - AdaBoost Classification",
    fontsize=15,
    fontweight="bold",
    pad=15
)

plt.xlabel("Predicted Class", fontsize=12)
plt.ylabel("Actual Class", fontsize=12)

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    bbox_inches="tight"
)

plt.close()

print("[1/5] confusion_matrix.png berhasil disimpan")


# ============================================================
# 7. VISUALISASI PERBANDINGAN METRIK VALIDATION
# ============================================================

# Grafik ini membandingkan tiga konfigurasi estimator
# berdasarkan data validation, bukan data testing.

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

metric_labels = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-Score"
}

metrics_plot_df = evaluation_df.melt(
    id_vars="n_estimators",
    value_vars=metric_columns,
    var_name="Metric",
    value_name="Score"
)

metrics_plot_df["Metric"] = (
    metrics_plot_df["Metric"].map(metric_labels)
)

metrics_plot_df["n_estimators"] = (
    metrics_plot_df["n_estimators"].astype(str)
)

plt.figure(figsize=(11, 7))

ax = sns.barplot(
    data=metrics_plot_df,
    x="Metric",
    y="Score",
    hue="n_estimators",
    palette=["#F4A7B9", "#A9C7F7", "#B9DDB3"]
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=8
    )

plt.title(
    "AdaBoost Model Comparison - Validation Data",
    fontsize=15,
    fontweight="bold",
    pad=15
)

plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")

plt.ylim(0, 1.15)

plt.legend(
    title="Number of Estimators",
    loc="upper right"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "metrics_comparison.png",
    bbox_inches="tight"
)

plt.close()

print("[2/5] metrics_comparison.png berhasil disimpan")


# ============================================================
# 8. VISUALISASI CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_test,
    y_pred,
    labels=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

# Mengambil metrik untuk setiap kelas
# dan weighted average sebagai ringkasan.

report_plot_df = report_df.loc[
    list(class_names) + ["weighted avg"],
    ["precision", "recall", "f1-score"]
]

plt.figure(figsize=(9, 8))

sns.heatmap(
    report_plot_df,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    linewidths=0.5,
    linecolor="white"
)

plt.title(
    "Classification Report - Testing Data",
    fontsize=15,
    fontweight="bold",
    pad=15
)

plt.xlabel("Evaluation Metrics")
plt.ylabel("Bean Classes")

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "classification_report.png",
    bbox_inches="tight"
)

plt.close()

print("[3/5] classification_report.png berhasil disimpan")


# ============================================================
# 9. VISUALISASI FEATURE IMPORTANCE
# ============================================================

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Menyimpan nilai feature importance
feature_importance_df.to_csv(
    DATA_DIR / "adaboost_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 9))

ax = sns.barplot(
    data=feature_importance_df,
    x="Importance",
    y="Feature",
    color="#E99AB2"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=8
    )

plt.title(
    "Feature Importance - AdaBoost",
    fontsize=15,
    fontweight="bold",
    pad=15
)

plt.xlabel("Importance Score")
plt.ylabel("Feature")

max_importance = feature_importance_df["Importance"].max()

plt.xlim(0, max_importance * 1.20)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    bbox_inches="tight"
)

plt.close()

print("[4/5] feature_importance.png berhasil disimpan")


# ============================================================
# 10. VISUALISASI DISTRIBUSI AKTUAL DAN PREDIKSI
# ============================================================

distribution_df = pd.DataFrame({
    "Actual": pd.Series(y_test).value_counts(),
    "Prediction": pd.Series(y_pred).value_counts()
})

# Mengurutkan sesuai kelas model
distribution_df = distribution_df.reindex(class_names)

distribution_df = distribution_df.fillna(0).astype(int)

distribution_plot_df = distribution_df.reset_index()

distribution_plot_df = distribution_plot_df.rename(
    columns={"index": "Class"}
)

distribution_plot_df = distribution_plot_df.melt(
    id_vars="Class",
    value_vars=["Actual", "Prediction"],
    var_name="Type",
    value_name="Count"
)

plt.figure(figsize=(12, 7))

ax = sns.barplot(
    data=distribution_plot_df,
    x="Class",
    y="Count",
    hue="Type",
    palette=["#A9C7F7", "#F4A7B9"]
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%d",
        padding=3,
        fontsize=8
    )

plt.title(
    "Actual vs Predicted Class Distribution",
    fontsize=15,
    fontweight="bold",
    pad=15
)

plt.xlabel("Bean Classes")
plt.ylabel("Number of Samples")

plt.xticks(rotation=25)

max_count = distribution_plot_df["Count"].max()

plt.ylim(0, max_count * 1.20)

plt.legend(
    title="Data Type",
    loc="upper right"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "prediction_distribution.png",
    bbox_inches="tight"
)

plt.close()

print("[5/5] prediction_distribution.png berhasil disimpan")


# ============================================================
# 11. MENAMPILKAN RINGKASAN HASIL MODEL
# ============================================================

print("\n" + "=" * 65)
print("RINGKASAN HASIL MODEL TERBAIK")
print("=" * 65)

print("\nJumlah estimator terbaik :", model.n_estimators)

print(
    "Jumlah data testing      :",
    len(y_test)
)

print(
    "Prediksi benar           :",
    saved_predictions["Correct"].sum()
)

print(
    "Prediksi salah           :",
    (~saved_predictions["Correct"]).sum()
)

print("\nMetrik evaluasi akhir testing:")

print(
    f"Accuracy  : "
    f"{test_metrics_df.loc[0, 'accuracy']:.4f}"
)

print(
    f"Precision : "
    f"{test_metrics_df.loc[0, 'precision']:.4f}"
)

print(
    f"Recall    : "
    f"{test_metrics_df.loc[0, 'recall']:.4f}"
)

print(
    f"F1-Score  : "
    f"{test_metrics_df.loc[0, 'f1_score']:.4f}"
)

print("\n5 fitur dengan importance tertinggi:")

print(
    feature_importance_df.head(5).to_string(index=False)
)


# ============================================================
# 12. INFORMASI FILE OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("VISUALISASI BERHASIL DIBUAT")
print("=" * 65)

print("\nFolder output:")
print(OUTPUT_DIR)

print("\nFile visualisasi:")

print("- confusion_matrix.png")
print("- metrics_comparison.png")
print("- classification_report.png")
print("- feature_importance.png")
print("- prediction_distribution.png")

print("\nFile data tambahan:")
print("- data/processed/adaboost_feature_importance.csv")

print("\nSemua proses visualisasi selesai.")