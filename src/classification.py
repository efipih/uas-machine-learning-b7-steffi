# ============================================================
# UAS MACHINE LEARNING B7
# ALGORITMA: ADABOOST CLASSIFICATION
# DATASET: DRY BEAN
# TAHAP: TRAINING, VALIDATION, TESTING
# ============================================================

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ============================================================
# 1. MENENTUKAN LOKASI FILE DAN FOLDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "dry_bean_clean.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MEMBACA DATASET
# ============================================================

print("=" * 60)
print("ADABOOST CLASSIFICATION - DRY BEAN DATASET")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nDataset berhasil dibaca")
print("Jumlah baris dan kolom :", df.shape)
print("Kolom dataset          :", df.columns.tolist())


# ============================================================
# 3. MEMISAHKAN FITUR DAN TARGET
# ============================================================

X = df.drop(columns=["Class"])
y = df["Class"]

print("\nJumlah fitur :", X.shape[1])
print("Target       : Class")

print("\nDistribusi kelas:")
print(y.value_counts())


# ============================================================
# 4. MEMBAGI DATA MENJADI TRAIN, VALIDATION, DAN TEST
# ============================================================

# Pembagian pertama:
# 70% training dan 30% data sementara

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Pembagian kedua:
# 30% data sementara dibagi menjadi:
# 15% validation dan 15% testing

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nPembagian dataset:")
print("Data Training   :", X_train.shape)
print("Data Validation :", X_val.shape)
print("Data Testing    :", X_test.shape)


# ============================================================
# 5. STANDARDISASI DATA
# ============================================================

scaler = StandardScaler()

# Scaler hanya dilatih menggunakan data training
X_train_scaled = scaler.fit_transform(X_train)

# Data validation dan testing hanya ditransformasikan
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nStandardisasi data berhasil dilakukan")


# ============================================================
# 6. MENCOBA BEBERAPA MODEL ADABOOST
# ============================================================

estimator_list = [50, 100, 150]

evaluation_results = []
trained_models = {}

print("\n" + "=" * 60)
print("PROSES TRAINING DAN VALIDATION")
print("=" * 60)

for n_estimator in estimator_list:

    print(f"\nMelatih AdaBoost dengan {n_estimator} estimator...")

    base_estimator = DecisionTreeClassifier(
        max_depth=1,
        random_state=42
    )

    model = AdaBoostClassifier(
        estimator=base_estimator,
        n_estimators=n_estimator,
        learning_rate=1.0,
        random_state=42
    )

    # Melatih model menggunakan data training
    model.fit(X_train_scaled, y_train)

    # Evaluasi menggunakan data validation
    y_val_pred = model.predict(X_val_scaled)

    accuracy = accuracy_score(
        y_val,
        y_val_pred
    )

    precision = precision_score(
        y_val,
        y_val_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        average="weighted",
        zero_division=0
    )

    evaluation_results.append({
        "n_estimators": n_estimator,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    trained_models[n_estimator] = model

    print(f"Validation Accuracy  : {accuracy:.4f}")
    print(f"Validation Precision : {precision:.4f}")
    print(f"Validation Recall    : {recall:.4f}")
    print(f"Validation F1-Score  : {f1:.4f}")


# ============================================================
# 7. MEMILIH MODEL TERBAIK BERDASARKAN VALIDATION
# ============================================================

evaluation_df = pd.DataFrame(evaluation_results)

best_row = evaluation_df.sort_values(
    by="accuracy",
    ascending=False
).iloc[0]

best_estimator = int(best_row["n_estimators"])

best_model = trained_models[best_estimator]

print("\n" + "=" * 60)
print("MODEL TERBAIK BERDASARKAN VALIDATION")
print("=" * 60)

print("\n", evaluation_df.to_string(index=False))

print("\nEstimator terbaik :", best_estimator)

print(
    "Validation Accuracy terbaik :",
    f"{best_row['accuracy']:.4f}"
)


# ============================================================
# 8. EVALUASI AKHIR MENGGUNAKAN DATA TESTING
# ============================================================

# Data testing hanya digunakan setelah model terbaik dipilih

y_pred = best_model.predict(X_test_scaled)

test_accuracy = accuracy_score(
    y_test,
    y_pred
)

test_precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

test_recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n" + "=" * 60)
print("HASIL EVALUASI AKHIR DATA TESTING")
print("=" * 60)

print(f"Accuracy  : {test_accuracy:.4f}")
print(f"Precision : {test_precision:.4f}")
print(f"Recall    : {test_recall:.4f}")
print(f"F1-Score  : {test_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# 9. MENYIMPAN MODEL DAN SCALER
# ============================================================

joblib.dump(
    best_model,
    MODEL_DIR / "adaboost_model.pkl"
)

joblib.dump(
    scaler,
    MODEL_DIR / "adaboost_scaler.pkl"
)

print("\nModel dan scaler berhasil disimpan")


# ============================================================
# 10. MENYIMPAN HASIL PERBANDINGAN VALIDATION
# ============================================================

evaluation_df.to_csv(
    OUTPUT_DIR / "classification_evaluation.csv",
    index=False
)


# ============================================================
# 11. MENYIMPAN HASIL PREDIKSI DATA TESTING
# ============================================================

prediction_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Prediction": y_pred
})

prediction_df["Correct"] = (
    prediction_df["Actual"]
    == prediction_df["Prediction"]
)

prediction_df.to_csv(
    OUTPUT_DIR / "dry_bean_predictions.csv",
    index=False
)


# ============================================================
# 12. MENYIMPAN METRIK EVALUASI AKHIR
# ============================================================

test_metrics_df = pd.DataFrame([{
    "n_estimators": best_estimator,
    "accuracy": test_accuracy,
    "precision": test_precision,
    "recall": test_recall,
    "f1_score": test_f1,
    "correct_predictions": int(
        prediction_df["Correct"].sum()
    ),
    "incorrect_predictions": int(
        (~prediction_df["Correct"]).sum()
    ),
    "total_testing_data": len(prediction_df)
}])

test_metrics_df.to_csv(
    OUTPUT_DIR / "classification_test_metrics.csv",
    index=False
)


# ============================================================
# 13. MENYIMPAN PEMBAGIAN DATA UNTUK VISUALISASI
# ============================================================

# Menyimpan indeks data testing agar visualisasi berikutnya
# menggunakan data testing yang sama dengan program ini.

joblib.dump(
    X_test.index.to_numpy(),
    MODEL_DIR / "adaboost_test_indices.pkl"
)

joblib.dump(
    X.columns.tolist(),
    MODEL_DIR / "adaboost_feature_names.pkl"
)


# ============================================================
# 14. INFORMASI HASIL AKHIR
# ============================================================

print("\n" + "=" * 60)
print("PROSES ADABOOST BERHASIL SELESAI")
print("=" * 60)

print("\nModel terbaik :", best_estimator, "estimator")

print("Accuracy akhir :", f"{test_accuracy:.4f}")

print(
    "Prediksi benar :",
    prediction_df["Correct"].sum()
)

print(
    "Prediksi salah :",
    (~prediction_df["Correct"]).sum()
)

print("\nFile yang berhasil disimpan:")

print("- models/adaboost_model.pkl")
print("- models/adaboost_scaler.pkl")
print("- models/adaboost_test_indices.pkl")
print("- models/adaboost_feature_names.pkl")

print("- data/processed/classification_evaluation.csv")
print("- data/processed/classification_test_metrics.csv")
print("- data/processed/dry_bean_predictions.csv")

print("\nSemua proses selesai.")