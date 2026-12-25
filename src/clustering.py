# ============================================================
# UAS MACHINE LEARNING B7
# ALGORITMA: AGGLOMERATIVE HIERARCHICAL CLUSTERING
# DATASET: ONLINE RETAIL
# METODE: RFM + LOG TRANSFORMATION + STANDARDIZATION
# ============================================================

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


# ============================================================
# 1. MENENTUKAN LOKASI FILE DAN FOLDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "online_retail_rfm.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MEMBACA DATASET RFM
# ============================================================

print("=" * 65)
print("AGGLOMERATIVE CLUSTERING - ONLINE RETAIL")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print("\nDataset berhasil dibaca")
print("Ukuran dataset :", df.shape)
print("Kolom dataset  :", df.columns.tolist())

print("\nLima data pertama:")
print(df.head().to_string(index=False))


# ============================================================
# 3. MEMERIKSA DATASET
# ============================================================

feature_names = [
    "Recency",
    "Frequency",
    "Monetary"
]

required_columns = ["CustomerID"] + feature_names

# Memeriksa kolom yang dibutuhkan
missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom berikut tidak ditemukan: {missing_columns}"
    )

# Memeriksa missing value
missing_values = df[required_columns].isnull().sum()

print("\nJumlah missing value:")
print(missing_values)

if missing_values.sum() > 0:
    raise ValueError(
        "Dataset RFM masih memiliki missing value. "
        "Periksa kembali preprocessing.py"
    )

# Memeriksa nilai negatif
# log1p pada program ini digunakan untuk nilai RFM nonnegatif

negative_values = (df[feature_names] < 0).sum()

print("\nJumlah nilai negatif:")
print(negative_values)

if negative_values.sum() > 0:
    raise ValueError(
        "Dataset memiliki nilai RFM negatif. "
        "Periksa kembali hasil preprocessing."
    )

# Memeriksa CustomerID duplikat
duplicate_customers = df["CustomerID"].duplicated().sum()

print("\nJumlah CustomerID duplikat:", duplicate_customers)

if duplicate_customers > 0:
    raise ValueError(
        "Terdapat CustomerID duplikat pada dataset RFM."
    )

print("\nDataset siap digunakan untuk clustering")


# ============================================================
# 4. STATISTIK DESKRIPTIF RFM SEBELUM TRANSFORMASI
# ============================================================

print("\n" + "=" * 65)
print("STATISTIK RFM SEBELUM TRANSFORMASI")
print("=" * 65)

print(
    df[feature_names].describe().round(2).to_string()
)

print("\nSkewness sebelum transformasi:")
print(
    df[feature_names].skew().round(4).to_string()
)


# ============================================================
# 5. TRANSFORMASI LOG1P
# ============================================================

# log1p(x) = log(1 + x)
#
# Tujuan:
# - Mengurangi pengaruh nilai RFM yang sangat besar
# - Mengurangi kemencengan distribusi
# - Tetap mempertahankan seluruh pelanggan
# - Memungkinkan transformasi nilai 0

X = df[feature_names].copy()

X_log = np.log1p(X)

print("\n" + "=" * 65)
print("TRANSFORMASI LOG1P")
print("=" * 65)

print("\nStatistik setelah transformasi:")
print(
    X_log.describe().round(4).to_string()
)

print("\nSkewness setelah transformasi:")
print(
    X_log.skew().round(4).to_string()
)


# ============================================================
# 6. STANDARDISASI DATA
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_log)

print("\nStandardisasi data berhasil dilakukan")

print("Ukuran data standardisasi:", X_scaled.shape)


# ============================================================
# 7. PENGUJIAN JUMLAH CLUSTER 2 SAMPAI 6
# ============================================================

print("\n" + "=" * 65)
print("PENGUJIAN JUMLAH CLUSTER")
print("=" * 65)

cluster_range = range(2, 7)

evaluation_results = []
cluster_models = {}
cluster_labels = {}

for n_clusters in cluster_range:

    print("\n" + "-" * 65)
    print(f"Jumlah Cluster: {n_clusters}")
    print("-" * 65)

    # Membuat model Agglomerative Clustering
    # Metode linkage tetap menggunakan Ward

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    # Melatih model sekaligus mendapatkan label cluster
    labels = model.fit_predict(X_scaled)

    # Menghitung Silhouette Score
    score = silhouette_score(
        X_scaled,
        labels
    )

    # Menghitung distribusi setiap cluster
    cluster_counts = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
    )

    # Menghitung persentase setiap cluster
    cluster_percentages = (
        cluster_counts / len(df) * 100
    )

    smallest_cluster = cluster_counts.min()
    largest_cluster = cluster_counts.max()

    smallest_percentage = cluster_percentages.min()
    largest_percentage = cluster_percentages.max()

    print(f"Silhouette Score: {score:.4f}")

    print("\nDistribusi cluster:")

    for cluster_id in cluster_counts.index:

        count = cluster_counts[cluster_id]

        percentage = cluster_percentages[cluster_id]

        print(
            f"Cluster {cluster_id}: "
            f"{count} pelanggan "
            f"({percentage:.2f}%)"
        )

    print(
        f"\nCluster terkecil : "
        f"{smallest_cluster} pelanggan "
        f"({smallest_percentage:.2f}%)"
    )

    print(
        f"Cluster terbesar : "
        f"{largest_cluster} pelanggan "
        f"({largest_percentage:.2f}%)"
    )

    # Menyimpan hasil evaluasi
    evaluation_results.append({
        "n_clusters": n_clusters,
        "silhouette_score": score,
        "smallest_cluster": smallest_cluster,
        "largest_cluster": largest_cluster,
        "smallest_percentage": smallest_percentage,
        "largest_percentage": largest_percentage
    })

    # Menyimpan model dan label setiap percobaan
    cluster_models[n_clusters] = model
    cluster_labels[n_clusters] = labels


# ============================================================
# 8. MEMBUAT TABEL HASIL EVALUASI
# ============================================================

evaluation_df = pd.DataFrame(evaluation_results)

print("\n" + "=" * 65)
print("PERBANDINGAN HASIL SELURUH MODEL")
print("=" * 65)

print(
    "\n",
    evaluation_df.round(4).to_string(index=False)
)


# ============================================================
# 9. MEMILIH MODEL TERBAIK
# ============================================================

# Model utama tetap dipilih berdasarkan Silhouette Score.
#
# Distribusi cluster ditampilkan sebagai informasi tambahan.
# Tidak ada batas minimal ukuran cluster yang ditetapkan
# karena kita belum memiliki aturan khusus dari soal.

best_row = evaluation_df.sort_values(
    by="silhouette_score",
    ascending=False
).iloc[0]

best_n_clusters = int(best_row["n_clusters"])

best_score = float(best_row["silhouette_score"])

best_model = cluster_models[best_n_clusters]

best_labels = cluster_labels[best_n_clusters]

print("\n" + "=" * 65)
print("MODEL TERBAIK BERDASARKAN SILHOUETTE SCORE")
print("=" * 65)

print("\nJumlah cluster terbaik :", best_n_clusters)

print(f"Silhouette Score       : {best_score:.4f}")

print(
    f"Persentase cluster terkecil : "
    f"{best_row['smallest_percentage']:.2f}%"
)

print(
    f"Persentase cluster terbesar : "
    f"{best_row['largest_percentage']:.2f}%"
)


# ============================================================
# 10. MENAMBAHKAN LABEL CLUSTER KE DATA RFM ASLI
# ============================================================

# Label ditambahkan ke nilai RFM asli,
# bukan ke nilai yang sudah ditransformasikan.
#
# Tujuan:
# agar karakteristik pelanggan tetap mudah diinterpretasikan.

clustered_df = df.copy()

clustered_df["Cluster"] = best_labels

print("\nLima data pertama setelah clustering:")

print(
    clustered_df[
        ["CustomerID", "Recency",
         "Frequency", "Monetary", "Cluster"]
    ].head().to_string(index=False)
)


# ============================================================
# 11. DISTRIBUSI CLUSTER TERBAIK
# ============================================================

cluster_distribution = (
    clustered_df["Cluster"]
    .value_counts()
    .sort_index()
)

cluster_distribution_df = pd.DataFrame({
    "Cluster": cluster_distribution.index,
    "Customer_Count": cluster_distribution.values,
    "Percentage": (
        cluster_distribution.values / len(clustered_df) * 100
    )
})

print("\n" + "=" * 65)
print("DISTRIBUSI CLUSTER TERBAIK")
print("=" * 65)

print(
    "\n",
    cluster_distribution_df.round(2).to_string(index=False)
)


# ============================================================
# 12. KARAKTERISTIK RFM SETIAP CLUSTER
# ============================================================

cluster_summary_df = (
    clustered_df
    .groupby("Cluster")[feature_names]
    .mean()
    .reset_index()
)

cluster_summary_df["Customer_Count"] = (
    cluster_summary_df["Cluster"].map(
        cluster_distribution
    )
)

cluster_summary_df["Percentage"] = (
    cluster_summary_df["Customer_Count"]
    / len(clustered_df) * 100
)

cluster_summary_df = cluster_summary_df[
    [
        "Cluster",
        "Customer_Count",
        "Percentage",
        "Recency",
        "Frequency",
        "Monetary"
    ]
]

print("\n" + "=" * 65)
print("RATA-RATA RFM SETIAP CLUSTER")
print("=" * 65)

print(
    "\n",
    cluster_summary_df.round(2).to_string(index=False)
)


# ============================================================
# 13. STATISTIK TAMBAHAN SETIAP CLUSTER
# ============================================================

print("\nMedian RFM setiap cluster:")

print(
    clustered_df
    .groupby("Cluster")[feature_names]
    .median()
    .round(2)
    .to_string()
)

print("\nMinimum dan maksimum RFM setiap cluster:")

print(
    clustered_df
    .groupby("Cluster")[feature_names]
    .agg(["min", "max"])
    .round(2)
    .to_string()
)


# ============================================================
# 14. MENYIMPAN MODEL DAN SCALER
# ============================================================

joblib.dump(
    best_model,
    MODEL_DIR / "agglomerative_model.pkl"
)

joblib.dump(
    scaler,
    MODEL_DIR / "agglomerative_scaler.pkl"
)

joblib.dump(
    feature_names,
    MODEL_DIR / "agglomerative_feature_names.pkl"
)

print("\nModel dan scaler berhasil disimpan")


# ============================================================
# 15. MENYIMPAN HASIL CLUSTERING
# ============================================================

# Data pelanggan beserta label cluster
clustered_df.to_csv(
    DATA_DIR / "online_retail_clustered.csv",
    index=False
)

# Hasil evaluasi jumlah cluster 2 sampai 6
evaluation_df.to_csv(
    DATA_DIR / "clustering_evaluation.csv",
    index=False
)

# Jumlah dan persentase pelanggan setiap cluster
cluster_distribution_df.to_csv(
    DATA_DIR / "clustering_distribution.csv",
    index=False
)

# Rata-rata karakteristik RFM setiap cluster
cluster_summary_df.to_csv(
    DATA_DIR / "clustering_summary.csv",
    index=False
)

# Data hasil transformasi log dan standardisasi
# dapat digunakan kembali untuk visualisasi.

scaled_df = pd.DataFrame(
    X_scaled,
    columns=feature_names
)

scaled_df["CustomerID"] = df["CustomerID"].to_numpy()

scaled_df["Cluster"] = best_labels

scaled_df.to_csv(
    DATA_DIR / "online_retail_rfm_scaled.csv",
    index=False
)


# ============================================================
# 16. MENYIMPAN METADATA MODEL
# ============================================================

metadata = {
    "algorithm": "AgglomerativeClustering",
    "dataset": "Online Retail",
    "linkage": "ward",
    "transformation": "log1p",
    "scaler": "StandardScaler",
    "features": feature_names,
    "n_clusters": best_n_clusters,
    "silhouette_score": best_score,
    "total_customers": len(df)
}

joblib.dump(
    metadata,
    MODEL_DIR / "agglomerative_metadata.pkl"
)


# ============================================================
# 17. INFORMASI HASIL AKHIR
# ============================================================

print("\n" + "=" * 65)
print("PROSES AGGLOMERATIVE CLUSTERING BERHASIL SELESAI")
print("=" * 65)

print("\nAlgoritma         : Agglomerative Clustering")
print("Linkage           : Ward")
print("Transformasi      : Log1p")
print("Standardisasi     : StandardScaler")
print("Total pelanggan   :", len(df))
print("Cluster terbaik   :", best_n_clusters)
print(f"Silhouette Score  : {best_score:.4f}")

print("\nFile model yang disimpan:")

print("- models/agglomerative_model.pkl")
print("- models/agglomerative_scaler.pkl")
print("- models/agglomerative_feature_names.pkl")
print("- models/agglomerative_metadata.pkl")

print("\nFile data yang disimpan:")

print("- data/processed/online_retail_clustered.csv")
print("- data/processed/clustering_evaluation.csv")
print("- data/processed/clustering_distribution.csv")
print("- data/processed/clustering_summary.csv")
print("- data/processed/online_retail_rfm_scaled.csv")

print("\nSemua proses selesai.")