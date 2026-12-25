from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Lokasi folder project
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Membuat folder jika belum tersedia
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. PREPROCESSING ONLINE RETAIL
# Agglomerative Clustering
# ==========================================

def preprocess_online_retail():
    print("\n=== PREPROCESSING ONLINE RETAIL ===")

    file_path = RAW_DIR / "Online Retail.xlsx"
    df = pd.read_excel(file_path)

    print("Data awal:", df.shape)

    # Menghapus data duplikat
    df = df.drop_duplicates()

    # Menghapus data tanpa CustomerID
    df = df.dropna(subset=["CustomerID"])

    # Menghapus transaksi dengan jumlah atau harga tidak positif
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

    # Menghitung total nilai transaksi
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Menentukan tanggal referensi
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Membentuk fitur RFM
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum")
    ).reset_index()

    # Menyimpan hasil preprocessing
    df.to_csv(PROCESSED_DIR / "online_retail_clean.csv", index=False)
    rfm.to_csv(PROCESSED_DIR / "online_retail_rfm.csv", index=False)

    print("Data setelah preprocessing:", df.shape)
    print("Jumlah pelanggan:", len(rfm))
    print("\nContoh data RFM:")
    print(rfm.head())

    return rfm


# ==========================================
# 2. PREPROCESSING DRY BEAN
# AdaBoost Classification
# ==========================================

def preprocess_dry_bean():
    print("\n=== PREPROCESSING DRY BEAN ===")

    file_path = RAW_DIR / "Dry_Bean_Dataset.xlsx"
    df = pd.read_excel(file_path)

    print("Data awal:", df.shape)

    # Menghapus duplikat dan missing value
    df = df.drop_duplicates().dropna()

    # Memisahkan fitur dan target
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Menyimpan data bersih
    df.to_csv(PROCESSED_DIR / "dry_bean_clean.csv", index=False)

    print("Data setelah preprocessing:", df.shape)
    print("Data training:", X_train.shape)
    print("Data testing:", X_test.shape)

    print("\nDistribusi kelas:")
    print(y.value_counts())

    return X_train, X_test, y_train, y_test


# Menjalankan kedua preprocessing
if __name__ == "__main__":
    preprocess_online_retail()
    preprocess_dry_bean()

    print("\n=== PREPROCESSING BERHASIL ===")