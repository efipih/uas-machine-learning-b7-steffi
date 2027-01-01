
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ==================================================
# PENGATURAN DIREKTORI PROJECT
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Membuat folder processed jika belum tersedia
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# FUNGSI PEMERIKSAAN DATASET
# ==================================================

def cek_kondisi_dataset(nama, df):
    print(f"\n=== PEMERIKSAAN {nama} ===")
    print("Jumlah baris:", df.shape[0])
    print("Jumlah kolom:", df.shape[1])
    print("Missing values:", df.isnull().sum().sum())
    print("Jumlah duplikasi:", df.duplicated().sum())
    print("\nTipe data:")
    print(df.dtypes)


# ==================================================
# 1. PREPROCESSING ONLINE RETAIL
# Metode: Agglomerative Clustering
# ==================================================

def preprocess_online_retail():
    print("\n" + "=" * 55)
    print("PREPROCESSING ONLINE RETAIL")
    print("=" * 55)

    # Membaca dataset asli
    file_path = RAW_DIR / "Online Retail.xlsx"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {file_path}"
        )

    df = pd.read_excel(file_path)

    # Memeriksa kondisi data sebelum preprocessing
    cek_kondisi_dataset("ONLINE RETAIL SEBELUM PREPROCESSING", df)

    # Menghapus data duplikat
    df = df.drop_duplicates()

    # Menghapus data tanpa CustomerID
    df = df.dropna(subset=["CustomerID"])

    # Menghapus transaksi dengan jumlah atau harga tidak positif
    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ].copy()

    # Menghitung total nilai transaksi
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Menentukan tanggal referensi
    reference_date = (
        df["InvoiceDate"].max() + pd.Timedelta(days=1)
    )

    # Membentuk fitur RFM
    rfm = df.groupby("CustomerID").agg(
        Recency=(
            "InvoiceDate",
            lambda x: (reference_date - x.max()).days
        ),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum")
    ).reset_index()

    # Menyimpan hasil preprocessing
    df.to_csv(
        PROCESSED_DIR / "online_retail_clean.csv",
        index=False
    )

    rfm.to_csv(
        PROCESSED_DIR / "online_retail_rfm.csv",
        index=False
    )

    # Memeriksa kondisi transaksi setelah preprocessing
    cek_kondisi_dataset(
        "ONLINE RETAIL SETELAH PREPROCESSING",
        df
    )

    # Memeriksa hasil pembentukan RFM
    cek_kondisi_dataset(
        "ONLINE RETAIL RFM",
        rfm
    )

    print("\nContoh data RFM:")
    print(rfm.head())

    print("\nJumlah pelanggan:", len(rfm))

    return rfm


# ==================================================
# 2. PREPROCESSING DRY BEAN
# Metode: AdaBoost Classification
# ==================================================

def preprocess_dry_bean():
    print("\n" + "=" * 55)
    print("PREPROCESSING DRY BEAN")
    print("=" * 55)

    # Membaca dataset asli
    file_path = RAW_DIR / "Dry_Bean_Dataset.xlsx"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {file_path}"
        )

    df = pd.read_excel(file_path)

    # Memeriksa kondisi data sebelum preprocessing
    cek_kondisi_dataset(
        "DRY BEAN SEBELUM PREPROCESSING",
        df
    )

    # Menghapus data duplikat dan missing values
    df = df.drop_duplicates().dropna()

    # Memeriksa kondisi data setelah preprocessing
    cek_kondisi_dataset(
        "DRY BEAN SETELAH PREPROCESSING",
        df
    )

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

    # Menyimpan dataset bersih
    df.to_csv(
        PROCESSED_DIR / "dry_bean_clean.csv",
        index=False
    )

    # Menampilkan hasil pembagian data
    print("\n=== PEMBAGIAN DATA DRY BEAN ===")
    print("Jumlah seluruh data:", len(df))
    print("Jumlah fitur:", X.shape[1])
    print("Jumlah kelas:", y.nunique())

    print("\nData training:", X_train.shape)
    print("Data testing:", X_test.shape)

    print("\nDistribusi kelas:")
    print(y.value_counts())

    return X_train, X_test, y_train, y_test


# ==================================================
# MENJALANKAN SELURUH PREPROCESSING
# ==================================================

if __name__ == "__main__":

    preprocess_online_retail()

    preprocess_dry_bean()

    print("\n" + "=" * 55)
    print("SELURUH PREPROCESSING BERHASIL DIJALANKAN")
    print("=" * 55)
