from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.cluster.hierarchy import dendrogram, linkage


# =========================================================
# 1. KONFIGURASI PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "assets" / "clustering"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(
    style="whitegrid",
    palette="pastel",
    font_scale=1.05
)

FEATURES = ["Recency", "Frequency", "Monetary"]

CLUSTER_COLORS = [
    "#EC7BA9",
    "#829DD9",
    "#79C7A5",
    "#F2B880",
    "#B49ADB",
    "#91C9D1"
]

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titleweight"] = "bold"


# =========================================================
# 2. FUNGSI MENYIMPAN GAMBAR
# =========================================================

def save_figure(filename):
    output_path = OUTPUT_DIR / filename

    plt.savefig(
        output_path,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print(f"[BERHASIL] {filename}")


# =========================================================
# 3. MEMBACA DATA DAN MODEL
# =========================================================

def load_data():
    print("=" * 65)
    print("VISUALISASI AGGLOMERATIVE CLUSTERING - ONLINE RETAIL")
    print("=" * 65)

    clustered = pd.read_csv(
        DATA_DIR / "online_retail_clustered.csv"
    )

    scaled = pd.read_csv(
        DATA_DIR / "online_retail_rfm_scaled.csv"
    )

    evaluation = pd.read_csv(
        DATA_DIR / "clustering_evaluation.csv"
    )

    distribution = pd.read_csv(
        DATA_DIR / "clustering_distribution.csv"
    )

    summary = pd.read_csv(
        DATA_DIR / "clustering_summary.csv"
    )

    model = joblib.load(
        MODEL_DIR / "agglomerative_model.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "agglomerative_scaler.pkl"
    )

    feature_names = joblib.load(
        MODEL_DIR / "agglomerative_feature_names.pkl"
    )

    metadata = joblib.load(
        MODEL_DIR / "agglomerative_metadata.pkl"
    )

    print("\nDataset dan model berhasil dibaca")

    print("Ukuran dataset clustering :", clustered.shape)
    print("Ukuran dataset scaled     :", scaled.shape)
    print("Fitur clustering          :", feature_names)

    # Validasi fitur
    if list(feature_names) != FEATURES:
        raise ValueError(
            "Urutan fitur tidak sesuai dengan model clustering."
        )

    # Validasi jumlah baris
    if len(clustered) != len(scaled):
        raise ValueError(
            "Jumlah baris dataset clustered dan scaled berbeda."
        )

    # Validasi label cluster
    labels = clustered["Cluster"].to_numpy()

    if not np.array_equal(labels, model.labels_):
        raise ValueError(
            "Label cluster pada CSV tidak sesuai dengan model."
        )

    # Validasi transformasi dan standardisasi
    log_data = np.log1p(clustered[FEATURES])

    expected_scaled = scaler.transform(log_data)

    actual_scaled = scaled[FEATURES].to_numpy()

    if not np.allclose(
        expected_scaled,
        actual_scaled,
        rtol=1e-5,
        atol=1e-6
    ):
        raise ValueError(
            "Data standardisasi tidak sesuai dengan model terbaru."
        )

    print("Validasi data dan model berhasil.")

    return (
        clustered,
        scaled,
        evaluation,
        distribution,
        summary,
        model,
        metadata
    )


# =========================================================
# 4. VISUALISASI DENDROGRAM
# =========================================================

def plot_dendrogram(scaled, model):
    print("\n[1/7] Membuat dendrogram...")

    X_scaled = scaled[FEATURES].to_numpy()

    # Menggunakan data standardisasi terbaru
    # dan linkage Ward sesuai model clustering
    linkage_matrix = linkage(
        X_scaled,
        method="ward",
        metric="euclidean"
    )

    fig, ax = plt.subplots(figsize=(15, 8))

    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=10,
        show_leaf_counts=True,
        above_threshold_color="#64748B",
        ax=ax
    )

    ax.set_title(
        "Dendrogram Agglomerative Clustering",
        fontsize=18,
        pad=20
    )

    ax.set_xlabel(
        "Kelompok cabang yang diringkas"
    )

    ax.set_ylabel(
        "Jarak penggabungan (Ward)"
    )

    ax.text(
        0.01,
        0.97,
        (
            f"Total pelanggan: {len(scaled):,}\n"
            f"Cluster terbaik: {model.n_clusters}\n"
            "Transformasi: Log1p + StandardScaler"
        ),
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round,pad=0.6",
            "facecolor": "#FFF1F6",
            "edgecolor": "#EC7BA9",
            "alpha": 0.95
        }
    )

    plt.tight_layout()

    save_figure("dendrogram.png")


# =========================================================
# 5. VISUALISASI SILHOUETTE SCORE
# =========================================================

def plot_silhouette(evaluation, model):
    print("[2/7] Membuat grafik silhouette score...")

    data = evaluation.sort_values("n_clusters")

    x = data["n_clusters"].astype(int).to_numpy()

    scores = data["silhouette_score"].to_numpy()

    colors = [
        "#EC7BA9"
        if k == model.n_clusters
        else "#C8D4E8"
        for k in x
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        x,
        scores,
        color=colors,
        width=0.6,
        edgecolor="white"
    )

    ax.plot(
        x,
        scores,
        color="#64748B",
        linewidth=1.5,
        marker="o",
        zorder=3
    )

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.012,
            f"{score:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )

    best_score = data.loc[
        data["n_clusters"] == model.n_clusters,
        "silhouette_score"
    ].iloc[0]

    ax.set_title(
        "Perbandingan Silhouette Score",
        fontsize=18,
        pad=20
    )

    ax.set_xlabel("Jumlah Cluster")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(x)

    ax.set_ylim(
        0,
        max(0.5, float(scores.max()) + 0.08)
    )

    ax.text(
        0.98,
        0.95,
        (
            f"Model terbaik: {model.n_clusters} cluster\n"
            f"Silhouette Score: {best_score:.4f}"
        ),
        transform=ax.transAxes,
        horizontalalignment="right",
        verticalalignment="top",
        bbox={
            "boxstyle": "round,pad=0.6",
            "facecolor": "#FFF1F6",
            "edgecolor": "#EC7BA9"
        }
    )

    plt.tight_layout()

    save_figure("silhouette_score.png")


# =========================================================
# 6. VISUALISASI SCATTER PLOT 3D
# =========================================================

def plot_scatter_3d(scaled, clustered):
    print("[3/7] Membuat scatter plot 3D...")

    fig = plt.figure(figsize=(13, 9))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    clusters = sorted(
        clustered["Cluster"].unique()
    )

    for cluster in clusters:
        mask = (
            clustered["Cluster"].to_numpy()
            == cluster
        )

        ax.scatter(
            scaled.loc[mask, "Recency"],
            scaled.loc[mask, "Frequency"],
            scaled.loc[mask, "Monetary"],
            c=CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)],
            label=(
                f"Cluster {cluster} "
                f"({mask.sum():,} pelanggan)"
            ),
            s=16,
            alpha=0.55,
            edgecolors="none"
        )

    ax.set_title(
        "Segmentasi Pelanggan Berdasarkan RFM",
        fontsize=18,
        pad=25
    )

    ax.set_xlabel("Recency (scaled)", labelpad=12)
    ax.set_ylabel("Frequency (scaled)", labelpad=12)
    ax.set_zlabel("Monetary (scaled)", labelpad=12)

    ax.view_init(
        elev=22,
        azim=35
    )

    ax.legend(
        loc="upper left",
        fontsize=10
    )

    fig.text(
        0.5,
        0.03,
        "Data ditampilkan setelah Log1p dan StandardScaler",
        ha="center",
        fontsize=11,
        color="#64748B"
    )

    plt.tight_layout()

    save_figure("rfm_scatter_3d.png")


# =========================================================
# 7. VISUALISASI DISTRIBUSI CLUSTER
# =========================================================

def plot_cluster_distribution(distribution):
    print("[4/7] Membuat grafik distribusi cluster...")

    data = distribution.sort_values("Cluster")

    labels = [
        f"Cluster {int(cluster)}"
        for cluster in data["Cluster"]
    ]

    counts = data["Customer_Count"].to_numpy()

    percentages = data["Percentage"].to_numpy()

    colors = [
        CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)]
        for cluster in data["Cluster"]
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    # Grafik batang
    bars = axes[0].bar(
        labels,
        counts,
        color=colors,
        edgecolor="white",
        width=0.6
    )

    for bar, count, percentage in zip(
        bars,
        counts,
        percentages
    ):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            count + max(counts) * 0.025,
            f"{count:,}\n({percentage:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )

    axes[0].set_title(
        "Jumlah Pelanggan"
    )

    axes[0].set_xlabel("Cluster")
    axes[0].set_ylabel("Jumlah Pelanggan")

    axes[0].set_ylim(
        0,
        max(counts) * 1.22
    )

    # Grafik donut
    axes[1].pie(
        counts,
        labels=labels,
        colors=colors,
        autopct="%1.2f%%",
        startangle=90,
        pctdistance=0.78,
        wedgeprops={
            "width": 0.42,
            "edgecolor": "white",
            "linewidth": 2
        },
        textprops={
            "fontsize": 11
        }
    )

    axes[1].text(
        0,
        0,
        f"{sum(counts):,}\nPelanggan",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

    axes[1].set_title(
        "Persentase Pelanggan"
    )

    fig.suptitle(
        "Distribusi Pelanggan Setiap Cluster",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    save_figure("cluster_distribution.png")


# =========================================================
# 8. VISUALISASI RATA-RATA RFM
# =========================================================

def plot_rfm_comparison(summary):
    print("[5/7] Membuat perbandingan rata-rata RFM...")

    data = summary.sort_values("Cluster")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 6)
    )

    descriptions = {
        "Recency": "Rata-rata hari sejak transaksi terakhir",
        "Frequency": "Rata-rata frekuensi transaksi",
        "Monetary": "Rata-rata nilai pembelian"
    }

    colors = [
        CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)]
        for cluster in data["Cluster"]
    ]

    for ax, feature in zip(axes, FEATURES):
        bars = ax.bar(
            [
                f"Cluster {int(c)}"
                for c in data["Cluster"]
            ],
            data[feature],
            color=colors,
            width=0.6,
            edgecolor="white"
        )

        ax.set_title(
            feature,
            fontsize=14
        )

        ax.set_ylabel(
            descriptions[feature]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=5,
            fontsize=10,
            fontweight="bold"
        )

        ax.set_ylim(
            0,
            max(data[feature]) * 1.2
        )

    fig.suptitle(
        "Perbandingan Rata-rata RFM Setiap Cluster",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    save_figure("rfm_comparison.png")


# =========================================================
# 9. HEATMAP KARAKTERISTIK CLUSTER
# =========================================================

def plot_cluster_heatmap(scaled, clustered):
    print("[6/7] Membuat heatmap karakteristik cluster...")

    heatmap_data = scaled[FEATURES].copy()

    heatmap_data["Cluster"] = (
        clustered["Cluster"].to_numpy()
    )

    # Menghitung rata-rata RFM yang sudah
    # ditransformasi dan distandardisasi
    heatmap_data = heatmap_data.groupby(
        "Cluster"
    )[FEATURES].mean()

    heatmap_data.index = [
        f"Cluster {int(cluster)}"
        for cluster in heatmap_data.index
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=1,
        linecolor="white",
        annot_kws={
            "size": 13,
            "weight": "bold"
        },
        cbar_kws={
            "label": "Rata-rata nilai standardisasi"
        },
        ax=ax
    )

    ax.set_title(
        "Heatmap Karakteristik Cluster",
        fontsize=18,
        pad=20
    )

    ax.set_xlabel("Variabel RFM")
    ax.set_ylabel("Cluster")

    fig.text(
        0.5,
        0.02,
        (
            "Nilai positif: di atas rata-rata keseluruhan | "
            "Nilai negatif: di bawah rata-rata keseluruhan"
        ),
        ha="center",
        fontsize=10,
        color="#64748B"
    )

    plt.tight_layout()

    save_figure("cluster_heatmap.png")


# =========================================================
# 10. GRAFIK PERSENTASE CLUSTER
# =========================================================

def plot_cluster_percentage(distribution):
    print("[7/7] Membuat grafik persentase cluster...")

    data = distribution.sort_values(
        "Percentage",
        ascending=True
    )

    labels = [
        f"Cluster {int(cluster)}"
        for cluster in data["Cluster"]
    ]

    percentages = data["Percentage"].to_numpy()

    colors = [
        CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)]
        for cluster in data["Cluster"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        labels,
        percentages,
        color=colors,
        height=0.5
    )

    for bar, percentage in zip(
        bars,
        percentages
    ):
        ax.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{percentage:.2f}%",
            va="center",
            fontsize=12,
            fontweight="bold"
        )

    ax.set_title(
        "Persentase Segmentasi Pelanggan",
        fontsize=18,
        pad=20
    )

    ax.set_xlabel("Persentase pelanggan (%)")

    ax.set_xlim(
        0,
        min(100, max(percentages) + 15)
    )

    plt.tight_layout()

    save_figure("cluster_percentage.png")


# =========================================================
# 11. PROGRAM UTAMA
# =========================================================

def main():
    (
        clustered,
        scaled,
        evaluation,
        distribution,
        summary,
        model,
        metadata
    ) = load_data()

    print("\n" + "=" * 65)
    print("PROSES PEMBUATAN VISUALISASI")
    print("=" * 65)

    plot_dendrogram(
        scaled,
        model
    )

    plot_silhouette(
        evaluation,
        model
    )

    plot_scatter_3d(
        scaled,
        clustered
    )

    plot_cluster_distribution(
        distribution
    )

    plot_rfm_comparison(
        summary
    )

    plot_cluster_heatmap(
        scaled,
        clustered
    )

    plot_cluster_percentage(
        distribution
    )

    print("\n" + "=" * 65)
    print("SEMUA VISUALISASI BERHASIL DIBUAT")
    print("=" * 65)

    best_score = evaluation.loc[
        evaluation["n_clusters"] == model.n_clusters,
        "silhouette_score"
    ].iloc[0]

    print(f"Algoritma         : Agglomerative Clustering")
    print(f"Linkage           : Ward")
    print(f"Transformasi      : Log1p")
    print(f"Standardisasi     : StandardScaler")
    print(f"Total pelanggan   : {len(clustered)}")
    print(f"Cluster terbaik   : {model.n_clusters}")
    print(f"Silhouette Score  : {best_score:.4f}")

    print("\nFile visualisasi:")

    filenames = [
        "dendrogram.png",
        "silhouette_score.png",
        "rfm_scatter_3d.png",
        "cluster_distribution.png",
        "rfm_comparison.png",
        "cluster_heatmap.png",
        "cluster_percentage.png"
    ]

    for filename in filenames:
        print(f"- assets/clustering/{filename}")

    print("\nFolder output:")
    print(OUTPUT_DIR)

    print("\nProses selesai.")


if __name__ == "__main__":
    main()