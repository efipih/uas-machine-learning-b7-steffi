from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Konfigurasi
st.set_page_config(page_title="Agglomerative Clustering | B7", page_icon="📊", layout="wide")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "online_retail_rfm.csv"
ASSETS_DIR = BASE_DIR / "assets" / "clustering"
FEATURES = ["Recency", "Frequency", "Monetary"]


# 2. Fungsi dataset dan clustering
@st.cache_data
def load_data(path, modified_time):
    df = pd.read_csv(path)
    required = ["CustomerID"] + FEATURES
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Kolom tidak ditemukan: " + ", ".join(missing))

    df = df[required].copy()
    if df["CustomerID"].isna().any() or df["CustomerID"].duplicated().any():
        raise ValueError("CustomerID kosong atau duplikat.")

    for feature in FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")

    values = df[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (df[FEATURES] < 0).any().any():
        raise ValueError("Fitur RFM harus berupa angka valid dan tidak negatif.")
    if len(df) < 7:
        raise ValueError("Dataset minimal harus memiliki 7 baris.")
    return df


@st.cache_data
def run_clustering(df):
    transformed = np.log1p(df[FEATURES])
    scaled = StandardScaler().fit_transform(transformed)

    if np.unique(scaled, axis=0).shape[0] < 7:
        raise ValueError("Kombinasi RFM unik tidak cukup.")

    rows = []
    labels_by_k = {}

    for k in range(2, 7):
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        rows.append({"Jumlah Cluster": k, "Silhouette Score": score})
        labels_by_k[k] = labels

    return pd.DataFrame(rows), labels_by_k


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


# 3. Header dan pembacaan data
st.title("📊 Agglomerative Clustering")
st.subheader("Segmentasi Pelanggan – Online Retail")
st.info(
    "Pelajari karakteristik pelanggan melalui EDA, lalu jalankan "
    "Agglomerative Clustering untuk membentuk kelompok pelanggan."
)

if not DATA_PATH.exists():
    st.error(f"Dataset tidak ditemukan: {DATA_PATH}")
    st.stop()

try:
    df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

tab_analysis, tab_previous = st.tabs([
    "🔎 EDA dan Clustering",
    "📁 Visualisasi Sebelumnya"
])

with tab_analysis:
    # 4. Informasi dataset
    st.header("1. Dataset Online Retail")
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah pelanggan", f"{len(df):,}")
    col2.metric("Jumlah fitur RFM", len(FEATURES))
    col3.metric("Data kosong", int(df[FEATURES].isna().sum().sum()))

    with st.expander("Lihat contoh data pelanggan"):
        st.dataframe(df.head(20), hide_index=True, use_container_width=True)

    st.divider()

    # 5. EDA
    st.header("2. Exploratory Data Analysis (EDA)")
    st.write(
        "EDA membantu memahami distribusi, karakteristik, dan hubungan "
        "antarvariabel RFM sebelum proses clustering."
    )

    st.subheader("2.1 Distribusi Variabel RFM")
    selected_feature = st.selectbox(
        "Pilih variabel yang ingin dilihat:",
        FEATURES,
        key="rfm_distribution_feature"
    )

    rfm_log = df[FEATURES].apply(np.log1p)
    distribution_chart = px.histogram(
        rfm_log,
        x=selected_feature,
        nbins=30,
        title=f"Distribusi {selected_feature} setelah Transformasi Log1p",
        labels={
            selected_feature: f"{selected_feature} setelah Log1p",
            "count": "Jumlah pelanggan"
        },
        color_discrete_sequence=["#E879A9"]
    )
    distribution_chart.update_layout(
        xaxis_title=f"{selected_feature} setelah Log1p",
        yaxis_title="Jumlah pelanggan"
    )
    st.plotly_chart(distribution_chart, use_container_width=True)
    st.caption(
        "Log1p membantu memperjelas pola distribusi. Statistik deskriptif "
        "di bawah tetap menggunakan nilai RFM asli."
    )

    st.subheader("2.2 Korelasi Antarvariabel RFM")
    correlation = df[FEATURES].corr(method="spearman")
    correlation_chart = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        zmin=-1,
        zmax=1,
        title="Korelasi Spearman Variabel RFM"
    )
    st.plotly_chart(correlation_chart, use_container_width=True)
    st.caption(
        "Korelasi Spearman menunjukkan arah dan kekuatan hubungan monotonik "
        "antarvariabel. Nilai positif menunjukkan hubungan searah, sedangkan "
        "nilai negatif menunjukkan hubungan berlawanan arah."
    )

    st.subheader("2.3 Statistik Deskriptif RFM")
    st.dataframe(df[FEATURES].describe().round(2), use_container_width=True)

    st.divider()

    # 6. Pengaturan clustering
    st.header("3. Pengaturan Agglomerative Clustering")
    st.write(
        "Pilih jumlah cluster yang ingin digunakan. Aplikasi juga menguji "
        "jumlah cluster 2 sampai 6 dan membandingkan Silhouette Score."
    )
    selected_k = st.slider(
        "Jumlah cluster yang dipilih:",
        min_value=2,
        max_value=6,
        value=2,
        help="Pilih jumlah kelompok pelanggan yang ingin dibentuk."
    )
    st.caption("Metode: Log1p → StandardScaler → Agglomerative Clustering (Ward Linkage).")

    if st.button("🚀 Jalankan Clustering", type="primary"):
        st.session_state.pop("agglomerative_result", None)
        try:
            with st.spinner("Menghitung cluster dan Silhouette Score..."):
                evaluation, labels_by_k = run_clustering(df)
                result = df.copy()
                result["Cluster"] = labels_by_k[selected_k]
                st.session_state["agglomerative_result"] = {
                    "result": result,
                    "evaluation": evaluation,
                    "selected_k": selected_k
                }
        except Exception as error:
            st.error(f"Proses clustering gagal: {error}")

    # 7. Hasil clustering
    saved = st.session_state.get("agglomerative_result")
    if saved:
        result = saved["result"]
        evaluation = saved["evaluation"]
        calculated_k = saved["selected_k"]

        if calculated_k != selected_k:
            st.warning("Jumlah cluster berubah. Tekan Jalankan Clustering kembali.")
        else:
            st.success("Clustering berhasil dijalankan.")
            best = evaluation.loc[evaluation["Silhouette Score"].idxmax()]
            selected_score = evaluation.loc[
                evaluation["Jumlah Cluster"] == calculated_k,
                "Silhouette Score"
            ].iloc[0]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Jumlah pelanggan", f"{len(result):,}")
            m2.metric("Cluster terpilih", calculated_k)
            m3.metric("Silhouette Score", f"{selected_score:.4f}")
            m4.metric("Cluster terbaik", int(best["Jumlah Cluster"]))

            st.subheader("3.1 Perbandingan Silhouette Score")
            st.write(
                "Semakin tinggi Silhouette Score, semakin baik pemisahan "
                "cluster secara relatif pada pengujian ini."
            )
            st.dataframe(evaluation.round(4), hide_index=True, use_container_width=True)
            score_chart = px.bar(
                evaluation,
                x="Jumlah Cluster",
                y="Silhouette Score",
                text_auto=".4f",
                title="Perbandingan Silhouette Score"
            )
            score_chart.update_layout(
                xaxis_title="Jumlah Cluster",
                yaxis_title="Silhouette Score"
            )
            st.plotly_chart(score_chart, use_container_width=True)

            # 8. Distribusi pelanggan
            st.subheader("3.2 Distribusi Pelanggan")
            distribution = (
                result["Cluster"].value_counts().sort_index()
                .rename_axis("Cluster").reset_index(name="Jumlah Pelanggan")
            )
            distribution["Persentase"] = (
                distribution["Jumlah Pelanggan"] / len(result) * 100
            )
            distribution["Label"] = "Cluster " + distribution["Cluster"].astype(str)

            st.dataframe(
                distribution.round(2),
                hide_index=True,
                use_container_width=True
            )
            pie_chart = px.pie(
                distribution,
                names="Label",
                values="Jumlah Pelanggan",
                hole=0.45,
                title="Persentase Pelanggan pada Setiap Cluster"
            )
            st.plotly_chart(pie_chart, use_container_width=True)

            # 9. Karakteristik RFM dengan tiga grafik terpisah
            st.subheader("3.3 Karakteristik Rata-rata RFM")
            means = result.groupby("Cluster")[FEATURES].mean()
            st.write("Tabel berikut menampilkan rata-rata RFM setiap cluster.")
            st.dataframe(means.round(2), use_container_width=True)

            st.markdown("**A. Rata-rata Recency**")
            st.caption("Recency lebih rendah berarti pelanggan lebih baru bertransaksi.")
            recency_chart = px.bar(
                means.reset_index(),
                x="Cluster",
                y="Recency",
                color="Cluster",
                text_auto=".2f",
                title="Perbandingan Rata-rata Recency",
                color_discrete_sequence=["#E879A9", "#8B9FE8", "#83BFA6",
                                         "#E6B566", "#9B8AD6", "#78B8C9"]
            )
            recency_chart.update_layout(
                xaxis_title="Cluster",
                yaxis_title="Rata-rata Recency (hari)",
                showlegend=False
            )
            st.plotly_chart(recency_chart, use_container_width=True)

            st.markdown("**B. Rata-rata Frequency**")
            st.caption("Frequency lebih tinggi berarti pelanggan lebih sering bertransaksi.")
            frequency_chart = px.bar(
                means.reset_index(),
                x="Cluster",
                y="Frequency",
                color="Cluster",
                text_auto=".2f",
                title="Perbandingan Rata-rata Frequency",
                color_discrete_sequence=["#E879A9", "#8B9FE8", "#83BFA6",
                                         "#E6B566", "#9B8AD6", "#78B8C9"]
            )
            frequency_chart.update_layout(
                xaxis_title="Cluster",
                yaxis_title="Rata-rata Frequency",
                showlegend=False
            )
            st.plotly_chart(frequency_chart, use_container_width=True)

            st.markdown("**C. Rata-rata Monetary**")
            st.caption("Monetary lebih tinggi berarti nilai pembelian pelanggan lebih besar.")
            monetary_chart = px.bar(
                means.reset_index(),
                x="Cluster",
                y="Monetary",
                color="Cluster",
                text_auto=",.2f",
                title="Perbandingan Rata-rata Monetary",
                color_discrete_sequence=["#E879A9", "#8B9FE8", "#83BFA6",
                                         "#E6B566", "#9B8AD6", "#78B8C9"]
            )
            monetary_chart.update_layout(
                xaxis_title="Cluster",
                yaxis_title="Rata-rata Monetary",
                showlegend=False
            )
            st.plotly_chart(monetary_chart, use_container_width=True)

            # 10. Interpretasi sederhana
            st.subheader("3.4 Interpretasi Cluster")
            overall = result[FEATURES].mean()

            for cluster_number, row in means.iterrows():
                count = int(
                    distribution.loc[
                        distribution["Cluster"] == cluster_number,
                        "Jumlah Pelanggan"
                    ].iloc[0]
                )

                if (
                    row["Recency"] < overall["Recency"]
                    and row["Frequency"] > overall["Frequency"]
                    and row["Monetary"] > overall["Monetary"]
                ):
                    description = (
                        "Relatif aktif: pelanggan lebih baru bertransaksi, "
                        "lebih sering bertransaksi, dan nilai pembeliannya "
                        "di atas rata-rata keseluruhan."
                    )
                elif (
                    row["Recency"] > overall["Recency"]
                    and row["Frequency"] < overall["Frequency"]
                ):
                    description = (
                        "Perlu diperhatikan: pelanggan cenderung lebih lama "
                        "tidak bertransaksi dan frekuensi transaksinya lebih rendah."
                    )
                else:
                    description = (
                        "Memiliki karakteristik campuran. Perhatikan nilai "
                        "Recency, Frequency, dan Monetary pada tabel."
                    )

                with st.expander(f"Cluster {cluster_number} — {count:,} pelanggan"):
                    st.write(description)
                    st.write(f"Recency rata-rata: {row['Recency']:.2f} hari")
                    st.write(f"Frequency rata-rata: {row['Frequency']:.2f}")
                    st.write(f"Monetary rata-rata: {row['Monetary']:.2f}")

            # 11. Hasil dan unduhan
            st.subheader("3.5 Data Hasil Clustering")
            st.dataframe(result, hide_index=True, use_container_width=True)

            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button(
                    "⬇️ Download hasil clustering",
                    to_csv(result),
                    "hasil_clustering.csv",
                    "text/csv",
                    use_container_width=True
                )
            with d2:
                st.download_button(
                    "⬇️ Download evaluasi",
                    to_csv(evaluation),
                    "evaluasi_cluster.csv",
                    "text/csv",
                    use_container_width=True
                )
            with d3:
                st.download_button(
                    "⬇️ Download ringkasan RFM",
                    to_csv(means.reset_index()),
                    "ringkasan_cluster.csv",
                    "text/csv",
                    use_container_width=True
                )

            st.subheader("Kesimpulan")
            st.write(
                f"Sebanyak **{len(result):,} pelanggan** dikelompokkan menjadi "
                f"**{calculated_k} cluster**. Silhouette Score yang diperoleh "
                f"adalah **{selected_score:.4f}**. Karakteristik cluster "
                "dibandingkan menggunakan Recency, Frequency, dan Monetary."
            )
    else:
        st.info(
            "Pilih jumlah cluster, kemudian tekan **Jalankan Clustering** "
            "untuk melihat hasil analisis."
        )

with tab_previous:
    st.header("Visualisasi Hasil Pelatihan Sebelumnya")
    st.caption("Grafik statis yang tersimpan pada folder assets/clustering.")

    if ASSETS_DIR.exists():
        image_files = sorted(ASSETS_DIR.glob("*.png"))
        if image_files:
            for image_path in image_files:
                st.subheader(image_path.stem.replace("_", " ").title())
                st.image(str(image_path), use_container_width=True)
        else:
            st.warning("Belum ada gambar PNG pada folder visualisasi.")
    else:
        st.warning("Folder assets/clustering tidak ditemukan.")

st.divider()
st.caption("UAS Machine Learning B7 | Agglomerative Clustering | Online Retail")
