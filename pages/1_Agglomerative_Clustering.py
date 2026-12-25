from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Agglomerative Clustering | B7", page_icon="📊", layout="wide")
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed" / "online_retail_rfm.csv"
ASSETS = BASE / "assets" / "clustering"
FEATURES = ["Recency", "Frequency", "Monetary"]

@st.cache_data
def load_data(path, mtime):
    df = pd.read_csv(path)
    df = df[["CustomerID"] + FEATURES].copy()
    if df["CustomerID"].isna().any() or df["CustomerID"].duplicated().any():
        raise ValueError("CustomerID kosong atau duplikat.")
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="raise")
    if len(df) < 7 or not np.isfinite(df[FEATURES].to_numpy()).all() or (df[FEATURES] < 0).any().any():
        raise ValueError("RFM harus numerik, tidak negatif, dan minimal 7 baris.")
    return df

@st.cache_data
def analyze(df, selected):
    X = StandardScaler().fit_transform(np.log1p(df[FEATURES]))
    if np.unique(X, axis=0).shape[0] < 7:
        raise ValueError("Kombinasi RFM unik tidak cukup.")
    rows, labels_selected = [], None
    for k in range(2, 7):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        rows.append({"Jumlah Cluster": k, "Silhouette Score": silhouette_score(X, labels)})
        if k == selected:
            labels_selected = labels
    result = df.copy()
    result["Cluster"] = labels_selected
    return result, pd.DataFrame(rows)

def show_conclusion(result, evaluation, chosen):
    """Tampilkan kesimpulan sesuai hasil cluster yang sedang dianalisis."""
    st.subheader("Kesimpulan")
    st.write(
        f"Model mengelompokkan **{len(result):,} pelanggan menjadi "
        f"{chosen} cluster** berdasarkan karakteristik Recency, "
        "Frequency, dan Monetary."
    )

def csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")

st.title("📊 Agglomerative Clustering")
st.subheader("Customer Segmentation – Online Retail")
st.info("Dataset Online Retail digunakan otomatis. Algoritma berjalan ketika tombol ditekan.")
interactive, history = st.tabs(["🚀 Analisis Interaktif", "📚 Hasil dan Visualisasi Sebelumnya"])
with interactive:
    if not DATA.exists():
        st.error(f"Dataset tidak ditemukan: {DATA}")
        st.stop()
    try:
        df = load_data(str(DATA), DATA.stat().st_mtime_ns)
    except Exception as e:
        st.error(f"Gagal membaca dataset: {e}")
        st.stop()
    st.header("📚 Dataset Online Retail")
    st.success(f"Dataset siap: {len(df):,} baris")
    with st.expander("Preview dataset"):
        st.dataframe(df.head(20), hide_index=True, use_container_width=True)
    st.header("⚙️ Konfigurasi Algoritma")
    k = st.slider("Pilih Jumlah Cluster", 2, 6, 2)
    st.caption("Rekomendasi 2–6 cluster dihitung berdasarkan Silhouette Score.")
    st.write("Metode: Log1p → StandardScaler → Ward Linkage")
    if st.button("🚀 Jalankan Algoritma dan Analisis", type="primary"):
        st.session_state.pop("cluster_final", None)
        try:
            with st.spinner("Menghitung clustering dan Silhouette Score..."):
                result, evaluation = analyze(df, k)
                st.session_state["cluster_final"] = (result, evaluation, k)
        except Exception as e:
            st.error(f"Analisis gagal: {e}")
    saved = st.session_state.get("cluster_final")
    if saved:
        result, evaluation, chosen = saved
        if chosen != k:
            st.warning("Slider berubah. Tekan tombol lagi untuk menghitung ulang.")
            st.stop()
        score = evaluation.loc[evaluation["Jumlah Cluster"] == chosen, "Silhouette Score"].iloc[0]
        best = evaluation.loc[evaluation["Silhouette Score"].idxmax()]
        st.success("Analisis selesai!")
        a,b,c,d = st.columns(4)
        a.metric("Total pelanggan", f"{len(result):,}")
        b.metric("Cluster pilihan", chosen)
        c.metric("Silhouette pilihan", f"{score:.4f}")
        d.metric("Cluster rekomendasi", int(best["Jumlah Cluster"]))
        st.subheader("Perbandingan Silhouette Score")
        st.dataframe(evaluation, hide_index=True, use_container_width=True)
        st.plotly_chart(px.bar(evaluation, x="Jumlah Cluster", y="Silhouette Score", text_auto=".4f"), use_container_width=True)
        dist = result["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah")
        dist["Persentase"] = dist["Jumlah"] / len(result) * 100
        dist["Label"] = "Cluster " + dist["Cluster"].astype(str)
        st.subheader("Distribusi pelanggan")
        st.dataframe(dist, hide_index=True, use_container_width=True)
        st.plotly_chart(px.pie(dist, names="Label", values="Jumlah", hole=.4), use_container_width=True)
        means = result.groupby("Cluster")[FEATURES].mean()
        st.subheader("Karakteristik RFM")
        st.dataframe(means, use_container_width=True)
        st.plotly_chart(px.bar(means.reset_index().melt(id_vars="Cluster", var_name="Fitur", value_name="Rata-rata"), x="Cluster", y="Rata-rata", color="Cluster", facet_col="Fitur"), use_container_width=True)
        st.subheader("Analisis otomatis")
        overall = result[FEATURES].mean()
        for cluster, row in means.iterrows():
            n = int(dist.loc[dist["Cluster"] == cluster, "Jumlah"].iloc[0])
            label = "Relatif lebih aktif" if row["Recency"] < overall["Recency"] and row["Frequency"] > overall["Frequency"] else "Perlu ditinjau"
            with st.expander(f"Cluster {cluster} — {label}"):
                st.write(f"Jumlah pelanggan: {n}")
                st.write(f"Recency: {row['Recency']:.2f} hari")
                st.write(f"Frequency: {row['Frequency']:.2f}")
                st.write(f"Monetary: {row['Monetary']:.2f}")
        st.subheader("Hasil clustering")
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button("Download hasil clustering", csv(result), "hasil_clustering.csv", "text/csv")
        st.download_button("Download evaluasi", csv(evaluation), "evaluasi_cluster.csv", "text/csv")
        st.download_button("Download ringkasan", csv(means.reset_index()), "ringkasan_cluster.csv", "text/csv")
        show_conclusion(result, evaluation, chosen)
with history:
    st.header("Hasil dan Visualisasi Sebelumnya")
    st.caption("Visualisasi statis dari pelatihan sebelumnya.")
    if ASSETS.exists() and list(ASSETS.glob("*.png")):
        for p in sorted(ASSETS.glob("*.png")):
            st.subheader(p.stem.replace("_", " ").title())
            st.image(str(p), use_container_width=True)
    else:
        st.warning("Folder visualisasi tidak ditemukan atau belum berisi file PNG.")
st.divider()
st.caption("UAS Machine Learning B7 | Agglomerative Clustering | Online Retail")
