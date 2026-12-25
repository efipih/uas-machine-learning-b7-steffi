import streamlit as st


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="UAS Machine Learning B7",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# TAMPILAN CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: bold;
    margin-bottom: 10px;
}

.sub-title {
    font-size: 18px;
    opacity: 0.8;
    margin-bottom: 25px;
}

.info-card {
    border: 1px solid #dddddd;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 15px;
}

.info-card h3 {
    margin-top: 10px;
}

.footer-text {
    text-align: center;
    font-size: 13px;
    opacity: 0.7;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🤖 Machine Learning")
st.sidebar.caption("UAS Machine Learning B7")

st.sidebar.divider()

st.sidebar.success("Beranda aplikasi")

st.sidebar.info(
    "Pilih halaman Agglomerative Clustering "
    "atau AdaBoost Classification melalui "
    "menu navigasi Streamlit."
)

st.sidebar.divider()

st.sidebar.caption("Project Machine Learning B7")


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🤖 UAS Machine Learning B7'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Implementasi Agglomerative Clustering '
    'dan AdaBoost Classification'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Aplikasi ini merupakan implementasi "
    "dua algoritma Machine Learning "
    "menggunakan dataset Online Retail "
    "dan Dry Bean."
)


# ==========================================
# RINGKASAN APLIKASI
# ==========================================

st.subheader("📊 Ringkasan Project")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Jumlah Dataset",
        value="2"
    )

with col2:
    st.metric(
        label="Jumlah Algoritma",
        value="2"
    )

with col3:
    st.metric(
        label="Pelanggan Online Retail",
        value="4.338"
    )

with col4:
    st.metric(
        label="Data Dry Bean Bersih",
        value="13.543"
    )

st.divider()


# ==========================================
# ALGORITMA MACHINE LEARNING
# ==========================================

st.subheader("📚 Algoritma yang Digunakan")

col1, col2 = st.columns(2)


# ------------------------------------------
# AGGLOMERATIVE CLUSTERING
# ------------------------------------------

with col1:

    st.markdown("""
    <div class="info-card">

    <p>UNSUPERVISED LEARNING</p>

    <h3>📊 Agglomerative Clustering</h3>

    <p><b>Dataset:</b> Online Retail</p>

    <p>
    Algoritma pengelompokan hierarkis
    untuk mengidentifikasi kelompok
    pelanggan berdasarkan perilaku
    transaksi.
    </p>

    <p><b>Fitur yang digunakan:</b></p>

    <ul>
        <li>Recency</li>
        <li>Frequency</li>
        <li>Monetary</li>
    </ul>

    <p><b>Metode:</b> Ward Linkage</p>

    <p><b>Jumlah cluster:</b> 2</p>

    <p><b>Silhouette Score:</b> 0.4040</p>

    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Halaman clustering digunakan untuk "
        "melihat hasil pengelompokan pelanggan, "
        "evaluasi, dan visualisasi."
    )


# ------------------------------------------
# ADABOOST CLASSIFICATION
# ------------------------------------------

with col2:

    st.markdown("""
    <div class="info-card">

    <p>SUPERVISED LEARNING</p>

    <h3>🌱 AdaBoost Classification</h3>

    <p><b>Dataset:</b> Dry Bean</p>

    <p>
    Algoritma ensemble learning untuk
    mengklasifikasikan jenis kacang
    berdasarkan karakteristik bentuk
    dan ukurannya.
    </p>

    <p><b>Karakteristik model:</b></p>

    <ul>
        <li>16 fitur numerik</li>
        <li>7 kelas kacang</li>
        <li>Decision Tree sebagai base estimator</li>
    </ul>

    <p><b>Metode:</b> Adaptive Boosting</p>

    <p><b>Jumlah estimator:</b> 50</p>

    <p><b>Akurasi data uji:</b> 88.78%</p>

    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Halaman classification digunakan untuk "
        "melakukan prediksi jenis kacang, "
        "melihat evaluasi, dan visualisasi."
    )

st.divider()


# ==========================================
# ALUR MACHINE LEARNING
# ==========================================

st.subheader("🔄 Alur Machine Learning")

steps = st.columns(6)

with steps[0]:
    st.info("1. Dataset")

with steps[1]:
    st.info("2. Preprocessing")

with steps[2]:
    st.info("3. Feature Engineering")

with steps[3]:
    st.info("4. Modelling")

with steps[4]:
    st.info("5. Evaluation")

with steps[5]:
    st.info("6. Visualization")

st.divider()


# ==========================================
# TEKNOLOGI
# ==========================================

st.subheader("🛠️ Teknologi yang Digunakan")

st.markdown("""
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Joblib
- Openpyxl
""")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer-text">'
    'UAS Machine Learning B7 | '
    'Universitas Nusantara PGRI Kediri'
    '</div>',
    unsafe_allow_html=True
)