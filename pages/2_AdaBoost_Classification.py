
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# 1. KONFIGURASI HALAMAN DAN LOKASI FILE
# ============================================================

st.set_page_config(
    page_title="AdaBoost Classification | B7",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
ASSETS_DIR = BASE_DIR / "assets" / "classification"

MODEL_PATH = MODEL_DIR / "adaboost_model.pkl"
SCALER_PATH = MODEL_DIR / "adaboost_scaler.pkl"
FEATURE_PATH = MODEL_DIR / "adaboost_feature_names.pkl"
DATA_PATH = DATA_DIR / "dry_bean_clean.csv"
METRICS_PATH = DATA_DIR / "classification_test_metrics.csv"

DESCRIPTIONS = {
    "Area": "Luas kacang",
    "Perimeter": "Keliling kacang",
    "MajorAxisLength": "Panjang sumbu utama",
    "MinorAxisLength": "Panjang sumbu kecil",
    "AspectRation": "Rasio bentuk kacang",
    "Eccentricity": "Tingkat kelonjangan",
    "ConvexArea": "Luas convex hull",
    "EquivDiameter": "Diameter ekuivalen",
    "Extent": "Rasio luas terhadap area pembungkus",
    "Solidity": "Kepadatan bentuk",
    "roundness": "Tingkat kebulatan",
    "Compactness": "Kekompakan bentuk",
    "ShapeFactor1": "Faktor bentuk pertama",
    "ShapeFactor2": "Faktor bentuk kedua",
    "ShapeFactor3": "Faktor bentuk ketiga",
    "ShapeFactor4": "Faktor bentuk keempat"
}


# ============================================================
# 2. FUNGSI MEMBACA MODEL DAN DATASET
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = list(joblib.load(FEATURE_PATH))

    return model, scaler, feature_names


@st.cache_data
def load_dataset(path, modified_time):
    return pd.read_csv(path)


# ============================================================
# 3. JUDUL APLIKASI
# ============================================================

st.title("🌱 AdaBoost Classification")
st.subheader("Klasifikasi Jenis Kacang – Dry Bean")

st.write(
    "Aplikasi ini digunakan untuk memprediksi jenis kacang "
    "berdasarkan 16 fitur bentuk dan ukuran menggunakan "
    "model AdaBoost yang telah dilatih."
)


# ============================================================
# 4. PEMERIKSAAN FILE DAN PEMUATAN MODEL
# ============================================================

required_files = [
    (MODEL_PATH, "Model AdaBoost"),
    (SCALER_PATH, "Scaler"),
    (FEATURE_PATH, "Daftar fitur model"),
    (DATA_PATH, "Dataset Dry Bean")
]

for required_path, description in required_files:
    if not required_path.exists():
        st.error(
            f"{description} tidak ditemukan: {required_path}"
        )
        st.stop()

try:
    model, scaler, features = load_model()

    df = load_dataset(
        str(DATA_PATH),
        DATA_PATH.stat().st_mtime_ns
    )

    if "Class" not in df.columns:
        raise ValueError("Kolom Class tidak ditemukan.")

    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "Fitur tidak ditemukan: "
            + ", ".join(missing_features)
        )

    if len(features) != 16:
        raise ValueError(
            "Model harus menggunakan tepat 16 fitur."
        )

    if df.empty:
        raise ValueError("Dataset Dry Bean kosong.")

    if df[features].isnull().any().any():
        raise ValueError(
            "Dataset masih memiliki nilai kosong pada fitur."
        )

    if not np.isfinite(
        df[features].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Dataset memiliki nilai numerik yang tidak valid."
        )

except Exception as error:
    st.error(f"Model atau dataset gagal dimuat: {error}")
    st.stop()


# ============================================================
# 5. TAB APLIKASI
# ============================================================

tab_analysis, tab_evaluation = st.tabs([
    "🔎 EDA dan Prediksi",
    "📊 Evaluasi Model"
])


# ============================================================
# TAB 1: EDA DAN PREDIKSI
# ============================================================

with tab_analysis:

    # --------------------------------------------------------
    # 5.1 INFORMASI DATASET
    # --------------------------------------------------------

    st.header("1. Dataset Dry Bean")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Data",
        f"{len(df):,}"
    )

    col2.metric(
        "Jumlah Fitur",
        len(features)
    )

    col3.metric(
        "Jumlah Kelas",
        df["Class"].nunique()
    )

    with st.expander("Lihat contoh dataset"):
        st.dataframe(
            df[features + ["Class"]].head(15),
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------------
    # 5.2 EXPLORATORY DATA ANALYSIS
    # --------------------------------------------------------

    st.header("2. Exploratory Data Analysis (EDA)")

    st.write(
        "EDA digunakan untuk memahami distribusi kelas dan "
        "karakteristik fitur numerik sebelum model klasifikasi "
        "digunakan."
    )

    # Distribusi kelas
    st.subheader("2.1 Distribusi Kelas Dry Bean")

    class_distribution = (
        df["Class"]
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Jumlah Data")
        .sort_values("Class")
    )

    class_chart = px.bar(
        class_distribution,
        x="Class",
        y="Jumlah Data",
        color="Class",
        text="Jumlah Data",
        title="Jumlah Data pada Setiap Kelas Dry Bean"
    )

    class_chart.update_layout(
        xaxis_title="Jenis Kacang",
        yaxis_title="Jumlah Data",
        showlegend=False
    )

    st.plotly_chart(
        class_chart,
        use_container_width=True
    )

    st.dataframe(
        class_distribution,
        hide_index=True,
        use_container_width=True
    )

    # Distribusi fitur numerik
    st.subheader("2.2 Distribusi Fitur Numerik")

    selected_feature = st.selectbox(
        "Pilih fitur yang ingin dianalisis:",
        features,
        key="dry_bean_eda_feature"
    )

    feature_chart = px.histogram(
        df,
        x=selected_feature,
        color="Class",
        nbins=30,
        marginal="box",
        title=(
            f"Distribusi {selected_feature} "
            "pada Setiap Kelas"
        )
    )

    feature_chart.update_layout(
        xaxis_title=selected_feature,
        yaxis_title="Jumlah Data"
    )

    st.plotly_chart(
        feature_chart,
        use_container_width=True
    )

    # Box plot
    st.subheader("2.3 Perbandingan Fitur Berdasarkan Kelas")

    box_chart = px.box(
        df,
        x="Class",
        y=selected_feature,
        color="Class",
        title=(
            f"Box Plot {selected_feature} "
            "Berdasarkan Kelas"
        )
    )

    box_chart.update_layout(
        xaxis_title="Jenis Kacang",
        yaxis_title=selected_feature,
        showlegend=False
    )

    st.plotly_chart(
        box_chart,
        use_container_width=True
    )

    st.caption(
        "Box plot membantu melihat median, rentang data, "
        "dan kemungkinan nilai pencilan pada setiap kelas."
    )

    # Statistik deskriptif
    st.subheader("2.4 Statistik Deskriptif")

    st.dataframe(
        df[features].describe().round(3),
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # 5.3 INPUT PREDIKSI
    # --------------------------------------------------------

    st.header("3. Prediksi Jenis Kacang")

    st.write(
        "Pilih kelas contoh untuk mengisi nilai awal secara "
        "otomatis. Nilai fitur tetap dapat diubah sebelum "
        "prediksi dilakukan."
    )

    available_classes = sorted(
        df["Class"].dropna().unique().tolist()
    )

    selected_class = st.selectbox(
        "Pilih contoh jenis kacang:",
        ["Input manual"] + available_classes,
        key="dry_bean_example_class"
    )

    if selected_class == "Input manual":

        sample_values = df[features].median()

        st.info(
            "Nilai awal menggunakan median setiap fitur "
            "dari dataset. Kamu dapat mengubahnya secara manual."
        )

    else:

        sample_values = (
            df.loc[
                df["Class"] == selected_class,
                features
            ].iloc[0]
        )

        st.info(
            f"Nilai awal diambil dari salah satu baris data "
            f"kelas {selected_class}. Pilihan ini hanya contoh "
            "input, bukan hasil prediksi."
        )

    # --------------------------------------------------------
    # 5.4 FORM INPUT 16 FITUR
    # --------------------------------------------------------

    with st.form("dry_bean_prediction_form"):

        st.subheader("Masukkan Karakteristik Kacang")

        values = {}

        for start in range(0, len(features), 2):

            columns = st.columns(2)

            for column, feature in zip(
                columns,
                features[start:start + 2]
            ):

                with column:

                    values[feature] = st.number_input(
                        label=feature,
                        value=float(sample_values[feature]),
                        min_value=0.0,
                        format="%.6f",
                        help=DESCRIPTIONS.get(
                            feature,
                            feature
                        ),
                        key=(
                            f"input_{selected_class}_{feature}"
                        )
                    )

        predict_button = st.form_submit_button(
            "🌱 Prediksi Jenis Kacang",
            type="primary",
            use_container_width=True
        )

    # --------------------------------------------------------
    # 5.5 PROSES PREDIKSI
    # --------------------------------------------------------

    if predict_button:

        st.session_state.pop(
            "dry_bean_prediction",
            None
        )

        try:

            input_data = pd.DataFrame(
                [values],
                columns=features
            )

            numeric_values = input_data.to_numpy(
                dtype=float
            )

            if not np.isfinite(numeric_values).all():
                raise ValueError(
                    "Semua nilai harus berupa angka yang valid."
                )

            if (numeric_values < 0).any():
                raise ValueError(
                    "Nilai fitur tidak boleh negatif."
                )

            scaled_data = scaler.transform(input_data)

            prediction = model.predict(
                scaled_data
            )[0]

            probabilities = model.predict_proba(
                scaled_data
            )[0]

            probability_table = pd.DataFrame({
                "Jenis Kacang": model.classes_,
                "Probabilitas (%)": probabilities * 100
            }).sort_values(
                "Probabilitas (%)",
                ascending=False
            )

            st.session_state[
                "dry_bean_prediction"
            ] = {
                "input": input_data,
                "prediction": prediction,
                "probabilities": probability_table,
                "example": selected_class
            }

        except Exception as error:

            st.error(
                f"Prediksi gagal: {error}"
            )

    # --------------------------------------------------------
    # 5.6 MENAMPILKAN HASIL PREDIKSI
    # --------------------------------------------------------

    saved = st.session_state.get(
        "dry_bean_prediction"
    )

    if saved:

        input_data = saved["input"]
        prediction = saved["prediction"]
        probability_table = saved["probabilities"]
        example_name = saved["example"]

        st.success(
            "Prediksi berhasil dilakukan."
        )

        st.subheader("3.1 Hasil Klasifikasi")

        result_col1, result_col2 = st.columns(2)

        result_col1.metric(
            "Hasil Prediksi",
            str(prediction)
        )

        result_col2.metric(
            "Probabilitas Tertinggi",
            (
                f"{probability_table['Probabilitas (%)'].max():.2f}%"
            )
        )

        if example_name != "Input manual":

            st.caption(
                f"Input awal berasal dari salah satu data "
                f"kelas {example_name}. Hasil akhir tetap "
                "ditentukan oleh model."
            )

        st.subheader("3.2 Probabilitas Setiap Kelas")

        probability_chart = px.bar(
            probability_table,
            x="Jenis Kacang",
            y="Probabilitas (%)",
            text_auto=".2f",
            title="Probabilitas Prediksi Setiap Kelas"
        )

        probability_chart.update_layout(
            xaxis_title="Jenis Kacang",
            yaxis_title="Probabilitas (%)"
        )

        st.plotly_chart(
            probability_chart,
            use_container_width=True
        )

        st.dataframe(
            probability_table,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Probabilitas merupakan skor keluaran model, "
            "bukan jaminan bahwa prediksi selalu benar."
        )

        with st.expander(
            "Lihat nilai 16 fitur yang digunakan"
        ):

            st.dataframe(
                input_data,
                hide_index=True,
                use_container_width=True
            )

        st.download_button(
            "⬇️ Download Hasil Prediksi",
            probability_table.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "hasil_prediksi_adaboost.csv",
            "text/csv"
        )

        st.subheader("Kesimpulan Prediksi")

        st.write(
            f"Berdasarkan 16 karakteristik yang dimasukkan, "
            f"model AdaBoost memprediksi jenis kacang "
            f"**{prediction}**."
        )

    else:

        st.info(
            "Sesuaikan karakteristik kacang, kemudian tekan "
            "tombol **Prediksi Jenis Kacang** untuk melihat "
            "hasilnya."
        )


# ============================================================
# TAB 2: EVALUASI MODEL
# ============================================================

with tab_evaluation:

    st.header("Evaluasi Model AdaBoost")

    st.write(
        "Evaluasi dilakukan menggunakan data testing yang "
        "tidak digunakan dalam proses pelatihan model."
    )

    # --------------------------------------------------------
    # 6.1 MEMBACA METRIK EVALUASI
    # --------------------------------------------------------

    if not METRICS_PATH.exists():

        st.error(
            "File classification_test_metrics.csv tidak ditemukan."
        )
        st.stop()

    try:

        metrics_df = pd.read_csv(METRICS_PATH)

        if metrics_df.empty:
            raise ValueError(
                "Data evaluasi kosong."
            )

        required_metrics = [
            "n_estimators",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "correct_predictions",
            "incorrect_predictions",
            "total_testing_data"
        ]

        missing_metrics = [
            column for column in required_metrics
            if column not in metrics_df.columns
        ]

        if missing_metrics:
            raise ValueError(
                "Kolom metrik tidak ditemukan: "
                + ", ".join(missing_metrics)
            )

        metrics = metrics_df.iloc[0]

    except Exception as error:

        st.error(
            f"Data evaluasi gagal dibaca: {error}"
        )
        st.stop()

    # --------------------------------------------------------
    # 6.2 RINGKASAN HASIL PENGUJIAN
    # --------------------------------------------------------

    st.subheader("1. Ringkasan Hasil Pengujian")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1-Score",
        f"{metrics['f1_score'] * 100:.2f}%"
    )

    col5, col6, col7 = st.columns(3)

    col5.metric(
        "Estimator Terbaik",
        int(metrics["n_estimators"])
    )

    col6.metric(
        "Prediksi Benar",
        f"{int(metrics['correct_predictions']):,}"
    )

    col7.metric(
        "Prediksi Salah",
        f"{int(metrics['incorrect_predictions']):,}"
    )

    st.caption(
        f"Total data pengujian: "
        f"{int(metrics['total_testing_data']):,} data."
    )

    st.divider()

    # --------------------------------------------------------
    # 6.3 TABEL METRIK EVALUASI
    # --------------------------------------------------------

    st.subheader("2. Tabel Metrik Evaluasi")

    display_metrics = metrics_df.copy()

    for column in [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]:

        if column in display_metrics.columns:
            display_metrics[column] = (
                display_metrics[column] * 100
            ).round(2)

    st.dataframe(
        display_metrics,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Nilai Accuracy, Precision, Recall, dan F1-Score "
        "ditampilkan dalam persentase."
    )

    st.divider()

    # --------------------------------------------------------
    # 6.4 VISUALISASI EVALUASI
    # --------------------------------------------------------

    st.subheader("3. Visualisasi Evaluasi Model")

    visualization_list = [
        (
            "confusion_matrix.png",
            "3.1 Confusion Matrix",
            "Menampilkan jumlah prediksi benar dan kesalahan "
            "klasifikasi pada setiap kelas."
        ),
        (
            "classification_report.png",
            "3.2 Classification Report",
            "Menampilkan precision, recall, dan F1-score "
            "untuk setiap kelas kacang."
        ),
        (
            "metrics_comparison.png",
            "3.3 Perbandingan Metrik Model",
            "Membandingkan hasil evaluasi estimator "
            "50, 100, dan 150."
        ),
        (
            "feature_importance.png",
            "3.4 Feature Importance",
            "Menunjukkan fitur yang memberikan kontribusi "
            "relatif terbesar dalam model AdaBoost."
        ),
        (
            "prediction_distribution.png",
            "3.5 Distribusi Prediksi",
            "Membandingkan distribusi kelas aktual "
            "dengan hasil prediksi model."
        )
    ]

    missing_images = []

    for filename, heading, description in visualization_list:

        image_path = ASSETS_DIR / filename

        st.markdown(f"**{heading}**")
        st.caption(description)

        if image_path.exists():

            st.image(
                str(image_path),
                use_container_width=True
            )

        else:

            missing_images.append(filename)

            st.warning(
                f"Visualisasi tidak ditemukan: {filename}"
            )

        st.divider()

    if missing_images:

        st.warning(
            "Beberapa visualisasi belum tersedia: "
            + ", ".join(missing_images)
        )

    # --------------------------------------------------------
    # 6.5 KESIMPULAN EVALUASI
    # --------------------------------------------------------

    st.subheader("4. Kesimpulan Evaluasi")

    accuracy_percent = (
        metrics["accuracy"] * 100
    )

    st.write(
        f"Model AdaBoost menggunakan "
        f"{int(metrics['n_estimators'])} estimator dan "
        f"memperoleh accuracy sebesar "
        f"{accuracy_percent:.2f}% pada "
        f"{int(metrics['total_testing_data']):,} "
        f"data pengujian. Sebanyak "
        f"{int(metrics['correct_predictions']):,} data "
        f"berhasil diklasifikasikan dengan benar, sedangkan "
        f"{int(metrics['incorrect_predictions']):,} data "
        f"mengalami kesalahan klasifikasi."
    )

    st.info(
        "Hasil evaluasi menunjukkan kemampuan model dalam "
        "mengklasifikasikan tujuh jenis kacang Dry Bean. "
        "Confusion matrix dapat digunakan untuk "
        "mengidentifikasi kelas yang masih sering mengalami "
        "kesalahan prediksi."
    )


# ============================================================
# 7. FOOTER
# ============================================================

st.divider()

st.caption(
    "UAS Machine Learning B7 | "
    "AdaBoost Classification | Dry Bean"
)
