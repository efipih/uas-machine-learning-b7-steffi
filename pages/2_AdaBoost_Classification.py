from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AdaBoost Classification | B7", page_icon="🌱", layout="wide")
BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
DATA = BASE / "data" / "processed"
ASSETS = BASE / "assets" / "classification"

# Contoh yang sebelumnya berhasil diprediksi sesuai kelas.
EXAMPLES = {
"BARBUNYA":[49166,856.332,293.7755666002112,214.16888258605397,1.3717005152799027,0.6844901513655532,50168,250.20011082421408,0.7759785353535353,0.9800271089140488,0.8425397396198888,0.851670932745413,0.005975177289187878,0.001939178820273841,0.7253433776834418,0.9949538849232422],
"BOMBAY":[117034,1265.926,425.92378748920083,351.21510887864844,1.2127148767861398,0.5657218525827331,118019,386.0211352743979,0.7463189108184803,0.9916538862386565,0.9177095970112145,0.9063150418293681,0.003639316672840378,0.0015146642024813153,0.8214069550461693,0.9961324342800933],
"CALI":[55972,897.386,342.4919163011904,208.79557617072572,1.6403217088332622,0.7926811004750944,56563,266.95648296663734,0.8008814102564102,0.9895514735781341,0.8734179432992722,0.7794533834540885,0.006118986570092017,0.001393220477400953,0.6075475769780264,0.9965734796661042],
"DERMASON":[20420,524.932,183.6011650038393,141.88621547951902,1.294002834477897,0.6346547081339138,20684,161.24376423134018,0.7901865180713568,0.9872365113130922,0.9312354606841701,0.878228437319384,0.00899124216473258,0.0032993579871328487,0.7712851881164475,0.9980452196135011],
"HOROZ":[33006,710.496,283.0203846998961,149.62371856555887,1.8915475929432164,0.84882891532034,33354,204.99888881047326,0.6354762317333795,0.9895664687893506,0.8216360477301875,0.7243255252721325,0.008574816236438711,0.0014559274841805731,0.5246474665607507,0.9923956525167446],
"SEKER":[30140,620.134,201.84788216673786,190.27927878664835,1.0607980199097815,0.333679657773177,30417,195.89650297623436,0.7730980351921203,0.9908932504849262,0.9848770693509095,0.970515523241471,0.006697010025439212,0.0036649719644516834,0.9419003808526663,0.9991660589607774],
"SIRA":[39345,834.349,271.2153929157197,186.43185445162962,1.454769592425459,0.7262846439726615,40593,223.82048585329488,0.7084593777009507,0.9692557830167763,0.7102380153975838,0.8252499367646408,0.0068932619879456015,0.0019721799823744475,0.6810374581300437,0.9907525853903143]
}

DESCRIPTIONS = {
"Area":"Luas kacang", "Perimeter":"Keliling kacang",
"MajorAxisLength":"Panjang sumbu utama", "MinorAxisLength":"Panjang sumbu kecil",
"AspectRation":"Rasio bentuk", "Eccentricity":"Tingkat kelonjongan",
"ConvexArea":"Luas convex hull", "EquivDiameter":"Diameter ekuivalen",
"Extent":"Rasio luas", "Solidity":"Kepadatan bentuk",
"roundness":"Tingkat kebulatan", "Compactness":"Kekompakan bentuk",
"ShapeFactor1":"Faktor bentuk pertama", "ShapeFactor2":"Faktor bentuk kedua",
"ShapeFactor3":"Faktor bentuk ketiga", "ShapeFactor4":"Faktor bentuk keempat"}

@st.cache_resource
def load_model():
    return (joblib.load(MODELS / "adaboost_model.pkl"),
            joblib.load(MODELS / "adaboost_scaler.pkl"),
            list(joblib.load(MODELS / "adaboost_feature_names.pkl")))

@st.cache_data
def load_data():
    return pd.read_csv(DATA / "dry_bean_clean.csv")

st.title("🌱 AdaBoost Classification")
st.subheader("Dry Bean Dataset")
st.info("Pilih contoh jenis kacang atau masukkan 16 karakteristik secara manual.")

try:
    model, scaler, features = load_model()
    df = load_data()
    if len(features) != 16 or not set(features).issubset(df.columns):
        raise ValueError("Fitur model tidak cocok dengan dataset.")
    if set(features) != set(DESCRIPTIONS):
        raise ValueError("Nama fitur model tidak cocok dengan contoh.")
except Exception as e:
    st.error(f"Model atau dataset gagal dimuat: {e}")
    st.stop()

interactive, history = st.tabs(["🚀 Analisis Interaktif", "📊 Evaluasi dan Visualisasi Sebelumnya"])

with interactive:
    st.header("📚 Dataset Dry Bean")
    a,b,c = st.columns(3)
    a.metric("Jumlah data", f"{len(df):,}")
    b.metric("Jumlah fitur", len(features))
    c.metric("Jumlah kelas", len(model.classes_))
    with st.expander("Preview dataset"):
        st.dataframe(df[features + (["Class"] if "Class" in df.columns else [])].head(10), hide_index=True, use_container_width=True)

    st.header("⚙️ Input Karakteristik Kacang")
    options = ["Input manual"] + list(EXAMPLES)
    if "ada_example_choice" not in st.session_state:
        st.session_state.ada_example_choice = "Input manual"
    if "ada_values" not in st.session_state:
        st.session_state.ada_values = {f:float(df[f].iloc[0]) for f in features}

    def change_example():
        choice = st.session_state.ada_example_choice
        values = (dict(zip(DESCRIPTIONS, EXAMPLES[choice])) if choice != "Input manual"
                  else {f:float(df[f].iloc[0]) for f in features})
        st.session_state.ada_values = values
        for f in features:
            st.session_state["bean_" + f] = values[f]
        st.session_state.pop("ada_manual_final", None)

    choice = st.selectbox("Pilih contoh jenis kacang", options, key="ada_example_choice", on_change=change_example)
    if choice == "Input manual":
        st.caption("Nilai awal berasal dari satu baris dataset. Ubah sesuai kebutuhan.")
    else:
        st.info(f"Contoh {choice} telah mengisi 16 fitur otomatis. Kamu tetap bisa mengubah nilainya.")
    st.caption("Nama contoh hanya sebagai acuan, bukan hasil prediksi.")

    with st.form("bean_form"):
        values = {}
        for i in range(0, len(features), 2):
            cols = st.columns(2)
            for col, feature in zip(cols, features[i:i+2]):
                with col:
                    key = "bean_" + feature
                    if key not in st.session_state:
                        st.session_state[key] = st.session_state.ada_values[feature]
                    values[feature] = st.number_input(feature, key=key, format="%.8f", help=DESCRIPTIONS.get(feature, feature))
        run = st.form_submit_button("🌱 Jalankan Algoritma dan Prediksi", type="primary", use_container_width=True)

    if run:
        st.session_state.pop("ada_manual_final", None)
        try:
            X = pd.DataFrame([values], columns=features)
            if not np.isfinite(X.to_numpy()).all() or (X < 0).any().any():
                raise ValueError("Masukkan nilai numerik berhingga dan tidak negatif.")
            scaled = scaler.transform(X)
            prediction = model.predict(scaled)[0]
            probs = model.predict_proba(scaled)[0]
            prob_df = pd.DataFrame({"Jenis Kacang":model.classes_, "Probabilitas (%)":probs*100}).sort_values("Probabilitas (%)", ascending=False)
            st.session_state["ada_manual_final"] = (X, prediction, prob_df, choice)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

    saved = st.session_state.get("ada_manual_final")
    if saved:
        X, prediction, prob_df, used = saved
        st.success("Prediksi selesai!")
        st.header("📊 Hasil Klasifikasi")
        a,b = st.columns(2)
        a.metric("Prediksi jenis kacang", str(prediction))
        b.metric("Probabilitas tertinggi", f"{prob_df['Probabilitas (%)'].max():.2f}%")
        if used != "Input manual":
            st.write(f"Contoh yang dipilih: **{used}**")
            if str(prediction) == used:
                st.success("Prediksi sesuai dengan label contoh.")
            else:
                st.warning("Prediksi berbeda dari label contoh.")
        st.subheader("Probabilitas setiap kelas")
        st.plotly_chart(px.bar(prob_df, x="Jenis Kacang", y="Probabilitas (%)", text_auto=".2f"), use_container_width=True)
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
        st.caption("Probabilitas merupakan skor keluaran model, bukan jaminan kebenaran.")
        with st.expander("Lihat 16 fitur yang diproses"):
            st.dataframe(X, hide_index=True, use_container_width=True)
        st.download_button("Download hasil prediksi", prob_df.to_csv(index=False).encode("utf-8-sig"), "probabilitas_adaboost.csv", "text/csv")
        st.subheader("Kesimpulan")
        st.write(f"Model memprediksi jenis kacang **{prediction}** berdasarkan 16 karakteristik yang dimasukkan.")

with history:
    st.header("Evaluasi dan Visualisasi Sebelumnya")
    st.caption("Hasil pengujian model sebelumnya, bukan hasil input manual.")
    metrics = DATA / "classification_test_metrics.csv"
    if metrics.exists():
        st.subheader("Metrik data uji")
        st.dataframe(pd.read_csv(metrics), hide_index=True, use_container_width=True)
    else:
        st.warning("File metrik data uji tidak ditemukan.")
    if ASSETS.exists():
        images = sorted(ASSETS.glob("*.png"))
        if images:
            for p in images:
                st.subheader(p.stem.replace("_", " ").title())
                st.image(str(p), use_container_width=True)
        else:
            st.warning("Belum ditemukan visualisasi PNG.")
    else:
        st.warning("Folder visualisasi tidak ditemukan.")

st.divider()
st.caption("UAS Machine Learning B7 | AdaBoost Classification | Dry Bean")
