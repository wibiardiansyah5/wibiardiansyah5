
import streamlit as st
import pandas as pd
import joblib
import re
import matplotlib.pyplot as plt

# ==========================================
# SESSION STATE UNTUK DATA UPLOAD BARU
# ==========================================

if "riwayat_upload" not in st.session_state:
    st.session_state.riwayat_upload = []

# =====================================
# DESAIN APLIKASI - SOFT BLUE THEME
# =====================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #F1F5F9;
    color: #26364A;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E2EAF4;
    border-right: 1px solid #D5DFEA;
}

/* Judul */
h1, h2, h3 {
    color: #203B5B !important;
    font-weight: 700 !important;
}

/* Paragraf */
p, label, span {
    color: #475569;
}

/* Kartu metric */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(30, 58, 95, 0.05);
}

/* Tombol */
.stButton > button {
    background-color: #3B82F6;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 9px 18px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #2563EB;
    color: white;
    border: none;
}

/* Area input */
.stTextArea textarea,
.stTextInput input {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 9px;
}

/* Container dan tabel */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 12px;
}

/* Garis pemisah */
hr {
    border-color: #D8E1EC;
}

/* Info box */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Navigasi sidebar */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #334155;
    font-weight: 500;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Analisis Sentimen KDMP",
    page_icon="📊",
    layout="wide"
)

# =====================================
# PREPROCESSING
# Harus sama dengan Google Colab
# =====================================

def preprocessing_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =====================================
# MEMUAT MODEL
# =====================================

@st.cache_resource
def load_model():
    bundle = joblib.load("model_logreg_kdmp.joblib")
    return bundle["model"], bundle["tfidf"]


@st.cache_data
def load_dataset():
    return pd.read_csv("hasil_label_sentimen_kdmp.csv")


try:
    model, tfidf = load_model()
    df = load_dataset()
except Exception as e:
    st.error(f"Gagal memuat file: {e}")
    st.stop()


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("📊 SENTIMEN KDMP")
st.sidebar.caption("Analisis Komentar TikTok")


menu = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Prediksi Sentimen",
        "Analisis Banyak Komentar",
        "Data Hasil Analisis",
        "Data Upload Baru",
        "Evaluasi Model",
        "Tentang Penelitian"
    ]
)




# =====================================
# DASHBOARD 
# =====================================

if menu == "Dashboard":

    st.title("Dashboard Analisis Sentimen")
    st.write(
        "Analisis opini masyarakat terhadap Program "
        "Koperasi Desa Merah Putih melalui komentar TikTok."
    )

    st.markdown("---")

    # Menghitung jumlah sentimen
    counts = df["sentiment"].value_counts()

    positif = counts.get("Positif", 0)
    negatif = counts.get("Negatif", 0)
    netral = counts.get("Netral", 0)
    total = len(df)

    # Menghitung persentase
    def persen(nilai):
        return nilai / total * 100 if total > 0 else 0

    # Kartu statistik
    st.subheader("Ringkasan Data")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div style="background:#DBEAFE;padding:20px;
            border-radius:14px;border:1px solid #BFDBFE;">
                <p style="color:#1E40AF;font-size:14px;">
                Total Komentar</p>
                <h2 style="color:#1E3A8A;margin:0;">
                {total:,}</h2>
                <p style="color:#475569;font-size:12px;">
                Data dianalisis</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="background:#D1FAE5;padding:20px;
            border-radius:14px;border:1px solid #A7F3D0;">
                <p style="color:#047857;font-size:14px;">
                Sentimen Positif</p>
                <h2 style="color:#065F46;margin:0;">
                {positif:,}</h2>
                <p style="color:#475569;font-size:12px;">
                {persen(positif):.2f}% dari data</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div style="background:#FEE2E2;padding:20px;
            border-radius:14px;border:1px solid #FECACA;">
                <p style="color:#B91C1C;font-size:14px;">
                Sentimen Negatif</p>
                <h2 style="color:#991B1B;margin:0;">
                {negatif:,}</h2>
                <p style="color:#475569;font-size:12px;">
                {persen(negatif):.2f}% dari data</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            f"""
            <div style="background:#FEF3C7;padding:20px;
            border-radius:14px;border:1px solid #FDE68A;">
                <p style="color:#92400E;font-size:14px;">
                Sentimen Netral</p>
                <h2 style="color:#78350F;margin:0;">
                {netral:,}</h2>
                <p style="color:#475569;font-size:12px;">
                {persen(netral):.2f}% dari data</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Grafik distribusi
    st.subheader("Distribusi Sentimen")
    st.write(
        "Grafik berikut menunjukkan jumlah komentar "
        "berdasarkan kategori sentimennya."
    )

    labels = ["Positif", "Negatif", "Netral"]
    values = [positif, negatif, netral]
    colors = ["#22A06B", "#E46B6B", "#E6A23C"]

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#F1F5F9")
    ax.set_facecolor("#FFFFFF")

    bars = ax.bar(
        labels,
        values,
        color=colors,
        width=0.55,
        edgecolor="none"
    )

    ax.set_ylabel("Jumlah Komentar")
    ax.set_xlabel("Kategori Sentimen")
    ax.set_title(
        "Jumlah Komentar Berdasarkan Sentimen",
        fontsize=14,
        fontweight="bold",
        color="#203B5B",
        pad=18
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    ax.bar_label(
        bars,
        labels=[f"{v:,}" for v in values],
        padding=4,
        fontsize=10,
        color="#334155"
    )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # Ringkasan interpretasi
    st.subheader("Ringkasan Hasil Analisis")

    if total > 0:
        kategori_terbanyak = max(
            [
                ("Positif", positif),
                ("Negatif", negatif),
                ("Netral", netral)
            ],
            key=lambda x: x[1]
        )

        st.markdown(
            f"""
            <div style="background:#FFFBEB;padding:22px;
            border-radius:14px;border:1px solid #FDE68A;">
                <h4 style="color:#92400E;margin-top:0;">
                Temuan Utama</h4>
                <p style="color:#475569;">
                Berdasarkan {total:,} komentar yang dianalisis,
                kategori sentimen terbanyak adalah
                <b>{kategori_terbanyak[0]}</b>, yaitu sebanyak
                <b>{kategori_terbanyak[1]:,} komentar</b>
                atau <b>{persen(kategori_terbanyak[1]):.2f}%</b>
                dari keseluruhan data.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        "Sumber: Dataset komentar TikTok Koperasi Desa Merah Putih "
        "yang telah melalui proses preprocessing dan pelabelan otomatis."
    )


# =====================================
# PREDIKSI SATU KOMENTAR
# =====================================

elif menu == "Prediksi Sentimen":

    st.title("Prediksi Sentimen Komentar")

    komentar = st.text_area(
        "Masukkan komentar TikTok",
        placeholder="Contoh: Semoga koperasi ini membantu masyarakat desa."
    )

    if st.button("Analisis Sentimen", type="primary"):

        if not komentar.strip():
            st.warning("Masukkan komentar terlebih dahulu.")

        else:
            teks = preprocessing_text(komentar)
            teks_tfidf = tfidf.transform([teks])

            prediksi = model.predict(teks_tfidf)[0]
            probabilitas = model.predict_proba(teks_tfidf)[0]

            st.subheader("Hasil Prediksi")

            if prediksi == "Positif":
                st.success("Sentimen Positif 😊")
            elif prediksi == "Negatif":
                st.error("Sentimen Negatif 😠")
            else:
                st.info("Sentimen Netral 😐")

            st.write("Komentar:", komentar)

            st.subheader("Probabilitas Sentimen")

            hasil = pd.DataFrame({
                "Sentimen": model.classes_,
                "Persentase": probabilitas * 100
            })

            st.dataframe(hasil, use_container_width=True)



# =====================================
# ANALISIS BANYAK KOMENTAR
# =====================================

elif menu == "Analisis Banyak Komentar":

    st.title("Analisis Banyak Komentar")

    st.write(
        "Unggah file CSV atau Excel untuk melakukan "
        "prediksi sentimen terhadap banyak komentar."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV atau Excel",
        type=["csv", "xlsx"],
        key="upload_komentar"
    )

    if uploaded_file:

        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)

        if "comment" not in data.columns:
            st.error("File harus memiliki kolom comment.")

        else:

            if st.button("Mulai Analisis", type="primary"):

                data = data.dropna(subset=["comment"]).copy()

                data["clean_text"] = data["comment"].apply(
                    preprocessing_text
                )

                fitur = tfidf.transform(data["clean_text"])

                data["sentiment"] = model.predict(fitur)

                st.success("Analisis selesai!")

                st.subheader("Hasil Prediksi Sentimen")

                st.dataframe(
                    data,
                    use_container_width=True
                )

                # Simpan hasil analisis ke riwayat upload
                st.session_state.riwayat_upload.append({
                    "nama_file": uploaded_file.name,
                    "waktu_upload": pd.Timestamp.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),
                    "data": data.copy()
                })

                st.success(
                    "Hasil analisis berhasil disimpan "
                    "ke menu Data Upload Baru!"
                )

                # Download hasil analisis
                hasil_csv = data.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    "Download Hasil Analisis",
                    hasil_csv,
                    "hasil_analisis_kdmp.csv",
                    "text/csv"
                )


# =====================================
# DATA HASIL ANALISIS
# =====================================

elif menu == "Data Hasil Analisis":

    st.title("Data Hasil Analisis")

    st.write("Data komentar yang sudah diberi label sentimen.")

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "Download Data Hasil Label",
        csv,
        "hasil_label_kdmp.csv",
        "text/csv"
    )


# =====================================
# DATA UPLOAD BARU
# =====================================

elif menu == "Data Upload Baru":

    st.title("Data Upload Baru")

    st.write(
        "Halaman ini menampilkan hasil analisis "
        "sentimen dari file yang diunggah pengguna."
    )

    st.divider()

    riwayat = st.session_state.riwayat_upload

    if len(riwayat) == 0:

        st.info(
            "Belum ada data upload baru. "
            "Silakan unggah file melalui menu "
            "Analisis Banyak Komentar."
        )

    else:

        # Pilihan sumber data
        daftar_file = [
            f"{i + 1}. {item['nama_file']} "
            f"({item['waktu_upload']})"
            for i, item in enumerate(riwayat)
        ]

        pilihan_file = st.selectbox(
            "Pilih sumber data:",
            daftar_file
        )

        indeks = daftar_file.index(pilihan_file)

        data_upload = riwayat[indeks]["data"].copy()

        st.subheader("Informasi File")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Jumlah Komentar",
                f"{len(data_upload):,}"
            )

        with col2:
            st.metric(
                "Jumlah Sumber Data",
                len(riwayat)
            )

        st.caption(
            f"Nama file: {riwayat[indeks]['nama_file']}"
        )

        st.caption(
            f"Waktu upload: {riwayat[indeks]['waktu_upload']}"
        )

        st.divider()

        # Ringkasan sentimen
        st.subheader("Ringkasan Sentimen")

        jumlah_sentimen = data_upload["sentiment"].value_counts()

        positif = jumlah_sentimen.get("Positif", 0)
        negatif = jumlah_sentimen.get("Negatif", 0)
        netral = jumlah_sentimen.get("Netral", 0)

        col1, col2, col3 = st.columns(3)

        col1.metric("Positif", f"{positif:,}")
        col2.metric("Negatif", f"{negatif:,}")
        col3.metric("Netral", f"{netral:,}")

        # Grafik distribusi sentimen
        st.subheader("Distribusi Sentimen")

        grafik = pd.Series({
            "Positif": positif,
            "Negatif": negatif,
            "Netral": netral
        })

        st.bar_chart(grafik)

        st.divider()

        # Tabel data
        st.subheader("Tabel Hasil Analisis")

        st.dataframe(
            data_upload,
            use_container_width=True,
            height=400
        )

        # Download data
        csv = data_upload.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Data CSV",
            csv,
            f"hasil_analisis_{indeks + 1}.csv",
            "text/csv"
        )

        st.divider()

        # Hapus sumber data
        if st.button("Hapus Data Upload Ini"):

            st.session_state.riwayat_upload.pop(indeks)

            st.success("Data upload berhasil dihapus.")

            st.rerun()


# =====================================
# EVALUASI MODEL
# =====================================

elif menu == "Evaluasi Model":

    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix
    )

    import seaborn as sns

    st.title("Evaluasi Model Logistic Regression")

    st.write(
        "Halaman ini menampilkan hasil evaluasi "
        "klasifikasi sentimen menggunakan Logistic Regression "
        "berdasarkan 2.000 data pengujian."
    )

    # Membaca data hasil prediksi
    hasil = pd.read_csv("hasil_prediksi_kdmp.csv")

    y_true = hasil["Sentimen Aktual"]
    y_pred = hasil["Hasil Prediksi"]

    labels = ["Negatif", "Netral", "Positif"]

    # Menghitung metrik
    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    # Menampilkan metrik utama
    st.subheader("Metrik Evaluasi")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{report['macro avg']['precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{report['macro avg']['recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1-Score",
        f"{report['macro avg']['f1-score'] * 100:.2f}%"
    )

    st.divider()

    # Classification report
    st.subheader("Classification Report")

    laporan = pd.DataFrame(
        report
    ).transpose()

    laporan = laporan.loc[
        ["Negatif", "Netral", "Positif"]
    ]

    laporan = laporan[
        ["precision", "recall", "f1-score", "support"]
    ]

    st.dataframe(
        laporan.style.format({
            "precision": "{:.2f}",
            "recall": "{:.2f}",
            "f1-score": "{:.2f}",
            "support": "{:.0f}"
        }),
        use_container_width=True
    )

    st.divider()

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax
    )

    ax.set_xlabel("Hasil Prediksi")
    ax.set_ylabel("Sentimen Aktual")
    ax.set_title("Confusion Matrix Logistic Regression")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Interpretasi
    st.subheader("Interpretasi Hasil")

    st.write(
        f"""
        Model Logistic Regression memperoleh accuracy sebesar
        {accuracy * 100:.2f}% dari total {len(hasil):,} data pengujian.

        Nilai precision, recall, dan F1-score ditampilkan
        berdasarkan masing-masing kategori sentimen.

        Sentimen negatif memiliki F1-score sebesar
        {report['Negatif']['f1-score'] * 100:.2f}%,
        sentimen netral sebesar
        {report['Netral']['f1-score'] * 100:.2f}%,
        dan sentimen positif sebesar
        {report['Positif']['f1-score'] * 100:.2f}%.
        """
    )

    st.info(
        "Catatan: Sentimen aktual pada data pengujian "
        "merupakan label otomatis dari IndoBERT. "
        "Evaluasi ini mengukur kesesuaian Logistic Regression "
        "terhadap label tersebut, bukan akurasi terhadap "
        "label manusia yang telah divalidasi."
    )


# =====================================
# TENTANG PENELITIAN
# =====================================

elif menu == "Tentang Penelitian":

    st.title("Tentang Penelitian")

    st.subheader(
        "Analisis Sentimen Masyarakat terhadap Program "
        "Koperasi Desa Merah Putih pada Media Sosial TikTok "
        "Menggunakan Metode Logistic Regression"
    )

    st.write("""
    ### Dataset
    Komentar TikTok mengenai program Koperasi Desa Merah Putih
    yang diperoleh dari Kaggle.

    ### Metode
    Logistic Regression.

    ### Ekstraksi Fitur
    Term Frequency-Inverse Document Frequency (TF-IDF).

    ### Kategori Sentimen
    - Positif
    - Negatif
    - Netral

    ### Tujuan
    Mengetahui kecenderungan opini masyarakat terhadap
    program Koperasi Desa Merah Putih berdasarkan komentar TikTok.
    """)
