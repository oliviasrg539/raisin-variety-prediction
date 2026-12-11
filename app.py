import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve,
    classification_report
)

st.set_page_config(
    page_title="Raisin Variety Prediction",
    page_icon="🍇",
    layout="wide"
)

FEATURES = [
    "Area", "MajorAxisLength", "MinorAxisLength",
    "Eccentricity", "ConvexArea", "Extent", "Perimeter"
]

TARGET = "Class"
MAPPING = {"Kecimen": 0, "Besni": 1}
RANDOM_STATE = 3009


# ==================================================
# FUNGSI PEMBACAAN DATASET
# ==================================================

def read_dataset(uploaded):
    uploaded.seek(0)

    if uploaded.name.lower().endswith(".xlsx"):
        return pd.read_excel(uploaded)

    return pd.read_csv(uploaded)


# ==================================================
# VALIDASI DATASET
# ==================================================

def validate_training_data(raw_data):

    required = FEATURES + [TARGET]

    missing_cols = [
        col for col in required
        if col not in raw_data.columns
    ]

    if missing_cols:
        raise ValueError(
            "Kolom tidak ditemukan: "
            + ", ".join(missing_cols)
        )

    data = raw_data[required].copy()

    for col in FEATURES:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data[TARGET] = (
        data[TARGET].astype("string").str.strip()
    )

    if data[FEATURES].isna().any().any():
        raise ValueError(
            "Terdapat missing values atau nilai nonnumerik "
            "pada variabel prediktor."
        )

    if data[TARGET].isna().any():
        raise ValueError(
            "Kolom Class memiliki nilai kosong."
        )

    unknown = set(data[TARGET].dropna()) - set(MAPPING)

    if unknown:
        raise ValueError(
            f"Kategori target tidak dikenal: {unknown}"
        )

    if not np.isfinite(
        data[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Dataset mengandung nilai tak hingga."
        )

    if len(data) < 500:
        raise ValueError(
            "Dataset harus memiliki minimal 500 pengamatan."
        )

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "Target harus memiliki dua kategori."
        )

    if data[TARGET].value_counts().min() < 2:
        raise ValueError(
            "Setiap kelas harus memiliki minimal dua pengamatan."
        )

    return data


# ==================================================
# PREPROCESSING DAN PEMBENTUKAN MODEL
# ==================================================

@st.cache_resource
def train_model(data):

    X = data[FEATURES].copy()
    y = data[TARGET].map(MAPPING)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    # Fit preprocessing dan model hanya pada data training
    pipeline.fit(X_train, y_train)

    return (
        pipeline,
        X_train,
        X_test,
        y_train,
        y_test
    )


# ==================================================
# VALIDASI DATA PREDIKSI
# ==================================================

def validate_features(data):

    missing = [
        col for col in FEATURES
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            "Kolom tidak ditemukan: "
            + ", ".join(missing)
        )

    clean = data[FEATURES].copy()

    for col in FEATURES:
        clean[col] = pd.to_numeric(
            clean[col], errors="coerce"
        )

    if clean.isna().any().any():
        raise ValueError(
            "Input memiliki nilai kosong atau nonnumerik."
        )

    if not np.isfinite(
        clean.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Input mengandung nilai tak hingga."
        )

    return clean


# ==================================================
# FUNGSI EKSPOR EXCEL
# ==================================================

def make_excel_bytes(sheets):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        for sheet_name, dataframe in sheets.items():

            dataframe.to_excel(
                writer,
                index=False,
                sheet_name=sheet_name[:31]
            )

    return output.getvalue()


# ==================================================
# HEADER APLIKASI
# ==================================================

st.title("🍇 Raisin Variety Prediction")

st.caption(
    "Aplikasi klasifikasi varietas kismis "
    "menggunakan Binary Logistic Regression"
)

st.markdown(
    "**Nama:** Nur Olivia Siregar | "
    "**NIM:** 230803009"
)

st.write(
    "Tujuan aplikasi adalah memprediksi varietas "
    "kismis Kecimen atau Besni berdasarkan tujuh "
    "karakteristik fisik."
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Navigasi")

    page = st.radio(
        "Pilih fitur",
        [
            "Dashboard & Dataset",
            "Model & Evaluasi",
            "Prediksi Individual",
            "Prediksi Batch",
            "Unduh Model"
        ]
    )

    st.divider()

    threshold = st.slider(
        "Classification Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )


# ==================================================
# UPLOAD DATASET
# ==================================================

st.subheader("1. Unggah Dataset Pelatihan")

uploaded_train = st.file_uploader(
    "Unggah Raisin Dataset (.xlsx atau .csv)",
    type=["xlsx", "csv"],
    key="training_data"
)

if uploaded_train is None:

    st.info(
        "Unggah dataset Raisin yang memiliki tujuh "
        "kolom prediktor dan satu kolom Class."
    )

    st.stop()


try:
    raw = read_dataset(uploaded_train)

except Exception as exc:

    st.error(f"File tidak dapat dibaca: {exc}")
    st.stop()


# ==================================================
# PEMERIKSAAN DATA UNTUK EDA
# ==================================================

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in raw.columns
]

if missing_columns:

    st.error(
        "Kolom wajib tidak ditemukan: "
        + ", ".join(missing_columns)
    )

    st.stop()


eda_data = raw[required_columns].copy()

for col in FEATURES:

    eda_data[col] = pd.to_numeric(
        eda_data[col], errors="coerce"
    )

eda_data[TARGET] = (
    eda_data[TARGET].astype("string").str.strip()
)

eda_data[TARGET] = eda_data[TARGET].replace(
    "", pd.NA
)


# ==================================================
# MISSING VALUES DAN DUPLIKASI
# ==================================================

missing_count = eda_data.isna().sum()

missing_percent = (
    missing_count / max(len(eda_data), 1)
) * 100

missing_summary = pd.DataFrame({
    "Jumlah Missing Values": missing_count,
    "Persentase Missing Values (%)": missing_percent
})

duplicate_count = int(
    eda_data.duplicated().sum()
)

duplicate_percent = (
    duplicate_count / max(len(eda_data), 1)
) * 100


# ==================================================
# VALIDASI SEBELUM PEMODELAN
# ==================================================

try:

    train_data = validate_training_data(raw)

except Exception as exc:

    st.error(
        f"Dataset belum dapat digunakan untuk pemodelan: {exc}"
    )

    st.subheader("Pemeriksaan Missing Values")

    st.dataframe(
        missing_summary,
        use_container_width=True
    )

    st.metric(
        "Jumlah Data Duplikat",
        duplicate_count
    )

    st.metric(
        "Persentase Data Duplikat",
        f"{duplicate_percent:.2f}%"
    )

    st.stop()


# ==================================================
# TRAINING MODEL
# ==================================================

try:

    (
        pipeline,
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_model(train_data)

except Exception as exc:

    st.error(f"Model gagal dilatih: {exc}")
    st.stop()


# ==================================================
# HASIL PREDIKSI DAN EVALUASI
# ==================================================

y_prob = pipeline.predict_proba(X_test)[:, 1]

y_pred = (
    y_prob >= threshold
).astype(int)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0 else 0
)

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "Specificity": specificity,
    "F1-score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, y_prob)
}

evaluation = pd.DataFrame({
    "Metrik": list(metrics.keys()),
    "Nilai": list(metrics.values())
})


# ==================================================
# C. EXPLORATORY DATA ANALYSIS
# ==================================================

if page == "Dashboard & Dataset":

    st.header("Dashboard Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Pengamatan",
        f"{len(train_data):,}"
    )

    col2.metric(
        "Jumlah Variabel",
        len(train_data.columns)
    )

    col3.metric(
        "Prediktor Numerik",
        len(FEATURES)
    )

    # TABEL DATASET

    st.subheader("Pratinjau Dataset")

    st.dataframe(
        train_data,
        use_container_width=True,
        height=420
    )

    # TIPE DATA

    st.subheader("Informasi Tipe Data")

    dtype_table = (
        train_data.dtypes.astype(str)
        .rename("Tipe Data")
        .reset_index()
        .rename(columns={"index": "Variabel"})
    )

    st.dataframe(
        dtype_table,
        use_container_width=True
    )

    # MISSING VALUES

    st.subheader("Pemeriksaan Missing Values")

    st.dataframe(
        missing_summary.style.format({
            "Persentase Missing Values (%)": "{:.2f}%"
        }),
        use_container_width=True
    )

    st.caption(
        "Nilai nonnumerik pada prediktor diperiksa "
        "sebagai missing values."
    )

    # DUPLIKASI

    st.subheader("Pemeriksaan Data Duplikat")

    col1, col2 = st.columns(2)

    col1.metric(
        "Jumlah Data Duplikat",
        duplicate_count
    )

    col2.metric(
        "Persentase Data Duplikat",
        f"{duplicate_percent:.2f}%"
    )

    # STATISTIKA DESKRIPTIF

    st.subheader("Statistika Deskriptif")

    st.dataframe(
        train_data[FEATURES].describe().T,
        use_container_width=True
    )

    # DISTRIBUSI TARGET

    st.subheader("Distribusi Kelas Target")

    target_counts = (
        train_data[TARGET]
        .value_counts()
        .reindex(
            ["Kecimen", "Besni"],
            fill_value=0
        )
    )

    target_table = pd.DataFrame({
        "Jumlah": target_counts,
        "Persentase (%)":
            target_counts / len(train_data) * 100
    })

    col1, col2 = st.columns(2)

    with col1:

        st.dataframe(
            target_table.style.format({
                "Persentase (%)": "{:.2f}%"
            })
        )

    with col2:

        st.bar_chart(target_counts)

    # HISTOGRAM

    st.subheader("Distribusi Variabel Numerik")

    st.write(
        "Histogram berikut menunjukkan distribusi "
        "masing-masing variabel prediktor."
    )

    for start in range(0, len(FEATURES), 2):

        columns = st.columns(2)

        for offset, container in enumerate(columns):

            index = start + offset

            if index >= len(FEATURES):
                continue

            feature = FEATURES[index]

            with container:

                fig, ax = plt.subplots(
                    figsize=(6, 3.5)
                )

                ax.hist(
                    train_data[feature],
                    bins=25,
                    edgecolor="black",
                    alpha=0.8
                )

                ax.set_title(
                    f"Distribusi {feature}"
                )

                ax.set_xlabel(feature)
                ax.set_ylabel("Frekuensi")

                ax.grid(
                    axis="y",
                    alpha=0.25
                )

                st.pyplot(fig)
                plt.close(fig)

    # KORELASI

    st.subheader(
        "Korelasi Antarvariabel Numerik"
    )

    corr = train_data[FEATURES].corr()

    fig, ax = plt.subplots(figsize=(9, 6))

    image = ax.imshow(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(FEATURES)),
        FEATURES,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(FEATURES)),
        FEATURES
    )

    ax.set_title(
        "Matriks Korelasi Prediktor"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Koefisien Korelasi"
    )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # DOWNLOAD EDA

    st.download_button(
        "Unduh Ringkasan EDA Excel",
        make_excel_bytes({
            "Missing_Values": missing_summary,
            "Statistik_Deskriptif":
                train_data[FEATURES].describe().T,
            "Distribusi_Target": target_table,
            "Korelasi": corr
        }),
        "Hasil_EDA_Raisin.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# ==================================================
# D. PREPROCESSING DAN E. MODELING
# ==================================================

elif page == "Model & Evaluasi":

    st.header("Pembentukan Model dan Evaluasi")

    st.write(
        f"Data training: {len(X_train)} observasi"
    )

    st.write(
        f"Data testing: {len(X_test)} observasi"
    )

    st.write(
        f"Random State: {RANDOM_STATE}"
    )

    st.subheader("D. Data Preprocessing")

    st.write(
        "Tujuh prediktor numerik diproses menggunakan "
        "StandardScaler yang ditempatkan di dalam Pipeline."
    )

    st.write(
        "StandardScaler hanya dipelajari dari data training. "
        "Parameter yang diperoleh kemudian digunakan untuk "
        "mentransformasikan data testing tanpa melakukan "
        "fit ulang."
    )

    scaler = pipeline.named_steps["scaler"]

    preprocessing_table = pd.DataFrame({
        "Variabel": FEATURES,
        "Mean Training": scaler.mean_,
        "Scale Training": scaler.scale_
    })

    st.write(
        "Parameter standardisasi berdasarkan data training:"
    )

    st.dataframe(
        preprocessing_table,
        use_container_width=True
    )

    st.write("Urutan Pipeline:")

    st.code(
        "1. StandardScaler\n"
        "2. Logistic Regression\n"
        "Regularization: L2\n"
        "Solver: lbfgs\n"
        "Max iteration: 1000"
    )

    # EVALUASI

    st.subheader("Hasil Evaluasi Model")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    col2.metric(
        "F1-score",
        f"{metrics['F1-score']:.2%}"
    )

    col3.metric(
        "ROC-AUC",
        f"{metrics['ROC-AUC']:.4f}"
    )

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    cm_table = pd.DataFrame(
        cm,
        index=[
            "Aktual Kecimen",
            "Aktual Besni"
        ],
        columns=[
            "Prediksi Kecimen",
            "Prediksi Besni"
        ]
    )

    st.dataframe(cm_table)

    # METRIK

    st.subheader("Metrik Evaluasi")

    st.dataframe(
        evaluation.style.format({
            "Nilai": "{:.4f}"
        }),
        use_container_width=True
    )

    # CLASSIFICATION REPORT

    st.subheader("Classification Report")

    report = pd.DataFrame(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Kecimen",
                "Besni"
            ],
            output_dict=True,
            zero_division=0
        )
    ).T

    st.dataframe(report)

    # ROC CURVE

    st.subheader("ROC Curve")

    fpr, tpr, _ = roc_curve(
        y_test,
        y_prob
    )

    fig, ax = plt.subplots()

    ax.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {metrics['ROC-AUC']:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    # THRESHOLD ANALYSIS

    st.subheader("Perbandingan Classification Threshold")

    comparison = []

    for value in [0.3, 0.5, 0.7]:

        pred_at_threshold = (
            y_prob >= value
        ).astype(int)

        tn0, fp0, fn0, tp0 = confusion_matrix(
            y_test,
            pred_at_threshold,
            labels=[0, 1]
        ).ravel()

        comparison.append({
            "Threshold": value,
            "Accuracy": accuracy_score(
                y_test, pred_at_threshold
            ),
            "Precision": precision_score(
                y_test,
                pred_at_threshold,
                zero_division=0
            ),
            "Recall": recall_score(
                y_test,
                pred_at_threshold,
                zero_division=0
            ),
            "Specificity": (
                tn0 / (tn0 + fp0)
                if (tn0 + fp0) else 0
            ),
            "F1-score": f1_score(
                y_test,
                pred_at_threshold,
                zero_division=0
            )
        })

    comparison_df = pd.DataFrame(
        comparison
    ).set_index("Threshold")

    st.dataframe(
        comparison_df.style.format("{:.2%}"),
        use_container_width=True
    )

    # DOWNLOAD EVALUASI

    st.download_button(
        "Unduh Evaluasi CSV",
        evaluation.to_csv(
            index=False
        ).encode("utf-8"),
        "evaluasi_model.csv",
        "text/csv"
    )

    st.download_button(
        "Unduh Evaluasi Excel",
        make_excel_bytes({
            "Metrik": evaluation,
            "Confusion_Matrix": cm_table,
            "Classification_Report": report,
            "Perbandingan_Threshold":
                comparison_df.reset_index()
        }),
        "evaluasi_model.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# ==================================================
# H. PREDIKSI INDIVIDUAL
# ==================================================

elif page == "Prediksi Individual":

    st.header("Prediksi Individual")

    st.write(
        "Masukkan tujuh nilai prediktor untuk satu objek kismis."
    )

    defaults = {
        "Area": 80000.0,
        "MajorAxisLength": 400.0,
        "MinorAxisLength": 250.0,
        "Eccentricity": 0.75,
        "ConvexArea": 82000.0,
        "Extent": 0.70,
        "Perimeter": 1100.0
    }

    with st.form("single_prediction"):

        values = {}

        columns = st.columns(2)

        for index, feature in enumerate(FEATURES):

            with columns[index % 2]:

                values[feature] = st.number_input(
                    feature,
                    value=defaults[feature],
                    format="%.6f"
                )

        submitted = st.form_submit_button(
            "Prediksi Varietas"
        )

    if submitted:

        one = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        probability = pipeline.predict_proba(one)[0]

        predicted_label = (
            "Besni"
            if probability[1] >= threshold
            else "Kecimen"
        )

        st.success(
            f"Hasil prediksi: {predicted_label}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Probabilitas Kecimen (0)",
            f"{probability[0]:.2%}"
        )

        col2.metric(
            "Probabilitas Besni (1)",
            f"{probability[1]:.2%}"
        )

        st.caption(
            f"Threshold: {threshold:.2f}"
        )

        result = pd.DataFrame([values])

        result["Probabilitas_Kecimen"] = probability[0]
        result["Probabilitas_Besni"] = probability[1]
        result["Kelas_Prediksi"] = predicted_label

        st.download_button(
            "Unduh Hasil Prediksi Individual",
            result.to_csv(
                index=False
            ).encode("utf-8"),
            "hasil_prediksi_individual.csv",
            "text/csv"
        )


# ==================================================
# H. PREDIKSI BATCH
# ==================================================

elif page == "Prediksi Batch":

    st.header("Prediksi Batch")

    st.write(
        "Unggah file baru berisi tujuh kolom prediktor. "
        "Kolom Class tidak diperlukan."
    )

    batch_file = st.file_uploader(
        "Unggah file prediksi (.xlsx atau .csv)",
        type=["xlsx", "csv"],
        key="batch"
    )

    if batch_file:

        try:

            batch_raw = read_dataset(batch_file)

            batch_X = validate_features(batch_raw)

            batch_probability = (
                pipeline.predict_proba(batch_X)[:, 1]
            )

            batch_prediction = (
                batch_probability >= threshold
            ).astype(int)

            result = batch_raw.copy()

            result["Probabilitas_Kecimen"] = (
                1 - batch_probability
            )

            result["Probabilitas_Besni"] = (
                batch_probability
            )

            result["Prediksi_Kode"] = (
                batch_prediction
            )

            result["Kelas_Prediksi"] = pd.Series(
                batch_prediction
            ).map({
                0: "Kecimen",
                1: "Besni"
            }).to_numpy()

            st.success(
                f"Berhasil memprediksi {len(result)} baris."
            )

            st.dataframe(
                result,
                use_container_width=True
            )

            st.download_button(
                "Unduh Hasil Prediksi CSV",
                result.to_csv(
                    index=False
                ).encode("utf-8"),
                "hasil_prediksi_batch.csv",
                "text/csv"
            )

            st.download_button(
                "Unduh Hasil Prediksi Excel",
                make_excel_bytes({
                    "Hasil_Prediksi": result
                }),
                "hasil_prediksi_batch.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

        except Exception as exc:

            st.error(
                f"File batch tidak valid: {exc}"
            )


# ==================================================
# SIMPAN MODEL DAN PIPELINE
# ==================================================

elif page == "Unduh Model":

    st.header("Simpan Model dan Pipeline")

    bundle = {
        "pipeline": pipeline,
        "features": FEATURES,
        "class_mapping": MAPPING,
        "threshold": threshold,
        "random_state": RANDOM_STATE
    }

    model_buffer = BytesIO()

    joblib.dump(
        bundle,
        model_buffer
    )

    model_buffer.seek(0)

    st.download_button(
        "Unduh model.joblib",
        model_buffer.getvalue(),
        "model.joblib",
        "application/octet-stream"
    )

    st.success(
        "Pipeline terlatih siap diunduh sebagai model.joblib."
    )