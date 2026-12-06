"""Aplikasi web prediksi risiko penyakit jantung.

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri:  streamlit run app.py
"""

import json

import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Prediksi Risiko Penyakit Jantung",
    page_icon=":material/favorite:",
    layout="wide",
)


LABELS = {
    "Age": "Usia",
    "Sex": "Jenis kelamin",
    "ChestPainType": "Tipe nyeri dada",
    "RestingBP": "Tekanan darah istirahat",
    "Cholesterol": "Kolesterol",
    "FastingBS": "Gula darah puasa > 120 mg/dl",
    "RestingECG": "Hasil EKG istirahat",
    "MaxHR": "Detak jantung maksimum",
    "ExerciseAngina": "Angina saat olahraga",
    "Oldpeak": "Oldpeak ST",
    "ST_Slope": "Kemiringan segmen ST",
}

CATEGORY_LABELS = {
    "Sex": {"F": "Perempuan", "M": "Laki-laki"},
    "ChestPainType": {
        "ASY": "Asimtomatik",
        "ATA": "Angina tipikal",
        "NAP": "Nyeri non-angina",
        "TA": "Angina atipikal",
    },
    "RestingECG": {"LVH": "Hipertrofi LV", "Normal": "Normal", "ST": "Kelainan ST-T"},
    "ExerciseAngina": {"N": "Tidak", "Y": "Ya"},
    "ST_Slope": {"Down": "Menurun", "Flat": "Datar", "Up": "Naik"},
}


def format_value(kolom, value):
    return CATEGORY_LABELS.get(kolom, {}).get(value, value)


@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi berjalan."""
    folder = Path(__file__).parent
    model = joblib.load(folder / 'model_terpilih.joblib')
    with open(folder / 'metadata.json', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_artefak()

st.title("Prediksi risiko penyakit jantung", icon=":material/favorite:")
st.caption(
    f"{meta['nama_model']}  •  Diperbarui {meta['tanggal_dibuat']}  •  "
    f"scikit-learn {meta['versi_sklearn']}"
)

metric = meta.get("metrik_uji", {})
metric_cols = st.columns(3)
metric_cols[0].metric("Akurasi", f"{metric.get('accuracy', 0):.1%}", border=True)
metric_cols[1].metric("Macro F1", f"{metric.get('macro_f1', 0):.1%}", border=True)
metric_cols[2].metric("Data uji", "918 pasien", border=True)

st.sidebar.header("Data pasien")
st.sidebar.caption("Isi parameter klinis, lalu jalankan prediksi.")

isian = {}
with st.sidebar.form("form_prediksi"):
    for kolom in meta["fitur_numerik"]:
        bawah, atas = meta["rentang_numerik"][kolom]
        label = LABELS.get(kolom, kolom)

        if kolom == "FastingBS":
            isian[kolom] = st.selectbox(
                label,
                options=[0, 1],
                format_func=lambda v: "Tidak" if v == 0 else "Ya",
            )
        else:
            bulat = float(bawah).is_integer() and float(atas).is_integer()
            if bulat:
                isian[kolom] = st.number_input(
                    label,
                    min_value=int(bawah),
                    max_value=int(atas),
                    value=int((bawah + atas) // 2),
                    step=1,
                )
            else:
                isian[kolom] = st.number_input(
                    label,
                    min_value=float(bawah),
                    max_value=float(atas),
                    value=float((bawah + atas) / 2),
                    step=0.1,
                    format="%.1f",
                )

    st.markdown("**Informasi klinis tambahan**")
    for kolom in meta["fitur_kategorik"]:
        opsi = meta["nilai_kategorik"][kolom]
        isian[kolom] = st.selectbox(
            LABELS.get(kolom, kolom),
            options=opsi,
            format_func=lambda v, k=kolom: format_value(k, v),
        )

    dijalankan = st.form_submit_button(
        "Jalankan prediksi",
        type="primary",
        icon=":material/monitor_heart:",
        width="stretch",
    )

tab_prediksi, tab_batch = st.tabs([
    ":material/person: Prediksi tunggal",
    ":material/upload_file: Uji banyak baris",
])

with tab_prediksi:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.subheader("Ringkasan data pasien", icon=":material/assignment:")
        ringkasan = pd.DataFrame(
            {
                "Parameter": [LABELS.get(k, k) for k in meta["kolom_input"]],
                "Nilai": [
                    format_value(k, isian[k]) if k in meta["fitur_kategorik"]
                    else ("Ya" if k == "FastingBS" and isian[k] == 1
                          else "Tidak" if k == "FastingBS" else isian[k])
                    for k in meta["kolom_input"]
                ],
            }
        )
        st.dataframe(
            ringkasan,
            hide_index=True,
            width="stretch",
            height=420,
            alt="Ringkasan parameter klinis pasien",
        )

    with right:
        st.subheader("Hasil prediksi", icon=":material/analytics:")
        if dijalankan:
            baris = pd.DataFrame([isian])[meta["kolom_input"]]
            hasil = model.predict(baris)[0]
            st.session_state["hasil_prediksi"] = str(hasil)

            if hasattr(model, "predict_proba"):
                peluang = model.predict_proba(baris)[0]
                st.session_state["peluang_prediksi"] = dict(
                    zip([str(k) for k in model.classes_], peluang)
                )

        hasil = st.session_state.get("hasil_prediksi")
        if hasil is None:
            with st.container(border=True):
                st.caption("Belum ada prediksi")
                st.markdown(
                    "Lengkapi data pasien di panel kiri, kemudian pilih "
                    "**Jalankan prediksi**."
                )
        elif hasil == "1":
            st.error(
                "Terindikasi risiko penyakit jantung",
                icon=":material/error:",
            )
        else:
            st.success(
                "Tidak terindikasi penyakit jantung",
                icon=":material/check_circle:",
            )

        peluang = st.session_state.get("peluang_prediksi")
        if peluang:
            tabel = pd.DataFrame(
                {
                    "Kelas": [
                        "Tidak ada penyakit jantung",
                        "Ada penyakit jantung",
                    ],
                    "Peluang": [
                        float(peluang.get("0", 0)),
                        float(peluang.get("1", 0)),
                    ],
                }
            ).set_index("Kelas")
            st.bar_chart(tabel, horizontal=True, height=220)
            st.caption(
                "Peluang model adalah tingkat keyakinan statistik, "
                "bukan diagnosis medis."
            )

    with st.expander("Tentang model dan keterbatasan", icon=":material/info:"):
        st.write(
            "Model memperkirakan risiko berdasarkan 11 parameter klinis dari "
            "dataset Heart Failure Prediction (918 pasien, gabungan lima sumber "
            "data UCI Machine Learning Repository)."
        )
        st.warning(
            "Aplikasi ini hanya untuk pembelajaran mesin. Hasilnya bukan "
            "diagnosis medis dan tidak boleh digunakan sebagai dasar keputusan "
            "kesehatan. Konsultasikan dengan tenaga medis.",
            icon=":material/medical_services:",
        )

with tab_batch:
    st.subheader("Validasi prediksi banyak data", icon=":material/table_view:")
    st.caption(
        "Unggah lima_baris_uji.csv untuk membandingkan prediksi aplikasi "
        "dengan prediksi Colab."
    )

    berkas = st.file_uploader(
        "Berkas CSV",
        type="csv",
    )
    if berkas is not None:
        data = pd.read_csv(berkas)
        kurang = [k for k in meta["kolom_input"] if k not in data.columns]
        if kurang:
            st.error(
                f"Kolom berikut tidak ada: {', '.join(kurang)}",
                icon=":material/error:",
            )
        else:
            siap = data[meta["kolom_input"]]
            data["y_prediksi_aplikasi"] = model.predict(siap)
            st.dataframe(data, width="stretch", hide_index=True)

            if "y_prediksi_colab" in data.columns:
                cocok = (
                    data["y_prediksi_colab"] == data["y_prediksi_aplikasi"]
                ).all()
                if cocok:
                    st.success(
                        "Seluruh prediksi aplikasi sama dengan prediksi Colab.",
                        icon=":material/check_circle:",
                    )
                else:
                    st.error(
                        "Ada prediksi yang berbeda. Periksa urutan kolom, "
                        "tipe data, dan versi berkas model.",
                        icon=":material/error:",
                    )
