"""Aplikasi SaaS analitik akademik: Deteksi Dini Risiko Dropout (Jaya Jaya Institut)."""
from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import prediction as pr

st.set_page_config(
    page_title="Academic Risk Analytics - Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #0F172A;
        --panel: #1E293B;
        --border: #334155;
        --primary: #38BDF8;
        --success: #10B981;
        --danger: #EF4444;
        --warning: #F59E0B;
        --text: #F8FAFC;
        --muted: #94A3B8;
    }

    /* --- Hilangkan elemen bawaan Streamlit --- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {visibility: hidden;}
    .stAppToolbar {visibility: hidden;}

    /* --- Dasar --- */
    .stApp {background-color: var(--bg); color: var(--text);}
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    /* --- Header kustom --- */
    .app-header {
        background: var(--panel);
        border: 1px solid var(--border);
        border-bottom: 2px solid var(--primary);
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1.4rem;
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }
    .app-badge {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        padding: 0.35rem 0.8rem;
        border-radius: 20px;
        background: rgba(56, 189, 248, 0.12);
        color: var(--primary);
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .app-brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        flex: 1;
    }
    .app-brand .mark {
        width: 32px; height: 32px;
        border-radius: 8px;
        background: linear-gradient(135deg, var(--primary), #0EA5E9);
        display: grid; place-items: center;
        font-weight: 800; font-size: 1.1rem; color: #020617;
    }
    .app-title {font-size: 1.4rem; font-weight: 700; letter-spacing: -0.02em; margin: 0;}
    .app-subtitle {font-size: 0.88rem; color: var(--muted); margin: 0.15rem 0 0 0;}

    /* --- KPI cards --- */
    .kpi-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.4rem;}
    .kpi-card {
        background: var(--panel);
        border: 1px solid var(--border);
        border-top: 3px solid var(--primary);
        border-left: 3px solid var(--primary);
        border-radius: 10px;
        padding: 1rem 1.1rem;
        display: flex; flex-direction: column; gap: 0.25rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .kpi-card:hover {transform: translateY(-2px); box-shadow: 0 8px 20px rgba(0,0,0,0.35);}
    .kpi-card.info   {border-top-color: var(--primary);   border-left-color: var(--primary);}
    .kpi-card.risk   {border-top-color: var(--danger);     border-left-color: var(--danger);}
    .kpi-card.safe   {border-top-color: var(--success);    border-left-color: var(--success);}
    .kpi-card.warn   {border-top-color: var(--warning);    border-left-color: var(--warning);}
    .kpi-label {font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);}
    .kpi-value {font-size: 1.75rem; font-weight: 800; line-height: 1.15;}
    .kpi-delta {font-size: 0.82rem; font-weight: 600;}
    .kpi-delta.up   {color: var(--success);}
    .kpi-delta.down {color: var(--danger);}
    .kpi-delta.neutral {color: var(--warning);}

    /* --- Badge / pill --- */
    .badge {display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 0.25rem 0.7rem; border-radius: 999px; border: 1px solid transparent;}
    .badge-high     {background: rgba(239, 68, 68, 0.15); color: #FCA5A5; border-color: rgba(239, 68, 68, 0.45);}
    .badge-moderate {background: rgba(245, 158, 11, 0.15); color: #FDBA74; border-color: rgba(245, 158, 11, 0.45);}
    .badge-low      {background: rgba(16, 185, 129, 0.15); color: #A7F3D0; border-color: rgba(16, 185, 129, 0.45);}

    /* --- Section --- */
    .section {margin-bottom: 1.6rem;}
    .section-head {display: flex; align-items: baseline; justify-content: space-between; gap: 0.5rem; margin-bottom: 0.9rem;}
    .section-title {font-size: 1.1rem; font-weight: 700; margin: 0;}
    .section-sub {font-size: 0.85rem; color: var(--muted); margin: 0 0 0.5rem 0;}
    .card {background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.1rem; box-shadow: 0 4px 10px rgba(0,0,0,0.2);}
    .card-title {font-size: 0.95rem; font-weight: 700; margin: 0 0 0.6rem 0;}

    /* --- Form / input --- */
    .form-card {background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 1.1rem 1.25rem 1rem 1.25rem; box-shadow: 0 4px 10px rgba(0,0,0,0.2);}
    .group-title {font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 1rem 0 0.6rem 0;}
    .group-title:first-child {margin-top: 0;}

    /* --- Result / callout --- */
    .callout {border-radius: 10px; padding: 0.9rem 1.1rem; margin: 0.8rem 0; border-left: 4px solid;}
    .callout-ok   {background: rgba(16, 185, 129, 0.10); border-color: var(--success);}
    .callout-warn {background: rgba(239, 68, 68, 0.10); border-color: var(--danger);}
    .callout-info {background: rgba(56, 189, 248, 0.10); border-color: var(--primary);}
    .callout-title {font-weight: 700; margin: 0 0 0.25rem 0;}
    .callout-body {font-size: 0.9rem; color: var(--muted); margin: 0;}

    /* Tabel rapi */
    .stDataFrame {border: 1px solid var(--border) !important;}
    div[data-testid="stMetric"] {background: transparent !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

PILIH = "pilih"
URUTAN_TAHAP = ["A", "B", "C"]
KETERANGAN_TAHAP = {
    "A": "Data saat masuk saja. Paling dini, tapi paling lemah.",
    "B": "Ditambah hasil semester 1. Keseimbangan terbaik untuk deteksi dini.",
    "C": "Ditambah hasil semester 2. Paling akurat, tapi sebagian sinyal muncul setelah mahasiswa mulai berhenti.",
}

WARNA = {
    "primary": "#38BDF8",
    "success": "#10B981",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "muted": "#94A3B8",
    "panel": "#1E293B",
    "border": "#334155",
}


def style_fig(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#F8FAFC", size=11),
        margin=dict(l=8, r=8, t=32, b=8),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#334155", font=dict(size=11)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#334155", zeroline=False, tickfont=dict(size=11), title_font=dict(size=12))
    fig.update_yaxes(showgrid=True, gridcolor="#334155", zeroline=False, tickfont=dict(size=11), title_font=dict(size=12))
    return fig


@st.cache_resource(show_spinner=False)
def muat_model_bundle():
    return pr.muat_model()


@st.cache_data(show_spinner=False)
def muat_data():
    return pd.read_csv("data/data.csv", sep=";", encoding="utf-8-sig")


try:
    M = muat_model_bundle()
except Exception as e:
    st.error(f"Model tidak bisa dimuat: {e}")
    st.stop()

try:
    DF = muat_data()
except Exception as e:
    DF = None
    st.warning(f"Data eksplorasi tidak tersedia: {e}")

STATUS_MAP = {"Graduate": "Lulus", "Dropout": "Dropout", "Enrolled": "Masih Aktif"}


def pct(x):
    return f"{x * 100:.0f}%" if x <= 1 else f"{x:.0f}%"


def risiko_badge(skor, ambang):
    if skor >= ambang:
        return '<span class="badge badge-high">High Risk</span>'
    if skor >= ambang * 0.7:
        return '<span class="badge badge-moderate">Moderate Risk</span>'
    return '<span class="badge badge-low">Low Risk</span>'


# -------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Filter Model</div>', unsafe_allow_html=True)
    tahap = st.radio(
        "Tahap data akademik",
        URUTAN_TAHAP,
        index=1,
        format_func=lambda k: f"{k}. {pr.TAHAP_NAMA[k]}",
        help="Pilih tahap sesuai data akademik yang sudah ada. Setiap tahap memakai model sendiri.",
    )
    st.caption(KETERANGAN_TAHAP[tahap])

    mode = st.radio(
        "Mode penandaan risiko",
        list(pr.MODE_NAMA),
        format_func=lambda m: "Sensitif (default)" if m == "sensitif" else "Seimbang",
        help="Sensitif menangkap lebih banyak calon dropout tapi menandai lebih banyak mahasiswa. Seimbang menandai lebih sedikit, dengan lebih banyak dropout terlewat.",
    )
    info = M["tahap"][tahap]
    uji = info["metrik"][mode]["uji"]
    st.markdown("**Performa pada data uji**")
    st.markdown(
        f"- Recall dropout: **{pct(uji['recall'])}**\n"
        f"- Precision: **{pct(uji['precision'])}**\n"
        f"- Mahasiswa ditandai: **{uji['ditandai']:.0f}%**"
    )
    st.caption(f"n = {M['n_uji']} (data uji), tahap {tahap}, mode {mode}.")
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------------------------------------------- header
st.markdown(
    """
    <div class="app-header">
        <div class="app-badge">Early Detection System</div>
        <div class="app-brand">
            <div class="mark">JJI</div>
            <div>
                <div class="app-title">Academic Risk Analytics</div>
                <div class="app-subtitle">Sistem deteksi dini risiko dropout : Jaya Jaya Institut</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_ringkasan, tab_prediksi, tab_data = st.tabs(["Ringkasan & Analisis Risiko", "Prediksi Mahasiswa Baru", "Eksplorasi Data"])

# ======================================================================================
# TAB 1: RINGKASAN & ANALISIS RISIKO
# ======================================================================================
with tab_ringkasan:
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Ringkasan Institusi</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Gambaran umum populasi mahasiswa, distribusi status akademik, dan indikator risiko dropout.</div>', unsafe_allow_html=True)

    if DF is not None:
        total = len(DF)
        dropout = int((DF["Status"] == "Dropout").sum())
        lulus = int((DF["Status"] == "Graduate").sum())
        aktif = int((DF["Status"] == "Enrolled").sum())
        rasio = dropout / total if total else 0.0

        k1, k2, k3, k4 = st.columns(4)
        cards = [
            ("Total Mahasiswa", f"{total:,}", "", "info"),
            ("Total Dropout", f"{dropout:,}", f"{rasio:.0%} dari populasi", "risk"),
            ("Rasio Dropout", f"{rasio:.1%}", "indikator risiko", "warn"),
            ("Lulus / Aktif", f"{lulus:,} / {aktif:,}", "", "safe"),
        ]
        for col, (label, value, delta, jenis) in zip([k1, k2, k3, k4], cards):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card {jenis}">
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-value">{value}</div>
                        <div class="kpi-delta {jenis}">{delta}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card section">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Distribusi Status Akademik</div>', unsafe_allow_html=True)
    if DF is not None:
        col_a, col_b = st.columns(2)
        with col_a:
            status_cnt = DF["Status"].map(STATUS_MAP).value_counts()
            fig_status = go.Figure(
                data=[go.Pie(
                    labels=status_cnt.index,
                    values=status_cnt.values,
                    hole=0.55,
                    marker=dict(colors=[WARNA["success"], WARNA["danger"], WARNA["warning"]],
                              line=dict(color="#0F172A", width=2)),
                    textinfo="label+percent",
                    hovertemplate="<b>%{label}</b><br>Jumlah: %{value}<br>Persentase: %{percent}<extra></extra>",
                    sort=False,
                )]
            )
            style_fig(fig_status)
            fig_status.update_layout(showlegend=False, annotations=[dict(text="Status Akademik", x=0.5, y=0.5, font_size=13, showarrow=False)])
            st.plotly_chart(fig_status, use_container_width=True)

        with col_b:
            course_dropout = (
                DF.assign(_s=DF["Status"].map(STATUS_MAP))
                .groupby("Course")["_s"]
                .apply(lambda s: (s == "Dropout").mean())
                .sort_values(ascending=False)
                .head(10)
            )
            fig_course = go.Figure(
                data=[go.Bar(
                    x=course_dropout.index.astype(str),
                    y=course_dropout.values,
                    marker_color=WARNA["danger"],
                    hovertemplate="<b>%{x}</b><br>Rasio Dropout: %{y:.1%}<extra></extra>",
                )]
            )
            style_fig(fig_course)
            fig_course.update_layout(
                xaxis_title="Program studi",
                yaxis=dict(tickformat=".0%", range=[0, 1]),
            )
            st.plotly_chart(fig_course, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card section">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Titik Operasi Model</div>', unsafe_allow_html=True)
    baris = []
    for k in URUTAN_TAHAP:
        t = M["tahap"][k]
        for m in ["sensitif", "seimbang"]:
            u = t["metrik"][m]["uji"]
            baris.append({
                "Tahap": f"{k}. {pr.TAHAP_NAMA[k]}",
                "Mode": "Sensitif" if m == "sensitif" else "Seimbang",
                "Threshold": round(t["threshold"][m], 3),
                "Recall (uji)": round(u["recall"], 3),
                "Precision (uji)": round(u["precision"], 3),
                "Ditandai (%)": round(u["ditandai"], 1),
                "PR-AUC (uji)": round(t["auc"]["pr_uji"], 3),
            })
    st.dataframe(pd.DataFrame(baris), use_container_width=True, hide_index=True)
    st.caption(f"Data uji: n = {M['n_uji']}. Angka tunggal tanpa interval kepercayaan; interval lengkap ada di notebook.")
    st.markdown('</div>', unsafe_allow_html=True)

# ======================================================================================
# TAB 2: PREDIKSI MAHASISWA BARU
# ======================================================================================
with tab_prediksi:
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Prediksi Risiko Dropout</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Masukkan data mahasiswa untuk mengetahui skor risiko dan rekomendasi tindakan prioritas bimbingan.</div>', unsafe_allow_html=True)

    # ---- helper form ----
    def pilih_kode(label, kolom, kunci, dengan_nama=True):
        kode = M["kategori_dikenal"][kolom]
        nama = M["label_kode"].get(kolom, {})
        if dengan_nama and nama:
            kode = sorted(kode, key=lambda k: nama.get(k, str(k)))
            fmt = lambda k: PILIH if k == PILIH else f"{nama.get(k, 'kode')} ({k})"  # noqa: E731
        else:
            fmt = lambda k: PILIH if k == PILIH else f"kode {k}"  # noqa: E731
        return st.selectbox(label, [PILIH] + kode, format_func=fmt, key=kunci)

    def pilih_ya_tidak(label, kunci, ya="Ya", tidak="Tidak"):
        pilihan = {PILIH: None, ya: 1, tidak: 0}
        return pilihan[st.selectbox(label, list(pilihan), key=kunci)]

    def kolom_semester(s, judul):
        p = f"Curricular_units_{s}_sem_"
        st.markdown(f'<div class="group-title">{judul}</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        nilai = {
            p + "credited": a.number_input("MK diakui (credited)", 0, 40, 0, key=p + "credited"),
            p + "enrolled": b.number_input("MK diambil", 0, 40, 6, key=p + "enrolled"),
            p + "evaluations": c.number_input("Evaluasi diikuti", 0, 100, 6, key=p + "evaluations"),
            p + "approved": a.number_input("MK lulus", 0, 40, 5, key=p + "approved"),
            p + "grade": b.number_input("Rata-rata nilai (0 sampai 20)", 0.0, 20.0, 12.0, 0.1, key=p + "grade"),
            p + "without_evaluations": c.number_input("MK tanpa evaluasi", 0, 40, 0, key=p + "without_evaluations"),
        }
        return nilai

    # ---- Form tunggal ----
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Formulir Data Mahasiswa</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Kolom angka berisi nilai contoh. Ganti semua dengan data mahasiswa yang sebenarnya sebelum membaca hasil.</div>', unsafe_allow_html=True)

    with st.form("form_mahasiswa"):
        st.markdown('<div class="group-title">1. Pendaftaran</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            course = pilih_kode("Program studi", "Course", "course")
            app_mode = pilih_kode("Jalur pendaftaran", "Application_mode", "app_mode")
            marital = pilih_kode("Status pernikahan", "Marital_status", "marital")
            prev_q = pilih_kode("Kualifikasi sebelumnya", "Previous_qualification", "prev_q")
            siang = pilih_ya_tidak("Jadwal kelas", "siang", ya="Siang", tidak="Malam")
        with c2:
            nilai_prev = st.number_input("Nilai kualifikasi sebelumnya (0 sampai 200)", 0.0, 200.0, 130.0, 0.1)
            nilai_masuk = st.number_input("Nilai masuk (0 sampai 200)", 0.0, 200.0, 127.0, 0.1)
            urutan = st.number_input("Urutan pilihan saat mendaftar (0 = pertama, 9 = terakhir)", 0, 9, 1)
            usia = st.number_input("Usia saat masuk (tahun)", 15, 100, 20)
            perantau = pilih_ya_tidak("Mahasiswa perantau (displaced)", "perantau")
            khusus = pilih_ya_tidak("Kebutuhan pendidikan khusus", "khusus")
            intl = pilih_ya_tidak("Mahasiswa internasional", "intl")

        st.markdown('<div class="group-title">2. Keuangan</div>', unsafe_allow_html=True)
        k1, k2, k3 = st.columns(3)
        with k1:
            debtor = pilih_ya_tidak("Memiliki tunggakan (debtor)", "debtor")
        with k2:
            lunas = pilih_ya_tidak("Biaya kuliah lunas", "lunas")
        with k3:
            beasiswa = pilih_ya_tidak("Penerima beasiswa", "beasiswa")

        with st.expander("3. Latar belakang orang tua (kode dari kamus data)"):
            st.caption("Kode ditampilkan apa adanya sesuai kamus data yang tersedia.")
            o1, o2 = st.columns(2)
            with o1:
                q_ibu = pilih_kode("Kualifikasi ibu", "Mothers_qualification", "q_ibu", False)
                q_ayah = pilih_kode("Kualifikasi ayah", "Fathers_qualification", "q_ayah", False)
            with o2:
                k_ibu = pilih_kode("Pekerjaan ibu", "Mothers_occupation", "k_ibu", False)
                k_ayah = pilih_kode("Pekerjaan ayah", "Fathers_occupation", "k_ayah", False)

        semester = {}
        if tahap in ("B", "C"):
            semester.update(kolom_semester("1st", "Semester 1"))
        if tahap == "C":
            semester.update(kolom_semester("2nd", "Semester 2"))

        kirim = st.form_submit_button("Hitung skor risiko", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    # ---- Hasil ----
    if kirim:
        baris = {
            "Course": course, "Application_mode": app_mode, "Marital_status": marital, "Previous_qualification": prev_q,
            "Mothers_qualification": q_ibu, "Fathers_qualification": q_ayah,
            "Mothers_occupation": k_ibu, "Fathers_occupation": k_ayah,
            "Daytime_evening_attendance": siang, "Displaced": perantau, "Educational_special_needs": khusus,
            "Debtor": debtor, "Tuition_fees_up_to_date": lunas, "Scholarship_holder": beasiswa, "International": intl,
            "Application_order": urutan, "Previous_qualification_grade": nilai_prev, "Admission_grade": nilai_masuk,
            "Age_at_enrollment": usia, **semester,
        }
        belum = [k for k, v in baris.items() if v == PILIH or v is None]
        if belum:
            nama_belum = ", ".join(pr.LABEL_FITUR.get(k, k) for k in belum)
            st.error(f"Lengkapi dulu kolom pilihan berikut: {nama_belum}.")
        else:
            data = pd.DataFrame([baris])
            try:
                h = pr.prediksi(data, tahap, mode, M, strict=True).iloc[0]
            except pr.InputError as e:
                st.error(f"Data tidak bisa diproses: {str(e).replace('baris 0: ', '')}")
            else:
                ya = h["prioritas_bimbingan"] == "Ya"
                skor = float(h["skor_risiko"])
                ambang = float(h["ambang"])

                st.markdown('<div class="card section">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">Hasil Penilaian Risiko</div>', unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Skor Risiko", f"{skor:.2f}")
                m2.metric(f"Threshold ({mode})", f"{ambang:.2f}")
                m3.metric("Prioritas Bimbingan", "Ya" if ya else "Tidak")

                st.markdown(f'<div style="text-align:center; margin-top:0.5rem;">{risiko_badge(skor, ambang)}</div>', unsafe_allow_html=True)

                if ya:
                    st.markdown(
                        '<div class="callout callout-warn">'
                        '<div class="callout-title">Masuk daftar prioritas bimbingan.</div>'
                        '<div class="callout-body">Skor berada di atas threshold. Ini dasar untuk menghubungi mahasiswa, '
                        'bukan kesimpulan bahwa ia akan dropout.</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="callout callout-ok">'
                        '<div class="callout-title">Belum masuk daftar prioritas.</div>'
                        '<div class="callout-body">Skor berada di bawah threshold. Ini bukan jaminan: sebagian dropout '
                        'tidak tertangkap oleh model.</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                g = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=skor,
                    domain={"x": [0, 1], "y": [0, 1]},
                    number={"font": {"size": 34, "color": "#F8FAFC"}},
                    gauge={
                        "axis": {"range": [None, 1], "tickformat": ".0f", "tickcolor": "#94A3B8"},
                        "bar": {"color": WARNA["danger"] if ya else WARNA["success"]},
                        "bgcolor": "rgba(0,0,0,0)",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, ambang], "color": "rgba(16, 185, 129, 0.15)"},
                            {"range": [ambang, 1], "color": "rgba(239, 68, 68, 0.15)"},
                        ],
                        "threshold": {
                            "line": {"color": WARNA["primary"], "width": 3},
                            "value": ambang,
                        },
                    },
                ))
                style_fig(g)
                g.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(g, use_container_width=True)

                if h["catatan"]:
                    st.markdown(
                        f'<div class="callout callout-info">'
                        f'<div class="callout-title">Perhatian</div>'
                        f'<div class="callout-body">{h["catatan"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.caption(f"Skor {skor:.2f} dari 1,00. Garis threshold di {ambang:.2f}. Skor memakai class_weight seimbang sehingga bukan peluang dropout.")

                st.markdown('<div class="section-title">Faktor yang Menggeser Skor</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-sub">Dibaca sebagai hubungan statistik di dalam model, bukan sebab-akibat. Satuannya log-odds.</div>', unsafe_allow_html=True)
                kt = pr.kontribusi(data, tahap, M)
                kt = kt.drop(index="(intersep)")
                naik = kt[kt["sumbangan"] > 0].sort_values("sumbangan", ascending=False).head(5)
                turun = kt[kt["sumbangan"] < 0].sort_values("sumbangan").head(5)
                t1, t2 = st.columns(2)
                t1.markdown("Mendorong skor naik (berisiko)")
                t1.dataframe(naik.round(2), use_container_width=True)
                t2.markdown("Menurunkan skor (pelindung)")
                t2.dataframe(turun.round(2), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

    # ---- Prediksi massal (CSV) ----
    st.markdown('<div class="card section">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Prediksi Secara Massal (CSV)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Unggah berkas CSV berisi satu baris per mahasiswa. Kolom wajib disesuaikan dengan tahap yang dipilih.</div>', unsafe_allow_html=True)
    wajib = pr.kolom_wajib(M, tahap)
    st.caption(f"Tahap aktif: {tahap}. {pr.TAHAP_NAMA[tahap]} : {len(wajib)} kolom wajib. "
               "Pemisah koma atau titik koma keduanya diterima.")
    st.download_button(
        "Unduh templat CSV (hanya nama kolom)",
        ",".join(wajib) + "\n",
        file_name=f"templat_tahap_{tahap}.csv",
        mime="text/csv",
    )
    berkas = st.file_uploader("Berkas CSV", type=["csv"], key="uploader_massal")
    if berkas is not None:
        try:
            mentah = pr.baca_csv(berkas)
            mentah.index = range(1, len(mentah) + 1)
            h = pr.prediksi(mentah, tahap, mode, M, strict=False)
        except pr.InputError as e:
            st.error(f"Berkas tidak bisa diproses: {e}")
        except Exception as e:
            st.error(f"Berkas tidak bisa dibaca sebagai CSV: {e}")
        else:
            n = len(h)
            ya_n = int((h["prioritas_bimbingan"] == "Ya").sum())
            tolak = int((h["status_input"] == "ditolak").sum())
            c1, c2, c3, c4 = st.columns(4)
            cards_massal = [
                ("Baris Diproses", f"{n:,}", "", "info"),
                ("Masuk Prioritas", f"{ya_n:,}", "", "risk"),
                ("Belum Prioritas", f"{n - ya_n - tolak:,}", "", "safe"),
                ("Ditolak", f"{tolak:,}", "", "warn"),
            ]
            for col, (label, value, delta, jenis) in zip([c1, c2, c3, c4], cards_massal):
                with col:
                    st.markdown(
                        f"""
                        <div class="kpi-card {jenis}">
                            <div class="kpi-label">{label}</div>
                            <div class="kpi-value">{value}</div>
                            <div class="kpi-delta {jenis}">{delta}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            if tolak:
                st.warning(
                    f"{tolak} baris ditolak karena datanya bermasalah. Lihat kolom catatan. "
                    "Nomor baris dihitung dari baris data pertama (tanpa header)."
                )
            if (h["catatan"] != "").sum() - tolak > 0:
                st.info("Beberapa baris diproses dengan peringatan (lihat kolom catatan).")
            tampil = h.assign(_u=h["skor_risiko"].fillna(-1)).sort_values("_u", ascending=False).drop(columns="_u")
            tampil = tampil.rename(columns={"skor_risiko": "skor risiko", "prioritas_bimbingan": "prioritas bimbingan", "status_input": "status input"})
            st.dataframe(tampil.round({"skor risiko": 3, "ambang": 3}), use_container_width=True)
            keluar = io.StringIO()
            pd.concat([h, mentah], axis=1).to_csv(keluar, index_label="baris")
            st.download_button("Unduh hasil (CSV)", keluar.getvalue(), file_name=f"hasil_tahap_{tahap}.csv", mime="text/csv")
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ======================================================================================
# TAB 3: EKSPLORASI DATA
# ======================================================================================
with tab_data:
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Eksplorasi Data Mahasiswa</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Tabel data mentah yang digunakan pelatihan model. Gunakan filter untuk menyaring baris.</div>', unsafe_allow_html=True)
    if DF is not None:
        f1, f2, f3 = st.columns(3)
        with f1:
            status_pilihan = st.multiselect("Filter status akademik", sorted(DF["Status"].unique()), default=sorted(DF["Status"].unique()))
        with f2:
            course_pilihan = st.multiselect("Filter program studi", sorted(DF["Course"].unique()), default=sorted(DF["Course"].unique())[:5])
        with f3:
            usia_range = st.slider("Rentang usia saat masuk", int(DF["Age_at_enrollment"].min()), int(DF["Age_at_enrollment"].max()), (int(DF["Age_at_enrollment"].min()), int(DF["Age_at_enrollment"].max())))

        d = DF[
            DF["Status"].isin(status_pilihan)
            & DF["Course"].isin(course_pilihan)
            & DF["Age_at_enrollment"].between(*usia_range)
        ]
        st.caption(f"Menampilkan {len(d):,} dari {len(DF):,} baris.")
        st.dataframe(d, use_container_width=True, hide_index=True)
        csv = d.to_csv(index=False).encode("utf-8")
        st.download_button("Unduh data yang difilter (CSV)", csv, file_name="data_difilter.csv", mime="text/csv")
    else:
        st.info("File data.csv tidak tersedia untuk eksplorasi.")
    st.markdown('</div>', unsafe_allow_html=True)
