"""Aplikasi SaaS analitik akademik: Deteksi Dini Risiko Dropout (Jaya Jaya Institut)."""
from __future__ import annotations

import html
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

WARNA = {
    "bg": "#0F1117",
    "surface": "#161B22",
    "border": "rgba(255, 255, 255, 0.08)",
    "grid": "rgba(255, 255, 255, 0.06)",
    "primary": "#58A6FF",
    "success": "#3FB984",
    "danger": "#E05A5A",
    "warning": "#D29922",
    "text": "#F0F6FC",
    "muted": "#8B949E",
}

st.markdown(
    f"""
    <style>
    :root {{
        --bg: {WARNA["bg"]};
        --surface: {WARNA["surface"]};
        --border: {WARNA["border"]};
        --accent: {WARNA["primary"]};
        --success: {WARNA["success"]};
        --danger: {WARNA["danger"]};
        --warning: {WARNA["warning"]};
        --text: {WARNA["text"]};
        --muted: {WARNA["muted"]};
    }}

    /* --- Bersihkan chrome bawaan Streamlit --- */
    #MainMenu, footer, .stDeployButton, .stAppToolbar {{visibility: hidden;}}
    header[data-testid="stHeader"] {{background: transparent; border-bottom: none;}}

    /* --- Dasar & tipografi --- */
    .stApp {{
        background-color: var(--bg);
        color: var(--text);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }}

    /* --- Sidebar --- */
    [data-testid="stSidebar"] {{
        background-color: #0B0E14;
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] .block-container {{
        padding-top: 1.5rem;
    }}
    .sidebar-title {{
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text);
        margin: 0 0 0.75rem 0;
        letter-spacing: -0.01em;
    }}
    .sidebar-metrics {{
        margin-top: 1rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border);
    }}
    .sidebar-metrics-title {{
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--muted);
        margin-bottom: 0.55rem;
    }}
    .sidebar-metric-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.84rem;
        padding: 0.25rem 0;
        color: var(--muted);
    }}
    .sidebar-metric-row strong {{
        color: var(--text);
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }}
    .sidebar-metrics-foot {{
        font-size: 0.75rem;
        color: var(--muted);
        margin-top: 0.6rem;
        line-height: 1.4;
    }}

    /* --- Header utama --- */
    .app-header {{
        padding: 0 0 1.1rem 0;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid var(--border);
    }}
    .app-title {{
        font-size: 1.5rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: var(--text);
        margin: 0;
        line-height: 1.25;
    }}
    .app-subtitle {{
        font-size: 0.875rem;
        color: var(--muted);
        margin: 0.3rem 0 0 0;
        line-height: 1.4;
    }}

    /* --- Tabs --- */
    [data-baseweb="tab-list"] {{
        gap: 1.5rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1.25rem;
    }}
    [data-baseweb="tab"] {{
        padding: 0.55rem 0.1rem;
        font-size: 0.875rem;
        font-weight: 500;
        color: var(--muted);
        background: transparent !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{
        color: var(--text);
    }}
    [data-baseweb="tab-highlight"] {{
        background-color: var(--accent) !important;
        height: 2px !important;
    }}
    [data-baseweb="tab-border"] {{
        display: none;
    }}

    /* --- KPI grid & cards --- */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        align-items: stretch;
        margin: 0.75rem 0 1.75rem 0;
    }}
    @media (max-width: 900px) {{
        .kpi-grid {{grid-template-columns: repeat(2, minmax(0, 1fr));}}
    }}
    .kpi-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem 1.125rem;
        height: 100%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 0.15s ease;
    }}
    .kpi-card:hover {{
        border-color: rgba(255, 255, 255, 0.15);
    }}
    .kpi-label {{
        font-size: 0.8125rem;
        font-weight: 500;
        color: var(--muted);
        margin: 0;
    }}
    .kpi-value {{
        font-size: 1.625rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
        color: var(--text);
        margin: 0.45rem 0;
    }}
    .kpi-meta {{
        font-size: 0.78rem;
        color: var(--muted);
        display: flex;
        align-items: center;
        gap: 0.4rem;
        font-variant-numeric: tabular-nums;
    }}
    .dot {{
        width: 6px;
        height: 6px;
        border-radius: 999px;
        display: inline-block;
        flex-shrink: 0;
    }}
    .dot-neutral {{background: var(--muted);}}
    .dot-accent {{background: var(--accent);}}
    .dot-risk {{background: var(--danger);}}
    .dot-safe {{background: var(--success);}}

    /* --- Section headings --- */
    .section-head {{
        margin: 0 0 0.85rem 0;
    }}
    .section-head.spaced {{
        margin-top: 1.75rem;
        padding-top: 1.5rem;
        border-top: 1px solid var(--border);
    }}
    .section-title {{
        font-size: 1.05rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: var(--text);
        margin: 0;
    }}
    .section-sub {{
        font-size: 0.84rem;
        color: var(--muted);
        margin: 0.25rem 0 0 0;
        line-height: 1.45;
    }}

    /* --- Form & surface widgets --- */
    [data-testid="stForm"] {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.25rem;
    }}
    [data-testid="stPlotlyChart"] {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.75rem 0.75rem 0.35rem 0.75rem;
    }}
    [data-testid="stMetric"] {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }}
    [data-testid="stMetricValue"] {{
        font-variant-numeric: tabular-nums;
        font-weight: 600;
    }}
    .group-title {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--muted);
        margin: 1.1rem 0 0.55rem 0;
    }}
    .group-title:first-child {{margin-top: 0;}}

    /* --- Badges & callouts --- */
    .badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background: var(--surface);
    }}
    .badge-high {{
        color: var(--danger);
        border-color: rgba(224, 90, 90, 0.35);
        background: rgba(224, 90, 90, 0.08);
    }}
    .badge-moderate {{
        color: var(--warning);
        border-color: rgba(210, 153, 34, 0.35);
        background: rgba(210, 153, 34, 0.08);
    }}
    .badge-low {{
        color: var(--success);
        border-color: rgba(63, 185, 132, 0.35);
        background: rgba(63, 185, 132, 0.08);
    }}

    .callout {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin: 0.85rem 0;
    }}
    .callout-ok   {{border-color: rgba(63, 185, 132, 0.30);}}
    .callout-warn {{border-color: rgba(224, 90, 90, 0.30);}}
    .callout-info {{border-color: rgba(88, 166, 255, 0.30);}}
    .callout-title {{
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--text);
        display: flex;
        align-items: center;
        gap: 0.45rem;
        margin: 0 0 0.25rem 0;
    }}
    .callout-body {{
        font-size: 0.85rem;
        color: var(--muted);
        margin: 0;
        line-height: 1.45;
    }}

    /* --- Dataframe & buttons --- */
    .stDataFrame {{
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
    }}
    button[kind="primary"], [data-testid="baseButton-primary"] {{
        background-color: var(--accent);
        color: #0B0E14;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }}
    button[kind="primary"]:hover, [data-testid="baseButton-primary"]:hover {{
        background-color: #79B8FF;
        color: #0B0E14;
    }}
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


def style_fig(fig, title=None):
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif',
            color=WARNA["text"],
            size=12,
        ),
        margin=dict(l=12, r=12, t=40 if title else 20, b=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=WARNA["border"], font=dict(size=11)),
        hovermode="x unified",
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=13, color=WARNA["text"]),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        tickfont=dict(size=11, color=WARNA["muted"]),
        title_font=dict(size=11, color=WARNA["muted"]),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=WARNA["grid"],
        zeroline=False,
        tickfont=dict(size=11, color=WARNA["muted"]),
        title_font=dict(size=11, color=WARNA["muted"]),
    )
    return fig


def render_kpi_grid(cards):
    items = []
    for label, value, meta, tone in cards:
        items.append(
            f'<div class="kpi-card">'
            f'<div><div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div></div>'
            f'<div class="kpi-meta"><span class="dot dot-{tone}"></span>'
            f'<span>{html.escape(meta)}</span></div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def render_section_head(title, subtitle=None, spaced=False):
    cls = "section-head spaced" if spaced else "section-head"
    sub_html = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="{cls}"><div class="section-title">{html.escape(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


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
        return '<span class="badge badge-high"><span class="dot dot-risk"></span>High Risk</span>'
    if skor >= ambang * 0.7:
        return '<span class="badge badge-moderate"><span class="dot" style="background:var(--warning);"></span>Moderate Risk</span>'
    return '<span class="badge badge-low"><span class="dot dot-safe"></span>Low Risk</span>'


# -------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="sidebar-title">Filter Model</div>', unsafe_allow_html=True)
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
    st.markdown(
        f"""
        <div class="sidebar-metrics">
            <div class="sidebar-metrics-title">Performa pada data uji</div>
            <div class="sidebar-metric-row"><span>Recall dropout</span><strong>{pct(uji['recall'])}</strong></div>
            <div class="sidebar-metric-row"><span>Precision</span><strong>{pct(uji['precision'])}</strong></div>
            <div class="sidebar-metric-row"><span>Mahasiswa ditandai</span><strong>{uji['ditandai']:.0f}%</strong></div>
            <div class="sidebar-metrics-foot">n = {M['n_uji']} (data uji), tahap {tahap}, mode {mode}.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------------------------------------------------------------------------- header
st.markdown(
    """
    <header class="app-header">
        <h1 class="app-title">Academic Risk Analytics</h1>
        <p class="app-subtitle">Jaya Jaya Institut · Sistem deteksi dini risiko dropout</p>
    </header>
    """,
    unsafe_allow_html=True,
)

tab_ringkasan, tab_prediksi, tab_data = st.tabs(
    ["Ringkasan & Analisis Risiko", "Prediksi Mahasiswa Baru", "Eksplorasi Data"]
)

# ======================================================================================
# TAB 1: RINGKASAN & ANALISIS RISIKO
# ======================================================================================
with tab_ringkasan:
    render_section_head(
        "Ringkasan Institusi",
        "Gambaran umum populasi mahasiswa, distribusi status akademik, dan indikator risiko dropout.",
    )

    if DF is not None:
        total = len(DF)
        dropout = int((DF["Status"] == "Dropout").sum())
        lulus = int((DF["Status"] == "Graduate").sum())
        aktif = int((DF["Status"] == "Enrolled").sum())
        rasio = dropout / total if total else 0.0

        render_kpi_grid(
            [
                ("Total Mahasiswa", f"{total:,}", "Populasi mahasiswa tercatat", "neutral"),
                ("Total Dropout", f"{dropout:,}", f"{rasio:.0%} dari populasi", "risk"),
                ("Rasio Dropout", f"{rasio:.1%}", "Indikator risiko putus studi", "risk"),
                ("Lulus / Aktif", f"{lulus:,} / {aktif:,}", f"{lulus:,} lulus, {aktif:,} aktif", "safe"),
            ]
        )

    render_section_head("Distribusi Status Akademik")
    if DF is not None:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            status_cnt = DF["Status"].map(STATUS_MAP).value_counts()
            warna_status = {
                "Lulus": WARNA["success"],
                "Dropout": WARNA["danger"],
                "Masih Aktif": WARNA["primary"],
            }
            fig_status = go.Figure(
                data=[
                    go.Pie(
                        labels=status_cnt.index,
                        values=status_cnt.values,
                        hole=0.6,
                        marker=dict(
                            colors=[warna_status.get(lbl, WARNA["muted"]) for lbl in status_cnt.index],
                            line=dict(color=WARNA["surface"], width=2),
                        ),
                        textinfo="label+percent",
                        textfont=dict(color=WARNA["text"], size=11),
                        hovertemplate="<b>%{label}</b><br>Jumlah: %{value}<br>Persentase: %{percent}<extra></extra>",
                        sort=False,
                    )
                ]
            )
            style_fig(fig_status, title="Proporsi Status Mahasiswa")
            fig_status.update_layout(
                showlegend=False,
                hovermode="closest",
                annotations=[
                    dict(
                        text="Status<br>Akademik",
                        x=0.5,
                        y=0.5,
                        font=dict(size=12, color=WARNA["muted"]),
                        showarrow=False,
                    )
                ],
            )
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
                data=[
                    go.Bar(
                        x=course_dropout.index.astype(str),
                        y=course_dropout.values,
                        marker_color=WARNA["danger"],
                        marker_line_width=0,
                        hovertemplate="<b>Program Studi %{x}</b><br>Rasio Dropout: %{y:.1%}<extra></extra>",
                    )
                ]
            )
            style_fig(fig_course, title="10 Program Studi dengan Rasio Dropout Tertinggi")
            fig_course.update_layout(
                xaxis_title="Kode program studi",
                yaxis=dict(tickformat=".0%", range=[0, 1]),
            )
            st.plotly_chart(fig_course, use_container_width=True)

    render_section_head("Titik Operasi Model", spaced=True)
    baris = []
    for k in URUTAN_TAHAP:
        t = M["tahap"][k]
        for m in ["sensitif", "seimbang"]:
            u = t["metrik"][m]["uji"]
            baris.append(
                {
                    "Tahap": f"{k}. {pr.TAHAP_NAMA[k]}",
                    "Mode": "Sensitif" if m == "sensitif" else "Seimbang",
                    "Threshold": round(t["threshold"][m], 3),
                    "Recall (uji)": round(u["recall"], 3),
                    "Precision (uji)": round(u["precision"], 3),
                    "Ditandai (%)": round(u["ditandai"], 1),
                    "PR-AUC (uji)": round(t["auc"]["pr_uji"], 3),
                }
            )
    st.dataframe(pd.DataFrame(baris), use_container_width=True, hide_index=True)
    st.caption(
        f"Data uji: n = {M['n_uji']}. Angka tunggal tanpa interval kepercayaan; interval lengkap ada di notebook."
    )

# ======================================================================================
# TAB 2: PREDIKSI MAHASISWA BARU
# ======================================================================================
with tab_prediksi:
    render_section_head(
        "Prediksi Risiko Dropout",
        "Masukkan data mahasiswa untuk mengetahui skor risiko dan rekomendasi tindakan prioritas bimbingan.",
    )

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
    render_section_head(
        "Formulir Data Mahasiswa",
        "Kolom angka berisi nilai contoh. Ganti semua dengan data mahasiswa yang sebenarnya sebelum membaca hasil.",
    )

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

                render_section_head("Hasil Penilaian Risiko", spaced=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Skor Risiko", f"{skor:.2f}")
                m2.metric(f"Threshold ({mode})", f"{ambang:.2f}")
                m3.metric("Prioritas Bimbingan", "Ya" if ya else "Tidak")

                st.markdown(f'<div style="margin-top:0.75rem;">{risiko_badge(skor, ambang)}</div>', unsafe_allow_html=True)

                if ya:
                    st.markdown(
                        '<div class="callout callout-warn">'
                        '<div class="callout-title"><span class="dot dot-risk"></span>Masuk daftar prioritas bimbingan.</div>'
                        '<div class="callout-body">Skor berada di atas threshold. Ini dasar untuk menghubungi mahasiswa, '
                        'bukan kesimpulan bahwa ia akan dropout.</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="callout callout-ok">'
                        '<div class="callout-title"><span class="dot dot-safe"></span>Belum masuk daftar prioritas.</div>'
                        '<div class="callout-body">Skor berada di bawah threshold. Ini bukan jaminan: sebagian dropout '
                        'tidak tertangkap oleh model.</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=skor,
                        domain={"x": [0, 1], "y": [0, 1]},
                        number={"font": {"size": 32, "color": WARNA["text"]}},
                        gauge={
                            "axis": {"range": [None, 1], "tickformat": ".0f", "tickcolor": WARNA["muted"]},
                            "bar": {"color": WARNA["danger"] if ya else WARNA["success"]},
                            "bgcolor": "rgba(0,0,0,0)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, ambang], "color": "rgba(63, 185, 132, 0.12)"},
                                {"range": [ambang, 1], "color": "rgba(224, 90, 90, 0.12)"},
                            ],
                            "threshold": {
                                "line": {"color": WARNA["primary"], "width": 2.5},
                                "value": ambang,
                            },
                        },
                    )
                )
                style_fig(g)
                g.update_layout(height=220, margin=dict(l=12, r=12, t=12, b=12))
                st.plotly_chart(g, use_container_width=True)

                if h["catatan"]:
                    st.markdown(
                        f'<div class="callout callout-info">'
                        f'<div class="callout-title"><span class="dot dot-accent"></span>Perhatian</div>'
                        f'<div class="callout-body">{html.escape(str(h["catatan"]))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.caption(
                    f"Skor {skor:.2f} dari 1,00. Garis threshold di {ambang:.2f}. "
                    "Skor memakai class_weight seimbang sehingga bukan peluang dropout."
                )

                render_section_head(
                    "Faktor yang Menggeser Skor",
                    "Dibaca sebagai hubungan statistik di dalam model, bukan sebab-akibat. Satuannya log-odds.",
                    spaced=True,
                )
                kt = pr.kontribusi(data, tahap, M)
                kt = kt.drop(index="(intersep)")
                naik = kt[kt["sumbangan"] > 0].sort_values("sumbangan", ascending=False).head(5)
                turun = kt[kt["sumbangan"] < 0].sort_values("sumbangan").head(5)
                t1, t2 = st.columns(2)
                t1.markdown("Mendorong skor naik (berisiko)")
                t1.dataframe(naik.round(2), use_container_width=True)
                t2.markdown("Menurunkan skor (pelindung)")
                t2.dataframe(turun.round(2), use_container_width=True)

    # ---- Prediksi massal (CSV) ----
    render_section_head(
        "Prediksi Secara Massal (CSV)",
        "Unggah berkas CSV berisi satu baris per mahasiswa. Kolom wajib disesuaikan dengan tahap yang dipilih.",
        spaced=True,
    )
    wajib = pr.kolom_wajib(M, tahap)
    st.caption(
        f"Tahap aktif: {tahap}. {pr.TAHAP_NAMA[tahap]} : {len(wajib)} kolom wajib. "
        "Pemisah koma atau titik koma keduanya diterima."
    )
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
            render_kpi_grid(
                [
                    ("Baris Diproses", f"{n:,}", "Total data masuk", "neutral"),
                    ("Masuk Prioritas", f"{ya_n:,}", "Di atas threshold", "risk"),
                    ("Belum Prioritas", f"{n - ya_n - tolak:,}", "Di bawah threshold", "safe"),
                    ("Ditolak", f"{tolak:,}", "Perlu periksa catatan", "neutral"),
                ]
            )
            if tolak:
                st.warning(
                    f"{tolak} baris ditolak karena datanya bermasalah. Lihat kolom catatan. "
                    "Nomor baris dihitung dari baris data pertama (tanpa header)."
                )
            if (h["catatan"] != "").sum() - tolak > 0:
                st.info("Beberapa baris diproses dengan peringatan (lihat kolom catatan).")
            tampil = h.assign(_u=h["skor_risiko"].fillna(-1)).sort_values("_u", ascending=False).drop(columns="_u")
            tampil = tampil.rename(
                columns={
                    "skor_risiko": "skor risiko",
                    "prioritas_bimbingan": "prioritas bimbingan",
                    "status_input": "status input",
                }
            )
            st.dataframe(tampil.round({"skor risiko": 3, "ambang": 3}), use_container_width=True)
            keluar = io.StringIO()
            pd.concat([h, mentah], axis=1).to_csv(keluar, index_label="baris")
            st.download_button("Unduh hasil (CSV)", keluar.getvalue(), file_name=f"hasil_tahap_{tahap}.csv", mime="text/csv")

# ======================================================================================
# TAB 3: EKSPLORASI DATA
# ======================================================================================
with tab_data:
    render_section_head(
        "Eksplorasi Data Mahasiswa",
        "Tabel data mentah yang digunakan pelatihan model. Gunakan filter untuk menyaring baris.",
    )
    if DF is not None:
        f1, f2, f3 = st.columns(3)
        with f1:
            status_pilihan = st.multiselect(
                "Filter status akademik", sorted(DF["Status"].unique()), default=sorted(DF["Status"].unique())
            )
        with f2:
            course_pilihan = st.multiselect(
                "Filter program studi", sorted(DF["Course"].unique()), default=sorted(DF["Course"].unique())[:5]
            )
        with f3:
            usia_range = st.slider(
                "Rentang usia saat masuk",
                int(DF["Age_at_enrollment"].min()),
                int(DF["Age_at_enrollment"].max()),
                (int(DF["Age_at_enrollment"].min()), int(DF["Age_at_enrollment"].max())),
            )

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
