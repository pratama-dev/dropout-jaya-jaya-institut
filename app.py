"""Prototype Streamlit: daftar prioritas bimbingan untuk mencegah dropout (Jaya Jaya Institut)."""
import io

import pandas as pd
import streamlit as st

import prediction as pr

st.set_page_config(page_title="Deteksi Dini Dropout - Jaya Jaya Institut", page_icon="🎓", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1150px;}
    div[data-testid="stMetricValue"] {font-size: 1.9rem;}
    .kotak {border-radius: 8px; padding: 0.9rem 1.1rem; margin: 0.4rem 0 0.8rem 0;}
    .kotak-ya {background: #fdecea; border-left: 6px solid #d32f2f;}
    .kotak-tidak {background: #e8f5e9; border-left: 6px solid #2e7d32;}
    </style>
    """,
    unsafe_allow_html=True,
)

PILIH = "— pilih —"
URUTAN_TAHAP = ["A", "B", "C"]
KETERANGAN_TAHAP = {
    "A": "Data saat masuk saja. Paling dini, tetapi paling lemah.",
    "B": "Ditambah hasil semester 1. Keseimbangan terbaik untuk deteksi dini.",
    "C": "Ditambah hasil semester 2. Paling akurat, tetapi sebagian sinyalnya muncul setelah mahasiswa mulai berhenti.",
}


@st.cache_resource(show_spinner=False)
def muat():
    return pr.muat_model()


def pct(x):
    return f"{x * 100:.0f}%" if x <= 1 else f"{x:.0f}%"


try:
    M = muat()
except Exception as e:  # file model hilang atau rusak
    st.error(f"Model tidak bisa dimuat: {e}")
    st.stop()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan")
    tahap = st.radio(
        "Data yang sudah tersedia",
        URUTAN_TAHAP,
        index=1,
        format_func=lambda k: f"{k}. {pr.TAHAP_NAMA[k]}",
        help="Pilih tahap sesuai data akademik yang sudah ada. Tiap tahap memakai model sendiri.",
    )
    st.caption(KETERANGAN_TAHAP[tahap])
    mode = st.radio(
        "Mode penandaan",
        list(pr.MODE_NAMA),
        format_func=lambda m: "Sensitif (default)" if m == "sensitif" else "Seimbang",
        help="Sensitif menangkap lebih banyak calon dropout tetapi menandai lebih banyak mahasiswa. "
             "Seimbang menandai lebih sedikit, dengan lebih banyak dropout terlewat.",
    )
    info = M["tahap"][tahap]
    uji = info["metrik"][mode]["uji"]
    st.markdown(
        f"**Pada data uji** (n = {M['n_uji']}, tahap {tahap}, mode {mode}):\n\n"
        f"- {pct(uji['recall'])} dari mahasiswa yang akhirnya dropout tertangkap\n"
        f"- {pct(uji['precision'])} dari yang ditandai benar-benar dropout\n"
        f"- {uji['ditandai']:.0f}% mahasiswa ditandai"
    )
    st.caption("Angka ini dari 885 mahasiswa yang tidak dipakai melatih model. Interval kepercayaannya lebar (lihat notebook).")

st.title("🎓 Deteksi dini risiko dropout")
st.write(
    "Prototype ini membantu staf Jaya Jaya Institut menyusun **daftar prioritas bimbingan**. "
    "Model membaca data mahasiswa dan memberi *skor risiko*. Skor ini bukan peluang dropout, dan bukan keputusan: "
    "ia hanya mengurutkan siapa yang sebaiknya didekati lebih dulu."
)

tab_satu, tab_banyak, tab_tentang = st.tabs(["Satu mahasiswa", "Banyak mahasiswa (CSV)", "Tentang model"])


# ----------------------------------------------------------------------------- helper form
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
    st.markdown(f"**{judul}**")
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


# ----------------------------------------------------------------------------- tab 1
with tab_satu:
    st.info(
        "Kolom pilihan harus diisi sendiri. Kolom angka berisi **nilai contoh** supaya formulir tidak kosong: "
        "ganti semuanya dengan data mahasiswa yang sebenarnya sebelum membaca hasil.",
        icon="ℹ️",
    )
    with st.form("form_mahasiswa"):
        st.subheader("1. Pendaftaran")
        c1, c2 = st.columns(2)
        with c1:
            course = pilih_kode("Program studi", "Course", "course")
            app_mode = pilih_kode("Jalur pendaftaran", "Application_mode", "app_mode")
            marital = pilih_kode("Status pernikahan", "Marital_status", "marital")
            prev_q = pilih_kode("Kualifikasi sebelumnya", "Previous_qualification", "prev_q")
            siang = pilih_ya_tidak("Kelas siang atau malam", "siang", ya="Siang", tidak="Malam")
        with c2:
            nilai_prev = st.number_input("Nilai kualifikasi sebelumnya (0 sampai 200)", 0.0, 200.0, 130.0, 0.1)
            nilai_masuk = st.number_input("Nilai masuk (0 sampai 200)", 0.0, 200.0, 127.0, 0.1)
            urutan = st.number_input("Urutan pilihan saat mendaftar (0 = pilihan pertama, 9 = terakhir)", 0, 9, 1)
            usia = st.number_input("Usia saat masuk (tahun)", 15, 100, 20)
            perantau = pilih_ya_tidak("Mahasiswa perantau (displaced)", "perantau")
            khusus = pilih_ya_tidak("Kebutuhan pendidikan khusus", "khusus")
            intl = pilih_ya_tidak("Mahasiswa internasional", "intl")

        st.subheader("2. Keuangan")
        k1, k2, k3 = st.columns(3)
        with k1:
            debtor = pilih_ya_tidak("Memiliki tunggakan (debtor)", "debtor")
        with k2:
            lunas = pilih_ya_tidak("Biaya kuliah lunas", "lunas")
        with k3:
            beasiswa = pilih_ya_tidak("Penerima beasiswa", "beasiswa")

        with st.expander("3. Latar belakang orang tua (kode dari kamus data)"):
            st.caption("Kamus data hanya memberi daftar panjang tanpa penjelasan di berkas yang kami punya, jadi kodenya ditampilkan apa adanya.")
            o1, o2 = st.columns(2)
            with o1:
                q_ibu = pilih_kode("Kualifikasi ibu", "Mothers_qualification", "q_ibu", False)
                q_ayah = pilih_kode("Kualifikasi ayah", "Fathers_qualification", "q_ayah", False)
            with o2:
                k_ibu = pilih_kode("Pekerjaan ibu", "Mothers_occupation", "k_ibu", False)
                k_ayah = pilih_kode("Pekerjaan ayah", "Fathers_occupation", "k_ayah", False)

        semester = {}
        if tahap in ("B", "C"):
            st.subheader("4. Hasil akademik")
            semester.update(kolom_semester("1st", "Semester 1"))
        if tahap == "C":
            semester.update(kolom_semester("2nd", "Semester 2"))

        kirim = st.form_submit_button("Hitung skor risiko", type="primary")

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
                st.subheader("Hasil")
                m1, m2, m3 = st.columns(3)
                m1.metric("Skor risiko", f"{h['skor_risiko']:.2f}")
                m2.metric(f"Threshold ({mode})", f"{h['ambang']:.2f}")
                m3.metric("Prioritas bimbingan", "Ya" if ya else "Tidak")
                if ya:
                    st.markdown(
                        '<div class="kotak kotak-ya"><b>Masuk daftar prioritas bimbingan.</b> Skor berada di atas threshold. '
                        "Ini alasan untuk menghubungi mahasiswa, bukan kesimpulan bahwa ia akan dropout.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="kotak kotak-tidak"><b>Belum masuk daftar prioritas.</b> Skor berada di bawah threshold. '
                        "Ini bukan jaminan: sebagian dropout tidak tertangkap oleh model.</div>",
                        unsafe_allow_html=True,
                    )
                if h["catatan"]:
                    st.warning("Perhatian: " + h["catatan"])
                st.progress(float(min(max(h["skor_risiko"], 0.0), 1.0)))
                st.caption(f"Skor {h['skor_risiko']:.2f} dari 1,00. Garis threshold di {h['ambang']:.2f}. "
                           "Skor memakai class_weight seimbang sehingga bukan peluang.")

                kt = pr.kontribusi(data, tahap, M)
                kt = kt.drop(index="(intersep)")
                naik = kt[kt["sumbangan"] > 0].sort_values("sumbangan", ascending=False).head(5)
                turun = kt[kt["sumbangan"] < 0].sort_values("sumbangan").head(5)
                st.markdown("**Faktor yang paling menggeser skor mahasiswa ini**")
                st.caption("Dibaca sebagai hubungan di dalam model, bukan sebab-akibat. Satuannya log-odds; kolom kategori dijumlahkan per kolom.")
                t1, t2 = st.columns(2)
                t1.markdown("Mendorong skor naik")
                t1.dataframe(naik.round(2), use_container_width=True)
                t2.markdown("Menurunkan skor")
                t2.dataframe(turun.round(2), use_container_width=True)

# ----------------------------------------------------------------------------- tab 2
with tab_banyak:
    wajib = pr.kolom_wajib(M, tahap)
    st.write(
        f"Unggah CSV berisi satu baris per mahasiswa. Tahap yang dipilih: **{tahap}. {pr.TAHAP_NAMA[tahap]}**, "
        f"dengan {len(wajib)} kolom wajib. Pemisah koma atau titik koma keduanya diterima. "
        "Kolom lain (misalnya `Status` atau `Gender`) diabaikan."
    )
    st.download_button("Unduh templat CSV (hanya nama kolom)", ",".join(wajib) + "\n", file_name=f"templat_tahap_{tahap}.csv", mime="text/csv")
    berkas = st.file_uploader("Berkas CSV", type=["csv"])
    if berkas is not None:
        try:
            mentah = pr.baca_csv(berkas)
            mentah.index = range(1, len(mentah) + 1)
            h = pr.prediksi(mentah, tahap, mode, M, strict=False)
        except pr.InputError as e:
            st.error(f"Berkas tidak bisa diproses: {e}")
        except Exception as e:  # CSV rusak atau tidak terbaca
            st.error(f"Berkas tidak bisa dibaca sebagai CSV: {e}")
        else:
            n = len(h)
            ya = int((h["prioritas_bimbingan"] == "Ya").sum())
            tolak = int((h["status_input"] == "ditolak").sum())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Baris", n)
            c2.metric("Masuk prioritas", ya)
            c3.metric("Belum prioritas", n - ya - tolak)
            c4.metric("Ditolak", tolak)
            if tolak:
                st.warning(f"{tolak} baris ditolak karena datanya bermasalah. Lihat kolom catatan. Nomor baris dihitung dari baris data pertama (tanpa header).")
            if (h["catatan"] != "").sum() - tolak > 0:
                st.info("Beberapa baris diproses dengan peringatan (lihat kolom catatan).")
            tampil = h.assign(_u=h["skor_risiko"].fillna(-1)).sort_values("_u", ascending=False).drop(columns="_u")
            tampil = tampil.rename(columns={"skor_risiko": "skor risiko", "prioritas_bimbingan": "prioritas bimbingan", "status_input": "status input"})
            st.dataframe(tampil.round({"skor risiko": 3, "ambang": 3}), use_container_width=True)
            keluar = io.StringIO()
            pd.concat([h, mentah], axis=1).to_csv(keluar, index_label="baris")
            st.download_button("Unduh hasil (CSV)", keluar.getvalue(), file_name=f"hasil_tahap_{tahap}.csv", mime="text/csv")

# ----------------------------------------------------------------------------- tab 3
with tab_tentang:
    st.subheader("Cara kerja singkat")
    st.write(
        f"Model dilatih pada {M['n_latih']:,} mahasiswa ({M['n_dropout_latih']:,} dropout) dan diuji satu kali pada {M['n_uji']} mahasiswa lain. "
        "Setiap tahap memakai Logistic Regression dengan pembobotan kelas. Threshold dipilih dari prediksi cross-validation pada data latih, "
        "bukan dari data uji. Jenis kelamin tidak dipakai sebagai input."
    )
    baris = []
    for k in URUTAN_TAHAP:
        t = M["tahap"][k]
        for m in ["sensitif", "seimbang"]:
            u = t["metrik"][m]["uji"]
            baris.append({"tahap": f"{k}. {pr.TAHAP_NAMA[k]}", "mode": m, "threshold": round(t["threshold"][m], 3),
                          "recall (data uji)": round(u["recall"], 3), "precision (data uji)": round(u["precision"], 3),
                          "mahasiswa ditandai (%)": round(u["ditandai"], 1), "PR-AUC uji": round(t["auc"]["pr_uji"], 3)})
    st.dataframe(pd.DataFrame(baris), use_container_width=True, hide_index=True)
    st.caption(f"Data uji: n = {M['n_uji']}. Angka tunggal tanpa interval kepercayaan; interval lengkap ada di notebook.")
    st.subheader("Batasan yang perlu diingat")
    st.markdown(
        "- Skor risiko bukan peluang dan bukan vonis. Gunakan untuk menentukan siapa yang didekati lebih dulu.\n"
        "- Faktor yang ditampilkan adalah hubungan statistik, bukan sebab-akibat. Menurunkan tunggakan tidak otomatis menurunkan risiko dropout.\n"
        "- Mahasiswa berstatus *Enrolled* di data dihitung bukan-dropout. Sebagian dari mereka mungkin dropout kelak, jadi sebagian \"salah tandai\" bisa jadi benar.\n"
        "- Model belum diuji pada angkatan lain atau institusi lain, dan tidak memakai faktor yang tidak ada di data (misalnya masalah pribadi).\n"
        "- Tahap A (saat masuk) menandai banyak mahasiswa dengan ketepatan rendah, jadi lebih cocok sebagai peringatan awal daripada daftar kerja.\n"
        "- Kelompok kecil, misalnya mahasiswa tanpa mata kuliah di kedua semester, terlalu sedikit untuk disimpulkan."
    )
    st.subheader("Titik operasi yang tersedia")
    st.write(
        "**Sensitif** (threshold F2) memberi bobot dua kali lipat pada recall. **Seimbang** (threshold F1) menimbang recall dan precision sama. "
        "Mana yang tepat bergantung pada jumlah konselor yang tersedia, dan itu keputusan institut."
    )
