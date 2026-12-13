"""Uji otomatis untuk prediction.py. Jalankan: python uji_prediction.py

Hanya memakai library di requirements.txt (tanpa pytest). Berhenti dengan kode 1 jika ada uji yang gagal.
"""
import os
import sys
import tempfile
import traceback
import warnings

import numpy as np
import pandas as pd

import prediction as pr

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "data.csv")
M = pr.muat_model()
df = pd.read_csv(DATA, sep=";", encoding="utf-8-sig")
HASIL = []


def uji(fungsi):
    try:
        fungsi()
        HASIL.append((fungsi.__name__, True, ""))
    except Exception:  # noqa: BLE001
        HASIL.append((fungsi.__name__, False, traceback.format_exc(limit=3)))
    return fungsi


def tolak(data, tahap="B", mode="sensitif", potongan=None):
    """Harus melempar InputError; pesan harus memuat 'potongan' jika diberikan."""
    try:
        pr.prediksi(data, tahap, mode, M, strict=True)
    except pr.InputError as e:
        if potongan:
            assert potongan in str(e), f"pesan tidak memuat '{potongan}': {e}"
        return str(e)
    raise AssertionError("seharusnya ditolak, tetapi diproses")


def satu(**ubah):
    x = df.iloc[[100]].copy()
    for k, v in ubah.items():
        x[k] = v
    return x


@uji
def model_lengkap():
    assert set(M["tahap"]) == {"A", "B", "C"}
    for kode, t in M["tahap"].items():
        assert "Gender" not in t["fitur_model"], "Gender tidak boleh jadi input model"
        assert set(t["input_wajib"]) <= set(t["fitur_model"])
        assert 0 < t["threshold"]["sensitif"] < t["threshold"]["seimbang"] < 1, "threshold F1 harus lebih tinggi dari F2"
    assert [len(M["tahap"][k]["input_wajib"]) for k in "ABC"] == [19, 25, 31]
    assert [len(M["tahap"][k]["fitur_model"]) for k in "ABC"] == [19, 27, 35]


@uji
def seluruh_data_diproses_dan_cocok_dengan_pipeline():
    for kode in "ABC":
        t = M["tahap"][kode]
        h = pr.prediksi(df, kode, "sensitif", M)
        assert (h["status_input"] == "valid").all(), f"tahap {kode}: ada baris ditolak: {h[h.status_input != 'valid'].catatan.head().tolist()}"
        # hitung langsung dengan rumus sendiri (tanpa lewat validasi)
        X = df[t["input_wajib"]].astype(float).copy()
        for s in (["1st"] if kode == "B" else ["1st", "2nd"] if kode == "C" else []):
            p = f"Curricular_units_{s}_sem_"
            X[f"Tanpa_MK_{s}_sem"] = (X[p + "enrolled"] == 0).astype(int)
            X[f"Approval_rate_{s}_sem"] = np.where(X[p + "enrolled"] > 0, X[p + "approved"] / X[p + "enrolled"].replace(0, 1), 0.0)
        langsung = t["pipeline"].predict_proba(X[t["fitur_model"]])[:, 1]
        assert np.allclose(h["skor_risiko"].to_numpy(), langsung, atol=1e-12, rtol=0)
        assert ((h["prioritas_bimbingan"] == "Ya").to_numpy() == (langsung >= t["threshold"]["sensitif"])).all()
        assert h["skor_risiko"].between(0, 1).all()


@uji
def mode_seimbang_menandai_lebih_sedikit():
    for kode in "ABC":
        a = (pr.prediksi(df, kode, "sensitif", M)["prioritas_bimbingan"] == "Ya").sum()
        b = (pr.prediksi(df, kode, "seimbang", M)["prioritas_bimbingan"] == "Ya").sum()
        assert b < a, (kode, a, b)


@uji
def input_tidak_diubah_dan_indeks_dipertahankan():
    x = df.iloc[:6].copy()
    x.index = [10, 20, 30, 40, 50, 60]
    asli = x.copy(deep=True)
    h = pr.prediksi(x, "C", "sensitif", M)
    pd.testing.assert_frame_equal(x, asli)
    assert list(h.index) == [10, 20, 30, 40, 50, 60]


@uji
def csv_titik_koma_dan_koma_sama_hasilnya():
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.csv"), os.path.join(d, "b.csv")
        df.iloc[:50].to_csv(a, sep=";", index=False, encoding="utf-8-sig")
        df.iloc[:50].to_csv(b, sep=",", index=False)
        ha = pr.prediksi(pr.baca_csv(a), "B", "sensitif", M)
        hb = pr.prediksi(pr.baca_csv(b), "B", "sensitif", M)
        assert np.allclose(ha["skor_risiko"], hb["skor_risiko"], atol=1e-12)
        asli = pr.prediksi(df.iloc[:50], "B", "sensitif", M)
        assert np.allclose(ha["skor_risiko"], asli["skor_risiko"], atol=1e-12)


@uji
def tipe_data_teks_diterima_jika_angka():
    angka = satu(Debtor=0, Age_at_enrollment=19)
    teks = angka.astype(object).copy()
    teks["Debtor"] = "0"
    teks["Age_at_enrollment"] = " 19 "
    teks["Admission_grade"] = str(float(angka["Admission_grade"].iloc[0]))
    teks["Course"] = f"{int(angka['Course'].iloc[0])}.0"
    a = pr.prediksi(angka, "B", "sensitif", M, strict=True)["skor_risiko"].iloc[0]
    b = pr.prediksi(teks, "B", "sensitif", M, strict=True)["skor_risiko"].iloc[0]
    assert abs(a - b) < 1e-12, (a, b)
    benar = angka.astype(object).copy()
    benar["Debtor"] = True      # boolean dibaca sebagai 1
    assert pr.prediksi(benar, "B", "sensitif", M, strict=True)["status_input"].iloc[0] == "valid"


@uji
def kolom_hilang():
    m = tolak(satu().drop(columns=["Admission_grade", "Debtor"]), potongan="Admission_grade")
    assert "Debtor" in m


@uji
def tahap_salah_atau_mode_salah():
    tolak(satu()[M["tahap"]["A"]["input_wajib"]], tahap="C", potongan="Curricular_units_1st_sem")
    tolak(satu(), tahap="D", potongan="tidak dikenal")
    tolak(satu(), mode="cepat", potongan="tidak dikenal")


@uji
def tabel_kosong_dan_bukan_tabel():
    tolak(satu().iloc[0:0], potongan="Tidak ada baris")
    tolak([1, 2, 3], potongan="tabel")


@uji
def nilai_kosong_teks_tak_hingga():
    tolak(satu(Debtor=np.nan), potongan="Debtor: nilai kosong")
    tolak(satu(Debtor=None), potongan="nilai kosong")
    tolak(satu(Admission_grade=""), potongan="nilai kosong")
    tolak(satu(Admission_grade="   "), potongan="nilai kosong")
    tolak(satu(Age_at_enrollment="dua puluh"), potongan="bukan angka")
    tolak(satu(Admission_grade=np.inf), potongan="tidak terbatas")
    tolak(satu(Admission_grade=-np.inf), potongan="tidak terbatas")


@uji
def bukan_bilangan_bulat():
    tolak(satu(Age_at_enrollment=20.5), potongan="bilangan bulat")
    tolak(satu(Course=9254.5), potongan="bilangan bulat")
    tolak(satu(Curricular_units_1st_sem_enrolled=5.5), potongan="bilangan bulat")


@uji
def kategori_asing_dan_negatif():
    tolak(satu(Course=9999), potongan="Course: kode 9999 tidak dikenal")
    tolak(satu(Application_mode=999), potongan="Application_mode")
    tolak(satu(Marital_status=0), potongan="Marital_status")
    tolak(satu(Previous_qualification=-1), potongan="negatif")
    tolak(satu(Mothers_occupation=-3), potongan="negatif")


@uji
def kode_nol_pekerjaan_orang_tua_sah():
    h = pr.prediksi(satu(Mothers_occupation=0), "B", "sensitif", M, strict=True)
    assert h["status_input"].iloc[0] == "valid"
    assert (df["Mothers_occupation"] == 0).any() and (df["Fathers_occupation"] == 0).any()


@uji
def kode_orang_tua_asing_hanya_peringatan():
    h = pr.prediksi(satu(Fathers_occupation=99999), "B", "sensitif", M, strict=True)
    assert h["status_input"].iloc[0] == "valid" and "Fathers_occupation" in h["catatan"].iloc[0]


@uji
def biner_dan_rentang():
    tolak(satu(Debtor=2), potongan="harus 0 atau 1")
    tolak(satu(Gender=5, Debtor=-1), potongan="Debtor")
    tolak(satu(Age_at_enrollment=-5), potongan="Age_at_enrollment")
    tolak(satu(Age_at_enrollment=14), potongan="Age_at_enrollment")
    tolak(satu(Age_at_enrollment=101), potongan="Age_at_enrollment")
    tolak(satu(Admission_grade=250), potongan="Admission_grade")
    tolak(satu(Admission_grade=-1), potongan="Admission_grade")
    tolak(satu(Application_order=12), potongan="Application_order")
    tolak(satu(Curricular_units_1st_sem_grade=25), potongan="grade")


@uji
def logika_semester():
    e = int(satu()["Curricular_units_1st_sem_enrolled"].iloc[0])
    tolak(satu(Curricular_units_1st_sem_approved=e + 5), potongan="MK lulus lebih banyak dari MK diambil")
    tolak(satu(Curricular_units_1st_sem_approved=50, Curricular_units_1st_sem_enrolled=60,
               Curricular_units_1st_sem_evaluations=3), potongan="lebih banyak dari evaluasi")
    # semester 2 hanya diperiksa pada tahap C
    x = satu(Curricular_units_2nd_sem_approved=99, Curricular_units_2nd_sem_enrolled=1)
    pr.prediksi(x, "B", "sensitif", M, strict=True)
    tolak(x, tahap="C", potongan="Semester 2")


@uji
def peringatan_tidak_menolak():
    h = pr.prediksi(satu(Age_at_enrollment=85), "B", "sensitif", M, strict=True)
    assert h["status_input"].iloc[0] == "valid" and "di luar rentang data latih" in h["catatan"].iloc[0]
    # tanpa MK tetapi ada evaluasi: tidak lazim, hanya peringatan
    x = satu(Curricular_units_1st_sem_enrolled=0, Curricular_units_1st_sem_approved=0,
             Curricular_units_1st_sem_without_evaluations=0, Curricular_units_1st_sem_evaluations=4)
    h = pr.prediksi(x, "B", "sensitif", M, strict=True)
    assert "tidak lazim" in h["catatan"].iloc[0]


@uji
def banyak_baris_campuran_tidak_saling_mengganggu():
    x = pd.concat([satu(), satu(Course=9999), satu(Age_at_enrollment=30), satu(Debtor=np.nan)]).reset_index(drop=True)
    h = pr.prediksi(x, "B", "sensitif", M, strict=False)
    assert h["status_input"].tolist() == ["valid", "ditolak", "valid", "ditolak"]
    assert h["skor_risiko"].isna().tolist() == [False, True, False, True]
    assert h["prioritas_bimbingan"].tolist()[1] == "Ditolak"
    tunggal = pr.prediksi(x.iloc[[2]], "B", "sensitif", M)["skor_risiko"].iloc[0]
    assert abs(h["skor_risiko"].iloc[2] - tunggal) < 1e-12, "skor satu baris harus sama dengan saat diproses bersama"
    try:
        pr.prediksi(x, "B", "sensitif", M, strict=True)
        raise AssertionError("strict harus melempar galat")
    except pr.InputError as e:
        assert "baris 1" in str(e) and "baris 3" in str(e)


@uji
def semua_baris_ditolak_tidak_error():
    x = pd.concat([satu(Course=9999), satu(Debtor=7)]).reset_index(drop=True)
    h = pr.prediksi(x, "B", "sensitif", M, strict=False)
    assert (h["status_input"] == "ditolak").all() and h["skor_risiko"].isna().all()


@uji
def kontribusi_konsisten_dengan_skor():
    for kode in "ABC":
        for i in [0, 7, 100, 2000, 4000]:
            r = df.iloc[[i]]
            t = pr.kontribusi(r, kode, M)
            p = pr.prediksi(r, kode, "sensitif", M)["skor_risiko"].iloc[0]
            assert abs(t["sumbangan"].sum() - np.log(p / (1 - p))) < 1e-9
    tolak_ = False
    try:
        pr.kontribusi(df.iloc[:2], "B", M)
    except pr.InputError:
        tolak_ = True
    assert tolak_


@uji
def baris_perintah():
    with tempfile.TemporaryDirectory() as d:
        masuk, keluar = os.path.join(d, "m.csv"), os.path.join(d, "k.csv")
        df.iloc[:20].to_csv(masuk, sep=";", index=False)
        assert pr.main([masuk, "--tahap", "B", "--keluar", keluar]) == 0
        hasil = pd.read_csv(keluar)
        assert len(hasil) == 20 and {"skor_risiko", "prioritas_bimbingan"} <= set(hasil.columns)
        df.iloc[:20].drop(columns=["Admission_grade"]).to_csv(masuk, sep=";", index=False)
        assert pr.main([masuk, "--tahap", "B"]) == 1
        assert pr.main([os.path.join(d, "tidak_ada.csv")]) == 1


@uji
def versi_library_tidak_cocok_memberi_peringatan():
    import joblib
    with tempfile.TemporaryDirectory() as d:
        b = joblib.load(pr.MODEL_PATH)
        b["library"]["scikit-learn"] = "0.0.0"
        p = os.path.join(d, "m.joblib")
        joblib.dump(b, p)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pr.muat_model(p)
        assert any("scikit-learn" in str(x.message) for x in w)
    try:
        pr.muat_model("/tidak/ada.joblib")
        raise AssertionError("harus FileNotFoundError")
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    for nama, ok, jejak in HASIL:
        print(("LULUS  " if ok else "GAGAL  ") + nama)
        if not ok:
            print(jejak)
    gagal = sum(not ok for _, ok, _ in HASIL)
    print(f"\n{len(HASIL) - gagal} dari {len(HASIL)} uji lulus.")
    sys.exit(1 if gagal else 0)
