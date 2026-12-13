"""Prediksi risiko dropout mahasiswa Jaya Jaya Institut.

Modul ini dipakai oleh app.py (Streamlit) dan bisa dipanggil langsung:

    python prediction.py data_mahasiswa.csv --tahap B --mode sensitif

Yang dilakukan modul ini:
1. memuat satu file model (tiga pipeline, daftar fitur, dua threshold),
2. memeriksa input (kolom hilang, nilai kosong, bukan angka, kode kategori asing,
   nilai mustahil), lalu
3. menghitung skor risiko dan menandai mahasiswa yang perlu diprioritaskan.

Catatan penting: skor adalah keluaran model dengan class_weight="balanced",
jadi BUKAN peluang dropout. Skor hanya dipakai untuk mengurutkan dan dibandingkan
dengan threshold.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "model" / "model_dropout.joblib"

TAHAP_NAMA = {
    "A": "Saat masuk",
    "B": "Sampai semester 1",
    "C": "Sampai semester 2",
}
MODE_NAMA = {
    "sensitif": "Sensitif (threshold F2): lebih banyak dropout tertangkap, lebih banyak yang ditandai",
    "seimbang": "Seimbang (threshold F1): lebih sedikit yang ditandai, lebih banyak dropout terlewat",
}

KATEGORI = ["Course", "Application_mode", "Marital_status", "Previous_qualification",
            "Mothers_qualification", "Fathers_qualification", "Mothers_occupation", "Fathers_occupation"]
BINER = ["Daytime_evening_attendance", "Displaced", "Educational_special_needs", "Debtor",
         "Tuition_fees_up_to_date", "Scholarship_holder", "International"]  # Gender sengaja tidak dipakai
NUMERIK_MASUK = ["Application_order", "Previous_qualification_grade", "Admission_grade", "Age_at_enrollment"]
SEMESTER = ["credited", "enrolled", "evaluations", "approved", "grade", "without_evaluations"]
KATEGORI_KETAT = ["Course", "Application_mode", "Marital_status", "Previous_qualification"]  # kode asing = ditolak
TURUNAN = ["Tanpa_MK_1st_sem", "Approval_rate_1st_sem", "Tanpa_MK_2nd_sem", "Approval_rate_2nd_sem"]

LABEL_FITUR = {
    "Course": "Program studi", "Application_mode": "Jalur pendaftaran",
    "Marital_status": "Status pernikahan", "Previous_qualification": "Kualifikasi sebelumnya",
    "Mothers_qualification": "Kualifikasi ibu", "Fathers_qualification": "Kualifikasi ayah",
    "Mothers_occupation": "Pekerjaan ibu", "Fathers_occupation": "Pekerjaan ayah",
    "Daytime_evening_attendance": "Kelas siang (1) atau malam (0)", "Displaced": "Mahasiswa perantau",
    "Educational_special_needs": "Kebutuhan pendidikan khusus", "Debtor": "Memiliki tunggakan",
    "Tuition_fees_up_to_date": "Biaya kuliah lunas", "Scholarship_holder": "Penerima beasiswa",
    "International": "Mahasiswa internasional", "Application_order": "Urutan pilihan saat mendaftar",
    "Previous_qualification_grade": "Nilai kualifikasi sebelumnya", "Admission_grade": "Nilai masuk",
    "Age_at_enrollment": "Usia saat masuk",
}
_NAMA_SEM = {"credited": "MK diakui", "enrolled": "MK diambil", "evaluations": "evaluasi diikuti",
             "approved": "MK lulus", "grade": "rata-rata nilai", "without_evaluations": "MK tanpa evaluasi"}
for _s, _n in [("1st", "Semester 1"), ("2nd", "Semester 2")]:
    for _k, _v in _NAMA_SEM.items():
        LABEL_FITUR[f"Curricular_units_{_s}_sem_{_k}"] = f"{_n}: {_v}"
    LABEL_FITUR[f"Tanpa_MK_{_s}_sem"] = f"{_n}: tidak mengambil MK"
    LABEL_FITUR[f"Approval_rate_{_s}_sem"] = f"{_n}: tingkat kelulusan MK"


class InputError(ValueError):
    """Input tidak lolos pemeriksaan. Pesan berisi alasan yang bisa dibaca staf."""


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def muat_model(path=None) -> dict:
    """Memuat file model dan memastikan isinya lengkap."""
    path = Path(path) if path else MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {path}")
    bundle = joblib.load(path)
    for kunci in ["tahap", "kategori_dikenal", "rentang_latih", "library", "label_kode"]:
        if kunci not in bundle:
            raise ValueError(f"File model tidak lengkap: kunci '{kunci}' tidak ada")
    import sklearn
    if bundle["library"]["scikit-learn"] != sklearn.__version__:
        warnings.warn(
            f"Model dilatih dengan scikit-learn {bundle['library']['scikit-learn']}, "
            f"sedangkan yang terpasang {sklearn.__version__}. Hasil bisa berbeda atau gagal dimuat.")
    return bundle


def tambah_fitur(d: pd.DataFrame, tahap: str) -> pd.DataFrame:
    """Fitur turunan, rumus sama persis dengan notebook (bagian Data Preparation)."""
    d = d.copy()
    semester = ["1st"] if tahap == "B" else (["1st", "2nd"] if tahap == "C" else [])
    for s in semester:
        p = f"Curricular_units_{s}_sem_"
        diambil = d[p + "enrolled"]
        d[f"Tanpa_MK_{s}_sem"] = (diambil == 0).astype(int)
        d[f"Approval_rate_{s}_sem"] = np.where(diambil > 0, d[p + "approved"] / diambil.where(diambil > 0, 1), 0.0)
    return d


def kolom_wajib(bundle: dict, tahap: str) -> list:
    _cek_tahap(bundle, tahap)
    return list(bundle["tahap"][tahap]["input_wajib"])


def _cek_tahap(bundle: dict, tahap: str) -> None:
    if tahap not in bundle["tahap"]:
        raise InputError(f"Tahap '{tahap}' tidak dikenal. Pilihan: {', '.join(bundle['tahap'])}")


# --------------------------------------------------------------------------------------
# Validasi
# --------------------------------------------------------------------------------------
def periksa(df: pd.DataFrame, tahap: str, bundle: dict):
    """Memeriksa data mentah. Mengembalikan (data_numerik, galat, peringatan).

    galat dan peringatan adalah list (satu elemen per baris) berisi daftar pesan.
    Baris dengan galat tidak akan diprediksi. Peringatan hanya memberi tahu.
    Kegagalan struktur (kolom hilang, data kosong) langsung melempar InputError.
    """
    _cek_tahap(bundle, tahap)
    if not isinstance(df, pd.DataFrame):
        raise InputError("Input harus berupa tabel (DataFrame).")
    if len(df) == 0:
        raise InputError("Tidak ada baris data.")
    wajib = bundle["tahap"][tahap]["input_wajib"]
    hilang = [c for c in wajib if c not in df.columns]
    if hilang:
        raise InputError(f"Kolom wajib untuk tahap {tahap} ({TAHAP_NAMA[tahap]}) tidak ada: {', '.join(hilang)}")
    kembar = [c for c in wajib if list(df.columns).count(c) > 1]
    if kembar:
        raise InputError(f"Nama kolom ganda: {', '.join(sorted(set(kembar)))}")

    n = len(df)
    galat = [[] for _ in range(n)]
    peringatan = [[] for _ in range(n)]

    def catat(daftar, mask, pesan):
        for i in np.flatnonzero(np.asarray(mask)):
            daftar[i].append(pesan)

    X = pd.DataFrame(index=df.index)
    for c in wajib:
        mentah = df[c]
        kosong = (mentah.isna() | mentah.astype(str).str.strip().eq("")).to_numpy()
        angka = pd.to_numeric(mentah, errors="coerce")
        bukan_angka = (~kosong) & angka.isna().to_numpy()
        tak_hingga = np.isinf(angka.to_numpy(dtype=float))
        catat(galat, kosong, f"{c}: nilai kosong")
        catat(galat, bukan_angka, f"{c}: bukan angka")
        catat(galat, tak_hingga, f"{c}: nilai tidak terbatas")
        X[c] = angka.astype(float)

    ok = lambda c: X[c].notna().to_numpy() & np.isfinite(X[c].to_numpy())  # noqa: E731
    bulat = KATEGORI + BINER + ["Application_order", "Age_at_enrollment"] + [
        c for c in wajib if c.startswith("Curricular_units_") and not c.endswith("_grade")]
    for c in wajib:
        v = X[c].to_numpy()
        if c in bulat:
            catat(galat, ok(c) & (np.mod(np.nan_to_num(v), 1) != 0), f"{c}: harus bilangan bulat")

    for c in KATEGORI:
        v = X[c].to_numpy()
        catat(galat, ok(c) & (v < 0), f"{c}: kode tidak boleh negatif")
        asing = ok(c) & (v >= 0) & ~X[c].isin(set(bundle["kategori_dikenal"][c])).to_numpy()
        for i in np.flatnonzero(asing):
            if c in KATEGORI_KETAT:   # kamus data lengkap: kode di luar daftar pasti salah ketik
                galat[i].append(f"{c}: kode {X[c].iloc[i]:g} tidak dikenal (tidak ada di data latih)")
            else:                      # kualifikasi/pekerjaan orang tua: daftar panjang, kode jarang wajar ada
                peringatan[i].append(f"{c}: kode {X[c].iloc[i]:g} tidak ada di data latih, diperlakukan sebagai kategori jarang")

    for c in BINER:
        catat(galat, ok(c) & ~X[c].isin([0, 1]).to_numpy(), f"{c}: harus 0 atau 1")

    batas = {"Application_order": (0, 9), "Previous_qualification_grade": (0, 200),
             "Admission_grade": (0, 200), "Age_at_enrollment": (15, 100)}
    for s in ["1st", "2nd"]:
        batas[f"Curricular_units_{s}_sem_grade"] = (0, 20)
        for k in ["credited", "enrolled", "evaluations", "approved", "without_evaluations"]:
            batas[f"Curricular_units_{s}_sem_{k}"] = (0, 100)
    for c, (lo, hi) in batas.items():
        if c in wajib:
            v = X[c].to_numpy()
            catat(galat, ok(c) & ((v < lo) | (v > hi)), f"{c}: di luar rentang yang masuk akal ({lo} sampai {hi})")

    semester = [s for s, t in [("1st", "BC"), ("2nd", "C")] if tahap in t]
    for s in semester:
        sn = "1" if s == "1st" else "2"
        p = f"Curricular_units_{s}_sem_"
        diambil, evaluasi, lulus, nilai, tanpa_eval = (X[p + k].to_numpy() for k in
                                                       ["enrolled", "evaluations", "approved", "grade", "without_evaluations"])
        semua = np.all([ok(p + k) for k in ["enrolled", "evaluations", "approved", "grade", "without_evaluations"]], axis=0)
        catat(galat, semua & (lulus > diambil), f"Semester {sn}: MK lulus lebih banyak dari MK diambil, tidak mungkin")
        catat(galat, semua & (lulus > evaluasi), f"Semester {sn}: MK lulus lebih banyak dari evaluasi diikuti, tidak mungkin")
        catat(peringatan, semua & (tanpa_eval > diambil), f"Semester {sn}: MK tanpa evaluasi lebih banyak dari MK diambil (data tidak lazim)")
        catat(peringatan, semua & (diambil == 0) & ((evaluasi > 0) | (nilai > 0) | (lulus > 0)),
              f"Semester {sn}: tidak mengambil MK tetapi ada evaluasi/nilai/kelulusan (data tidak lazim)")

    for c in wajib:
        if c in KATEGORI or c in BINER:
            continue
        lo, hi = bundle["rentang_latih"][c]
        v = X[c].to_numpy()
        luar = ok(c) & ((v < lo) | (v > hi))
        catat(peringatan, luar, f"{c}: di luar rentang data latih ({lo:g} sampai {hi:g}), prediksi kurang dapat diandalkan")

    return X, galat, peringatan


# --------------------------------------------------------------------------------------
# Prediksi
# --------------------------------------------------------------------------------------
def prediksi(df: pd.DataFrame, tahap: str, mode: str = "sensitif", bundle: dict | None = None,
             strict: bool = False) -> pd.DataFrame:
    """Menghitung skor risiko dropout.

    strict=False : baris bermasalah ditolak (skor kosong, alasan di kolom 'catatan'), baris lain tetap diproses.
    strict=True  : jika ada satu saja baris bermasalah, langsung melempar InputError.
    Kolom tambahan di input (misalnya Status atau Gender) diabaikan.
    """
    bundle = bundle or muat_model()
    if mode not in MODE_NAMA:
        raise InputError(f"Mode '{mode}' tidak dikenal. Pilihan: {', '.join(MODE_NAMA)}")
    X, galat, peringatan = periksa(df, tahap, bundle)
    if strict and any(galat):
        pesan = [f"baris {df.index[i]}: " + "; ".join(g) for i, g in enumerate(galat) if g]
        raise InputError(" | ".join(pesan[:10]) + (f" | ... dan {len(pesan) - 10} baris lain" if len(pesan) > 10 else ""))

    info = bundle["tahap"][tahap]
    ambang = info["threshold"][mode]
    valid = np.array([not g for g in galat])
    hasil = pd.DataFrame({"skor_risiko": np.nan, "ambang": ambang, "prioritas_bimbingan": "Ditolak",
                          "status_input": np.where(valid, "valid", "ditolak"), "catatan": ""}, index=df.index)
    if valid.any():
        Xv = tambah_fitur(X.loc[valid], tahap)
        for c in KATEGORI + BINER + ["Application_order", "Age_at_enrollment"]:
            if c in Xv:
                Xv[c] = Xv[c].astype(int)
        skor = info["pipeline"].predict_proba(Xv[info["fitur_model"]])[:, 1]
        hasil.loc[valid, "skor_risiko"] = skor
        hasil.loc[valid, "prioritas_bimbingan"] = np.where(skor >= ambang, "Ya", "Tidak")
    for i in range(len(df)):
        pesan = galat[i] if galat[i] else peringatan[i]
        hasil.iloc[i, hasil.columns.get_loc("catatan")] = "; ".join(pesan)
    return hasil


def kontribusi(baris: pd.DataFrame, tahap: str, bundle: dict | None = None) -> pd.DataFrame:
    """Sumbangan tiap fitur pada skor satu mahasiswa (koefisien x nilai terstandar, dalam log-odds).

    Ini gambaran hubungan di model, bukan sebab-akibat. Fitur kategori dijumlahkan per kolom asal.
    Jumlah seluruh sumbangan ditambah 'intersep' sama dengan keluaran decision_function model.
    """
    bundle = bundle or muat_model()
    if len(baris) != 1:
        raise InputError("kontribusi() hanya untuk satu baris.")
    X, galat, _ = periksa(baris, tahap, bundle)
    if galat[0]:
        raise InputError("; ".join(galat[0]))
    info = bundle["tahap"][tahap]
    Xv = tambah_fitur(X, tahap)
    for c in KATEGORI + BINER + ["Application_order", "Age_at_enrollment"]:
        if c in Xv:
            Xv[c] = Xv[c].astype(int)
    pipe = info["pipeline"]
    z = pipe.named_steps["pre"].transform(Xv[info["fitur_model"]])[0]
    nama = pipe.named_steps["pre"].get_feature_names_out()
    koef = pipe.named_steps["clf"].coef_[0]
    asal = []
    for n_ in nama:
        grup, _, sisa = n_.partition("__")
        asal.append(next((k for k in KATEGORI if sisa == k or sisa.startswith(k + "_")), sisa) if grup == "kategori" else sisa)
    t = pd.DataFrame({"fitur": asal, "sumbangan": koef * z}).groupby("fitur", sort=False)["sumbangan"].sum()
    t = t.rename(index=lambda k: LABEL_FITUR.get(k, k)).rename("sumbangan").to_frame()
    t.loc["(intersep)"] = float(pipe.named_steps["clf"].intercept_[0])
    return t


# --------------------------------------------------------------------------------------
# Baris perintah
# --------------------------------------------------------------------------------------
def baca_csv(sumber) -> pd.DataFrame:
    """Membaca CSV dengan pemisah koma atau titik koma, termasuk berkas dengan BOM."""
    return pd.read_csv(sumber, sep=None, engine="python", encoding="utf-8-sig")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prediksi risiko dropout dari berkas CSV.")
    ap.add_argument("csv", help="berkas CSV data mahasiswa")
    ap.add_argument("--tahap", choices=list(TAHAP_NAMA), default="B", help="A saat masuk, B sampai semester 1, C sampai semester 2")
    ap.add_argument("--mode", choices=list(MODE_NAMA), default="sensitif")
    ap.add_argument("--keluar", help="berkas CSV hasil (opsional)")
    a = ap.parse_args(argv)
    try:
        hasil = prediksi(baca_csv(a.csv), a.tahap, a.mode)
    except (InputError, FileNotFoundError) as e:
        print(f"GAGAL: {e}", file=sys.stderr)
        return 1
    print(hasil["prioritas_bimbingan"].value_counts().to_string())
    if a.keluar:
        hasil.to_csv(a.keluar, index=True, index_label="baris")
        print(f"Hasil ditulis ke {a.keluar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
