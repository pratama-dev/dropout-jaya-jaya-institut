# Student Dropout Early Detection Dashboard | Jaya Jaya Institut

[![Streamlit App](https://img.shields.io/badge/Live%20App-Streamlit-58A6FF?logo=streamlit&logoColor=white)](https://dropout-jaya-jaya-institut-submission.streamlit.app/)
[![Tableau Public](https://img.shields.io/badge/Tableau%20Public-Dashboard-3FB984?logo=tableau&logoColor=white)](https://public.tableau.com/views/DashboardAttritionJayaJayaMaju/Dashboard1)

**Tautan Cepat:**
- **Live Streamlit App:** [dropout-jaya-jaya-institut-submission.streamlit.app](https://dropout-jaya-jaya-institut-submission.streamlit.app/)
- **Tableau Public Dashboard:** [DashboardAttritionJayaJayaMaju](https://public.tableau.com/views/DashboardAttritionJayaJayaMaju/Dashboard1)

## Ringkasan Proyek

Proyek ini merupakan submission kelas Dicoding **Belajar Penerapan Data Science (kode a590)** untuk menyelesaikan permasalahan retensi mahasiswa di Jaya Jaya Institut menggunakan dataset *Predict students' dropout and academic success* (UCI). Dari **4.424 data mahasiswa**, tercatat **1.421 mahasiswa dropout** dengan rasio dropout **32,1%** (2.209 lulus dan 794 masih aktif).

Aplikasi ini menggabungkan dashboard analitik eksploratif dengan sistem deteksi dini berbasis Machine Learning untuk membantu pembimbing akademik memprioritaskan mahasiswa yang perlu dihubungi lebih awal.

## Metodologi & Evaluasi Model

- **Pendekatan Masalah:** Klasifikasi biner **Dropout (`1`)** melawan **non-Dropout (`Graduate` + `Enrolled` = `0`)**.
- **Pemisahan & Validasi Data:** Pembagian data latih dan data uji **80/20** (`random_state=42`) dengan menjaga data uji 20% terisolasi ketat tanpa *data leakage*. Evaluasi pada data latih menggunakan **5-fold `StratifiedKFold`** (`shuffle=True`, `random_state=42`) dengan stratifikasi pada 3 kelas `Status`.
- **Arsitektur Model:** Logistic Regression dengan `class_weight="balanced"`, dilatih terpisah untuk tiga tahap ketersediaan data akademik.

| Tahap Model | Cakupan Data | PR-AUC (5-Fold CV Latih) | Catatan Operasi |
| :--- | :--- | :---: | :--- |
| **Set A** | Data saat masuk | `0,727` | Paling dini, sinyal paling terbatas |
| **Set B** | Ditambah hasil semester 1 | `0,848` | Keseimbangan terbaik untuk deteksi dini (`precision 0,73` pada `recall 0,80`; `precision 0,56` pada `recall 0,90`) |
| **Set C** | Ditambah hasil semester 2 | `0,880` | Akurasi tertinggi, namun sebagian sinyal muncul terlambat |

## Fitur Utama Aplikasi

Aplikasi Streamlit terbagi menjadi tiga tab analitik utama:

### 1. Ringkasan & Analisis Risiko
- **KPI Ringkasan Institusi:** total mahasiswa, total dropout, rasio dropout, serta jumlah lulus dan aktif.
- **Visualisasi Interaktif (Plotly):** proporsi status akademik (donut chart) dan 10 program studi dengan rasio dropout tertinggi (bar chart).
- **Titik Operasi Model:** tabel ringkasan threshold, recall, precision, persentase mahasiswa ditandai, dan PR-AUC pada data uji per tahap dan mode (`Sensitif` dan `Seimbang`).

### 2. Prediksi Mahasiswa Baru
- **Prediksi Individu Real-time:** formulir terstruktur (pendaftaran, keuangan, latar belakang orang tua, dan performa semester) dengan validasi input ketat.
- **Skor & Indikator Risiko:** skor terhadap threshold aktif, badge status (`High Risk`, `Moderate Risk`, `Low Risk`), gauge visual, serta kontribusi fitur (log-odds) yang menggeser skor.
- **Prediksi Massal (CSV):** unduh templat CSV per tahap, unggah berkas batch, ringkasan KPI hasil pemrosesan, dan unduh hasil prediksi.

### 3. Eksplorasi Data
- Filter interaktif berdasarkan status akademik, program studi, dan rentang usia saat masuk, lengkap dengan ekspor CSV.

## Temuan Utama Analisis

- Rasio dropout keseluruhan mencapai **32,1%** dari 4.424 mahasiswa.
- Performa akademik semester 1 membedakan risiko secara tajam: mahasiswa dengan **0 MK lulus di semester 1** mencatat tingkat dropout **79,4%**, dibanding **13,8%** pada mahasiswa yang lulus **5-6 MK**.
- Indikator keuangan berkorelasi kuat dengan dropout: mahasiswa dengan biaya kuliah **menunggak** mencatat dropout **86,6%** (vs **24,7%** yang lunas), sementara **penerima beasiswa** jauh lebih rendah (**12,2%** vs **38,7%** bukan penerima).

## Keputusan Etis & Keterbatasan

- **Keputusan Etis:** Fitur `Gender` sengaja tidak dimasukkan ke dalam pemodelan untuk menghindari bias berbasis jenis kelamin dalam penentuan prioritas bimbingan.
- **Keterbatasan:**
  - Hubungan antar fitur di dalam analisis dan model bersifat korelasional, bukan sebab-akibat.
  - Beberapa program studi atau subkelompok memiliki ukuran sampel kecil (misalnya `Course 33` hanya berjumlah 12 mahasiswa).
  - Mahasiswa berstatus `Enrolled` belum diketahui hasil akhirnya apakah akan lulus atau dropout.

## Tech Stack & Kompatibilitas

- **Bahasa & Runtime:** Python **3.9 hingga 3.11**
- **Aplikasi Web & Visualisasi:** Streamlit (`1.24.1`), Plotly (`5.18.0`), Matplotlib, Seaborn
- **Pengolahan Data & ML:** `scikit-learn==1.2.2`, `numpy<2`, `pandas<2.3`, `scipy`, `joblib==1.3.1`, `pyarrow<15`

Seluruh versi dependensi tercantum lengkap di `requirements.txt` untuk menjaga kompatibilitas deserialisasi artefak model `joblib` dan reproduktibilitas hasil.

## Preview / Screenshots

### Aplikasi Prediksi & Analitik (Streamlit)
![Dashboard Streamlit](assets/app_streamlit.png)

### Dashboard Eksploratif (Tableau)
![Dashboard Tableau](satrio_budi_pratama_m9Oe-dashboard.png)

## Cara Menjalankan Secara Lokal

1. Clone repositori ini:
   ```bash
   git clone https://github.com/pratama-dev/dropout-jaya-jaya-institut.git
   cd dropout-jaya-jaya-institut
   ```

2. Buat dan aktifkan virtual environment (disarankan Python 3.9 - 3.11):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

5. Buka `http://localhost:8501` di browser.

## Lisensi

Proyek ini disusun untuk keperluan submission dan portofolio data science pada kasus retensi mahasiswa Jaya Jaya Institut.
