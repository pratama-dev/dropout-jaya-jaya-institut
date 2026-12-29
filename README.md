# Student Dropout Early Detection Dashboard | Jaya Jaya Institut

[![Streamlit App](https://img.shields.io/badge/Live%20App-Streamlit-red?logo=streamlit)](https://example.com)
[![Tableau Public](https://img.shields.io/badge/Tableau%20Public-Dashboard-orange?logo=tableau)](https://example.com)

> **Catatan:** Tautan live Streamlit dan Tableau Public di atas adalah placeholder. Ganti dengan URL sebenarnya setelah aplikasi di-deploy dan dashboard Tableau dipublikasikan.

## Ringkasan Proyek

Dashboard analitik akademik untuk deteksi dini risiko dropout mahasiswa di Jaya Jaya Institut. Aplikasi ini membantu staf akademik mengidentifikasi mahasiswa berisiko dropout sehingga bimbingan dapat diberikan tepat waktu sebelum keputusan putus studi diambil.

### Masalah Bisnis

Jaya Jaya Institut menghadapi tantangan retensi mahasiswa. Dari total **4.424 data mahasiswa**, terdapat **1.421 mahasiswa dropout** dengan rasio dropout sekitar **32,1 persen**. Tanpa sistem deteksi dini, staf kesulitan menentukan siapa yang perlu didekati lebih dulu dari sekian banyak mahasiswa.

Aplikasi ini menggunakan model Machine Learning (Logistic Regression dengan pembobotan kelas) yang dilatih pada data historis untuk menghasilkan skor risiko per mahasiswa. Skor ini digunakan untuk mengurutan prioritas bimbingan, bukan sebagai keputusan pasti tentang dropout.

## Fitur Utama

Aplikasi dibangun dengan Streamlit dan terbagi menjadi tiga tab analitik:

### 1. Ringkasan & Analisis Risiko
- KPI card: total mahasiswa, total dropout, rasio dropout, dan jumlah lulus/aktif
- Grafik interaktif (Plotly, tema gelap): distribusi status akademik dan rasio dropout per program studi
- Tabel titik operasi model: threshold, recall, precision, dan PR-AUC per tahap dan mode

### 2. Prediksi Mahasiswa Baru
- Form input data mahasiswa yang dikelompokkan (pendaftaran, keuangan, latar belakang orang tua, hasil akademik)
- Gauge skor risiko dengan indikator status: High Risk, Moderate Risk, Low Risk
- Rekomendasi tindakan singkat berdasarkan hasil prediksi
- Tabel kontribusi fitur yang paling menggeser skor mahasiswa
- Prediksi massal melalui unggah berkas CSV dengan unduhan hasil

### 3. Eksplorasi Data
- Tabel data mentah yang dapat difilter menurut status akademik, program studi, dan rentang usia
- Unduhan data yang telah difilter dalam format CSV

## Temuan Utama Analisis

- Rasio dropout sekitar 32,1 persen dari seluruh populasi mahasiswa.
- Beberapa program studi menunjukkan rasio dropout yang lebih tinggi dibandingkan yang lain.
- Model memadai untuk deteksi dini pada tahap B (sampai semester 1) sebagai keseimbangan antara kepastian dan kecepatan deteksi.
- Skor risiko adalah output model dengan class_weight seimbang, sehingga bukan peluang statistik dropout tetapi digunakan untuk pengurutan prioritas.

## Tech Stack

- **Bahasa:** Python 3
- **Aplikasi Web:** Streamlit
- **Analisis Data:** pandas, numpy
- **Visualisasi:** Plotly (tema gelap), Matplotlib, Seaborn
- **Machine Learning:** scikit-learn, joblib
- **Manajemen Berkas:** pyarrow

Seluruh library tercantum di `requirements.txt`.

## Preview / Screenshots

- ![Dashboard Streamlit](assets/app_streamlit.png)
- ![Dashboard Tableau](assets/dashboard_tableau.png)

> **Catatan:** File `assets/dashboard_tableau.png` belum tersedia. Silakan tambahkan screenshot dashboard Tableau Public ke folder `assets/` dan sesuaikan nama file di atas jika perlu.

## Cara Menjalankan Secara Lokal

1. Clone repositori ini:
   ```bash
   git clone https://github.com/pratama-dev/dropout-jaya-jaya-institut.git
   cd dropout-jaya-jaya-institut
   ```

2. Buat dan aktifkan virtual environment (direkomendasikan):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

5. Buka aplikasi di browser pada `http://localhost:8501`.

## Catatan Pengembangan

- Logika model, preprocessing, dan akurasi prediksi tidak diubah dari versi asli.
- Tampilan menggunakan tema dark SaaS dengan kustom CSS untuk KPI card, badge status, dan kontainer grafik.
- Semua tulisan dalam aplikasi dan berkas ini dibuat tanpa karakter em dash atau en dash.

## Lisensi

Proyek ini dibuat untuk keperluan portofolio dan analisis akademik di Jaya Jaya Institut.
