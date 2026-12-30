# Student Dropout Early Detection Dashboard | Jaya Jaya Institut

[![Streamlit App](https://img.shields.io/badge/Live%20App-Streamlit-58A6FF?logo=streamlit&logoColor=white)](https://example.com)
[![Tableau Public](https://img.shields.io/badge/Tableau%20Public-Dashboard-3FB984?logo=tableau&logoColor=white)](https://example.com)

> **Catatan:** Tautan Live App dan Tableau Public di atas masih menggunakan placeholder (`https://example.com`). Perbarui dengan URL publikasi setelah deployment selesai.

## Ringkasan Proyek

Dashboard analitik akademik untuk deteksi dini risiko dropout mahasiswa di Jaya Jaya Institut. Aplikasi ini membantu tim akademik dan pembimbing mengidentifikasi mahasiswa berisiko putus studi lebih awal sehingga intervensi bimbingan dapat diprioritaskan secara terukur.

### Masalah Bisnis

Jaya Jaya Institut menghadapi tantangan tingkat retensi mahasiswa yang cukup tinggi. Dari total **4.424 mahasiswa**, tercatat **1.421 mahasiswa dropout** dengan rasio dropout **32,1%** (2.209 lulus dan 794 masih aktif). Tanpa sistem pemeringkatan risiko, pembimbing akademik kesulitan menentukan mahasiswa mana yang perlu dihubungi terlebih dahulu.

Model Machine Learning (Logistic Regression dengan `class_weight` seimbang) dilatih pada data historis untuk menghasilkan skor risiko per mahasiswa sesuai tahap ketersediaan data akademik (Saat Masuk, Semester 1, dan Semester 2). Skor ini berfungsi sebagai alat bantu prioritas bimbingan, bukan vonis kepastian dropout.

## Fitur Utama

Aplikasi Streamlit terbagi menjadi tiga tab analitik utama:

### 1. Ringkasan & Analisis Risiko
- **KPI Ringkasan Institusi**: total mahasiswa, total dropout, rasio dropout, serta jumlah mahasiswa lulus dan aktif.
- **Visualisasi Interaktif (Plotly)**: proporsi status akademik (donut chart) dan 10 program studi dengan rasio dropout tertinggi (bar chart).
- **Titik Operasi Model**: perbandingan threshold, recall, precision, persentase mahasiswa ditandai, dan PR-AUC pada data uji untuk setiap tahap dan mode (`Sensitif` dan `Seimbang`).

### 2. Prediksi Mahasiswa Baru
- **Prediksi Individu Real-time**: formulir terstruktur (pendaftaran, keuangan, latar belakang orang tua, dan performa semester) dengan validasi input ketat.
- **Skor & Indikator Risiko**: metrik skor terhadap threshold aktif, badge status (`High Risk`, `Moderate Risk`, `Low Risk`), gauge visual, dan ringkasan faktor kontribusi (log-odds) yang menaikkan atau menurunkan skor.
- **Prediksi Massal (CSV)**: unduh templat CSV per tahap, unggah berkas batch, ringkasan KPI hasil pemrosesan, dan unduh tabel hasil prediksi.

### 3. Eksplorasi Data
- Filter interaktif berdasarkan status akademik, program studi, dan rentang usia saat masuk.
- Pratinjau tabel data historis dan ekspor hasil filter ke format CSV.

## Temuan Utama Analisis

- Tingkat dropout keseluruhan mencapai **32,1%** dari 4.424 mahasiswa.
- Faktor akademik awal sangat membedakan risiko: mahasiswa dengan **0 MK lulus di semester 1** memiliki tingkat dropout **79,4%**, sedangkan mahasiswa yang lulus **5-6 MK** hanya **13,8%**.
- Faktor keuangan berkorelasi kuat dengan dropout: mahasiswa dengan biaya kuliah **menunggak** mencatat tingkat dropout **86,6%** (dibanding **24,7%** pada yang lunas), dan **penerima beasiswa** jauh lebih rendah (**12,2%** vs **38,7%** bukan penerima).
- Model **Tahap B (sampai semester 1)** memberikan keseimbangan terbaik untuk deteksi dini sebelum mahasiswa terlambat ditangani.

## Tech Stack

- **Bahasa**: Python 3
- **Aplikasi Web**: Streamlit (`1.24.1`)
- **Pengolahan Data**: pandas, numpy, scipy, pyarrow
- **Visualisasi**: Plotly, Matplotlib, Seaborn
- **Machine Learning**: scikit-learn, joblib

Seluruh versi dependensi tercantum lengkap pada `requirements.txt`.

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

2. Buat dan aktifkan virtual environment:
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

Proyek ini disusun untuk keperluan portofolio analisis data dan sistem pendukung keputusan akademik di Jaya Jaya Institut.
