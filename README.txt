PANDUAN PROJECT UAS MACHINE LEARNING

Judul: Pengembangan Aplikasi Prediksi Varietas Kismis Menggunakan Binary
Logistic Regression

Nama : Nur Olivia Siregar NIM : 230803009

LINK APLIKASI
https://humble-couscous-xrqq6r7v4x7rhpq7v-8501.app.github.dev/

============================================================ 1.
DESKRIPSI PROJECT
============================================================

Project ini mengembangkan aplikasi klasifikasi varietas kismis
menggunakan metode Binary Logistic Regression. Model digunakan untuk
mengklasifikasikan objek kismis ke dalam dua kategori, yaitu Kecimen (0)
dan Besni (1), berdasarkan tujuh karakteristik fisik.

Aplikasi dikembangkan menggunakan Python dan Streamlit.

============================================================ 2. ISI
FOLDER PROJECT
============================================================

File utama yang disiapkan untuk pengumpulan:

1.  app.py Kode utama aplikasi Streamlit.

2.  dataset.xlsx Dataset Raisin yang digunakan dalam project.

3.  requirements.txt Daftar library Python beserta versi yang
    diperlukan.

4.  README.txt Petunjuk instalasi, menjalankan aplikasi, dan reproduksi
    hasil.

5.  Laporan_Project.pdf Laporan project yang memuat teori matematis,
    metodologi, hasil analisis, evaluasi, implementasi, pembahasan,
    kesimpulan, daftar pustaka, dan lampiran pengujian.

6.  Hasil_Prediksi.xlsx Hasil prediksi pada data testing yang memuat
    target aktual, probabilitas kelas, dan hasil klasifikasi.

7.  model.joblib Model Logistic Regression beserta pipeline
    preprocessing yang telah dilatih.

File pendukung yang dapat disertakan:

8.  Raisin_Dataset.csv Salinan dataset dalam format CSV.

9.  Hasil_EDA_Raisin.xlsx Hasil analisis eksplorasi data.

10. Pengujian_Model_Logistic_Regression_Raisin_Dataset_230803009.ipynb
    Notebook Google Colab untuk dokumentasi pemuatan kembali model dan
    pengujian prediksi, jika disertakan.

Pastikan semua file wajib di atas tersedia di folder project sebelum
membuat ZIP pengumpulan.

============================================================ 3.
PERSYARATAN SISTEM
============================================================

-   Python telah terpasang pada komputer.
-   Koneksi internet diperlukan saat instalasi library.
-   Seluruh file project berada dalam satu folder.
-   Versi library mengikuti file requirements.txt.
-   Scikit-learn yang digunakan untuk model tersimpan adalah versi
    1.8.0.

============================================================ 4.
INSTALASI LIBRARY
============================================================

Buka Terminal atau Command Prompt pada folder project, kemudian jalankan
perintah:

pip install -r requirements.txt

Tunggu hingga seluruh library selesai diinstal.

============================================================ 5.
MENJALANKAN APLIKASI
============================================================

Pastikan terminal berada pada folder yang berisi app.py. Jalankan
perintah:

streamlit run app.py

Aplikasi akan terbuka melalui browser pada alamat lokal yang ditampilkan
oleh Streamlit.

============================================================ 6.
PENGGUNAAN APLIKASI
============================================================

A. Unggah Dataset Pelatihan

Unggah dataset Raisin dalam format Excel (.xlsx) atau CSV (.csv) sesuai
petunjuk pada aplikasi. Dataset pelatihan memuat tujuh prediktor dan
satu kolom target Class.

B. Exploratory Data Analysis

Gunakan bagian EDA untuk melihat informasi dataset, dimensi data, tipe
variabel, statistik deskriptif, distribusi target, dan visualisasi data
yang tersedia.

C. Pembentukan Model dan Evaluasi

Jalankan proses pembentukan model sesuai pengaturan aplikasi. Periksa
hasil evaluasi klasifikasi dan visualisasi yang disediakan.

D. Analisis Classification Threshold

Gunakan pengaturan threshold untuk melihat perubahan hasil klasifikasi.
Nilai pembanding yang digunakan dalam project adalah 0,3; 0,5; dan 0,7.

E. Prediksi Individual

Masukkan nilai tujuh prediktor untuk satu objek kismis. Aplikasi
menampilkan probabilitas kelas Kecimen dan Besni serta hasil klasifikasi
berdasarkan threshold yang dipilih.

F. Prediksi Batch

Unggah file Excel atau CSV berisi data baru dengan kolom:

Area MajorAxisLength MinorAxisLength Eccentricity ConvexArea Extent
Perimeter

Kolom Class tidak diperlukan untuk prediksi data baru. Pastikan nama
kolom dan tipe data sesuai dengan ketentuan aplikasi.

G. Unduh Hasil

Gunakan fasilitas unduh pada aplikasi untuk menyimpan hasil prediksi
atau evaluasi yang tersedia. File Hasil_Prediksi.xlsx untuk pengumpulan
harus berisi target aktual, probabilitas kelas, dan hasil klasifikasi
pada data testing.

H. Penyimpanan Model

File model.joblib menyimpan pipeline preprocessing dan model yang telah
dilatih. File tersebut dapat dimuat kembali menggunakan library Joblib
dan versi Scikit-learn yang sesuai.

============================================================ 7.
KONFIGURASI MODEL
============================================================

Metode : Binary Logistic Regression Dataset : Raisin Dataset Jumlah
observasi : 900 Jumlah prediktor : 7 Variabel target : Class Kelas 0 :
Kecimen Kelas 1 : Besni Pembagian data : 80% training dan 20% testing
Stratified splitting : Digunakan Random state : 3009 Preprocessing :
StandardScaler Regularisasi : L2 Solver : lbfgs C : 1.0 Max iteration :
1000 Threshold awal : 0.50 Scikit-learn : 1.8.0

Prediktor yang digunakan: 1. Area 2. MajorAxisLength 3. MinorAxisLength
4. Eccentricity 5. ConvexArea 6. Extent 7. Perimeter

============================================================ 8.
REPRODUKSI DAN PENGUJIAN MODEL
============================================================

Untuk menjalankan kembali project:

1.  Instal library menggunakan requirements.txt.
2.  Jalankan aplikasi dengan streamlit run app.py.
3.  Gunakan dataset yang disertakan untuk mengulang analisis dan
    pembentukan model sesuai pengaturan project.
4.  Periksa hasil evaluasi pada data testing.
5.  Lakukan prediksi individual dan batch.
6.  Simpan hasil prediksi serta evaluasi yang diperlukan.
7.  Untuk memeriksa model tersimpan, muat model.joblib menggunakan
    Joblib pada lingkungan Python dengan versi Scikit-learn yang sesuai.

Contoh pemuatan model:

import joblib

model_data = joblib.load(“model.joblib”) pipeline =
model_data[“pipeline”]

print(pipeline)

Notebook Google Colab dapat digunakan sebagai dokumentasi tambahan untuk
pengujian pemuatan model dan prediksi.

============================================================ 9. CATATAN
PENGGUNAAN ============================================================

-   Gunakan dataset dan nama kolom sesuai dengan format yang diharapkan
    aplikasi.
-   Untuk prediksi batch, file masukan harus memiliki tujuh kolom
    prediktor dan tidak perlu menyertakan Class.
-   Hasil prediksi data baru berbeda dari hasil prediksi pada data
    testing karena sumber datanya berbeda.
-   Hasil evaluasi model mengacu pada data testing yang digunakan dalam
    proses pengujian.
-   Pastikan file model.joblib sesuai dengan versi library pada
    requirements.txt.
-   Periksa kembali kelengkapan file sebelum membuat ZIP.

============================================================ 10. FORMAT
PENGUMPULAN ============================================================

Nama ZIP mengikuti format:

230803009_Nur_Olivia_Siregar_UAS_Machine_Learning.zip

ZIP wajib memuat app.py, dataset.xlsx atau dataset.csv,
requirements.txt, README.txt, Laporan_Project.pdf, Hasil_Prediksi.xlsx,
dan model.joblib.

Ukuran ZIP maksimal 100 MB.

Aplikasi dijalankan menggunakan:

pip install -r requirements.txt streamlit run app.py

README ini menjadi panduan instalasi, penggunaan aplikasi, dan
reproduksi project UAS Machine Learning.