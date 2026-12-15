# 🎤 Daftar Pertanyaan & Jawaban Kemungkinan — Sidang / Presentasi

**Judul Proyek:** *Implementasi Multiple Linear Regression untuk Estimasi Harga Rumah di Jabodetabek*
**Subjek:** Business Intelligence (BI) — Dashboard Web Flask + MLR + ekspor Power BI.

> Panduan: hafalkan **angka-angka kunci** (R², MAE/RMSE/MAPE, jumlah baris). Setiap jawaban disusun singkat agar mudah disampaikan dalam 30–60 detik, dan ditandai **[ANGKA]** bila memakai angka asli proyek.

---

## 📌 Angka Kunci yang Wajib Dihafal

| Item | Nilai |
|---|---|
| Dataset awal | 3.553 iklan (Kaggle / rumah123.com) |
| Data bersih | 3.295 baris (hapus 258: 95 duplikat, 1 kosong/≤0, 162 outlier) |
| Pembagian data | 80:20 → 2.636 training / 659 testing (random_state=42) |
| Fitur | 10 numerik + 3 kategori (kota, sertifikat, furnishing) |
| Model terpilih | **MLR A (harga langsung)** |
| R² testing | **0,784** |
| MAE / RMSE testing | **≈ Rp 1,13 M / ≈ Rp 2,07 M** |
| MAPE testing | **56,85%** |
| Baseline median (testing) | R² = **–0,124** → model kita jauh lebih baik |
| Faktor terkuat | Luas bangunan (β=0,413), luas tanah (β=0,332) |
| Kota termahal / termurah | Jakarta Utara (median Rp 9 M) / Bekasi (Rp ~0,99 M) |
| VIF maksimum | ±4,6 (< 10 → aman dari multikolinearitas) |

---

## A. Kelompok Umum & Latar Belakang

**1. Mengapa mengambil topik estimasi harga rumah?**
Harga properti Jabodetabek sangat bervariasi dan sulit dinilai secara intuitif (asimetri informasi antara penjual dan pembeli). Model kuantitatif membantu memberikan estimasi yang objektif, *explainable*, dan menjadi dasar pengambilan keputusan berbasis data.

**2. Apa kontribusi proyek ini?**
Tiga hal: (1) model MLR untuk estimasi harga beserta analisis faktor pengaruh, (2) dashboard *Business Intelligence* web interaktif (Flask + Chart.js), dan (3) integrasi Power BI via ekspor CSV, dilengkapi jejak audit pembersihan data (*cleaning log*) yang transparan.

**3. Mengapa memilih Multiple Linear Regression, bukan Random Forest / XGBoost?**
Karena tujuan utama bukan hanya prediksi, tetapi **interpretasi**: mengetahui faktor paling berpengaruh dan besarnya. MLR menghasilkan koefisien yang langsung terbaca. Model non-linear disarankan sebagai pengembangan (akurasi lebih tinggi, tetapi lemah interpretasi).

**4. Apa yang membedakan proyek ini dengan sekadar "uji ML di Jupyter"?**
Proyek ini merangkai ML menjadi **produk BI**: pipeline otomatis, dashboard interaktif dengan cross-filter, estimator real-time, dokumentasi uji asumsi statistik, dan rilis data siap Power BI — bukan sekadar akurasi model di notebook.

---

## B. Kelompok Data & Preprocessing

**5. Dari mana data diperoleh? Apakah resmi?**
Dataset publik dari Kaggle (unggahan Nafis Barizki), berisi iklan rumah dari rumah123.com untuk Jabodetabek. **[ANGKA: 3.553 baris, 26 kolom, 9 kota.]** Keterbatasan: data *iklan* (asking price), bukan transaksi — diakui sebagai kelemahan.

**6. Bagaimana penanganan nilai kosong (missing values)?**
(a) Kolom inti `harga`, `luas tanah`, `luas bangunan` yang kosong atau ≤ 0 langsung dihapus karena tidak bisa dilengkapi; (b) fitur numerik lain diisi **median training**; (c) kategori kosong diisi label **"Tidak Diketahui"**. **[ANGKA: tersisa 3.295 baris.]**

**7. Mengapa imputasi dilakukan di dalam Pipeline, tidak manual?**
Agar **tidak terjadi data leakage**: median dihitung hanya dari *training* lalu diterapkan ke *testing*. Bila median dihitung dari seluruh data, hasil pengujian akan bias/terlalu optimistis.

**8. Bagaimana strategi penanganan outlier?**
Outlier dibuang dengan batas **persentil 1 dan 99** pada harga, luas tanah, dan luas bangunan. Alasan: nilai ekstrem (salah input atau properti super mewah) dapat menarik garis regresi tidak proporsional. **[ANGKA: 162 baris dihapus.]**

**9. Mengapa perlu transformasi log pada Model B?**
Distribusi harga sangat condong ke kanan **[skewness = 3,31]**. Setelah transformasi log mendekati normal **[skewness = 0,56]**, sehingga asumsi normalitas residual lebih terpenuhi.

**10. Mengapa pembagian data 80:20 dan random_state = 42?**
80:20 standar dan memberi testing cukup representatif **[659 unit]**; `random_state=42` membuat hasil dapat diulang (reproduksibel) oleh pemeriksa.

**11. Bagaimana mengatasi variabel kategorik?**
Dengan **one-hot encoding**, lalu satu kategori dibuang per variabel (`drop='first'`) untuk menghindari *dummy variable trap* (multikolinearitas sempurna). Ini dilakukan di dalam pipeline bersama imputasi.

<!--CHUNK2-->

---

## C. Kelompok EDA

**12. Apa insight utama dari EDA?**
Empat hal: (1) distribusi harga sangat condong → dasar pemakaian log; (2) korelasi terkuat **luas bangunan r=0,834** dan **luas tanah r=0,756** terhadap harga; (3) volume iklan terbesar Tangerang (827) dan Bogor (802), harga termahal Jakarta; (4) median harga kota dari **Rp 0,99 M (Bekasi)** hingga **Rp 9 M (Jakarta Utara)**.

**13. Mengapa korelasi ≠ kausalitas?**
Korelasi tinggi bisa timbul dari variabel perantara (*confounding*). Contoh: rumah luas sering berada di lokasi bagus. Karena itu kami memakai koefisien regresi, beta terstandar, dan uji asumsi — bukan hanya korelasi.

**14. Kamar tidur berkorelasi positif dengan harga, tetapi koefisien regresinya negatif. Mengapa?**
Ini fenomena *suppression* akibat korelasi antar fitur (kamar tidur–kamar mandi–luas). Koefisien regresi dihitung **dengan fitur lain tetap**; bila luas tetap, menambah kamar berarti kamar lebih kecil/spek berbeda sehingga estimasi harga relatif turun. VIF kamar tidur 3,3 menegaskan adanya kolinearitas antar fitur.

---

## D. Kelompok Metodologi & Model

**15. Jelaskan mekanisme MLR secara singkat.**
ŷ = β₀ + β₁x₁ + … + βₖxₖ. Koefisien β dicari dengan **Ordinary Least Squares** = meminimalkan jumlah kuadrat selisih harga aktual vs estimasi.

**16. Apa perbedaan Model A dan Model B?**
Model A memprediksi harga langsung (Rp); Model B memprediksi log(harga) lalu di-eksponensialkan kembali. Keduanya dievaluasi pada **skala Rupiah** agar perbandingan adil.

**17. Model B (log) MAPE-nya lebih kecil (32,6%), tetapi bukan model terpilih. Jelaskan.**
Model B dioptimalkan pada skala persentase sehingga unggul MAPE; namun error pada properti bernilai tinggi menghasilkan selisih Rupiah besar dan **RMSE membengkak [Rp 4,4 M vs Rp 2,07 M]**. RMSE menghukum error besar secara kuadrat, maka Model A lebih cocok untuk hierarki harga ekstrem. Pemilihan akhir memakai **RMSE testing terkecil**.

**18. Mengapa perlu baseline?**
Sebagai pembanding "tebakan naif". Bila model tidak lebih baik dari memprediksi median/rata-rata, model tidak berguna. **[Baseline median R² = –0,124; model = 0,784]** — selisih ini menjadi bukti nilai tambah model.

**19. Apa arti R² = 0,784 pada testing?**
78,4% variasi harga pada data yang belum pernah dilihat model dijelaskan oleh fitur. Sisanya dipengaruhi faktor lain (lingkungan, aksesibilitas, kondisi pasar).

**20. Apa arti MAE, RMSE, MAPE?**
- **MAE**: rata-rata selisih absolut estimasi vs aktual — mudah dipahami (Rp).
- **RMSE**: akar rata-rata kuadrat selisih — penalti lebih berat untuk error besar.
- **MAPE**: error rata-rata dalam persen — intuitif, tetapi sensitif saat harga aktual kecil.

**21. Apa itu cross-validation dan mengapa digunakan?**
*5-Fold CV* membagi training menjadi 5 lipatan; model dilatih pada 4 lipatan, diuji 1 lipatan, berulang 5×, skor (R²) dirata-rata. Tujuannya memastikan performa stabil, tidak bergantung satu pembagian data.

**22. Bagaimana model terbaik dipilih secara sistematis?**
Membandingkan R², MAE/RMSE, MAPE terhadap baseline dan konsistensi CV. Keputusan: **MLR A** karena RMSE testing terkecil.

**23. Apa itu one-hot encoding dan mengapa perlu drop satu kategori?**
Mengubah kategori menjadi kolom biner 0/1. Satu kategori dibuang agar tidak terjadi kolinearitas sempurna (dummy trap) saat model memiliki intercept.

---

## E. Kelompok Interpretasi & Statistik

**24. Bagaimana membaca koefisien pada Model A?**
Koefisien = tambahan harga (Rp) bila fitur naik **1 satuan**, fitur lain tetap. Contoh koefisien luas bangunan ≈ **Rp 12 juta/m²** (koefisien mentah).

**25. Apa itu koefisien terstandar (beta) dan kegunaannya?**
Beta = koefisien setelah variabel distandardisasi (dimensi seragam), sehingga perbandingan kekuatan pengaruh antar fitur berskala beda (m², VA, jumlah lantai) menjadi adil.

**26. Apa itu VIF dan hasilnya di proyek ini?**
VIF mengukur inflasi varians koefisien akibat korelasi antar fitur. Ambang umum >10 = multikolinearitas serius. **[VIF maksimum ±4,6 → aman.]**

**27. Apa itu p-value dan bagaimana membacanya?**
Menguji H₀ "koefisien = 0". p < 0,05 → fitur signifikan. Sebagian besar fitur teratas (luas bangunan, luas tanah, Jakarta Utara/Selatan, listrik) signifikan (p < 0,05).

**28. Asumsi regresi apa saja yang diuji dan hasilnya?**
- **Linearitas**: residual vs fitted menyebar acak di sekitar nol → cukup linear.
- **Normalitas**: Q-Q plot residual mendekati garis normal; skewness/kurtosis kecil.
- **Homoskedastisitas**: korelasi |residual| vs fitted kecil → ragam cenderung konstan.
- **Multikolinearitas**: VIF < 10 → aman.

**29. Apa beda OLS statsmodels vs LinearRegression sklearn?**
Secara matematis sama (kuadrat terkecil). Statsmodels menambah output statistik (p-value, F-test, adj-R²); sklearn fokus prediksi dan ringkas dalam pipeline (imputasi + encoding).

<!--CHUNK3-->

---

## F. Kelompok Dashboard & Business Intelligence

**30. Bagaimana arsitektur aplikasi dashboard?**
`app.py` (Flask) menyediakan REST API; `ml_engine.py` menjalankan pipeline (baca CSV → cleaning → split → MLR → evaluasi → diagnostik → ekspor) dan menjadi sumber data semua endpoint: `/api/overview`, `/api/eda`, `/api/model`, `/api/predict`, `/api/houses`, `/api/export/<file>`. Frontend: `index.html` + `dashboard.js` + Chart.js dengan 6 tab.

**31. Fitur BI apa yang paling menonjol?**
Cross-filter interaktif ala Power BI: slicer kota/sertifikat/furnishing/luas membuat seluruh KPI dan chart sinkron; klik batang kota atau baris matriks memfilter seluruh halaman. Ditambah **estimator real-time** dengan rentang kepercayaan 80% dan simulasi **what-if** luas bangunan.

**32. Bagaimana rentang kepercayaan 80% dihitung?**
Dari data testing: model menghitung rasio (model log) atau selisih (model langsung) antara harga aktual vs estimasi, lalu mengambil **persentil 10 dan 90** sebagai batas bawah-atas. Rentang ini menunjukkan wajar-tidaknya sebuah estimasi.

**33. Bagaimana integrasi dengan Power BI?**
Pipeline mengekspor ±9 CSV ke `output/`. Kuncinya: `12_dashboard_house.csv` sebagai **tabel fakta** (fitur + aktual + estimasi + error), `05_model_evaluation.csv` (metrik), `06_coefficients.csv` (faktor & signifikansi), `08_price_by_city.csv` (per kota). Dashboard menyediakan tombol "Unduh CSV Power BI".

**34. Mengapa data diekspor CSV, tidak langsung connect database?**
Untuk kemudahan laporan/offline dan kesederhanaan: user tinggal mengimpor file ke Power BI. Struktur tabel fakta + tabel pendukung sudah siap, dan file adalah hasil versi terbaru pipeline (reproduksibel).

---

## G. Kelompok Kelemahan & Pengembangan

**35. Apa kelemahan utama proyek ini?**
- **MAPE masih tinggi (±57%)** — harga iklan ≠ harga transaksi; faktor non-spesifikasi tak tertangkap.
- Data per kota tidak seimbang (Jakarta Pusat hanya 11 unit).
- Rumah "super mewah" dibuang pada tahap outlier sehingga tidak diperhitungkan.
- Tidak ada variabel waktu/tren pasar; asumsi linear tidak sepenuhnya sempurna.

**36. Apa saran pengembangan ke depan?**
Tambah fitur spasial (kecamatan, jarak stasiun/tol), umur & kondisi bangunan; uji model non-linear (Random Forest / Gradient Boosting) dan model per kota; feature engineering harga per m²; uji formal heteroskedastisitas/normalitas; pembaruan data berkala.

**37. Apakah model ini siap dipakai untuk keputusan transaksi nyata?**
Sebagai **alat estimasi indikatif** — layak untuk penyaringan awal dan dasar negosiasi. Untuk taksiran formal tetap perlu verifikasi lapangan, data transaksi, dan jasa penilai profesional.

---

## ⚡ Kartu Kilat saat Sidang (jika jawaban harus super singkat)
- **Kenapa MLR?** Karena kebutuhan interpretasi → faktor berpengaruh (bukan hanya akurasi).
- **Kenapa model Anda baik?** R² testing 0,784, CV konsisten, jauh di atas baseline median (–0,124).
- **Apa faktor terpenting?** Luas bangunan & luas tanah, disusul premium lokasi Jakarta Utara/Selatan.
- **Kejujuran yang disukai penguji:** akui keterbatasan (MAPE, iklan≠transaksi) lalu sampaikan rencana perbaikan yang jelas.

---

*Dokumen ini disusun dari kode & output nyata proyek (`ml_engine.py`, `app.py`, `output/*.csv`). Angka dapat berubah sesuai hasil eksekusi ulang pipeline.*


