# Analisis Nonstasioneritas dan Peramalan IHK Umum Kota Surabaya dengan SARIMA

Proyek akhir mata kuliah Analisis Deret Waktu. Proyek ini menguji stasioneritas IHK Umum Kota Surabaya,
membangun model SARIMA, dan membandingkannya dengan ARIMA dan Holt (keluarga Holt-Winters) serta baseline naif.

## Data

| Komponen | Isi |
|---|---|
| Variabel | IHK Umum Kota Surabaya, tahun dasar 2022 = 100 (indeks, bukan persentase inflasi) |
| Periode | Januari 2024 – September 2026, bulanan, 33 observasi, lengkap |
| Sumber | BPS Kota Surabaya: publikasi *Perkembangan IHK Kota Surabaya* 2024 dan 2025 (Lampiran 2), BRS bulanan Jan–Sep 2026 |
| Verifikasi | 32 angka inflasi m-to-m / y-on-y resmi BPS dihitung ulang dari indeks dan cocok (±0,02 poin persen) |

Rincian URL, halaman tabel, dan catatan verifikasi: [data/source_log.md](data/source_log.md).

## Struktur

```text
01_validasi_data.py      validasi data mentah + pemeriksaan silang BPS -> data/processed/
02_analisis.py           seluruh analisis (sel # %%): EDA, ADF/KPSS, identifikasi, evaluasi, diagnostik, ramalan
03_pembanding_ml.py      pembanding ML (Gradient Boosting, scikit-learn) dengan rancangan rolling-origin yang sama
04_grafik_poster.py      grafik poster pada ukuran cetak A1 -> poster_ihk_surabaya/assets/
poster_ihk_surabaya/     aset poster: 3 grafik PNG (300 dpi, ukuran cetak A1) dan tabel evaluasi
build_notebook.py        mengubah 02_analisis.py menjadi notebook yang telah dieksekusi
analisis_ihk.ipynb       notebook hasil eksekusi (untuk diperiksa)
data/raw/                dataset mentah hasil kompilasi (tidak diubah)
data/processed/          dataset bersih
data/source_documents/   PDF publikasi BPS dan halaman BRS asli
outputs/figures/         grafik (PNG, 200 dpi)
outputs/tables/          tabel hasil (CSV)
```

## Cara menjalankan

Versi yang diuji tercantum di [requirements.txt](requirements.txt) (Python 3.11.7). Jalankan dari folder root proyek (Windows PowerShell):

```powershell
python -m venv .venv          # gunakan interpreter Python 3.11
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name python3
python 01_validasi_data.py
python build_notebook.py
python 03_pembanding_ml.py
python 04_grafik_poster.py
```

## Tahapan dan keputusan metodologis

1. **Validasi**: urutan, duplikasi, kelengkapan bulan, rentang nilai, dan pencocokan dengan angka inflasi BPS.
2. **EDA**: statistik deskriptif, grafik level, perubahan bulanan, plot musiman, ACF.
3. **Stasioneritas**: ADF dan KPSS (konstanta, serta konstanta + tren) pada level, selisih pertama, dan selisih kedua, α = 5%.
   Orde differencing ditentukan dari jendela latih pertama saja (Jan 2024–Sep 2025) agar tidak ada kebocoran data uji.
4. **Identifikasi**: ACF/PACF jendela latih; kandidat kecil (p + q ≤ 2, satu komponen musiman); pemilihan dengan AICc.
5. **Evaluasi rolling-origin**: 12 origin (latih berakhir Sep 2025 … Agu 2026), horizon 1–3 bulan, estimasi ulang setiap origin,
   target uji Okt 2025–Sep 2026 sama untuk semua model. Metrik: MAE, RMSE (poin indeks), sMAPE (%), MASE (penskala naif lag-1 data latih).
6. **Diagnostik residual**: Ljung-Box lag 6 dan 12, Jarque-Bera.
7. **Ramalan**: Okt–Des 2026 dengan model berperforma terbaik (MASE), interval prediksi 95%.

Holt-Winters musiman tidak dipakai karena membutuhkan minimal 24 observasi latih dan sekitar 17 parameter;
keluarga Holt-Winters diwakili oleh Holt (tren aditif) tanpa komponen musiman.

## Hasil utama

Semua angka berasal dari `outputs/tables/` hasil eksekusi notebook.

- Level IHK **nonstasioner** (ADF p = 0,961; KPSS p < 0,01, spesifikasi konstanta). Selisih pertama **stasioner** (ADF p < 0,001; KPSS p > 0,10). Keputusan: `d = 1`, `D = 0`.
- ACF selisih pertama pada lag 12 tidak signifikan, sehingga pola musiman tahunan tidak didukung data.
- Model terpilih: SARIMA(0,1,1)(0,0,1)[12] + drift, ARIMA(0,1,2) + drift, Holt aditif.

| Model | MAE (poin) | RMSE (poin) | sMAPE (%) | MASE |
|---|---|---|---|---|
| SARIMA | 0,464 | 0,594 | 0,418 | 1,099 |
| ARIMA | 0,534 | 0,658 | 0,481 | 1,263 |
| Holt | 0,432 | 0,535 | 0,388 | 1,022 |
| Naif | 0,694 | 0,834 | 0,626 | 1,642 |
| Naif musiman | 3,880 | 3,934 | 3,541 | 9,108 |

*Gabungan 33 ramalan (h = 1: 12, h = 2: 11, h = 3: 10). Rincian per horizon: `06_metrik_per_horizon.csv`.*

- Holt memberikan galat terkecil secara keseluruhan; SARIMA unggul dari ARIMA dan dari baseline naif.
- Koefisien musiman SARIMA (MA musiman lag 12 = 0,125; p = 0,535) dan MA lag 1 tidak signifikan pada sampel penuh.
- Residual ketiga model tidak menunjukkan autokorelasi tersisa (Ljung-Box p > 0,5 pada lag 6 dan 12).
- Ramalan Holt (bukan angka resmi BPS): Okt 2026 = 113,02 (95%: 112,11–113,93); Nov = 113,25 (111,96–114,54); Des = 113,48 (111,91–115,06).

## Pembanding pembelajaran mesin (poster)

`03_pembanding_ml.py` menambahkan Gradient Boosting Regressor (scikit-learn; XGBoost tidak tersedia di
lingkungan eksekusi). Eksekusi ulang pada scikit-learn 1.5.1 menghasilkan tabel yang identik dengan eksekusi awal. Target Δ IHK, fitur Δ lag 1–3, 100 pohon, kedalaman 2, laju 0,05, min_samples_leaf 3,
parameter tetap; 17–28 baris latih per origin; ramalan rekursif 1–3 bulan pada 33 pasangan (origin, h) yang sama.

| Model | MAE | RMSE | MASE |
|---|---|---|---|
| SARIMA | 0,464 | 0,594 | 1,099 |
| Gradient Boosting | 0,652 | 0,834 | 1,546 |

Pada h = 1 keduanya setara (MAE 0,396 vs 0,393); pada h = 2–3 Gradient Boosting jauh lebih buruk.
SARIMA lebih kecil galatnya pada 23 dari 33 ramalan (tabel 14).

## Keterbatasan

- Hanya 33 observasi (±2,75 siklus tahunan); komponen musiman tidak dapat diestimasi dengan andal.
- Periode uji 12 bulan dengan 10–12 ramalan per horizon; selisih antar-model kecil dan belum diuji signifikansinya (mis. uji Diebold-Mariano).
- Model univariat; faktor harga komoditas, kebijakan, dan kejadian eksternal tidak dimodelkan.
- Pemeriksaan visual halaman PDF belum dilakukan; validitas nilai ditopang pencocokan angka inflasi BPS.

## Lisensi dan atribusi

Data dan dokumen sumber © Badan Pusat Statistik (BPS) Kota Surabaya; dokumen asli disertakan di
`data/source_documents/` sebagai bukti asal data, dengan atribusi kepada BPS. Lisensi kode belum ditetapkan.
# UAS-Analisis-Deret-Waktu
