# Log Sumber Data — IHK Umum Kota Surabaya (2022=100)

Tanggal akses seluruh sumber: 2026-11-30. Lembaga: Badan Pusat Statistik (BPS) Kota Surabaya.
Variabel: baris **"0 UMUM"** pada tabel *Indeks Harga Konsumen (2022=100)* — indeks, bukan persentase inflasi.

| Kode `sumber` | Dokumen | Periode | Lokasi nilai | Berkas lokal |
|---|---|---|---|---|
| `PUB2024_L2` | Perkembangan Indeks Harga Konsumen Kota Surabaya Tahun 2024 (rilis 30 Jun 2025) | Jan–Des 2024 | Lampiran 2, hlm. cetak 37 (hlm. PDF ±53) | `source_documents/BPS_Surabaya_Perkembangan_IHK_2024.pdf` |
| `PUB2025_L2` | Perkembangan Indeks Harga Konsumen Kota Surabaya Tahun 2025 (rilis 30 Apr 2026) | Jan–Des 2025 | Lampiran 2, hlm. cetak 50 (hlm. PDF ±62) | `source_documents/BPS_Surabaya_Perkembangan_IHK_2025.pdf` |
| `BRS_2026-01` … `BRS_2026-09` | Berita Resmi Statistik bulanan inflasi Kota Surabaya, Jan–Sep 2026 (rilis awal bulan berikutnya) | per bulan | kalimat ringkasan: "...dengan Indeks Harga Konsumen (IHK) sebesar X" | `source_documents/brs_2026/<bulan>-2026.html` |

URL halaman sumber:
- Publikasi 2024: https://surabayakota.bps.go.id/id/publication/2025/06/30/a74b619e74aa2c498289fe7a/development-of-the-consumer-price-index-in-surabaya-city-2024.html
- Publikasi 2025: https://surabayakota.bps.go.id/id/publication/2026/04/30/267aa95222a788ea2d5ea694/perkembangan-indeks-harga-konsumen-kota-surabaya-tahun-2025.html
- BRS 2026: `https://surabayakota.bps.go.id/id/pressrelease/2026/<mm>/<dd>/<id>/<slug>.html`, misalnya September 2026: https://surabayakota.bps.go.id/id/pressrelease/2026/10/01/173455/september-2026--inflasi-year-on-year--y-on-y--kota-surabaya-sebesar-3-68-persen.html (tautan pada prompt memakai id `375`; id pada daftar BRS adalah `173455`; isi sama: IHK 112,79).
- PDF diunduh dari tautan "Unduh Publikasi" (`webapi.bps.go.id/download.php?f=...`; token berubah per sesi, jadi tidak dicatat).

## Catatan verifikasi

1. **Basis 2022=100.** Judul tabel Lampiran 2 pada kedua publikasi menyatakan "(2022=100)". Publikasi 2024 menyatakan bahwa mulai tahun 2024 IHK menggunakan tahun dasar 2022 = 100.
2. **Ekstraksi PDF.** Teks diekstrak dengan `pdftotext -layout`. Pada kolom Jul–Des, ekstraksi menggeser baris satu tingkat sehingga angka di samping label "UMUM" milik baris lain. Nilai UMUM Jul–Des diambil dari baris yang konsisten dengan inflasi m-to-m UMUM pada Lampiran 4. Halaman PDF tidak dapat dirender di lingkungan ini; pemeriksaan visual belum dilakukan dan digantikan oleh pemeriksaan silang di bawah.
3. **Pemeriksaan silang (dijalankan oleh `01_validasi_data.py`).** Inflasi m-to-m Feb 2024–Des 2025 (23 bulan, Lampiran 4) dan inflasi y-on-y Jan–Sep 2026 (9 bulan, judul BRS) dihitung ulang dari nilai indeks. Seluruh 32 nilai cocok dengan angka BPS (toleransi 0,02 poin persen). Jan 2024 dicek manual: Des 2023 = 105,65 (Lampiran 1 publikasi 2024) → m-to-m −0,26 %, sesuai BPS.
4. **Konsistensi antarpublikasi.** Nilai Jan–Jun 2024 pada publikasi 2025 (Lampiran 1) identik dengan publikasi 2024; tidak ditemukan revisi pada bulan yang dibandingkan.
5. **Di luar cakupan.** BRS Oktober 2026 sudah terbit (y-on-y 3,33 %) tetapi tidak dimasukkan karena periode proyek berakhir September 2026.
