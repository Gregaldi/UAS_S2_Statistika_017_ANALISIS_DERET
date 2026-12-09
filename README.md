# Lampiran UAS: Peramalan Request per Jam ELB (SARIMA)

Kelompok: Gregorius Aldi Bagaskoro (26051905017) dan Alina Rusyda Hariadi (26051905023)

## Cara menjalankan ulang
```
pip install -r requirements.txt
cd code
python analisis_deret_waktu.py
```
Skrip membaca `data/elb_request_count_8c0756.csv`, lalu menulis ulang `data/elb_request_hourly.csv`, `out/*` dan `fig/*.png`.
Seed acak 2026 (analisis bersifat deterministik). Diuji dengan Python 3.13.18. Waktu jalan sekitar 2 menit.
Font gambar: Liberation Sans (bila tidak ada, matplotlib memakai font cadangan sehingga tampilan gambar dapat sedikit berbeda; angka tidak berubah).

## Isi
- `code/analisis_deret_waktu.py`: seluruh analisis (praproses, uji ADF/KPSS, grid SARIMA, diagnostik, pembanding, rolling-origin, Diebold-Mariano, gambar).
- `data/`: data mentah NAB dan deret per jam yang dianalisis.
- `out/results.json`: seluruh angka yang dilaporkan di artikel; `grid_sarima.csv`: 144 model; `ramalan_data_uji.csv`, `ramalan_24jam.csv`: ramalan.
- `fig/`: gambar artikel (300 dpi).
- `INSTRUMEN_deskripsi_data.md`: deskripsi sumber data.
