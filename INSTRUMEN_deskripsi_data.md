# Deskripsi Sumber Data, Periode, dan Interval Pengamatan

| Butir | Keterangan |
|---|---|
| Sumber | Numenta Anomaly Benchmark (NAB), https://github.com/numenta/NAB |
| Berkas | `data/realAWSCloudwatch/elb_request_count_8c0756.csv` |
| Isi | Jumlah request yang diterima sebuah Elastic Load Balancer (AWS), dicatat lewat Amazon CloudWatch |
| Kolom | `timestamp` (yyyy-mm-dd hh:mm:ss, diasumsikan UTC), `value` (jumlah request per 5 menit) |
| Periode | 2014-04-10 00:04:00 s.d. 2014-04-24 00:39:00 |
| Interval asli | 5 menit; 4032 catatan; 8 selang 10 menit (satu catatan hilang) |
| Interval analisis | 1 jam (jumlah 12 catatan; 8 jam berisi 11 catatan diproporsikan 12/11) |
| Deret dianalisis | 336 titik per jam, 2014-04-10 00:00:00 s.d. 2014-04-23 23:00:00 |
| Pembagian | Latih 288 jam (s.d. 2014-04-21 23:00:00); uji 48 jam (mulai 2014-04-22 00:00:00) |
| Data pribadi | Tidak ada (metrik mesin teragregasi) |
| Praproses | Jam terakhir tak lengkap (24 April) dibuang; tanpa penghapusan pencilan; transformasi ln untuk pemodelan |
| Lisensi | Mengikuti lisensi repositori NAB; periksa berkas LICENSE pada repositori sebelum redistribusi |
