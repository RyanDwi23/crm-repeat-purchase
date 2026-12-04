# Aplikasi CRM Prediksi Pembelian Ulang (Streamlit)

Aplikasi web untuk memprediksi peluang pelanggan berbelanja lagi dalam 90 hari, memakai model
Hybrid Stacked Ensemble MLP pada Gradient Boosting hasil notebook `Stacking_MLP_GB_Repeat_Purchase_v2.ipynb`.

Menu aplikasi:

- **Prediksi tunggal**: isi riwayat transaksi satu pelanggan secara manual.
- **Prediksi batch**: unggah file transaksi (CSV/Excel), semua pelanggan aktif diprediksi sekaligus, hasil bisa diunduh.
- **Simulasi**: ubah perilaku pelanggan dan lihat perubahan peluang kembalinya.
- **Tentang model**: konfigurasi model dan daftar fitur.

## Isi folder

```
crm_repeat_purchase/
├── app.py                 # tampilan aplikasi
├── src/
│   ├── features.py        # perhitungan fitur (sama persis dengan notebook)
│   └── predictor.py       # memuat model dan menghitung prediksi
├── models/                # diisi otomatis oleh sel Colab (model dari stacking_v2)
├── data/contoh_transaksi.csv   # contoh file untuk menu Prediksi batch
├── .streamlit/config.toml # warna tema
└── requirements.txt       # diisi otomatis oleh sel Colab (versi library sama dengan Colab)
```

## Langkah 1: lengkapi folder `models` dan `requirements.txt`

Jalankan sel "Paket aplikasi Streamlit" di Colab setelah notebook v2 selesai. Sel itu:

1. menyalin model dari `outputs/stacking_v2/models` ke folder `models/`,
2. menulis `requirements.txt` dengan versi library yang sama persis dengan Colab,
3. mencetak versi Python Colab (catat angkanya, misalnya 3.12),
4. membuat file zip `crm_repeat_purchase.zip` dan mengunduhnya.

Versi library harus sama dengan Colab, karena model yang disimpan dengan satu versi belum tentu bisa dibuka versi lain.

## Langkah 2: jalankan di komputer sendiri (lokal)

1. Pasang **Python** dengan versi yang sama dengan Colab (lihat angka dari Langkah 1) dari python.org.
   Saat instalasi di Windows, centang **Add Python to PATH**.
2. Pasang **VS Code** (opsional, tapi memudahkan).
3. Ekstrak `crm_repeat_purchase.zip`, lalu buka foldernya di VS Code (File > Open Folder).
4. Buka terminal (Terminal > New Terminal), lalu jalankan satu per satu:

   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```

   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   streamlit run app.py
   ```

5. Browser akan terbuka di `http://localhost:8501`. Untuk menghentikan aplikasi, tekan `Ctrl + C` di terminal.

Lain kali cukup aktifkan lagi `.venv` lalu jalankan `streamlit run app.py`.

## Langkah 3: online di Streamlit Community Cloud (gratis)

1. Buat akun **GitHub**, lalu buat repository baru (misalnya `crm-repeat-purchase`, pilih Public atau Private).
2. Klik **Add file > Upload files**, lalu seret semua isi folder hasil ekstrak (termasuk folder `models`, `src`,
   `data`, `.streamlit`). Klik **Commit changes**.
   Folder `.streamlit` kadang tersembunyi; aplikasi tetap jalan tanpa folder itu, hanya warnanya bawaan.
3. Buka **share.streamlit.io**, masuk dengan akun GitHub, klik **Create app**.
4. Pilih repository, branch `main`, dan main file `app.py`.
5. Buka **Advanced settings**, pilih versi Python yang sama dengan Colab, lalu klik **Deploy**.
6. Tunggu beberapa menit (TensorFlow cukup besar). Setelah selesai, aplikasi punya alamat web sendiri.

## Masalah yang sering muncul

| Pesan | Penyebab dan solusi |
|---|---|
| `Model gagal dimuat` | Folder `models` kosong atau versi library berbeda. Ulangi Langkah 1 dan pasang dari `requirements.txt`. |
| `No matching distribution found for tensorflow==...` | Versi Python tidak cocok. Pakai versi Python yang sama dengan Colab. |
| `ModuleNotFoundError: No module named 'src'` | Perintah `streamlit run` dijalankan di luar folder aplikasi. Pindah dulu ke folder `crm_repeat_purchase`. |
| `Kolom berikut tidak ditemukan` | Nama kolom file unggahan berbeda. Gunakan format seperti `data/contoh_transaksi.csv`. |
| Pelanggan "di luar cakupan model" | Pelanggan tidak belanja dalam 365 hari sebelum cutoff. Model hanya untuk pelanggan aktif. |

## Catatan

Model dilatih dengan data toko online di Inggris (nilai dalam GBP). Untuk UMKM Indonesia, isi pembagi mata uang
dengan kurs bila memasukkan Rupiah, atau latih ulang model dengan data lokal untuk hasil terbaik.
