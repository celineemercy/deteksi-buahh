# Deteksi kesegaran alpukat dan pepaya

Proyek ini memakai empat kelas: `alpukat_segar`, `alpukat_busuk`, `pepaya_segar`, dan `pepaya_busuk`.

## Dataset dan hasil awal

- Sumber: 1.203 JPG berukuran 640 × 640 piksel.
- Audit membuang 9 berkas identik, sehingga 1.194 gambar unik digunakan.
- Pembagian dengan seed 42: 835 latih, 179 validasi, 180 uji. Rinciannya ada di `data_split/audit.json`.
- Model klasifikasi YOLO11n dengan bobot pra-latih, dilatih 8 epoch pada CPU.
- Akurasi pada data uji terpisah: 90,0%. Rincian per kelas dan confusion matrix ada di `models/evaluation.json`.

Model klasifikasi berlaku untuk **seluruh gambar**. Untuk lokasi dan kelas tiap buah, gunakan model deteksi hasil anotasi Roboflow di bawah.

## Anotasi dan deteksi objek

- Proyek Roboflow: [Fruit Inspection, versi 1](https://app.roboflow.com/celines-workspace-avqpo/fruit-inspection-d6ddf/1).
- Dari 1.194 gambar unik, empat gambar bermasalah ditolak; 1.190 gambar dianotasi otomatis menjadi empat kelas dan masuk versi dataset. Delapan sampel ditinjau satu per satu sebelum persetujuan massal. Anotasi lain belum seluruhnya diperiksa manual; beberapa kotak bertumpuk masih mungkin ada.
- Ekspor YOLOv8 berada di `roboflow_export/`, dengan 833 gambar latih, 238 validasi, dan 119 uji. Statistik kotak dapat dicek memakai `audit_detection.py`.
- Detektor memakai bobot pra-latih YOLO11n. Skrip melatih pada bagian latih/validasi, lalu menghitung mAP pada bagian uji terpisah. Hasilnya disimpan di `models/detection_evaluation.json`.
- Setelah 12 epoch di CPU, hasil pada 119 gambar uji: **mAP50 0,769** dan **mAP50–95 0,709**. mAP50 per kelas: alpukat busuk 0,666; alpukat segar 0,771; pepaya busuk 0,768; pepaya segar 0,869. Kelas busuk hanya memiliki 14 dan 23 kotak dalam data uji, sehingga nilainya masih mudah berubah jika diuji pada foto baru.

## Menjalankan aplikasi

Di PowerShell, dari folder proyek:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat lokal yang dicetak Streamlit. Pilih **Deteksi tiap buah** untuk kotak lokasi dan kelas per buah, atau **Klasifikasi foto** untuk satu label seluruh gambar. Pilih foto atau kamera dan atur ambang keyakinan. Kedua model berada di `models/`.

Untuk prediksi dari terminal:

```powershell
.venv\Scripts\python.exe predict.py C:\path\to\foto.jpg
```

Perintah tersebut mencetak kelas, keyakinan, dan koordinat setiap kotak sebagai JSON.

## Menyiapkan ulang dan melatih

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe prepare_dataset.py
.venv\Scripts\python.exe train.py --epochs 15 --batch 16
```

Model baru dan evaluasi data uji akan tersimpan di `models/`. Untuk melatih ulang detektor:

```powershell
.venv\Scripts\python.exe train_detection.py roboflow_export\data.yaml --epochs 12 --imgsz 416
```

Bobot detektor tersimpan di `runs/buah_detector/weights/best.pt` dan disalin ke `models/buah_detector.pt`; setelah file itu ada, aplikasi menampilkan mode **Deteksi tiap buah**. Akurasi klasifikasi 90,0% dan mAP deteksi mengukur tugas yang berbeda.
