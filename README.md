# FreshScan - Deep Learning AoL

Paket ini berisi source code inti FreshScan yang sudah disiapkan dalam percakapan.

## Struktur folder

```text
AoL_DeepLearning/
├── dataset_clean/
│   ├── train/
│   ├── val/
│   └── test/
├── models/
│   └── checkpoints/
├── results/
│   ├── graphs/
│   ├── metrics/
│   └── confusion_matrix/
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── test_pipeline.py
│   └── test_train_checkpoint.py
└── requirements.txt
```

## Dataset

Folder `dataset_clean` tidak disertakan karena gambar dataset asli tidak tersedia di sesi ini. Salin folder `dataset_clean` milik project lokal ke root folder ini. Struktur kelas harus konsisten di `train`, `val`, dan `test`.

Dataset yang dibahas sebelumnya berisi 18 kelas. Nama kelas disimpan di `src/config.py`.

## Menjalankan

Buka folder project di VS Code. Jalankan file Python dari root project.

1. Jalankan `src/config.py` untuk memeriksa konfigurasi.
2. Jalankan `src/test_train_checkpoint.py` untuk menguji save/load checkpoint.
3. Jalankan `src/test_pipeline.py` untuk menguji dataset dan forward pass kedua model.
4. Jika pipeline lolos, jalankan `src/train.py` untuk memulai tiga eksperimen.

## Catatan

- Perangkat dipilih otomatis: Apple MPS, CUDA, lalu CPU.
- MobileNetV2 memakai pretrained ImageNet weights dan hanya classifier yang dilatih.
- Checkpoint disimpan per epoch di `models/checkpoints/`.
- Riwayat metrik disimpan di `results/metrics/`.
- Jangan menghapus checkpoint atau file `_completed.json` jika ingin melanjutkan eksperimen yang sudah berjalan.
- ZIP ini berisi source code inti yang dapat direkonstruksi dari percakapan, bukan salinan lengkap folder project lokal. Script audit/preparation dataset dan file dataset gambar tidak disertakan.
