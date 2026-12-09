# PI-CMGT: Physics-Informed Cross-Modality Graph-Transformer

Kerangka kerja riset untuk prediksi risiko fragilitas vertebra dan instabilitas mekanis tulang belakang pasca-radioterapi berbasis dataset publik (**SPIDER**, **Spine-Mets-CT-SEG**, **CC-Tumor-Heterogeneity**, **TCGA-CESC**, dan **OpenKBP**).

Rencana metodologi lengkap tersedia di [`rencana_kerja_riset_q1_pi_cmgt.md`](rencana_kerja_riset_q1_pi_cmgt.md) dan panduan resmi server kampus ada di [`panduan-mahasiswa.pdf`](panduan-mahasiswa.pdf).

---

## Struktur Repositori

```text
.
├── configs/
│   └── datasets.yaml                  # Konfigurasi 5 dataset publik, parameter preprocessing & splitting
├── scripts/
│   ├── setup_computehub.sh            # Setup library tambahan di ComputeHub UNISMUH (tanpa .venv)
│   ├── run_computehub_phase1_job.py   # Job Batch Fase 1 (CPU-only, 0 menit kuota GPU, aman saat laptop mati)
│   ├── download_datasets.py           # CLI unduh otomatis (Zenodo, TCIA NBIA REST API, OpenKBP)
│   ├── audit_datasets.py              # CLI audit integritas file & ringkasan JSON/Markdown
│   └── create_patient_splits.py       # CLI pembuat hold-out + 5-fold CV anti-data-leakage
├── src/pi_cmgt/
│   ├── config.py                      # Loader YAML, resolusi /persist & PI_CMGT_DATA_ROOT, safe ZIP extraction
│   └── data/
│       ├── zenodo_downloader.py       # Unduh SPIDER + verifikasi MD5
│       ├── tcia_downloader.py         # Query & unduh seri DICOM TCIA secara resumable
│       ├── openkbp_downloader.py      # Clone / unduh arsip OpenKBP (RTDOSE calibration)
│       ├── audit.py                   # Auditor integritas dataset
│       └── splitting.py               # Pembagian patient-level dengan verifikasi zero-leakage
└── tests/                             # Unit tests (offline/mocked, tanpa unduhan dataset besar)
```

---

## Panduan UNISMUH ComputeHub (Sesuai `panduan-mahasiswa.pdf`)

* **Pilih Python `3.11` (atau `3.10` default):** Keduanya sudah menyediakan **PyTorch 2.5.1 + CUDA 12.1** serta >250 paket bawaan. Hindari Python `3.13` karena kompatibilitas `pyradiomics`/`antspyx`.
* **Tanpa `.venv` & Jangan Install Ulang `torch`:** `pip install` di ComputeHub sudah otomatis terisolasi per akun & per versi Python di `/persist`.
* **Penyimpanan Permanen (`/persist`):** Simpan dataset di `/persist/pi_cmgt_data` dan log TensorBoard di `/persist/runs` (klik tombol **Lihat grafik** untuk memantau training secara gratis di CPU).
* **Kuota GPU & Job Batch:**
  * Skrip CPU-only (`run_computehub_phase1_job.py`, `download_datasets.py`, `audit_datasets.py`, `create_patient_splits.py`) **tidak memakai VRAM/CUDA** sehingga **0 menit kuota GPU**.
  * Untuk proses panjang (unduh dataset, preprocessing, dan training), jalankan melalui **`Daftar Job → Submit Job`** agar tetap berjalan meskipun laptop dimatikan.
* **Google Drive & GitHub Push:**
  * `drive.mount` tidak berlaku; untuk file Google Drive yang dibagikan publik gunakan `gdown`.
  * `git push` ke GitHub dijalankan lewat **Terminal (`Ctrl+\``)** menggunakan **Fine-Grained Personal Access Token** (`git config --global credential.helper store`).

### 1. Setup di ComputeHub (Sekali di Terminal Devbox/Notebook Python 3.11)

```bash
bash scripts/setup_computehub.sh
```

### 2. Uji Manifest Tanpa Mengunduh File Besar (`--mode dry-run`)

```bash
python3 scripts/run_computehub_phase1_job.py --dataset all --mode dry-run
```

### 3. Submit Job Batch Fase 1 (Laptop Boleh Mati Total, 0 Menit Kuota GPU)

```bash
# Mode hemat: filter CC-Tumor-Heterogeneity ke MR/RTSTRUCT/REG (~50 GB raw, hemat ~12.5 GB)
python3 scripts/run_computehub_phase1_job.py --dataset all --mode hemat --cleanup-spider-zips

# Atau mode penuh (~65 GB raw) setelah tambahan storage 200 GB aktif:
python3 scripts/run_computehub_phase1_job.py --dataset all --mode full
```

> **Catatan Metadata Klinis TCIA:** Unduhan via NBIA API mengambil seri citra DICOM & `DICOM-SEG`/`RTSTRUCT`. Spreadsheet klinis pendamping dari halaman koleksi TCIA / IDC ditempatkan ke subfolder `<data_root>/raw/<collection>/clinical/`.

### 4. Audit Manual & Pembuatan *Patient-Level Split*

```bash
python3 scripts/audit_datasets.py --data-root /persist/pi_cmgt_data --inspect-headers

python3 scripts/create_patient_splits.py \
  --manifest path/to/patient_series_manifest.csv \
  --stratify-col label_fragility \
  --holdout-ratio 0.2 \
  --n-folds 5 \
  --seed 42
```

---

## Menjalankan Unit Test Lokal (Windows / CPU)

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```
