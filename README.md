# PI-CMGT: Physics-Informed Cross-Modality Graph-Transformer

Kerangka kerja riset untuk prediksi risiko fragilitas vertebra dan instabilitas mekanis tulang belakang pasca-radioterapi berbasis dataset publik (**SPIDER**, **Spine-Mets-CT-SEG**, **CC-Tumor-Heterogeneity**, **TCGA-CESC**, dan **OpenKBP**).

---

## Struktur Repositori

```text
.
├── configs/
│   └── datasets.yaml                  # Konfigurasi 5 dataset publik, parameter preprocessing & splitting
├── job_phase1_dryrun.py               # Entrypoint ComputeHub (Submit Job): uji manifest tanpa unduh besar
├── job_phase1_hemat.py                # Entrypoint ComputeHub (Submit Job): unduh + audit mode hemat (~50 GB)
├── job_phase1_full.py                 # Entrypoint ComputeHub (Submit Job): unduh + audit mode penuh (~65 GB)
├── job_phase1_preprocess.py           # Entrypoint ComputeHub (Submit Job): konversi NIfTI 1mm RAS, N4, reg, & split
├── job_phase1_finalize.py             # Entrypoint ComputeHub (Submit Job): finalisasi Fase 1 dari preprocessed/
├── job_phase2.py                      # Entrypoint ComputeHub (Submit Job): Fase 2 (TotalSegmentator + 3D SwinUNETR + Radiomics)
├── job_phase3.py                      # Entrypoint ComputeHub (Submit Job): Fase 3 (OpenKBP Calibration + Virtual Dosiomics + Graf)
├── job_phase4.py                      # Entrypoint ComputeHub (Submit Job): Fase 4 (PI-CMGT + Benchmark + XAI + Counterfactual)
├── job_imaging_figures.py             # Entrypoint ComputeHub (Submit Job): Generator Figure Imaging 600 DPI
├── main.py                            # Default GitHub entrypoint (mengarah ke job_imaging_figures)
├── scripts/
│   ├── setup_computehub.sh            # Setup library tambahan di ComputeHub UNISMUH (tanpa .venv)
│   ├── run_computehub_phase1_job.py   # Job Batch Fase 1 (CPU-only, 0 menit kuota GPU, aman saat laptop mati)
│   ├── run_phase1_preprocess.py       # CLI Preprocessing Fase 1 (NIfTI 1mm RAS, N4, registrasi, split)
│   ├── run_phase2.py                  # CLI Fase 2 (TotalSegmentator + 3D SwinUNETR + IBSI Radiomics)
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

## Panduan UNISMUH ComputeHub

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

### 2. Submit Job Batch via Form ComputeHub (`Daftar Job -> Submit Job`)

Pada form **Submit job baru**, Anda bisa memakai tab **Upload Folder** atau **GitHub**, pilih **Versi Python: `3.11`**, lalu isi **Entrypoint** dengan salah satu file siap-jalan di root proyek (tanpa argumen tambahan, **0 menit kuota GPU**):

* `job_phase1_dryrun.py` — Uji manifest & koneksi Zenodo/TCIA/OpenKBP tanpa mengunduh file besar.
* `job_phase1_hemat.py` — Unduh & audit mode hemat (~50 GB raw, filter `CC-Tumor-Heterogeneity` ke `MR/RTSTRUCT/REG` + hapus ZIP SPIDER setelah audit lulus).
* `job_phase1_full.py` — Unduh & audit mode penuh (~65 GB raw, cocok setelah tambahan storage 200 GB aktif).

Atau lewat Terminal (`Ctrl+\``) dengan CLI langsung:

```bash
python3 scripts/run_computehub_phase1_job.py --dataset all --mode dry-run
python3 scripts/run_computehub_phase1_job.py --dataset all --mode hemat --cleanup-spider-zips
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

### 5. Preprocessing NIfTI Isotropik 1mm RAS, N4, & Patient Split (Fase 1 Lanjutan)

Setelah semua 5 dataset lolos audit (`present`), jalankan **Entrypoint `job_phase1_preprocess.py`** di **Submit Job** (Python `3.11`, **0 menit kuota GPU**) atau lewat Terminal:

```bash
python3 scripts/run_phase1_preprocess.py --dataset all --workers 16
```

Keluaran tersimpan di `<data_root>/preprocessed/` (`preprocessed_manifest.csv`, `preprocessed_manifest_clean.csv`, serta `splits/patient_splits.csv` & `splits/patient_splits.json`).

### 6. Fase 2: Segmentasi 3D, Pelengkapan Sakrum, & *IBSI Bone Radiomics*

Jalankan **Entrypoint `job_phase2.py`** (atau tab **GitHub** yang otomatis menjalankan `main.py`, Versi Python `3.11`, GPU L40S dengan proteksi BF16 & plafon VRAM 10 GB):

```bash
python3 scripts/run_phase2.py --stage all --arch swinunetr --epochs 25 --workers 4
```

Keluaran tersimpan di `<data_root>/outputs/phase2/` (`table2_segmentation_summary.csv`, `table2_segmentation_summary.md`, dan `radiomics/radiomics_fold_{0..4}_{train,val,holdout}.csv`).

---

## Menjalankan Unit Test Lokal (Windows / CPU)

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```
