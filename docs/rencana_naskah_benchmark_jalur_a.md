# Rencana Naskah Jalur A — Leakage-Controlled Multimodal Benchmark (Negative Result)

Target: jurnal Scopus **Q2 Computer Science / Informatics** (bukan Q1 top-tier CS).

## 1. Posisi paper

Paper ini bukan klaim SOTA AUROC. Posisinya adalah **empirical evaluation study + benchmark & negative result**:

> Pada kohort publik N=55 (`Spine-Mets-CT-SEG`) dengan label fragilitas/instabilitas,
> fusi multimodal (radiomics graf, SwinUNETR 3D, virtual dosiomics) **tidak menambah**
> diskriminasi di atas anchor klinis+anatomi pada protokol evaluasi yang bebas leakage.

Kontribusi yang dijual (CS-scoped):

1. **Protokol evaluasi leak-free** untuk fusion multimodal small-N: anchor LR in-fold (fit,
   scaler, top-k, PCA semua di train fold), SWA tanpa seleksi val, Repeated Stratified 5×5 CV,
   holdout terkunci.
2. **Studi sistematis kegagalan fusion** pada dua level sekaligus: feature-level fusion
   (patient vector + in-fold PCA) dan architecture-level residual fusion (ablasi Graph/Swin/Dose).
3. **Analisis kausal & fisika**: virtual dosiomics terkalibrasi `OpenKBP`, counterfactual
   dose-escalation (15→30 fx, 900 langkah) monoton 100%, XAI node/edge.
4. **Power/statistical analysis**: bukti bahwa N=55 tidak mampu membedakan effect size kecil;
   CI ±0.13. Diperkuat dengan perhitungan sampel yang dibutuhkan.

## 2. Judul kandidat (CS-scoped, jangan sebut "proposed SOTA")

- *Leakage-Controlled Evaluation of Multimodal Fusion for Vertebral Fragility and Instability
  Prediction on Public Imaging Data: A Negative Benchmark Study*
- *When Multimodal Fusion Does Not Beat the Clinical Anchor: A Reproducible Benchmark on
  CT, Radiomics Graphs, and Virtual Dosiomics*

## 3. Urutan target jurnal

1. **Computers in Biology and Medicine** (Q1/Q2 CS, terima validation/benchmark kalau rigor kuat) — target utama.
2. **IEEE Access** (Q2 CS, broad, menerima benchmark/reproducibility) — alternatif kuat.
3. **Informatics in Medicine Unlocked** / **BMC Medical Informatics and Decision Making** (Q2/Q3) — fallback.
4. **Procedia Computer Science** / Scopus-indexed conference (ISBI/BIBM/SPIE MI) — cadangan.

Kuartil WAJIB diverifikasi ulang di Scopus/SJR saat submission (bisa berubah per category).

## 4. Bukti yang WAJIB ada sebelum submit

| Bukti | Sumber | Status |
| :--- | :--- | :--- |
| MAE / DVH / gamma virtual dosiomics vs RTDOSE OpenKBP | output Fase 3 | perlu angka final di naskah |
| Dice segmentasi vertebra / validasi backbone | output Fase 2 | perlu angka final |
| Audit derivasi label `y_frag`/`y_instab` + feature-target isolation | metadata `Spine-Mets-CT-SEG` | perlu tabel eksplisit |
| Tabel 4 & 4B (7 model + 4 ablasi + 3 feature fusion) | `outputs/phase4` | sudah ada (v7) |
| Counterfactual + monotonisitas | `counterfactual_summary.json` | sudah ada |
| XAI attention node/edge | `xai_*.csv` | sudah ada |
| Power analysis | dihitung dari CI makro | perlu ditulis |

Perhitungan ringkas (berdasarkan CI ensemble macro AUROC 0.6220 [0.493–0.748], half-width 0.1275, N=55):

- Setengah lebar CI ∝ 1/sqrt(N).
- Untuk half-width ±0.07 → N ≈ 55 × (0.1275/0.07)² ≈ **183**
- Untuk ±0.06 → N ≈ **248**
- Untuk ±0.05 → N ≈ **358**

Observed delta anchor vs full (0.6256 vs 0.6244 = 0.0012) ≈ 1% dari half-width CI → tidak terbedakan.

## 5. Struktur naskah (mapping ke artefak repo)

1. **Introduction** — masalah validasi fusion multimodal di small-N; celah reproducibility/leakage.
2. **Related Work** — baselines (ResNet-3D, Swin encoder, radiomics, GCN), anchor klinis, studi negative-result.
3. **Materials** — dataset, label derivation, splitting; audit.
4. **Leakage-controlled protocol** — anchor LR in-fold, SWA, Repeated 5×5, feature fusion in-fold PCA, posisi holdout.
5. **Experiments** — Table 4 (cv_oof + holdout), Table 4B (repeated CV), ablasi, counterfactual, XAI, power analysis.
6. **Discussion** — kenapa fusion kolaps ke anchor; implikasi untuk riset multimodal di data kecil.
7. **Limitations** — N=55, holdout N=11, label dari anotasi, tidak ada eksternal validation.
8. **Reproducibility** — kode, config, split, versi output (v4→v7).

## 6. Serangan reviewer yang harus diantisipasi

1. **"N=55 terlalu kecil"** → jawab dengan power analysis + posisikan sebagai batas data, bukan klaim mutlak.
2. **"Label derived dari fitur yang sama"** → tampilkan aturan feature-target isolation; jika ada komponen SINS di fitur, nyatakan risiko dan lakukan sensorisitas (hapus fitur tersebut).
3. **"Tidak ada validasi eksternal"** → akui eksplisit di limitations; holdout N=11 hanya eksploratif.
4. **"Negative result tidak menarik"** → tonjolkan protokol + bukti kuantitatif virtual dosiomics + counterfactual monoton.
5. **"Kenapa anchor klinis begitu dominan?"** → tunjukkan feature importance/SHAP anchor (Age/Sex/BMI + anatomi) sebagai temuan, bukan kebetulan.

## 7. Linimasa 10 hari

| Hari | Kerjaan |
| :--- | :--- |
| 1–2 | Kumpulkan angka validasi OpenKBP + segmentasi + audit label |
| 3–5 | Draft Methods + hasil (copy angka dari `phase4_summary.json`, `table4*`) |
| 6–7 | Draft Intro/Discussion dengan framing empirical study |
| 8 | Power analysis + Tabel/Figure final (minimal: pipeline, AUROC, counterfactual) |
| 9 | Internal review: cek klaim vs angka, TRIPOD+AI/CLAIM checklist |
| 10 | Submit ke CBM; siapkan fallback IEEE Access |

## 8. Klaim yang TIDAK boleh ditulis

- "Fusion never works" (harus: "pada kohort ini / N=55").
- "SOTA" / "mengalahkan baseline klinis" (tidak signifikan, p>0.3).
- "Validasi eksternal" (holdout N=11 terlalu kecil).
- "Pipeline siap klinis" (tidak ada kalibrasi klinis / validasi prospektif).

## 9. Jalur B paralel (untuk klaim metode baru nanti)

- Komunikasi RS untuk kohort retrospektif: CT + RTDOSE asli + skor SINS + follow-up fraktur.
- Target N ≥ 150–200; etik + anotasi radiolog.
- Kalau data didapat, ulangi protokol yang sama dan submit versi method ke Q1 CS/medical imaging.
