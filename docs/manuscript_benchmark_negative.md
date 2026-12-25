# Leakage-Controlled Evaluation of Multimodal Fusion for Vertebral Fragility and Instability Prediction: A Negative Benchmark Study

> **Status:** skeleton naskah Jalur A (target: Scopus Q2 CS/Informatics, mis. *Computers in Biology and Medicine* / *IEEE Access*).
> Angka diambil dari run Phase 4 v7 (`table4_model_comparison.*`, `table4_repeated_cv.*`, `phase4_summary.json`).
> Placeholder `[TODO: ...]` wajib diisi dari output Fase 1–3 sebelum submit.

## Authors
[Author names, affiliations, corresponding author]

## Abstract

**Background.** Multimodal fusion of clinical, radiomic, graph, and deep 3D imaging features is widely assumed to improve prediction of post-radiotherapy vertebral fragility (VF) and mechanical instability (VI). Evidence in small public cohorts with strict leakage control is limited.

**Methods.** We evaluated a physics-informed multimodal pipeline on the public `Spine-Mets-CT-SEG` cohort (N=55 labeled CT, 44 CV / 11 locked holdout) using a repeated stratified 5×5 cross-validation protocol. The evaluation was leakage-controlled at every level: the clinical+anatomical anchor (logistic regression) and all preprocessing (scaler, top-k selection, PCA) were fitted inside training folds only; checkpoint selection used SWA without validation-based selection. We compared a proposed graph-transformer model (PI-CMGT), six baselines, four architecture-level ablations, and three patient-level feature-fusion variants. Virtual dosiomics were calibrated on `OpenKBP` RTDOSE. Counterfactual dose escalation (15→30 fractions) and attention-based XAI were analysed.

**Results.** The frozen clinical+anatomical anchor achieved macro AUROC 0.6256 ± 0.0270. The full PI-CMGT model achieved 0.6244 ± 0.0269 (DeLong p=0.382 / 0.658 vs anchor), and all architecture ablations (Anchor Only, +Graph, +Swin, +Graph+Swin) were statistically indistinguishable (0.6241–0.6267). Patient-level feature-level fusion performed worse (macro AUROC 0.4512–0.4699; DeLong p<0.05 for most comparisons). [TODO: OpenKBP calibration metrics, e.g. MAE = X Gy; 3D gamma pass rate = Y%.] Counterfactual dose escalation was monotonic in 100% of 900 escalation steps, but the 15→30 fx effect was small (+0.011 macro probability) and group ordering reversed in the holdout.

**Conclusions.** On this N=55 public cohort, 3D, graph, and virtual-dosiomic modalities did not add measurable discrimination beyond the clinical+anatomical anchor. With a 95% CI half-width of ±0.1275, the study was underpowered to detect small effects; sample-size analysis indicates N≈183–358 for ±0.07–0.05 precision. We release the leakage-controlled protocol and benchmark as a reproducible evaluation framework and advise against claiming multimodal superiority on similarly sized cohorts.

**Keywords:** multimodal fusion; negative results; leakage-controlled evaluation; vertebral fragility; dose-volume; graph neural networks; reproducibility

## 1. Introduction

- Paragraf 1: Kebutuhan prediksi VF/VI pasca-radioterapi; klaim umum bahwa multimodal fusion (klinis + radiomics + 3D + dosiomics) meningkatkan performa.
- Paragraf 2: Masalah metodologis di small-N public cohorts: leakage seleksi fitur/checkpoint, tidak ada ablasi terkontrol, klaim berlebihan tanpa CI/DeLong.
- Paragraf 3: Celah: belum ada benchmark yang menguji apakah multimodal fusion benar-benar menambah nilai di atas anchor klinis+anatomi pada N=55 dengan protokol ketat.
- **Contributions (CS-scoped):**
  1. Leakage-controlled evaluation protocol for small-N multimodal fusion (in-fold anchor fitting, in-fold scaler/top-k/PCA, SWA without validation-based selection, repeated 5×5 CV, locked holdout).
  2. Systematic failure analysis at two levels: architecture-level residual fusion (4 controlled ablations) and feature-level patient fusion (3 variants).
  3. Calibrated physics-informed virtual dosiomics (OpenKBP-validated) + counterfactual monotonicity + attention XAI.
  4. Power analysis quantifying the detection limit of N=55 and reproducible benchmark artefacts.

## 2. Related Work

- Multimodal fusion in medical imaging (early/late/hybrid), GNN-based spine modelling.
- Physics-informed dosiomics and virtual dose fields.
- Negative results / reproducibility / leakage in ML for health; benchmark and reporting standards (TRIPOD+AI, CLAIM).

## 3. Materials and Cohort

- `Spine-Mets-CT-SEG`: 55 labeled CT patients (44 development, 11 locked holdout); `SPIDER`, `CC-Tumor-Heterogeneity`, `TCGA-CESC` for anatomical/domain context; `OpenKBP` (340 patients) for RTDOSE calibration.
- **Label derivation** `[TODO: concrete table: y_frag, y_instab definitions from annotations/SINS-Bilsky components; class counts; inter-rater if any]`.
- **Feature–target isolation rule:** fitur turunan label (kategori tipe lesi eksplisit, rasio kolaps) dilarang masuk input `[TODO: audit list of retained vs excluded features]`.
- Splits: patient-level stratified; seed 42.

## 4. Leakage-Controlled Evaluation Protocol

1. Clinical anchor (`LogReg`, C=0.2) and its scaler fit per training fold (`_fit_clinical_anchor`).
2. Node-level CT standardisation fit per training fold (`_restandardize_ct_fold_graphs`).
3. Feature-level fusion: scaler, univariate top-k (k=12), and Swin PCA (4 components) fit in-fold only.
4. SWA/EMA checkpoint used without validation-loss early stopping selection.
5. Primary evaluation: Repeated Stratified 5×5 CV on the 55 labeled patients (same splits/seeds across models).
6. Secondary: locked 5-fold train/val/holdout (N=44/11) for Table 4.
7. Metrics: AUROC per task + macro, AUPRC, F1, Brier, ECE; DeLong & McNemar for inference; bootstrap 95% CI on ensemble macro AUROC.

## 5. Models, Baselines, and Ablations

| Group | Models |
| :--- | :--- |
| Clinical baseline | LogReg clinical+anatomy anchor |
| 3D vision | ResNet-3D; Swin-Encoder (frozen/finetuned `[TODO: exact setting]`) |
| Tabular | Radiomics Only; Radiomics + EQD2 |
| Graph | Standard 2-layer GCN |
| Proposed | Full PI-CMGT (gated residual fusion of graph + Swin + dose on frozen anchor) |
| Architecture ablations | Anchor Only; Anchor+Graph; Anchor+Swin; Anchor+Graph+Swin |
| Feature-level fusion | Clin+Anat+Graph (LR); +Swin-PCA (LR); +Swin-PCA (GBDT) |

## 6. Results

### 6.1 Repeated 5×5 CV (primary, N=55)

[Insert Table 4B]

Key numbers:
- Anchor: macro 0.6256 ± 0.0270; Full PI-CMGT: 0.6244 ± 0.0269; DeLong p=0.382 / 0.658.
- All architecture ablations: 0.6241–0.6267 (±0.027–0.029) → no measurable contribution.
- Feature-level fusion: 0.4512–0.4699, significantly worse than anchor for most variants.
- Only weak baselines were significantly below the anchor (ResNet-3D p=0.0249; Radiomics p=0.0103; Radiomics+EQD2 p=0.0008/0.0061; GCN p=0.0435).

### 6.2 Locked holdout (N=11, exploratory)

[Insert Table 4]
- PI-CMGT = Clinical Baseline = 0.3607 macro AUROC; holdout too small for inferential claims.

### 6.3 Virtual dosiomics calibration (OpenKBP)

`[TODO: MAE (Gy), DVH error (D95/Dmean/Dmax), 3D gamma pass rate (3%/3mm), dan parameter kalibrasi]`

### 6.4 Segmentation backbone validation

`[TODO: Dice/IoU vertebra segmentation pada Spine-Mets-CT-SEG atau data validasi; jumlah pasien]`

### 6.5 Counterfactual dose escalation and XAI

- 900 escalation steps (15→20→25→30 fx), monotonic both tasks: **100%** both.
- cv_oof: osteolytic 0.5661→0.5773 (VF) / 0.5782→0.5897 (VI); intact 0.3920→0.4033 / 0.4258→0.4375 across 15→30 fx (Δ ≈ +0.011–0.012).
- holdout_ensemble ordering reverses: osteolytic 0.4663 < intact 0.5025 (VF) at 15 fx `[TODO: verify with counterfactual_summary.json v7]`.
- XAI attention exports: `xai_node_attention.csv`, `xai_edge_attention.csv` `[TODO: 1–2 qualitative findings]`.

### 6.6 Statistical power

- Anchor ensemble macro CI 0.6220 (0.493–0.748) → half-width ±0.1275 at N=55.
- Half-width ∝ 1/√N: ±0.07 → N≈183; ±0.06 → N≈248; ±0.05 → N≈358.
- Observed anchor-vs-PI-CMGT delta 0.0012 ≈ 1% of half-width → undetectable.

## 7. Discussion

- Fusion collapses to the anchor: with N≈35 training patients per fold and strong regularisation, residual/side branches become effectively inert; architecture choice is not the bottleneck.
- Feature-level fusion hurt performance: 50+ tabular dimensions swamp the ~5 clinical/anatomical signals under small-N top-k selection.
- Label signal is largely clinical/anatomical; 3D texture, graph topology, and virtual dosiomics carry little *additional* discriminative information in this cohort.
- Implication: benchmark papers should always report a tuned clinical anchor and report CIs/DeLong; otherwise reported multimodal gains may be noise or leakage.
- Counterfactual monotonicity confirms the physics constraint is satisfiable but does not validate clinical dose-response at this N.

## 8. Limitations

- N=55 single public cohort (44 CV + 11 holdout); no external validation.
- Labels derived from radiologist annotations; possible subjectivity and correlation with anatomy features.
- Virtual dose fields are synthetic (calibrated on OpenKBP, not patient-specific RTDOSE).
- Local test environment uses a compact 3D fallback without MONAI; GPU runs use SwinUNETR.
- `[TODO: any remaining confounders]`.

## 9. Reproducibility and Artefacts

- Code repository: `[URL]`; pinned deps; Phase 1–4 entrypoints (`job_phase1_*.py` … `job_phase4.py`).
- Outputs: Table 4/4B CSV+MD, `phase4_summary.json`, counterfactual summary, XAI CSVs, `all_models_predictions.csv`.
- Power analysis script: `scripts/phase4_benchmark_summary.py`.

---

## Table 4 (locked holdout + cv_oof, N=44 cv / 11 holdout)

| Split | N | Model | Frag AUROC | Instab AUROC | PerFold AUROC (F/I) | Macro AUROC | Macro AUPRC | Macro F1 | Brier | ECE | DeLong p (Frag / Instab) |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| cv_oof | 44 | Clinical Baseline (LogReg) | 0.7667 | 0.7019 | 0.7456 / 0.7029 | 0.7343 | 0.7856 | 0.6599 | 0.2040 | 0.1158 | 0.7282 / 0.5967 |
| cv_oof | 44 | SOTA 3D CNN (ResNet-3D) | 0.4802 | 0.4317 | 0.4778 / 0.5081 | 0.4559 | 0.4769 | 0.4130 | 0.2558 | 0.0424 | 0.0045 / 0.0071 |
| cv_oof | 44 | SOTA 3D Vision (Swin-Encoder) | 0.5146 | 0.5155 | 0.5867 / 0.6868 | 0.5151 | 0.5251 | 0.4672 | 0.2754 | 0.1602 | 0.0065 / 0.0551 |
| cv_oof | 44 | Tabular ML (Radiomics Only) | 0.5188 | 0.3520 | 0.5556 / 0.3443 | 0.4354 | 0.4575 | 0.4607 | 0.2906 | 0.1515 | 0.0212 / 0.0011 |
| cv_oof | 44 | Ablation: Radiomics + EQD2 (No Graph) | 0.4583 | 0.3561 | 0.4933 / 0.3456 | 0.4072 | 0.4303 | 0.4071 | 0.2961 | 0.1594 | 0.0005 / 0.0002 |
| cv_oof | 44 | Standard GNN (GCN) | 0.5583 | 0.3996 | 0.5144 / 0.4467 | 0.4789 | 0.4622 | 0.5239 | 0.2878 | 0.1920 | 0.0296 / 0.0028 |
| cv_oof | 44 | Proposed Full PI-CMGT | 0.7687 | 0.7060 | 0.7456 / 0.7071 | 0.7373 | 0.7858 | 0.6734 | 0.2046 | 0.1073 | — |
| holdout_test | 11 | Clinical Baseline (LogReg) | 0.4000 | 0.3214 | — | 0.3607 | 0.5394 | 0.4308 | 0.3099 | 0.2343 | 1.0000 / 1.0000 |
| holdout_test | 11 | SOTA 3D CNN (ResNet-3D) | 0.3667 | 0.3214 | — | 0.3441 | 0.5909 | 0.4333 | 0.2535 | 0.0655 | 0.8586 / 1.0000 |
| holdout_test | 11 | SOTA 3D Vision (Swin-Encoder) | 0.4000 | 0.5000 | — | 0.4500 | 0.5497 | 0.4683 | 0.2589 | 0.1555 | 1.0000 / 0.2386 |
| holdout_test | 11 | Tabular ML (Radiomics Only) | 0.5333 | 0.4286 | — | 0.4809 | 0.5576 | 0.2500 | 0.2806 | 0.1640 | 0.4788 / 0.5458 |
| holdout_test | 11 | Ablation: Radiomics + EQD2 (No Graph) | 0.3000 | 0.4643 | — | 0.3821 | 0.5458 | 0.4327 | 0.2805 | 0.1477 | 0.4054 / 0.2851 |
| holdout_test | 11 | Standard GNN (GCN) | 0.3000 | 0.1786 | — | 0.2393 | 0.4564 | 0.5853 | 0.3140 | 0.3809 | 0.6146 / 0.5271 |
| holdout_test | 11 | Proposed Full PI-CMGT | 0.4000 | 0.3214 | — | 0.3607 | 0.5394 | 0.4308 | 0.3092 | 0.2218 | — |

## Table 4B (Repeated 5×5 Stratified CV, N=55)

| Model | Frag AUROC (Mean ± SD) | Instab AUROC (Mean ± SD) | Macro AUROC (Mean ± SD) | Ens Macro (95% CI) | Macro AUPRC | Macro F1 | Brier | ECE | DeLong p (F/I) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clinical Baseline (LogReg) | 0.7061 ± 0.0162 | 0.5451 ± 0.0458 | 0.6256 ± 0.0270 | 0.6220 (0.493–0.748) | 0.6558 | 0.5934 | 0.2366 | 0.0851 | 0.3821 / 0.6585 |
| SOTA 3D CNN (ResNet-3D) | 0.5019 ± 0.0657 | 0.4321 ± 0.0545 | 0.4670 ± 0.0585 | 0.4394 (0.314–0.573) | 0.4998 | 0.3897 | 0.2517 | 0.0287 | 0.0249 / 0.0922 |
| SOTA 3D Vision (Swin-Encoder) | 0.5023 ± 0.0529 | 0.6003 ± 0.0360 | 0.5513 ± 0.0401 | 0.5626 (0.421–0.702) | 0.5631 | 0.4642 | 0.2499 | 0.0523 | 0.0636 / 0.3862 |
| Tabular ML (Radiomics Only) | 0.4523 ± 0.0440 | 0.3981 ± 0.0875 | 0.4252 ± 0.0401 | 0.4067 (0.292–0.531) | 0.4638 | 0.4570 | 0.2871 | 0.1568 | 0.0103 / 0.1268 |
| Ablation: Radiomics + EQD2 (No Graph) | 0.4374 ± 0.0509 | 0.3376 ± 0.0457 | 0.3875 ± 0.0324 | 0.3374 (0.234–0.453) | 0.4455 | 0.4606 | 0.3029 | 0.2032 | 0.0008 / 0.0061 |
| Standard GNN (GCN) | 0.4909 ± 0.0404 | 0.4061 ± 0.0539 | 0.4485 ± 0.0378 | 0.4493 (0.333–0.576) | 0.4706 | 0.4800 | 0.2781 | 0.1475 | 0.0435 / 0.1212 |
| Proposed Full PI-CMGT | 0.7053 ± 0.0167 | 0.5435 ± 0.0445 | 0.6244 ± 0.0269 | 0.6187 (0.486–0.744) | 0.6552 | 0.5979 | 0.2365 | 0.0870 | — |
| Ablation: Anchor Only | 0.7061 ± 0.0162 | 0.5451 ± 0.0458 | 0.6256 ± 0.0270 | 0.6220 (0.493–0.748) | 0.6558 | 0.5934 | 0.2366 | 0.0851 | 0.3821 / 0.6585 |
| Ablation: Anchor + Graph | 0.7067 ± 0.0163 | 0.5445 ± 0.0456 | 0.6256 ± 0.0271 | 0.6227 (0.493–0.749) | 0.6550 | 0.5944 | 0.2366 | 0.0851 | 0.3821 / 0.5240 |
| Ablation: Anchor + Swin | 0.7053 ± 0.0163 | 0.5440 ± 0.0478 | 0.6247 ± 0.0286 | 0.6206 (0.488–0.746) | 0.6550 | 0.5953 | 0.2365 | 0.0823 | 0.4795 / 0.8058 |
| Ablation: Anchor + Graph + Swin | 0.7048 ± 0.0169 | 0.5435 ± 0.0475 | 0.6241 ± 0.0286 | 0.6213 (0.489–0.746) | 0.6546 | 0.5953 | 0.2365 | 0.0823 | 0.4795 / 0.6585 |
| Feature Fusion: Clin+Anat+Graph (LR) | 0.5619 ± 0.0450 | 0.3405 ± 0.0157 | 0.4512 ± 0.0230 | 0.4173 (0.303–0.526) | 0.4937 | 0.4794 | 0.3037 | 0.2142 | 0.0273 / 0.0000 |
| Feature Fusion: Clin+Anat+Graph+Swin-PCA (LR) | 0.5728 ± 0.0344 | 0.3669 ± 0.0197 | 0.4699 ± 0.0137 | 0.4627 (0.342–0.577) | 0.5221 | 0.4795 | 0.3050 | 0.1992 | 0.0642 / 0.0063 |
| Feature Fusion: Clin+Anat+Graph+Swin-PCA (GBDT) | 0.5355 ± 0.0513 | 0.3936 ± 0.0433 | 0.4645 ± 0.0349 | 0.4594 (0.340–0.579) | 0.5149 | 0.4645 | 0.2816 | 0.1512 | 0.0377 / 0.0486 |

## TODO / Submission Checklist

- [ ] Isi semua `[TODO: ...]` (angka kalibrasi OpenKBP, Dice, audit label, XAI).
- [ ] Verifikasi kuartil jurnal di Scopus/SJR saat submission.
- [ ] Tambah referensi (belum ada sitasi di skeleton ini).
- [ ] Cek kepatuhan TRIPOD+AI & CLAIM checklist.
- [ ] Pastikan klaim sesuai angka (tidak ada klaim SOTA / validasi eksternal).
- [ ] Cek ulang angka counterfactual v7 dari `counterfactual_summary.json` (terutama urutan holdout).
