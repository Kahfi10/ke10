# Rencana Kerja Penelitian (*Research Work Plan* — Standar Q1)

## Judul Final Penelitian
> **"Physics-Informed Cross-Modality Graph-Transformer with Virtual Dosiomics for Predicting Post-Radiotherapy Vertebral Fragility and Mechanical Spinal Instability"**

### Metadata Penelitian & Infrastruktur
* **Target Publikasi Q1:** *Medical Image Analysis* (MedIA), *IEEE Transactions on Medical Imaging* (IEEE TMI), atau *Computers in Biology and Medicine* (CBM).
* **Arsitektur Komputasi (*Hybrid Workflow*):**
  * **Lingkungan Lokal (`d:\ke10`):** Windows, Python 3.11 (CPU-only, sisa penyimpanan ~59 GB) — digunakan untuk perancangan arsitektur kode, *unit testing* berbasis *mini-sample*, manajemen versi, serta penyusunan manuskrip dan figure publikasi.
  * **Server Komputasi Kampus (ComputeHub Lab IF Unismuh):** `https://computehub.lab.if.unismuh.ac.id/welcome` — digunakan untuk akuisisi penuh repositori dataset publik, harmonisasi NIfTI 3D, segmentasi berbasis GPU, ekstraksi fitur *radiomics/dosiomics* skala penuh, dan pelatihan model `PI-CMGT` beserta seluruh studi ablasi.
* **Standar Audit & Kepatuhan Pelaporan:** **TRIPOD+AI (2024)**, **CLAIM (2024)**, dan **IBSI** (*Image Biomarker Standardisation Initiative*).

---

## 1. Ringkasan Eksekutif & Pilar Kebaruan (*Novelty & SOTA*)

Penelitian ini merancang kerangka kerja komputasional lintas-disiplin (*Computer Science* & *Medical Imaging / Radiation Oncology*) yang dieksekusi sepenuhnya menggunakan **5 dataset publik terbuka** (*independent researcher friendly*), namun dirancang untuk lolos audit metodologis ketat reviewer jurnal **Q1**.

### Empat Pilar Kebaruan Utama:
1. **Externally Calibrated Physics-Informed Virtual Dosiomics:** Mengatasi ketiadaan matriks dosis rumah sakit (`RTDOSE`) pada kohort publik dengan membangun generator medan dosis 3D berbasis atenuasi efektif dan *OAR spinal-cord sparing kernel*, disertai konversi radiobiologi **EQD2** ($\alpha/\beta = 3\text{ Gy}$ untuk jaringan tulang/trabekula *late-responding*). Berbeda dari pendekatan sintetis murni, generator ini **dikalibrasi dan divalidasi secara eksternal** terhadap `RTDOSE` klinis asli dari kohort `OpenKBP` sebelum diterapkan pada dataset tanpa `RTDOSE`.
2. **Anatomical Trabecular-to-Canal Graph ($\mathcal{G} = (\mathcal{V}, \mathcal{E})$):** Merepresentasikan segmen tulang belakang torakolumbal–lumbosakral (`T12–S1` dan sakrum) sebagai graf spasial dengan vektor atribut mikroarsitektur trabekula (*IBSI-compliant bone radiomics*) serta *edge* yang memodelkan penyaluran beban aksial (*craniocaudal axial loading*) dan kedekatan geometris terhadap kanal spinal (*epidural compromise*).
3. **FOV-Harmonized Unpaired Cross-Modality Domain Adaptation ($\text{CT} \leftrightarrow \text{MRI}$):** Menyelaraskan representasi fitur struktural antara CT metastasis tulang (`Spine-Mets-CT-SEG`) dan MRI lumbosakral/pelvis (`SPIDER`, `CC-Tumor-Heterogeneity`, `TCGA-CESC`) pada ruang anatomi kanonik menggunakan *sub-graph masking* untuk menangani perbedaan *Field-of-View* (FOV) dan *pathological domain shift* tanpa memerlukan citra berpasangan dari pasien yang sama.
4. **Biophysically Constrained *In-Silico* Counterfactual Dose-Escalation:** Menyediakan *in-silico stress-testing* biofisik dengan *radiobiological monotonicity constraint* untuk memetakan sensitivitas risiko fragilitas dan instabilitas mekanis saat fraksinasi ditingkatkan secara bertahap ($15 \rightarrow 20 \rightarrow 25 \rightarrow 30$ fraksi) pada trabekula sehat versus osteolitik/rapuh—diposisikan secara ketat sebagai simulasi sensitivitas biofisik, bukan klaim kausalitas uji klinis acak (RCT).

---

## 2. Kurasi Dataset Publik, Strategi *Ground-Truth* Anti-Circularity, & Harmonisasi FOV

Seluruh eksperimen memanfaatkan kombinasi terstruktur dari lima repositori terbuka berikut:

| Nama Dataset | Sumber | Ukuran & Modalitas | Skema Label Asli & Catatan Teknis | Peran dalam Pipeline `PI-CMGT` |
| :--- | :--- | :--- | :--- | :--- |
| **SPIDER** | Zenodo | 218–257 pasien (447–500+ seri); MRI sagital T1w, T2w, T2-SPACE (`.mha`) | Skema *bottom-up*: `1..N` vertebra lumbal, `100` kanal spinal, `201+` IVD (**tidak menyertakan masker sakrum**); metadata Pfirrmann/Modic/Spondylolisthesis | Pelatihan segmentasi vertebra lumbal & kanal spinal, ekstraksi tekstur tulang MRI sehat/degeneratif, serta basis penambah masker sakrum via `TotalSegmentator` (CT/MRI) yang diaudit manual pada subset |
| **Spine-Mets-CT-SEG** | TCIA / IDC | **55 pasien**; CT perencanaan radioterapi tulang belakang (DICOM + DICOM-SEG) | Masker vertebra per level, delineasi lesi (*Lytic*, *Blastic*, *Mixed*), anotasi fraktur patologis & metadata klinis | **Kohort supervisi utama** untuk pelatihan klasifikasi lesi, ekstraksi label *ground-truth* fragilitas & instabilitas mekanis, serta adaptasi CT |
| **CC-Tumor-Heterogeneity** | TCIA | **23 pasien** kanker serviks FIGO IB2–IVA; MRI multiparametrik serial (T1w, T2w, DCE, DWI), PET/CT, `RTSTRUCT` | Citra longitudinal pra- & intra-radioterapi (2–4 minggu selama terapi) beserta *follow-up* lokal | Pemodelan dinamika jaringan pelvis–lumbosakral longitudinal lintas titik dosis & pelatihan registrasi deformabel |
| **TCGA-CESC** | TCIA / GDC | Kohort kanker serviks multi-pusat; citra pelvis (MRI/CT) & metadata klinis | Data klinis, stadium, dan citra pelvis–lumbosakral terbuka | Kohort validasi eksternal distribusi fitur anatomi pelvis–lumbosakral & konsistensi domain shift pada populasi kanker serviks |
| **OpenKBP** | AAPM Grand Challenge / Open-Access | **340 pasien** radioterapi; `CT + RTSTRUCT + RTDOSE` klinis asli | Distribusi dosis 3D terhitung (`RTDOSE`) dan kontur target/OAR (`RTSTRUCT`) standar | **Kohort kalibrasi & validasi eksternal independen** khusus untuk menguji dan mengkalibrasi akurasi *Virtual Dose-Field Generator* sebelum diterapkan pada kohort tanpa `RTDOSE` |

### 2.1 Definisi *Ground-Truth* & Pencegahan *Circularity* (*Target Leakage*)
Untuk menghindari kritik reviewer Q1 terkait label sintetis yang diturunkan secara melingkar dari fitur input:
* **Target 1 — *Vertebral Fragility Risk* ($y_{\text{frag}}$):** Ditetapkan secara ketat dari anotasi fraktur patologis / *vertebral body collapse* serta keberadaan lesi osteolitik destruktif pada metadata klinis dan masker radiologis terverifikasi di `Spine-Mets-CT-SEG`—sepenuhnya independen dari keluaran generator *virtual dosiomics*.
* **Target 2 — *Mechanical Spinal Instability & Epidural Compromise* ($y_{\text{instab}}$):** Diturunkan dari sub-komponen radiologis objektif **Spinal Instability Neoplastic Score (SINS)** yang tersedia dari pencitraan (*junctional/mobile location*, *bone lesion quality* [lytic = +2, mixed = +1, blastic = 0], *spinal alignment*, *vertebral body collapse*, dan *posterolateral involvement*) serta indeks kedekatan/invasi kanal berbasis skor **Bilsky ESCC** (*Epidural Spinal Cord Compression* proxy).
* **Aturan *Feature-Target Isolation*:** Variabel diskrit atau skor geometris mentah yang dipakai untuk membentuk definisi label $y_{\text{frag}}$ maupun $y_{\text{instab}}$ (misalnya kategori tipe lesi eksplisit atau rasio kolaps target) **dilarang keras** dimasukkan kembali sebagai fitur masukan model, sehingga model wajib belajar dari tekstur mikroarsitektur trabekula (*radiomics*), profil gradien dosis, dan topologi graf.

### 2.2 Strategi Harmonisasi *Field-of-View* (FOV) & Penanganan *Domain Shift*
Keempat kohort anatomis memiliki cakupan FOV yang tidak identik: `SPIDER` mencakup `L1–L5` (tanpa sakrum terlabel), `Spine-Mets-CT-SEG` mencakup segmen torakolumbal hingga lumbosakral, sedangkan `CC-Tumor-Heterogeneity` dan `TCGA-CESC` berpusat pada pelvis (sering hanya menangkap `L5–Sakrum` secara utuh). Untuk mencegah bias struktural:
1. **Pemetaan Koordinat Anatomi Kanonik:** Seluruh level vertebra dipetakan ke indeks anatomi absolut terstandar (mengonversi skema *bottom-up* `SPIDER` dengan verifikasi posisi taut lumbosakral, dan melengkapi masker `S1`/sakrum menggunakan `TotalSegmentator` yang diaudit secara visual pada subset uji).
2. **Sub-Graph Masking & Node Availability Mask:** Pada graf $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, setiap node membawa indikator visibilitas $m_v \in \{0, 1\}$. Operasi *message passing* GAT dan *Cross-Attention* hanya menghitung atensi atas node dan *edge* yang valid pada FOV pasien tersebut sehingga vertebra yang terpotong FOV tidak menimbulkan *zero-padding artifact*.
3. **Alignment Domain Non-Paired:** Penyelarasan distribusi laten antara domain CT onkologi, MRI non-onkologi (`SPIDER`), dan MRI pelvis onkologi (`CC-Tumor-Heterogeneity` / `TCGA-CESC`) diterapkan khusus pada ruang fitur trabekula tulang yang dinormalisasi per modalitas.

---

## 3. Formulasi Matematis & Arsitektur `PI-CMGT`

### 3.1 Generator Medan Dosis Virtual & Konversi Radiobiologi $\text{EQD}_2$
Pada koordinat spasial 3D $\mathbf{x} \in \Omega$, intensitas dosis virtual $D_{\text{virt}}(\mathbf{x})$ dimodelkan menggunakan kernel atenuasi efektif berbasis jarak terhadap volume target klinis (*CTV/GTV proxy*) dan faktor pelindungan organ berisiko (*OAR spinal-cord sparing*):

$$D_{\text{virt}}(\mathbf{x}) = D_{\text{presc}} \cdot \exp\bigl(-\mu_{\text{eff}} \cdot d_{\text{target}}(\mathbf{x})\bigr) \cdot \Psi_{\text{OAR}}(\mathbf{x})$$

dengan $D_{\text{presc}} = n_{\text{fx}} \cdot d_{\text{fx}}$ adalah dosis preskripsi total ($n_{\text{fx}} \in \{15, 20, 25, 30\}$ fraksi), $\mu_{\text{eff}}$ adalah koefisien atenuasi spasial terkalibrasi pada `OpenKBP`, $d_{\text{target}}(\mathbf{x})$ adalah jarak Euclidean tertransformasi terhadap kontur target, dan $\Psi_{\text{OAR}}(\mathbf{x}) \in (0, 1]$ memodelkan penurunan gradien dosis tajam (*steep dose gradient*) di sekitar kanal spinal:

$$\Psi_{\text{OAR}}(\mathbf{x}) = 1 - \alpha_{\text{spare}} \cdot \exp\left(-\frac{d_{\text{canal}}(\mathbf{x})^2}{2\sigma_{\text{canal}}^2}\right)$$

Untuk menyetarakan dampak biologis lintas skema fraksinasi pada jaringan tulang/trabekula (*late-responding tissue* dengan $\alpha/\beta = 3\text{ Gy}$), seluruh peta dosis virtual dikonversi ke *Equivalent Dose in 2 Gy fractions* ($\text{EQD}_2$):

$$\text{EQD}_2(\mathbf{x}) = D_{\text{virt}}(\mathbf{x}) \cdot \frac{d_{\text{fx}}(\mathbf{x}) + \alpha/\beta}{2 + \alpha/\beta}, \quad \frac{\alpha}{\beta} = 3\text{ Gy}$$

### 3.2 Konstruksi Graf Spasial *Trabecular-to-Canal*
Setiap pasien direpresentasikan sebagai graf berarah/berbobot $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, di mana setiap node $v \in \mathcal{V}$ berkorespondensi dengan segmen korpus vertebra (`T12–S1` dan sakrum yang terlihat dalam FOV). Vektor fitur awal node $v$ dibentuk melalui konkatenasi:

$$\mathbf{h}_v^{(0)} = \bigl[\,\mathbf{f}_{\text{rad}}(v) \parallel \mathbf{f}_{\text{dose}}(v) \parallel \mathbf{f}_{\text{morph}}(v)\,\bigr]$$

yang masing-masing memuat fitur tekstur *IBSI bone radiomics* ($\mathbf{f}_{\text{rad}}$), statistik dan gradien $\text{EQD}_2$ virtual ($\mathbf{f}_{\text{dose}}$), serta posisi anatomi kanonik dan kedekatan kanal ($\mathbf{f}_{\text{morph}}$). *Edge* $(u, v) \in \mathcal{E}$ menghubungkan ruas vertebra berdekatan secara kraniokaudal ($u \leftrightarrow v$) dan taut ke kanal spinal dengan bobot mekanis awal:

$$e_{uv} = w_{\text{axial}} \cdot \exp\left(-\frac{\lvert z_u - z_v \rvert}{\tau_z}\right) + w_{\text{canal}} \cdot \exp\left(-\frac{d_{\text{canal}}(u, v)}{\tau_c}\right)$$

### 3.3 Fungsi Objektif *Multi-Task* & Regularisasi *Physics-Informed*
Model `PI-CMGT` menggabungkan *cross-modality encoder*, lapisan *Graph Attention Network* (GAT) yang sensitif terhadap *edge* mekanis, dan *Multi-Head Cross-Attention Transformer* untuk memprediksi probabilitas $\hat{y}_{\text{frag}}$ dan $\hat{y}_{\text{instab}}$ secara simultan dengan fungsi objektif total:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{frag}} + \lambda_1 \mathcal{L}_{\text{instab}} + \lambda_2 \mathcal{L}_{\text{DA}} + \lambda_3 \bigl(\mathcal{L}_{\text{axial}} + \mathcal{L}_{\text{mono}}\bigr)$$

Keterangan komponen objektif:
* $\mathcal{L}_{\text{frag}}, \mathcal{L}_{\text{instab}}$: *Class-balanced Focal Binary Cross-Entropy* untuk mengatasi ketidakseimbangan kelas kejadian fraktur/instabilitas.
* $\mathcal{L}_{\text{DA}}$: *Maximum Mean Discrepancy* (MMD) + *Domain Adversarial Alignment* antara representasi laten CT dan MRI pada ruang anatomi bersama.
* $\mathcal{L}_{\text{axial}}$ (*Axial Load Continuity Penalty*): menjaga kehalusan gradien risiko antar-ruas berurutan proporsional terhadap bobot penyaluran beban aksial $e_{uv}$.
* $\mathcal{L}_{\text{mono}}$ (*Radiobiological Monotonicity Constraint*): menghukum prediksi yang melanggar hukum biofisik radioterapi apabila kenaikan $\text{EQD}_2$ ($\Delta \text{EQD}_2 > 0$) pada segmen identik justru menurunkan probabilitas kerusakan tulang ($\max(0, \hat{y}(D_1) - \hat{y}(D_2))$ untuk $D_2 > D_1$).

---

## 4. Infrastruktur Komputasi & Alur Kerja *Hybrid* (Lokal $\leftrightarrow$ ComputeHub Unismuh)

Mengingat keterbatasan GPU dan kapasitas disk pada mesin lokal, eksekusi penelitian dibagi secara tegas antara stasiun kerja lokal dan server komputasi kampus **ComputeHub Lab IF Unismuh** (`https://computehub.lab.if.unismuh.ac.id/welcome`):

| Komponen Kerja | Mesin Lokal (`d:\ke10`, Windows / Python 3.11) | Server Kampus (**ComputeHub Lab IF Unismuh**) |
| :--- | :--- | :--- |
| **Kapasitas & Peran** | CPU-only, sisa disk ~59 GB; *authoring* kode, *linting*, *unit test* dengan *synthetic/mini-volume*, dan penulisan manuskrip/figure | Multi-core CPU + GPU + penyimpanan terpusat besar; unduh dataset penuh, preprocessing NIfTI, segmentasi 3D, ekstraksi fitur, dan pelatihan model |
| **Akuisisi Data Otomatis** | Menyusun & memvalidasi skrip CLI unduh + audit (*Zenodo REST API*, *TCIA NBIA REST API / `tcia_utils` / `idc-index`*, *OpenKBP*) | Menjalankan skrip unduh penuh secara paralel, verifikasi *checksum/DICOM completeness*, dan penyusunan manifest SQLite/CSV |
| **Pelatihan & Evaluasi** | Evaluasi tabel metrik, *bootstrapping* statistik, plot 600 DPI dari file hasil CSV/JSON ringan | Pelatihan `nnU-Net v2`/`SwinUNETR`, eksperimen *5-fold CV* `PI-CMGT`, 7 pembanding SOTA/ablasi, dan inferensi kontrafaktual |

### Protokol Akuisisi Otomatis (Zenodo + TCIA + OpenKBP)
Seluruh unduhan data pada ComputeHub dijalankan melalui skrip deterministik yang mencatat versi dataset, tanggal akses, jumlah pasien, dan log integritas volume:
1. **Zenodo API (`SPIDER`):** Mengunduh arsip citra `.mha`, masker segmentasi, serta file CSV grading radiologis, lalu memverifikasi kecocokan setiap ID seri dengan metadata CSV.
2. **TCIA / IDC (`Spine-Mets-CT-SEG`, `CC-Tumor-Heterogeneity`, `TCGA-CESC`):** Menggunakan `tcia_utils` / *NBIA REST API* atau `idc-index` untuk mengunduh seri CT, MRI, `DICOM-SEG`, dan `RTSTRUCT` beserta *clinical spreadsheets* pendamping tanpa intervensi klik manual.
3. **OpenKBP:** Mengambil paket kontur dan `RTDOSE` standar untuk validasi kalibrasi dosis.

---

## 5. Rencana Kerja Terstruktur (18 Minggu / 5 Fase)

### Fase 1: Akuisisi Otomatis, Audit Integritas, & Harmonisasi Spasial (Minggu 1–3)
* **Tugas 1.1 (Setup Infrastruktur & Skrip Akuisisi Otomatis):** Menyiapkan struktur repositori standar, *environment* ComputeHub (`PyTorch`, `MONAI`, `PyTorch Geometric`, `SimpleITK`, `PyRadiomics`, `tcia_utils`), dan menjalankan skrip unduh + audit integritas otomatis untuk **kelima dataset** (`SPIDER`, `Spine-Mets-CT-SEG`, `CC-Tumor-Heterogeneity`, `TCGA-CESC`, dan `OpenKBP`).
* **Tugas 1.2 (Standarisasi Volume & Konversi Format):** Mengonversi `.mha`, DICOM, `DICOM-SEG`, `RTSTRUCT`, dan `RTDOSE` ke format NIfTI standar dalam ruang *isotropic voxel spacing* ($1.0 \times 1.0 \times 1.0\text{ mm}^3$, orientasi kanonik `RAS`), menerapkan *N4 bias field correction* pada MRI, serta normalisasi intensitas adaptif (*windowing* tulang CT dan *Z-score* persentil pada MRI).
* **Tugas 1.3 (*Strict Patient-Level Data Splitting*):** Membagi data ke dalam *stratified 5-fold cross-validation* dan *locked hold-out test set* secara ketat pada **level pasien** (serta memastikan seluruh *pipeline* seleksi fitur dan kalibrasi hanya melihat *training fold*) untuk menjamin *zero data leakage*.
* **Tugas 1.4 (Registrasi Longitudinal & Pemetaan Label Awal):** Melakukan registrasi deformabel antar-waktu (`ANTsPy` / `SimpleITK`) pada seri `CC-Tumor-Heterogeneity`, serta mengekstraksi tabel label *ground-truth* $y_{\text{frag}}$ dan $y_{\text{instab}}$ sesuai aturan *Feature-Target Isolation*.
* **Deliverable:** Manifest audit kelima dataset, volume NIfTI terstandar, dan file indeks pembagian *patient-level* terkunci.

### Fase 2: Segmentasi Otomatis, Pelengkapan Sakrum, & Ekstraksi *IBSI Bone Radiomics* (Minggu 4–6)
* **Tugas 2.1 (Pelatihan Backbone Segmentasi & Harmonisasi Label):** Melatih model segmentasi 3D (`nnU-Net v2` / `MONAI SwinUNETR`) untuk memisahkan korpus vertebra, elemen posterior, dan kanal spinal. Skema *bottom-up* `SPIDER` dipetakan ke indeks anatomi kanonik, sedangkan masker sakrum/`S1` yang tidak tersedia pada `SPIDER` dilengkapi menggunakan `TotalSegmentator` dengan audit verifikasi visual pada subset sampel.
* **Tugas 2.2 (Validasi Segmentasi):** Mengevaluasi akurasi masker anatomi per struktur menggunakan *Dice Similarity Coefficient* (DSC), *Normalized Surface Dice* (NSD), dan *95th percentile Hausdorff Distance* (HD95).
* **Tugas 2.3 (Ekstraksi Fitur *IBSI-Compliant Bone Radiomics*):** Menggunakan `PyRadiomics` berstandar IBSI untuk mengekstraksi fitur *shape*, *first-order*, dan matriks tekstur (*GLCM*, *GLRLM*, *GLSZM*, *NGTDM*) pada ROI trabekula intra-vertebral (dengan erosi kortikal terkalibrasi) dan zona korteks.
* **Tugas 2.4 (Seleksi Fitur Stabil *In-Fold*):** Menghitung stabilitas fitur terhadap *spatial perturbation* (*Intraclass Correlation Coefficient*, $\text{ICC} \ge 0.85$) dan menghapus fitur redundan ($\lvert r \rvert > 0.90$) **secara ketat di dalam masing-masing training fold**.
* **Deliverable:** Bobot model segmentasi terlatih, laporan DSC/NSD/HD95, dan matriks fitur *trabecular bone radiomics* bebas kebocoran data.

### Fase 3: Kalibrasi *Virtual Dosiomics* (`OpenKBP`) & Konstruksi Graf Spasial (Minggu 7–9)
* **Tugas 3.1 (Implementasi & Kalibrasi Eksternal *Virtual Dose-Field Generator*):** Mengembangkan generator medan dosis 3D berbasis persamaan pada Subbagian 3.1 dan mengkalibrasi parameter $(\mu_{\text{eff}}, \alpha_{\text{spare}}, \sigma_{\text{canal}})$ terhadap matriks `RTDOSE` asli pada kohort `OpenKBP` menggunakan metrik validasi **MAE (Gy)**, **galat DVH ($D_{95}, D_{\text{mean}}, D_{\max}$)**, dan **3D Gamma Passing Rate (3%/3mm)**.
* **Tugas 3.2 (Simulasi Protokol & Ekstraksi *3D Virtual Dosiomics* $\text{EQD}_2$):** Membangkitkan peta $\text{EQD}_2$ ($\alpha/\beta = 3\text{ Gy}$) untuk protokol standar (20–25 fraksi) dan eskalasi (30 fraksi), lalu mengekstraksi fitur gradien dosis spasial dan statistik dosis lokal per ruas tulang belakang.
* **Tugas 3.3 (Konstruksi Graf Spasial dengan *Sub-Graph Masking*):** Membangun *Trabecular-to-Canal Graph* $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ (`PyTorch Geometric`) lengkap dengan bobot *edge* mekanis $e_{uv}$ dan *node visibility mask* $m_v$ untuk menangani variasi FOV lintas dataset.
* **Deliverable:** Modul Python *Virtual Dose-Field Generator* terkalibrasi, laporan validasi dosis pada `OpenKBP`, dan *dataset object* graf siap latih.

### Fase 4: Pelatihan `PI-CMGT`, *Benchmark* SOTA Eksternal, Ablasi, & Simulasi Kontrafaktual (Minggu 10–13)
* **Tugas 4.1 (Implementasi Arsitektur `PI-CMGT`):** Menggabungkan *Cross-Modality Feature Encoder* ($\text{CT} \leftrightarrow \text{MRI}$), *Edge-Aware Graph Attention Network* (GAT), dan *Multi-Head Cross-Attention Transformer* yang dioptimalkan dengan objektif total $\mathcal{L}_{\text{total}}$ (termasuk $\mathcal{L}_{\text{DA}}, \mathcal{L}_{\text{axial}}, \mathcal{L}_{\text{mono}}$).
* **Tugas 4.2 (Pelatihan *Multi-Task*):** Melatih model secara end-to-end (5-fold CV di ComputeHub) untuk memprediksi $y_{\text{frag}}$ dan $y_{\text{instab}}$ secara simultan dengan penyetelan hiperparameter sistematis.
* **Tugas 4.3 (*Benchmarking* SOTA Eksternal & Studi Ablasi Sistematis):** Membandingkan performa pada set uji *hold-out* dan lintas-fold terhadap **7 konfigurasi pembanding**:
  1. *Clinical Baseline:* Skor klinis SINS/radiologis + *Logistic Regression*.
  2. *SOTA 3D CNN:* `3D ResNet-50 / DenseNet-121` (citra saja).
  3. *SOTA 3D Vision Backbone:* `3D SwinUNETR / MedNeXt` *Classifier*.
  4. *Tabular ML Baseline:* *Bone Radiomics* + `XGBoost / LightGBM`.
  5. *Ablasi Dosiomics:* *Bone Radiomics* + *3D Virtual Dosiomics* (tanpa graf).
  6. *Standard GNN Baseline:* `GCN / GraphSAGE` standar (tanpa *Cross-Attention* & tanpa *Physics-Informed Loss*).
  7. *Proposed Full `PI-CMGT`:* *Cross-Modality* + *Calibrated EQD2 Virtual Dosiomics* + *Trabecular-to-Canal Graph* + *Physics-Informed Regularization*.
  Seluruh perbandingan AUROC diuji signifikansinya secara statistik menggunakan **DeLong's test** dan **McNemar's test** ($p < 0.05$).
* **Tugas 4.4 (*In-Silico Counterfactual Dose-Escalation Simulation*):** Menjalankan simulasi sensitivitas trayektori risiko saat fraksi ditingkatkan ($15 \rightarrow 20 \rightarrow 25 \rightarrow 30$ fraksi) dengan penegakan *monotonicity constraint* pada kelompok trabekula sehat vs. trabekula osteolitik/rapuh.
* **Deliverable:** *Checkpoint* model terbaik lintas-*fold*, tabel perbandingan 7 model lengkap dengan uji DeLong, dan kurva trayektori simulasi kontrafaktual.

### Fase 5: Evaluasi Klinis, XAI, Audit Q1, Visualisasi 600 DPI, & Penulisan Manuskrip (Minggu 14–18)
* **Tugas 5.1 (Evaluasi Klinis, Kalibrasi, & Utilitas):** Menghitung *AUROC*, *AUPRC* (dengan *95% Confidence Interval* via *1000-bootstrap*), *F1-Score*, *Sensitivity/Specificity*, *Brier Score*, *Expected Calibration Error* (ECE), *Calibration Curve*, dan *Decision Curve Analysis* (DCA) pada berbagai ambang batas keputusan klinis.
* **Tugas 5.2 (*Explainable AI* & Audit Anatomis):** Menghasilkan peta atensi spasial (*3D Grad-CAM*, *GAT Edge/Node Attention Weights*, dan *Integrated Gradients*) pada irisan sagital/aksial untuk memverifikasi secara kualitatif dan kuantitatif fokus model pada taut `L5–S1`, sakrum, lesi lytik, dan batas kanal spinal.
* **Tugas 5.3 (Audit Kepatuhan *TRIPOD+AI 2024*, *CLAIM 2024*, & *IBSI*):** Melengkapi daftar periksa pelaporan resmi jurnal Q1 (pembagian pasien, penanganan *missing FOV*, ketidakseimbangan kelas, kalibrasi eksternal, dan ketersediaan kode reproduksibel).
* **Tugas 5.4 (Penyusunan Manuskrip & Ekspor *Figures* 600 DPI):** Menyusun naskah lengkap format IMRaD (*Introduction, Methods, Results, Discussion*) dengan gaya prosa akademik mengalir (*zero bullet points* di badan naskah), aturan *dual-mention* (pra-sebut dan pasca-interpretasi) untuk setiap tabel/figure, persamaan matematis dalam format native Office Math (`<m:oMath>`) apabila diekspor ke `.docx`, serta ekspor **Figure 1–4** pada resolusi **600 DPI** (vektor `PDF`/`SVG` dan `PNG`/`TIFF` *lossless*).
* **Deliverable:** Manuskrip siap kirim (*ready-to-submit*), lampiran daftar periksa *TRIPOD+AI/CLAIM*, dan repositori kode publik terdokumentasi rapi.

---

## 6. Rancangan Tabel & Visualisasi Utama Manuskrip

### Daftar Tabel Wajib
* **Tabel 1:** Karakteristik kohort 5 dataset publik (`SPIDER`, `Spine-Mets-CT-SEG`, `CC-Tumor-Heterogeneity`, `TCGA-CESC`, `OpenKBP`) dan distribusi pembagian *patient-level split* (*Train/Val/Hold-out Test*).
* **Tabel 2:** Performa segmentasi otomatis struktur anatomi tulang belakang, sakrum, dan kanal spinal (*DSC*, *NSD*, *HD95*).
* **Tabel 3:** Hasil kalibrasi dan validasi eksternal *Virtual Dose-Field Generator* terhadap `RTDOSE` asli pada kohort `OpenKBP` (*MAE Gy*, galat DVH, dan *3D Gamma Passing Rate*).
* **Tabel 4:** Perbandingan performa lintas-*fold* & *hold-out test* antara *baseline* klinis, model SOTA eksternal, studi ablasi, dan *Full `PI-CMGT`* (*AUROC*, *AUPRC*, *F1-Score*, *Brier Score*, *ECE*, serta *p-value* uji DeLong).

### Daftar *Figure* Utama (600 DPI — Panel `(a)`, `(b)`, `(c)`)
* **Figure 1:** Diagram arsitektur *end-to-end* `PI-CMGT` — **(a)** Akuisisi multimodal & harmonisasi FOV; **(b)** *Calibrated Virtual Dosiomics* ($\text{EQD}_2$) & konstruksi *Trabecular-to-Canal Graph*; **(c)** *Cross-Modality Graph-Transformer* & *Physics-Informed Multi-Task Heads*.
* **Figure 2:** Validasi kalibrasi *Virtual Dose-Field* pada `OpenKBP` — **(a)** Perbandingan profil dosis spasial `RTDOSE` klinis vs. dosis virtual; **(b)** Kurva DVH & galat $\text{EQD}_2$; **(c)** Sebaran *3D Gamma Passing Rate*.
* **Figure 3:** Validasi kuantitatif & utilitas klinis — **(a)** Kurva ROC perbandingan 7 model (*SOTA + Ablasi*); **(b)** *Probability Calibration Plot* (*Brier/ECE*); **(c)** *Decision Curve Analysis* (DCA).
* **Figure 4:** Interpretabilitas klinis & simulasi *in-silico* — **(a)** Trayektori simulasi kontrafaktual eskalasi $15 \rightarrow 30$ fraksi (trabekula sehat vs. osteolitik); **(b)** Peta atensi *3D Grad-CAM* pada irisan sagital MRI/CT lumbosakral; **(c)** Visualisasi bobot atensi graf (*node & edge weights*) antara korpus vertebra dan kanal spinal.

---

## 7. Ringkasan Jadwal, *Milestone*, & Mitigasi Risiko Reviewer Q1

### 7.1 Jadwal & *Milestone* (18 Minggu)
| Fase | Minggu | Fokus Utama | Indikator Keberhasilan (*Milestone*) |
| :--- | :---: | :--- | :--- |
| **Fase 1** | 1–3 | Akuisisi Otomatis (ComputeHub) & Harmonisasi | 5 dataset teraudit lengkap; *zero patient-level data leakage*; label $y_{\text{frag}}, y_{\text{instab}}$ bebas *circularity* |
| **Fase 2** | 4–6 | Segmentasi, Pelengkapan Sakrum, & *Radiomics* | DSC/NSD/HD95 tervalidasi; fitur *IBSI radiomics* lolos seleksi stabilitas ($\text{ICC} \ge 0.85$) *in-fold* |
| **Fase 3** | 7–9 | Kalibrasi *Virtual Dosiomics* (`OpenKBP`) & Graf | Generator $\text{EQD}_2$ tervalidasi terhadap `RTDOSE` asli; graf dengan *sub-graph masking* terbentuk |
| **Fase 4** | 10–13 | Pelatihan `PI-CMGT`, Benchmark SOTA, & Ablasi | *Full `PI-CMGT`* mengungguli 6 pembanding secara signifikan (DeLong $p < 0.05$); kurva kontrafaktual monotonik |
| **Fase 5** | 14–18 | Evaluasi Klinis, XAI, Audit Q1, & Manuskrip | Draf manuskrip IMRaD + Figure 600 DPI + daftar periksa *TRIPOD+AI* & *CLAIM 2024* lengkap |

### 7.2 Matriks Risiko & Mitigasi Antisipasi Reviewer Q1
| Risiko Kritis Reviewer Q1 | Strategi Mitigasi yang Dikunci dalam Rencana |
| :--- | :--- |
| **1. *Circularity / Target Leakage* pada definisi label** | Label $y_{\text{frag}}$ & $y_{\text{instab}}$ diturunkan eksklusif dari anotasi fraktur/lesi & skor radiologis SINS/Bilsky pada `Spine-Mets-CT-SEG`, terpisah dari *virtual dosiomics*, dengan aturan ketat *Feature-Target Isolation*. |
| **2. Medan dosis sintetis dianggap tidak realistis secara klinis** | Penambahan *OAR spinal-cord sparing kernel*, konversi $\text{EQD}_2$ ($\alpha/\beta=3\text{ Gy}$), dan kalibrasi/validasi kuantitatif terhadap `RTDOSE` klinis asli dari kohort `OpenKBP`. |
| **3. Ketidakcocokan FOV & absennya masker sakrum di `SPIDER`** | Pemetaan koordinat anatomi kanonik, pelengkapan masker sakrum via `TotalSegmentator` + audit visual subset, serta *node visibility sub-graph masking* pada `PI-CMGT`. |
| **4. Klaim kausalitas berlebih pada simulasi eskalasi fraksi** | Penegakan *radiobiological monotonicity constraint* ($\mathcal{L}_{\text{mono}}$) dan pembingkaian eksplisit sebagai *in-silico counterfactual sensitivity / stress-testing*, bukan pengganti bukti RCT. |
| **5. Ketiadaan pembanding SOTA eksternal & uji statistik** | Menambahkan `3D SwinUNETR/MedNeXt`, `3D ResNet/DenseNet`, `XGBoost/LightGBM`, dan `GCN/GraphSAGE` beserta uji signifikansi statistik *DeLong's test* dan *bootstrapping* 95% CI. |
