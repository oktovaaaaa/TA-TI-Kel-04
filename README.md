# Hybrid ConvNeXt + Vision Transformer dengan S-Adapter untuk Face Anti-Spoofing

Repositori resmi Proyek Tugas Akhir (**TA-TI-Kel 04**) yang merancang, melatih, mengevaluasi, dan men-deploy sistem **Face Anti-Spoofing (FAS)** berbasis *deep learning* untuk membedakan wajah asli (*Live / Bonafide*) dari serangan pemalsuan (*Spoof / Presentation Attack*, meliputi *print attack*, *paper cut*, *replay screen*, dan *3D mask*).

Pendekatan utama penelitian ini menggabungkan **ConvNeXt** (ekstraksi fitur tekstur spasial lokal) dan **Vision Transformer / ViT** (ekstraksi konteks struktur wajah global) dalam skema *Late Token Fusion* (**Bidirectional Token Cross-Attention** + **Token Refinement Block**), serta memanfaatkan **S-Adapter** (*Statistical Adapter*, Cai dkk., IEEE TIFS 2024) untuk *Parameter-Efficient Fine-Tuning (PEFT)* dengan strategi pembekuan backbone (*backbone freeze*).

---

## Daftar Isi

1. [Latar Belakang dan Kontribusi Penelitian](#1-latar-belakang-dan-kontribusi-penelitian)
2. [Dataset dan Pembagian Data (CelebA-Spoof 80:10:10)](#2-dataset-dan-pembagian-data-celeba-spoof-801010)
3. [Arsitektur Model dan Mekanisme S-Adapter](#3-arsitektur-model-dan-mekanisme-s-adapter)
4. [Rancangan 15 Arsitektur dan Rincian Parameter (Trainable vs Frozen)](#4-rancangan-15-arsitektur-dan-rincian-parameter-trainable-vs-frozen)
5. [Protokol Pelatihan, Hyperparameter, dan Grid Search](#5-protokol-pelatihan-hyperparameter-dan-grid-search)
6. [Metrik Evaluasi dan Output Grafik Otomatis](#6-metrik-evaluasi-dan-output-grafik-otomatis)
7. [Alur Sistem End-to-End dan Deployment (API Server dan Mobile Flutter)](#7-alur-sistem-end-to-end-dan-deployment-api-server-dan-mobile-flutter)
8. [Struktur Direktori Repositori](#8-struktur-direktori-repositori)
9. [Panduan Menjalankan Program](#9-panduan-menjalankan-program)
10. [Referensi Ilmiah](#10-referensi-ilmiah)

---

## 1. Latar Belakang dan Kontribusi Penelitian

Sistem pengenalan wajah rentan terhadap *Presentation Attack* (foto cetak, video layar ponsel/tablet, maupun topeng). Metode berbasis CNN unggul menangkap artefak tekstur halus berskala lokal (*moiré*, serat kertas, pantulan spekular), sedangkan Vision Transformer unggul menangkap dependensi jarak jauh dan konsistensi struktur wajah secara global.

Penelitian ini menyajikan:
- **Desain Arsitektur Hybrid Token-Level:** Menyatukan peta fitur akhir ConvNeXt (`7×7 = 49` token lokal) dan ViT (`14×14 = 196` token patch global) pada dimensi token yang seragam (`d = 192 / 384 / 768`) melalui **Bidirectional Token Cross-Attention** dan **Transformer Refinement Block**.
- **Adaptasi Statistik Ringan (S-Adapter):** Mengadopsi S-Adapter sesuai paper Cai dkk. (IEEE TIFS 2024) dengan dimensi bottleneck `k = 8` pada kedua cabang untuk mengekstraksi fitur gradien *Central Difference* dan *Soft Histogram* secara *parameter-efficient*.
- **Studi Ablasi Sistematis 15 Model:** Membandingkan **9 arsitektur Hybrid (`H1–H9`)**, **3 Baseline ConvNeXt (`C1–C3`)**, dan **3 Baseline ViT (`V4–V6`)** beserta *Grid Search* hyperparameter (`learning rate × batch size`).
- **Protokol Evaluasi Ketat Anti Data-Leakage:** Pembagian dataset 80:10:10 berbasis subjek (*subject-disjoint*, 0 overlap subjek), seleksi checkpoint berbasis `val_hter` terendah, serta evaluasi *testing set* satu kali di akhir mengikuti standar **ISO/IEC 30107-3**.
- **Implementasi Sistem Real-Time:** Integrasi model terbaik ke layanan **FastAPI** (deteksi wajah OpenCV YuNet) dan aplikasi mobile **Flutter** (deteksi wajah on-device Google ML Kit).

---

## 2. Dataset dan Pembagian Data (CelebA-Spoof 80:10:10)

### 2.1 Sumber Dataset dan Aturan Pelabelan

Penelitian ini menggunakan dataset berskala besar **CelebA-Spoof** (*Zhang dkk., ECCV 2020*). Seluruh data berlabel resmi dari `metas/intra_test/train_label.txt` dan `metas/intra_test/test_label.txt` digabungkan (**561.575 citra** dari **9.193 subjek unik**) lalu dibagi ulang dengan skrip [`training/buat_split.py`](training/buat_split.py) menggunakan `seed = 42`.

Aturan ketat yang diterapkan pada pembagian data:
1. **Label Resmi:** Seluruh label dibaca langsung dari berkas metadata resmi (`train_label.txt` dan `test_label.txt`), **bukan** dari nama subfolder (teridentifikasi **2.022 citra** yang nama foldernya berbeda dari label resmi).
2. **Konvensi Label:** `1 = Live (Bonafide)` dan `0 = Spoof (Attack)`. Skor keluaran model adalah probabilitas kelas *Live* (`softmax(logits)[:, 1]`).
3. **Subject-Disjoint (Anti Data-Leakage):** Pembagian 80:10:10 dilakukan berdasarkan **ID Subjek**, bukan per citra acak. Seluruh citra dari satu individu hanya berada di satu bagian (*Train*, *Validation*, atau *Test*) dengan **0 overlap subjek** (`assert` diverifikasi ulang otomatis setiap kali `training/train.py` dijalankan).

### 2.2 Distribusi Split Resmi (`training/split_80_10_10/ringkasan_split.json`)

| Bagian Split | Jumlah Subjek | % Subjek | Jumlah Citra | % Citra | Citra Live (1) | Citra Spoof (0) | Rasio Live | Rasio Spoof |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 7.352 | 79,97% | 449.081 | 79,97% | 145.929 | 303.152 | 32,50% | 67,50% |
| **Validation** | 913 | 9,93% | 55.929 | 9,96% | 18.318 | 37.611 | 32,75% | 67,25% |
| **Test** | 928 | 10,09% | 56.565 | 10,07% | 18.138 | 38.427 | 32,07% | 67,93% |
| **Total Resmi** | **9.193** | **100,00%** | **561.575** | **100,00%** | **182.385** | **379.190** | **32,48%** | **67,52%** |

### 2.3 Preprocessing dan Augmentasi Citra (`training/common.py`)

- **Face Cropping:** Setiap citra di-crop menggunakan anotasi *bounding box* resmi CelebA-Spoof (`*_BB.txt`) agar model berfokus pada area wajah dan tepi media serangan.
- **Resolusi Masukan:** Diubah ukurannya (*resize*) menjadi `224 × 224` piksel.
- **Augmentasi Data (khusus Train):** *Random Horizontal Flip*, *ColorJitter* (kecerahan, kontras, saturasi), dan *Random Rotation* ringan untuk meningkatkan ketahanan terhadap variasi pencahayaan dan sudut kamera.
- **Normalisasi:** Normalisasi standar ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) untuk ConvNeXt. Pada cabang ViT, modul `ViTInputRenorm` (tanpa parameter latih) secara internal mengonversi normalisasi ke standar pretrained ViT `timm` (`mean = 0.5`, `std = 0.5`).
- **Penanganan Ketidakseimbangan Kelas (~1 : 2):** Menggunakan `WeightedRandomSampler` agar komposisi sampel *Live* dan *Spoof* pada setiap epoch pelatihan seimbang, dikombinasikan dengan **Focal Loss** (`gamma = 2.0`, `alpha = 0.25`).

---

## 3. Arsitektur Model dan Mekanisme S-Adapter

### 3.1 Alur Tensor Model Hybrid (`models/hybrid_convnext_vit_s_adapter.py`)

Kedua cabang diseragamkan sebagai **peta token 2D** berdimensi `d` (mengikuti `embed_dim` ViT: `192` untuk ViT-Tiny, `384` untuk ViT-Small, atau `768` untuk ViT-Base):

```text
Citra Masukan (B, 3, 224, 224)
 │
 ├──► CABANG 1 — ConvNeXt (Fitur Lokal, C4 = 768 untuk Tiny/Small atau 1024 untuk Base)
 │     Stem → Stage 1–3 [FROZEN] → Stage 4 [TRAINABLE] ──► Peta Fitur (B, C4, 7, 7)
 │     → Residual + S-Adapter pada grid 7×7 [TRAINABLE]
 │     → Final LayerNorm [FROZEN]
 │     → Flatten 49 token → Linear(C4 → d) + LayerNorm [TRAINABLE]
 │     └──► Local Tokens Tc : (B, 49, d)
 │
 └──► CABANG 2 — Vision Transformer / ViT (Fitur Global, 12 Blok Transformer)
       ViTInputRenorm → Patch Embed 16×16 → [CLS] + 196 Token Patch + Pos Embed
       → 12 Blok Transformer [BACKBONE FROZEN 100%], pada tiap blok:
           x = x + MHSA(LN(x));  x = x + S-Adapter_MSA(x)   [S-Adapter TRAINABLE]
           x = x + MLP(LN(x));   x = x + S-Adapter_MLP(x)   [S-Adapter TRAINABLE]
       → Final LayerNorm → Buang token [CLS]
       └──► Global Tokens Tv : (B, 196, d)
 │
 ▼
FUSI 1 — Bidirectional Token Cross-Attention (Dropout 0.1) [TRAINABLE]
  • Local-to-Global : T'c = Attn(Q = Tc, K = Tv, V = Tv)  ──► (B, 49, d)
  • Global-to-Local : T'v = Attn(Q = Tv, K = Tc, V = Tc)  ──► (B, 196, d)
 │
 ▼
FUSI 2 — Concatenation & Transformer Refinement Block (Dropout 0.1) [TRAINABLE]
  • Gabung token    : Tr = [T'c ; T'v]                    ──► (B, 245, d)
  • Self-Attention + FeedForward MLP (mlp_ratio = 4.0)    ──► (B, 245, d)
  • Global Average Pooling pada 245 token                 ──► (B, d)
 │
 ▼
KLASIFIKASI — MLP Classifier Head [TRAINABLE]
  • Linear(d → 256) → ReLU → Dropout(0.3) → Linear(256 → 2) ──► Logits (B, 2) → Softmax
```

### 3.2 Detail Modul S-Adapter (`models/s_adapter.py`)

Modul `StatisticalAdapter` diimplementasikan seragam untuk kedua cabang mengikuti **Cai dkk. (IEEE TIFS 2024, arXiv:2309.04038)**:

1. **Proyeksi Turun (`down_proj`):** `Linear(C → 8)` memampatkan dimensi kanal dari `C` ke dimensi bottleneck `k = 8` (mengikuti Bagian III-A paper: `N^P × 8`).
2. **Central Difference Convolution 3×3 (`conv`):** Konvolusi `8 → 8` (tanpa bias) yang menggabungkan konvolusi standar dan selisih gradien piksel lokal dengan bobot tetap `theta = 0.7`:
   - `Z* = conv3x3(z) - theta * (sum_bobot_kernel) * z`
3. **Soft Statistical Histogram (`hist_center`, `hist_width`, `hist_pool`):** Menghitung distribusi histogram lunak pada jendela `3×3` (`AvgPool2d`, stride 1, padding 1):
   - `Hist_c = AvgPool3x3( exp( -gamma_c^2 * (Z*_c - mu_c)^2 ) )`
4. **Proyeksi Naik (`up_proj`):** `Linear(8 → C)` mengembalikan dimensi ke `C` (diinisialisasi nol agar pada awal pelatihan tidak mengganggu bobot pretrained) lalu dijumlahkan sebagai *residual*.

**Mengapa dimensi bottleneck `k = 8`?**
- Mengikuti spesifikasi resmi Bagian III-A dan Tabel VII paper Cai dkk. (2024), di mana 24 S-Adapter pada ViT-Base (`C = 768`) menambah `24 × 13.656 = 327.744` parameter (`±0,33 M`), cocok dengan angka pada paper (`85,65 M → 85,98 M`).
- `k` merupakan *trade-off*: terlalu kecil (1–2) menyebabkan *underfitting* karena sinyal tekstur terbuang; terlalu besar (64–128) membuat parameter konvolusi `3×3` membengkak secara kuadratik (`k² × 9`) dan rentan *overfitting*.

**Rumus jumlah parameter 1 blok S-Adapter** (100% *trainable*, otomatis menyesuaikan dimensi `C` backbone):

```text
Param(C) = (8C + 8) [down_proj] + 576 [conv 3x3] + 16 [mu, gamma] + (8C + C) [up_proj]
         = 17C + 600
```

| Dimensi Masukan `C` | Proyeksi Turun (`C→8`) | Conv 3×3 (`8→8`) | Histogram (`μ`, `γ`) | Proyeksi Naik (`8→C`) | Total 1 S-Adapter |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **192** (ViT-Tiny) | 1.544 | 576 | 16 | 1.728 | **3.864** |
| **384** (ViT-Small) | 3.080 | 576 | 16 | 3.456 | **7.128** |
| **768** (ViT-Base, ConvNeXt-T/S) | 6.152 | 576 | 16 | 6.912 | **13.656** |
| **1.024** (ConvNeXt-Base) | 8.200 | 576 | 16 | 9.216 | **18.008** |

#### Status Parameter S-Adapter: Tetap (Fixed) vs Dinamis (Trainable)

| Parameter | Nama di Kode (`models/s_adapter.py`) | Status | Keterangan |
| :--- | :--- | :--- | :--- |
| **`theta` (θ)** | `self.theta = 0.7` | **Tetap (Fixed / Statis)** | Berupa `float` biasa (`0.7`), bukan `nn.Parameter`, sehingga tidak diperbarui optimizer. Seluruh 15 model memakai `0.7` sesuai hasil HTER terbaik di paper (Bagian IV-E5). |
| **`mu` (μ)** | `self.hist_center` | **Dinamis (Trainable)** | `nn.Parameter(torch.zeros(8))` — diinisialisasi `0`, ikut belajar selama training untuk menentukan pusat bin histogram. |
| **`gamma` (γ)** | `self.hist_width` | **Dinamis (Trainable)** | `nn.Parameter(torch.ones(8))` — diinisialisasi `1`, ikut belajar selama training untuk mengatur lebar bin histogram. |
| **Bobot proyeksi & conv** | `down_proj`, `conv`, `up_proj` | **Dinamis (Trainable)** | Dilatih dengan `lr_adapter`. Bobot `up_proj` diinisialisasi nol untuk stabilitas adaptasi awal. |

---

## 4. Rancangan 15 Arsitektur dan Rincian Parameter (Trainable vs Frozen)

Seluruh definisi 15 model berada di [`models/ablasi/`](models/ablasi/) (1 berkas per arsitektur):
- **9 Model Hybrid (`H1–H9`):** Kombinasi silang ConvNeXt (`Tiny / Small / Base`) × ViT (`Tiny / Small / Base`) menggunakan `HybridTokenSAdapterConvNeXt`.
- **3 Baseline ConvNeXt (`C1–C3`):** Cabang tunggal ConvNeXt (`Tiny / Small / Base`) + 1 S-Adapter (`models/convnext_s_adapter.py`).
- **3 Baseline ViT (`V4–V6`):** Cabang tunggal ViT (`Tiny / Small / Base`) + 24 S-Adapter (`models/vit_s_adapter.py`).

### 4.1 Strategi Freeze dan Rincian Per Stage ConvNeXt

Pada seluruh model (mode default `freeze`):
- **Backbone ViT:** 100% dibekukan (**`0` parameter trainable**); seluruh adaptasi cabang ViT berlangsung melalui 24 S-Adapter.
- **Backbone ConvNeXt:** **Stem + Stage 1–3 + Final LayerNorm dibekukan**; hanya **Stage 4** (ditambah 1 S-Adapter dan proyeksi token pada Hybrid) yang dilatih.

| Bagian Backbone ConvNeXt | Status | ConvNeXt-Tiny | ConvNeXt-Small | ConvNeXt-Base |
| :--- | :--- | ---: | ---: | ---: |
| Stem | Frozen | 4.896 | 4.896 | 6.528 |
| Stage 1 | Frozen | 237.888 | 237.888 | 415.488 |
| Stage 2 | Frozen | 992.256 | 992.256 | 1.748.992 |
| Stage 3 | Frozen | 11.112.960 | 32.747.520 | 57.950.208 |
| Final LayerNorm | Frozen | 1.536 | 1.536 | 2.048 |
| **Subtotal Frozen ConvNeXt** | **Frozen** | **12.349.536** | **33.984.096** | **60.123.264** |
| **Stage 4** | **Trainable** | **15.470.592** | **15.470.592** | **27.443.200** |
| **Total Backbone ConvNeXt** | — | **27.820.128** | **49.454.688** | **87.566.464** |

> Catatan: ConvNeXt-Tiny dan ConvNeXt-Small hanya berbeda jumlah blok pada **Stage 3** (9 blok vs 27 blok, yang keduanya di-freeze). Akibatnya, jumlah parameter *trainable* pada Stage 4 keduanya identik (`15.470.592`), sedangkan parameter *frozen* pada ConvNeXt-Small lebih besar `+21,63 M`.

### 4.2 Ringkasan Kompleksitas 15 Arsitektur (Total, Trainable, Frozen, % Trainable, GFLOPs)

GFLOPs diukur menggunakan `torch.utils.flop_counter.FlopCounterMode` untuk 1 citra `224 × 224` (sumber: [`arsitektur_baru/tabel/tabel_1_parameter_15_model.csv`](arsitektur_baru/tabel/tabel_1_parameter_15_model.csv)).

| Kode | Arsitektur Model | Kelompok | `C4` | `d` | Head | Jumlah S-Adapter | Total Parameter | Trainable | Frozen | % Trainable | GFLOPs |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H1** | ConvNeXt-Tiny + ViT-Tiny | Hybrid | 768 | 192 | 3 | 25 (24 ViT + 1 CN) | 34.391.738 | 16.517.786 | 17.873.952 | 48,03% | 11,46 |
| **H2** | ConvNeXt-Tiny + ViT-Small | Hybrid | 768 | 384 | 6 | 25 (24 ViT + 1 CN) | 53.025.914 | 19.010.714 | 34.015.200 | 35,85% | 18,76 |
| **H3** | ConvNeXt-Tiny + ViT-Base | Hybrid | 768 | 768 | 12 | 25 (24 ViT + 1 CN) | 126.568.442 | 28.420.250 | 98.148.192 | 22,45% | 47,65 |
| **H4** | ConvNeXt-Small + ViT-Tiny | Hybrid | 768 | 192 | 3 | 25 (24 ViT + 1 CN) | 56.026.298 | 16.517.786 | 39.508.512 | 29,48% | 19,92 |
| **H5** | ConvNeXt-Small + ViT-Small | Hybrid | 768 | 384 | 6 | 25 (24 ViT + 1 CN) | 74.660.474 | 19.010.714 | 55.649.760 | 25,46% | 27,22 |
| **H6** | ConvNeXt-Small + ViT-Base | Hybrid | 768 | 768 | 12 | 25 (24 ViT + 1 CN) | 148.203.002 | 28.420.250 | 119.782.752 | 19,18% | 56,11 |
| **H7** | ConvNeXt-Base + ViT-Tiny | Hybrid | 1024 | 192 | 3 | 25 (24 ViT + 1 CN) | 94.191.578 | 28.543.898 | 65.647.680 | 30,30% | 33,26 |
| **H8** | ConvNeXt-Base + ViT-Small | Hybrid | 1024 | 384 | 6 | 25 (24 ViT + 1 CN) | 112.874.906 | 31.085.978 | 81.788.928 | 27,54% | 40,57 |
| **H9** | ConvNeXt-Base + ViT-Base | Hybrid | 1024 | 768 | 12 | 25 (24 ViT + 1 CN) | 186.515.738 | 40.593.818 | 145.921.920 | 21,76% | 69,47 |
| **C1** | ConvNeXt-Tiny + S-Adapter | Baseline ConvNeXt | 768 | — | — | 1 (grid 7×7) | 28.031.162 | 15.681.626 | 12.349.536 | 55,94% | 8,91 |
| **C2** | ConvNeXt-Small + S-Adapter | Baseline ConvNeXt | 768 | — | — | 1 (grid 7×7) | 49.665.722 | 15.681.626 | 33.984.096 | 31,57% | 17,37 |
| **C3** | ConvNeXt-Base + S-Adapter | Baseline ConvNeXt | 1024 | — | — | 1 (grid 7×7) | 87.847.386 | 27.724.122 | 60.123.264 | 31,56% | 30,71 |
| **V4** | ViT-Tiny + S-Adapter | Baseline ViT | — | 192 | 3 | 24 (grid 14×14) | 5.667.074 | 142.658 | 5.524.416 | 2,52% | 2,18 |
| **V5** | ViT-Small + S-Adapter | Baseline ViT | — | 384 | 6 | 24 (grid 14×14) | 21.935.810 | 270.146 | 21.665.664 | 1,23% | 8,55 |
| **V6** | ViT-Base + S-Adapter | Baseline ViT | — | 768 | 12 | 24 (grid 14×14) | 86.323.778 | 525.122 | 85.798.656 | 0,61% | 33,82 |

### 4.3 Pecahan Parameter Trainable per Komponen (Seluruh 15 Arsitektur)

Tabel berikut memisahkan secara eksplisit jumlah parameter yang dilatih pada **ConvNeXt**, **ViT**, **S-Adapter ConvNeXt**, **S-Adapter ViT**, **Fusi**, dan **Classifier** (seluruh angka juga dicatat otomatis ke `config.json`, `final_summary.json`, dan grafik `parameter_breakdown.png` setiap kali training dijalankan):

| Kode | ConvNeXt Stage 4 | Proyeksi Token ConvNeXt | S-Adapter ConvNeXt (1×) | Backbone ViT | S-Adapter ViT (24×) | Total S-Adapter | Fusi (Cross-Attn + Refine) | Classifier | **Total Trainable** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H1** | 15.470.592 | 148.032 | 13.656 | 0 | 92.736 | 106.392 | 742.848 | 49.922 | **16.517.786** |
| **H2** | 15.470.592 | 296.064 | 13.656 | 0 | 171.072 | 184.728 | 2.960.256 | 99.074 | **19.010.714** |
| **H3** | 15.470.592 | 592.128 | 13.656 | 0 | 327.744 | 341.400 | 11.818.752 | 197.378 | **28.420.250** |
| **H4** | 15.470.592 | 148.032 | 13.656 | 0 | 92.736 | 106.392 | 742.848 | 49.922 | **16.517.786** |
| **H5** | 15.470.592 | 296.064 | 13.656 | 0 | 171.072 | 184.728 | 2.960.256 | 99.074 | **19.010.714** |
| **H6** | 15.470.592 | 592.128 | 13.656 | 0 | 327.744 | 341.400 | 11.818.752 | 197.378 | **28.420.250** |
| **H7** | 27.443.200 | 197.184 | 18.008 | 0 | 92.736 | 110.744 | 742.848 | 49.922 | **28.543.898** |
| **H8** | 27.443.200 | 394.368 | 18.008 | 0 | 171.072 | 189.080 | 2.960.256 | 99.074 | **31.085.978** |
| **H9** | 27.443.200 | 788.736 | 18.008 | 0 | 327.744 | 345.752 | 11.818.752 | 197.378 | **40.593.818** |
| **C1** | 15.470.592 | 0 | 13.656 | — | — | 13.656 | 0 | 197.378 | **15.681.626** |
| **C2** | 15.470.592 | 0 | 13.656 | — | — | 13.656 | 0 | 197.378 | **15.681.626** |
| **C3** | 27.443.200 | 0 | 18.008 | — | — | 18.008 | 0 | 262.914 | **27.724.122** |
| **V4** | — | — | — | 0 | 92.736 | 92.736 | 0 | 49.922 | **142.658** |
| **V5** | — | — | — | 0 | 171.072 | 171.072 | 0 | 99.074 | **270.146** |
| **V6** | — | — | — | 0 | 327.744 | 327.744 | 0 | 197.378 | **525.122** |

---

## 5. Protokol Pelatihan, Hyperparameter, dan Grid Search

### 5.1 Spesifikasi Pelatihan (`training/train.py`)

| Komponen | Konfigurasi |
| :--- | :--- |
| **Resolusi Input** | `224 × 224` piksel (RGB) |
| **Mode Pelatihan** | `freeze` (PEFT — default penelitian); opsi `fullft` tersedia untuk pembanding |
| **Fungsi Loss** | `FocalLoss(gamma=2.0, alpha=0.25)` |
| **Sampler** | `WeightedRandomSampler` (menyeimbangkan kelas Live dan Spoof tiap epoch) |
| **Optimizer** | `AdamW` dengan *differential learning rate*: grup `adapter` (`S-Adapter + ConvNeXt Stage 4`, `weight_decay=1e-4`) dan grup `head` (`Fusi + Classifier`, `lr_head=1e-3`, `weight_decay=1e-2`) |
| **LR Scheduler** | `CosineAnnealingLR(T_max=25, eta_min=1e-6)` |
| **Gradient Clipping** | `max_norm = 1.0` |
| **Dropout** | `0.1` pada modul Fusi (Cross-Attention & Refinement), `0.3` pada Classifier Head |
| **Presisi Komputasi** | *Automatic Mixed Precision* (`bfloat16` pada GPU Ampere/Hopper/Blackwell, `float16` pada GPU lama) |
| **Epoch Maksimal** | `25` epoch |
| **Metrik Seleksi Best Model** | **`val_hter` terendah** pada *Validation Set* |
| **Early Stopping** | `patience = 5`, `min_delta = 0.0005` (`0,05%`) berdasarkan **`val_hter`** |
| **Grid Search Hyperparameter** | `lr_adapter` ∈ `{1e-4, 5e-5, 1e-5}` × `batch_size` ∈ `{16, 32, 64}` (**9 kombinasi** per arsitektur) |

### 5.2 Protokol Tiap Epoch (Anti Data-Leakage)

1. **Di dalam loop epoch (`epoch = 1 .. 25`):** Program **hanya menjalankan `TRAINING` dan `VALIDATION`**. Data *Test* **tidak pernah diakses** selama proses pelatihan maupun penentuan checkpoint terbaik.
2. **Penyimpanan Checkpoint Terbaik:** Apabila `val_hter` pada epoch berjalan lebih kecil dari `best_ckpt_hter`, bobot disimpan ke `best_checkpoint.pth`. Bobot epoch terakhir disimpan ke `last_checkpoint.pth` agar pelatihan dapat dilanjutkan sewaktu-waktu dengan `--resume`.
3. **Evaluasi Akhir Resmi (Sekali di Akhir):** Setelah pelatihan selesai atau berhenti oleh *Early Stopping*, bobot `best_checkpoint.pth` dimuat kembali dan dievaluasi **satu kali** pada *Validation Set* dan *Testing Set* untuk menghasilkan hasil resmi (`final_summary.json`).

---

## 6. Metrik Evaluasi dan Output Grafik Otomatis

### 6.1 Metrik Standar ISO/IEC 30107-3

- **APCER** (*Attack Presentation Classification Error Rate*): Proporsi citra *Spoof* yang salah diklasifikasikan sebagai *Live*, yaitu `FP / (TN + FP)`.
- **BPCER** (*Bonafide Presentation Classification Error Rate*): Proporsi citra *Live* yang salah diklasifikasikan sebagai *Spoof*, yaitu `FN / (TP + FN)`.
- **HTER / ACER** (*Half Total Error Rate*): `(APCER + BPCER) / 2` — metrik error utama *Face Anti-Spoofing*.
- **AUC-ROC:** Luas area di bawah kurva ROC untuk menilai separabilitas kelas pada seluruh ambang batas.
- **EER** (*Equal Error Rate*): Titik kesalahan ketika `FAR = FRR`.
- **Protokol Validation EER Threshold (`ValThr`):** Pada `training/rekap_grid_search.py`, nilai ambang batas EER dicari dari *Validation Set* (`va['eer_threshold']`), lalu dikunci untuk menghitung Akurasi, APCER, BPCER, dan HTER resmi pada *Testing Set*.
- **Metrik Kompleksitas & Sumber Daya:** Total/Trainable/Frozen Parameter, `% Trainable`, **GFLOPs**, ukuran file `.pth` (MB), penggunaan VRAM puncak (`gpu_peak_mem_gb`), waktu per epoch, serta throughput inferensi (`citra/detik`).

### 6.2 Output Otomatis per Skenario (`training/train.py`)

Setiap 1 skenario pelatihan selesai, direktori output otomatis berisi:
- `config.json` & `final_summary.json` — seluruh konfigurasi, metrik Val & Test resmi, GFLOPs, ukuran `.pth`, dan blok `parameter_rincian` (ConvNeXt per stage, ViT, S-Adapter ConvNeXt & ViT, Fusi, Classifier).
- `training_history.csv` & `training_history.json` — catatan metrik lengkap setiap epoch (loss, acc, AUC, EER, APCER, BPCER, HTER, waktu, throughput, VRAM puncak).
- `predictions_val.csv` & `predictions_test.csv` — skor probabilitas prediksi untuk setiap citra.
- `parameter_breakdown.png` — grafik batang horizontal *Trainable vs Frozen* per komponen.
- `training_history.png` — kurva Loss, Accuracy, AUC, HTER, dan APCER/BPCER per epoch.
- `confusion_matrix_val.png` & `confusion_matrix_test.png` — *Confusion Matrix* ternormalisasi beserta jumlah citra.
- `roc_curve_val.png` & `roc_curve_test.png` — Kurva ROC lengkap dengan inset *zoom* FPR 0–5%.
- `best_checkpoint.pth`, `last_checkpoint.pth`, dan `log_training.txt`.

### 6.3 Output Otomatis Rekap dan 6 Grafik Bab 4 (`training/rekap_grid_search.py`)

Menjalankan `python training/rekap_grid_search.py --buat_grafik_param` otomatis menghasilkan:
- `rekap_grid_search.csv` dan `rekap_grid_best_per_model.csv`
- Seluruh 6 grafik evaluasi Bab 4 di dalam folder `grafik_rekap/`:
  1. `01_Grid_Search_Heatmap.png` — Heatmap Grid Search (Test HTER & Akurasi tiap kombinasi `LR × BS`)
  2. `02_Confusion_Matrix_Best.png` — Confusion Matrix Testing Set model terbaik per arsitektur
  3. `03_ROC_Curve_Best.png` — Overlay perbandingan Kurva ROC (+ inset zoom FPR 0–5%)
  4. `04_Training_History_Best.png` — Perbandingan kurva pelatihan (Val Loss, HTER, Accuracy, AUC)
  5. `05_Perbandingan_HTER_dan_Throughput_Best.png` — Perbandingan Test HTER (%) dan Throughput (citra/detik)
  6. `06_Tradeoff_HTER_vs_GFLOPs_Best.png` — Scatter *Trade-off* Test HTER (%) vs Kompleksitas (GFLOPs)
  7. `parameter_breakdown_<model>.png` — Rincian parameter *Trainable vs Frozen* tiap arsitektur terbaik.

---

## 7. Alur Sistem End-to-End dan Deployment (API Server dan Mobile Flutter)

```text
[FASE 1: PERSIAPAN DATA]
CelebA_Spoof/metas/intra_test/*.txt ──► training/buat_split.py ──► split_80_10_10/split.csv

[FASE 2: PELATIHAN & REKAP (Server GPU)]
training/train.py ──► training/common.py ──► models/ablasi/<kode>.py
  ├─ Loop epoch: Train ──► Validation (pilih best_checkpoint.pth via val_hter terendah)
  ├─ Evaluasi akhir (1×): Validation & Test ──► final_summary.json, CSV, PNG
  └─ training/rekap_grid_search.py ──► rekap CSV + 6 Grafik Bab 4 (grafik_rekap/)

[FASE 3: SERVER API INFERENSI (api_server.py)]
FastAPI + Uvicorn (:8000) ──► POST /predict (multipart field "image")
  1. Deteksi & crop wajah dengan OpenCV YuNet (margin 15%) → bila kosong balas "NO_FACE"
  2. Resize 224×224 + normalisasi ImageNet → Forward pass model Hybrid → Softmax
  3. Respons JSON: {prediction, is_live, confidence_live, confidence_spoof, box, latency_ms}

[FASE 4: APLIKASI MOBILE FLUTTER (mobile_app/lib/main.dart)]
  • Mode Live : Camera stream → Google ML Kit FaceDetector di HP → bila ada wajah, kirim
                tiap >= 1,2 detik ke POST /predict → tampilkan bounding box & status real-time
  • Mode Foto : Pilih gambar galeri → POST /predict → tampilkan hasil + simpan ke tab Riwayat
```

---

## 8. Struktur Direktori Repositori

```text
TA-TI-Kel-04/
├── models/
│   ├── s_adapter.py                        # Implementasi S-Adapter (Cai dkk., IEEE TIFS 2024)
│   ├── hybrid_convnext_vit_s_adapter.py    # Template induk Hybrid (H1–H9)
│   ├── convnext_s_adapter.py               # Template Baseline ConvNeXt (C1–C3)
│   ├── vit_s_adapter.py                    # Template Baseline ViT (V4–V6)
│   └── ablasi/                             # Definisi 15 model (h1..h9, c1..c3, v4..v6) + __init__.py
├── training/
│   ├── buat_split.py                       # Generator split 80:10:10 berbasis subjek
│   ├── common.py                           # Dataset, transform, optimizer, metrik, rincian param, grafik
│   ├── train.py                            # Skrip pelatihan utama (train/val per epoch, test akhir)
│   ├── rekap_grid_search.py                # Rekap CSV + generator otomatis 6 grafik Bab 4
│   ├── kirim_wa.py                         # Notifikasi opsional hasil training
│   ├── run_conv_tiny.sh / run_conv_small.sh / run_semua.sh
│   └── split_80_10_10/                     # split.csv & ringkasan_split.json (resmi)
├── arsitektur_baru/
│   ├── generate_tabel.py                   # Generator otomatis tabel parameter & GFLOPs 15 model
│   ├── generate_gambar.py                  # Generator diagram arsitektur 2D
│   └── tabel/                              # TABEL_LENGKAP.md & tabel_1..5 CSV
├── evaluation/
│   ├── test_image.py                       # Uji inferensi 1 citra secara lokal
│   ├── test_webcam.py / test_webcam_mediapipe.py
│   └── benchmark_api_fps.py                # Benchmark latensi & FPS end-to-end API server
├── api_server.py                           # Layanan inferensi FastAPI + OpenCV YuNet
├── mobile_app/                             # Aplikasi Android/iOS Flutter (lib/main.dart)
├── requirements.txt                        # Dependensi Python
└── README.md                               # Dokumentasi proyek ini
```

---

## 9. Panduan Menjalankan Program

### 9.1 Instalasi Dependensi dan Pembuatan Split Data
```bash
pip install -r requirements.txt
python training/buat_split.py --data_dir ./CelebA_Spoof --cek_file
```

### 9.2 Pelatihan Model (`training/train.py`)
Contoh menjalankan satu skenario Grid Search (misal `H3`, `lr_adapter=1e-4`, `batch_size=16`, `workers=20` pada server B200 atau `workers=6` pada H200):
```bash
python training/train.py \
  --model h3 \
  --mode freeze \
  --split 80_10_10 \
  --lr_adapter 1e-4 \
  --batch_size 16 \
  --workers 8 \
  --out_dir training/hasil_grid/split_80_10_10/h3_lr1e-4_bs16 \
  --resume
```

### 9.3 Rekap Grid Search dan Pembuatan 6 Grafik Bab 4
```bash
# Rekap seluruh arsitektur yang sudah selesai + 6 grafik Bab 4 + grafik rincian parameter
python training/rekap_grid_search.py --buat_grafik_param

# Opsional: filter arsitektur tertentu saja (misalnya H1, H2, H3)
python training/rekap_grid_search.py --models h1 h2 h3 --buat_grafik_param
```

### 9.4 Regenerasi Tabel Kompleksitas 15 Model
```bash
python arsitektur_baru/generate_tabel.py
python arsitektur_baru/generate_gambar.py
```

### 9.5 Menjalankan API Server, Benchmark, dan Aplikasi Mobile
```bash
# 1. Jalankan API server di mesin GPU
python api_server.py --checkpoint training/hasil_grid/split_80_10_10/h3_lr1e-4_bs16/best_checkpoint.pth --port 8000

# 2. Benchmark latensi & FPS end-to-end
python evaluation/benchmark_api_fps.py --url http://localhost:8000 --n 20 --mode mixed

# 3. Jalankan / build aplikasi mobile Flutter (sesuaikan _serverUrl di mobile_app/lib/main.dart)
cd mobile_app
flutter pub get
flutter build apk --release
```

---

## 10. Referensi Ilmiah

1. **Y. Zhang, Z. Yin, Y. Li, G. Yin, J. Yan, J. Shao, dan Z. Liu**, *"CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations,"* Proceedings of the European Conference on Computer Vision (ECCV), 2020. [arXiv:2007.12342](https://arxiv.org/abs/2007.12342)
2. **R. Cai, Z. Yu, C. Kong, H. Li, C. Chen, Y. Hu, dan A. C. Kot**, *"S-Adapter: Generalizing Vision Transformer for Face Anti-Spoofing with Statistical Tokens,"* IEEE Transactions on Information Forensics and Security (TIFS), 2024. [arXiv:2309.04038](https://arxiv.org/abs/2309.04038)
3. **ISO/IEC 30107-3:2017**, *"Information technology — Biometric presentation attack detection — Part 3: Testing and reporting."*
