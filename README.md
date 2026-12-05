# Hybrid ConvNeXt + Vision Transformer (S-Adapter) untuk Face Anti-Spoofing

Proyek Tugas Akhir (**TA-TI-Kel 4**) yang mengimplementasikan sistem **Face Anti-Spoofing (FAS)** berbasis *deep learning* untuk membedakan citra wajah asli (*Live / Bonafide*) dari serangan pemalsuan (*Spoof / Presentation Attack*, seperti foto cetak atau *replay* layar).

Pendekatan utama menggabungkan **ConvNeXt** (ekstraksi tekstur spasial lokal) dan **Vision Transformer / ViT** (pemahaman konteks spasial global) menggunakan **S-Adapter** (*Sequential Adapter*) untuk *Parameter-Efficient Fine-Tuning (PEFT)* pada skenario *backbone freeze*.

---

## 1. Gambaran Umum & Arsitektur (15 Model)

Penelitian ini membandingkan **15 arsitektur** yang terdiri dari **9 model Hybrid** dan **6 model Baseline**:

### A. 9 Model Hybrid (`H1` – `H9`)
Menggabungkan cabang **ConvNeXt** dan **ViT** dengan **S-Adapter** di kedua cabang, *Token-to-Feature-Map Bridge* (konversi token 1D ViT ke grid 2D), dan *Cross-Attention Fusion* pada tahap akhir (*Late Fusion*):

| Kode | Cabang ConvNeXt | Cabang ViT |
| :--- | :--- | :--- |
| **H1** | ConvNeXt-Tiny | ViT-Tiny |
| **H2** | ConvNeXt-Tiny | ViT-Small |
| **H3** | ConvNeXt-Tiny | ViT-Base |
| **H4** | ConvNeXt-Small | ViT-Tiny |
| **H5** | ConvNeXt-Small | ViT-Small |
| **H6** | ConvNeXt-Small | ViT-Base |
| **H7** | ConvNeXt-Base | ViT-Tiny |
| **H8** | ConvNeXt-Base | ViT-Small |
| **H9** | ConvNeXt-Base | ViT-Base |

### B. 6 Model Baseline (`C1` – `C3` dan `V4` – `V6`)
- **ConvNeXt + S-Adapter**: `C1` (ConvNeXt-Tiny), `C2` (ConvNeXt-Small), `C3` (ConvNeXt-Base)
- **ViT + S-Adapter**: `V4` (ViT-Tiny), `V5` (ViT-Small), `V6` (ViT-Base)

Seluruh definisi arsitektur tersedia di direktori [`models/ablasi/`](models/ablasi/).

---

## 2. Dataset (`CelebA-Spoof` — Split 80:10:10 Subject-Independent)

Dataset yang digunakan adalah **CelebA-Spoof** (*Zhang et al., ECCV 2020*). Seluruh data berlabel yang tersedia pada rilis publik digabung (**561.575 citra** dari **9.193 subjek**) lalu dibagi ulang secara **subject-independent (berbasis ID subjek)** dengan proporsi **80 : 10 : 10** agar tidak terjadi kebocoran data (*data leakage*) antar *split*.

| Bagian | Subjek | Citra | % Citra | Live | Spoof | % Live | % Spoof |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 7.352 | 449.081 | 79,97% | 145.929 | 303.152 | 32,50% | 67,50% |
| **Validation** | 913 | 55.929 | 9,96% | 18.318 | 37.611 | 32,75% | 67,25% |
| **Test** | 928 | 56.565 | 10,07% | 18.138 | 38.427 | 32,07% | 67,93% |
| **Total** | **9.193** | **561.575** | **100%** | **182.385** | **379.190** | **32,48%** | **67,52%** |

---

## 3. Spesifikasi Training & Hyperparameter

- **Resolusi Input (`Imgsz`)**: `224 × 224` piksel
- **Mode Pelatihan**: `Freeze` (*pretrained backbone* dibekukan; hanya melatih *S-Adapter*, *Bridge/Fusion*, dan *Classification Head*)
- **Loss Function**: `FocalLoss` (menangani ketidakseimbangan kelas ~1 : 2 antara `Live` dan `Spoof`)
- **Optimizer**: `AdamW`
- **Grid Search Learning Rate (`Adapter / Head`)**:
  - `1e-4 / 1e-3`
  - `5e-5 / 1e-3`
  - `1e-5 / 1e-3`
- **Grid Search Batch Size**: `64`, `32`, `16`
- **Epoch & Early Stopping**: Maksimal `25` epoch dengan `Patience = 5`
- **Dropout**: `0.1 / 0.3` (Hybrid) dan `0.3` (Baseline)
- **Lingkungan Komputasi**: PyTorch (presisi campuran `bf16`) pada GPU `NVIDIA H200 MIG 1g.18gb`

---

## 4. Metrik Evaluasi

Evaluasi dilakukan mengikuti standar pengujian *Face Anti-Spoofing* (**ISO/IEC 30107-3**):
- **AUC-ROC**: Luas area di bawah kurva ROC untuk mengukur separabilitas kelas *Live* vs *Spoof*.
- **EER** (*Equal Error Rate*): Titik kesalahan ketika `FAR = FRR`.
- **APCER** (*Attack Presentation Classification Error Rate*): Tingkat kesalahan mengklasifikasikan serangan (*Spoof*) sebagai *Live*.
- **BPCER** (*Bonafide Presentation Classification Error Rate*): Tingkat kesalahan mengklasifikasikan wajah asli (*Live*) sebagai *Spoof*.
- **HTER** (*Half Total Error Rate*): Rata-rata dari `APCER` dan `BPCER`, yaitu `(APCER + BPCER) / 2`.
- **Accuracy**: Akurasi klasifikasi pada threshold default (`0.5`) maupun threshold optimal validasi (`ValThr`).

---

## 5. Struktur Direktori Utama

```text
TA-TI-Kel-04/
├── models/
│   ├── hybrid_convnext_vit_s_adapter.py   # Arsitektur Dual-Branch Hybrid + S-Adapter + FocalLoss
│   ├── convnext_s_adapter.py              # Arsitektur Baseline ConvNeXt + S-Adapter
│   ├── vit_s_adapter.py                   # Arsitektur Baseline ViT + S-Adapter
│   └── ablasi/                            # Konfigurasi 15 model (h1..h9, c1..c3, v4..v6)
├── eksperimen_split_resmi/
│   ├── buat_split.py                      # Generator split 80:10:10 subject-independent
│   ├── common.py                          # Dataset loader, metrik evaluasi, konfigurasi model & optimizer
│   ├── train.py                           # Skrip training, validasi, early stopping, dan evaluasi test
│   ├── run_grid_search.sh                 # Runner grid search (3 LR × 3 Batch Size per model)
│   ├── rekap_grid_search.py               # Rekap otomatis hasil grid search ke CSV
│   └── split_80_10_10/ringkasan_split.csv # Ringkasan statistik split dataset
├── requirements.txt                       # Daftar dependensi Python
└── README.md
```

---

## 6. Cara Menjalankan

```bash
# 1. Install dependensi
pip install -r requirements.txt

# 2. Jalankan grid search untuk satu model (contoh: H3)
bash eksperimen_split_resmi/run_grid_search.sh h3

# 3. Rekap seluruh hasil eksperimen grid search
python eksperimen_split_resmi/rekap_grid_search.py
```

---

## Referensi Dataset

> Y. Zhang, Z. Yin, Y. Li, G. Yin, J. Yan, J. Shao, and Z. Liu, *"CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations,"* in **Proceedings of the European Conference on Computer Vision (ECCV)**, 2020. [[arXiv:2007.12342](https://arxiv.org/abs/2007.12342)] [[CUHK MMLab](https://mmlab.ie.cuhk.edu.hk/projects/CelebA/CelebA_Spoof.html)]
