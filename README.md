# Hybrid ConvNeXt + Vision Transformer (S-Adapter) untuk Face Anti-Spoofing

Proyek Tugas Akhir (**TA-TI-Kel 4**) yang mengimplementasikan sistem **Face Anti-Spoofing (FAS)** berbasis *deep learning* untuk membedakan citra wajah asli (*Live / Bonafide*) dari serangan pemalsuan (*Spoof / Presentation Attack*, seperti foto cetak atau *replay* layar).

Pendekatan utama menggabungkan **ConvNeXt** (ekstraksi tekstur spasial lokal) dan **Vision Transformer / ViT** (pemahaman konteks spasial global) menggunakan **S-Adapter** (*Statistical Adapter*, Cai dkk., IEEE TIFS 2024) untuk *Parameter-Efficient Fine-Tuning (PEFT)* pada skenario *backbone freeze*.

> **Cara membaca README ini:** Bagian 1–4 menjelaskan penelitiannya. **Bagian 5** berisi alur besar sistem dari dataset sampai aplikasi HP. **Bagian 6** berisi catatan untuk **setiap file dan setiap fungsi**, diurutkan sesuai alur (split data → model → training → rekap → server → mobile). **Bagian 7** berisi perintah untuk menjalankan semuanya, dan **Bagian 8** berisi hal yang perlu diperhatikan.

---

## Daftar Isi

1. [Gambaran Umum & Arsitektur (15 Model)](#1-gambaran-umum--arsitektur-15-model)
2. [Dataset](#2-dataset-celeba-spoof--split-801010-subject-independent)
3. [Spesifikasi Training & Hyperparameter](#3-spesifikasi-training--hyperparameter)
4. [Metrik Evaluasi](#4-metrik-evaluasi)
5. [Alur Besar Sistem (Training → Server → Mobile)](#5-alur-besar-sistem-training--server--mobile)
6. [Catatan per File & per Fungsi](#6-catatan-per-file--per-fungsi)
   - [6.1 Tahap 1: Membuat Split Data](#61-tahap-1--membuat-split-data)
   - [6.2 Tahap 2: Definisi Model](#62-tahap-2--definisi-model)
   - [6.3 Tahap 3: Komponen Bersama Training](#63-tahap-3--komponen-bersama-training-commonpy)
   - [6.4 Tahap 4: Training](#64-tahap-4--training)
   - [6.5 Tahap 5: Rekap Hasil](#65-tahap-5--rekap-hasil-grid-search)
   - [6.6 Tahap 6: Tabel & Gambar Arsitektur](#66-tahap-6--tabel--gambar-arsitektur-untuk-laporan)
   - [6.7 Tahap 7: Uji Model Secara Lokal](#67-tahap-7--uji-model-secara-lokal-tanpa-server)
   - [6.8 Tahap 8: Deploy Server API](#68-tahap-8--deploy-server-api-api_serverpy)
   - [6.9 Tahap 9: Aplikasi Mobile Flutter](#69-tahap-9--aplikasi-mobile-flutter-mobile_applibmaindart)
   - [6.10 Tahap 10: Benchmark Server dari Luar](#610-tahap-10--benchmark-latensi-server)
7. [Cara Menjalankan (Urutan Lengkap)](#7-cara-menjalankan-urutan-lengkap)
8. [Catatan Penting & Hal yang Perlu Diperhatikan](#8-catatan-penting--hal-yang-perlu-diperhatikan)

---

## 1. Gambaran Umum & Arsitektur (15 Model)

Penelitian ini membandingkan **15 arsitektur** yang terdiri dari **9 model Hybrid** dan **6 model Baseline**:

### A. 9 Model Hybrid (`H1` – `H9`)
Menggabungkan cabang **ConvNeXt** dan **ViT** dengan **S-Adapter** di kedua cabang, penyamaan dimensi token kedua cabang, dan *Bidirectional Cross-Attention Fusion* pada tahap akhir (*Late Fusion*):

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
- **Mode Pelatihan**: `Freeze` (*pretrained backbone* dibekukan; hanya melatih *S-Adapter*, ConvNeXt *stage 4*, *Fusion*, dan *Classification Head*)
- **Loss Function**: `FocalLoss(gamma=2.0, alpha=0.25)` (menangani ketidakseimbangan kelas ~1 : 2 antara `Live` dan `Spoof`)
- **Sampler**: `WeightedRandomSampler` (batch train seimbang live/spoof)
- **Optimizer**: `AdamW` dengan *differential learning rate* (adapter vs head) + `CosineAnnealingLR`
- **Grid Search Learning Rate (`Adapter / Head`)**:
  - `1e-4 / 1e-3`
  - `5e-5 / 1e-3`
  - `1e-5 / 1e-3`
- **Grid Search Batch Size**: `64`, `32`, `16`
- **Epoch & Early Stopping**: Maksimal `25` epoch dengan `Patience = 5` (skor validasi = `AUC + Accuracy − HTER − Loss`)
- **Dropout**: `0.1` (fusi) / `0.3` (classifier) pada Hybrid, `0.3` pada Baseline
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

**Konvensi label di seluruh kode:** `1 = live`, `0 = spoof`. Skor model = **probabilitas live** (`softmax(logits)[:, 1]`).

---

## 5. Alur Besar Sistem (Training → Server → Mobile)

```text
┌──────────────────────────── FASE A: PERSIAPAN DATA ────────────────────────────┐
│ CelebA_Spoof/metas/intra_test/train_label.txt + test_label.txt                 │
│        │                                                                       │
│        ▼  eksperimen_split_resmi/buat_split.py                                 │
│ split_80_10_10/split.csv   (path, subject, label, split=train/val/test)        │
└────────────────────────────────────────────────────────────────────────────────┘
                                   │
┌──────────────────────────── FASE B: TRAINING (server GPU H200) ────────────────┐
│ run_conv_tiny.sh / run_conv_small.sh / run_semua.sh                            │
│        │  (memanggil berulang)                                                 │
│        ▼                                                                       │
│ train.py ──► common.py ──► models/ablasi/__init__.py:buat_model("h3")          │
│   │             │                  │                                           │
│   │             │                  ▼                                           │
│   │             │          models/ablasi/h3_*.py:build()                       │
│   │             │                  │                                           │
│   │             │                  ▼                                           │
│   │             │          models/hybrid_convnext_vit_s_adapter.py             │
│   │             │                  └─ memakai models/s_adapter.py              │
│   │             ├─ SplitDataset (baca citra + crop BB wajah)                   │
│   │             ├─ buat_optimizer (AdamW, LR adapter vs head)                  │
│   │             └─ hitung_metrik (APCER/BPCER/HTER/AUC/EER)                    │
│   ▼                                                                            │
│ Loop epoch: train ► val ► test ► EarlyStopping ► simpan best_checkpoint.pth    │
│   ▼                                                                            │
│ hasil/split_80_10_10/<model>_freeze/ : best_checkpoint.pth, final_summary.json,│
│ training_history.csv, predictions_*.csv, confusion_matrix_*.png, roc_*.png     │
│   ▼                                                                            │
│ (opsional) kirim_wa.py ► notifikasi WhatsApp hasil training                    │
│ rekap_grid_search.py ► rekap_grid_search.csv + rekap_grid_best_per_model.csv   │
└────────────────────────────────────────────────────────────────────────────────┘
                                   │  checkpoint model terbaik (.pth)
┌──────────────────────────── FASE C: DEPLOY SERVER ─────────────────────────────┐
│ python api_server.py --checkpoint <file.pth>                                   │
│   init_face_detector()  ► OpenCV YuNet (evaluation/face_detection_yunet_*.onnx)│
│   load_h5_model()       ► bangun model H5/H3 + muat bobot ► MODEL              │
│   uvicorn :8000  ── diekspos ke internet lewat tunnel (Cloudflare / Tailscale) │
│                                                                                │
│ POST /predict (foto) ► run_inference():                                        │
│     1. detect_and_crop_face()  → tidak ada wajah? balas "NO_FACE"              │
│     2. resize 224 + normalisasi ImageNet → MODEL → softmax                     │
│     3. balas JSON {prediction, is_live, confidence_live/spoof, box, latency}   │
└────────────────────────────────────────────────────────────────────────────────┘
                                   ▲  HTTP multipart (field "image")
┌──────────────────────────── FASE D: APLIKASI MOBILE (Flutter) ─────────────────┐
│ Tab Kamera (mode Live):                                                        │
│   kamera stream ► _processCameraImage() ► ML Kit cek ada wajah di HP?          │
│     ├─ tidak ada wajah → kotak dihapus, TIDAK kirim ke server                  │
│     └─ ada wajah → gambar kotak, tiap ≥1,2 detik _captureAndVerifyLive()       │
│                    ► takePicture ► _sendImageToServer() ► POST /predict        │
│ Tab Kamera (mode Foto): _pickFromGallery() ► _sendImageToServer()              │
│ Hasil JSON ► _scanResult (warna kotak hijau/merah) + _history (tab Riwayat)    │
└────────────────────────────────────────────────────────────────────────────────┘
```

**Bentuk tensor di dalam model Hybrid** (d = 192 / 384 / 768 sesuai ViT Tiny / Small / Base):

```text
Citra (B,3,224,224)
 ├─ Cabang ConvNeXt: stem → stage 1-4 → (B,C4,7,7) → +S-Adapter → LayerNorm
 │                   → 49 token → Linear(C4→d) → Tc (B,49,d)
 └─ Cabang ViT     : renorm → patch 16×16 → [CLS]+196 token → 12 blok (tiap blok 2 S-Adapter)
                     → buang CLS → Tv (B,196,d)
Bidirectional Cross-Attention : T'c = Attn(Q=Tc, K=V=Tv) (B,49,d) ; T'v = Attn(Q=Tv, K=V=Tc) (B,196,d)
Concat                        : Tr = [T'c ; T'v] (B,245,d)
Refinement (Transformer block): (B,245,d) → rata-rata token → (B,d)
Classifier                    : Linear(d→256) → ReLU → Dropout(0.3) → Linear(256→2) → logits
```

---

## 6. Catatan per File & per Fungsi

Format setiap entri: **nama fungsi/kelas** → apa yang dilakukan → *dipanggil oleh siapa / memanggil apa*.

### 6.1 Tahap 1 — Membuat Split Data

#### [`eksperimen_split_resmi/buat_split.py`](eksperimen_split_resmi/buat_split.py)
Membuat `split.csv` yang membagi seluruh citra CelebA-Spoof per **subjek** (satu orang hanya ada di satu bagian). Dijalankan **sekali** sebelum training.

**Alur file:** `main()` → `baca_label_resmi()` ×2 (train & test resmi) → gabung → catat label folder yang beda dari label resmi → `bagi_80_10_10()` (atau `bagi_resmi()`) → assert tidak ada subjek bocor → (opsional) cek file ada di disk → simpan `split.csv` → `ringkas()` → simpan `ringkasan_split.csv/.json`.

| Fungsi | Catatan |
| :--- | :--- |
| `baca_label_resmi(data_dir, nama_file, split_resmi)` | Membaca `metas/intra_test/<nama_file>`. Mengambil ID subjek dari path (`Data/train/<subject>/live/xxx.jpg`) lalu **membalik label** dari konvensi resmi (0=live) menjadi konvensi proyek (1=live). |
| `ringkas(df, total_citra, total_subjek)` | Menghitung jumlah subjek, citra, live, spoof, dan persentasenya untuk tiap bagian + total. Hasilnya menjadi tabel di Bagian 2. |
| `bagi_resmi(train_resmi, test_resmi, seed)` | **Skema lama (76:12:12)**. Test resmi dipertahankan utuh; subjek yang ada di train & test dibuang dari train; validation diambil dari subjek train secara acak sampai ukurannya ≈ test. |
| `bagi_80_10_10(semua, seed, rasio)` | **Skema dipakai (80:10:10)**. Semua citra digabung, subjek diacak (seed 42), lalu setiap subjek dimasukkan ke bagian yang **paling jauh di bawah targetnya**, sambil menyeimbangkan jumlah citra **dan** jumlah live. |
| `main()` | Membaca argumen (`--data_dir`, `--skema`, `--seed`, `--cek_file`), menjalankan alur di atas, dan **meng-assert** irisan subjek train∩val, train∩test, val∩test = kosong (anti *data leakage*). |

Output: `split_80_10_10/split.csv`, `ringkasan_split.csv/.json`, `label_folder_vs_resmi.csv`, `citra_dibuang_overlap.csv`.

---

### 6.2 Tahap 2 — Definisi Model

Hubungan antar file model:

```text
train.py / generate_tabel.py / api_server.py
        │
        ▼
models/ablasi/__init__.py  ── buat_model("h3")  (dispatcher: kode → file)
        │
        ├─ h1..h9_*.py ──► HybridTokenSAdapterConvNeXt   (hybrid_convnext_vit_s_adapter.py)
        ├─ c1..c3_*.py ──► ConvNeXtSAdapter              (convnext_s_adapter.py)
        └─ v4..v6_*.py ──► ViTSAdapter                   (vit_s_adapter.py)
                                   │
                                   └─ semua memakai StatisticalAdapter (s_adapter.py)
```

#### [`models/s_adapter.py`](models/s_adapter.py) — inti S-Adapter, dipakai semua model
| Fungsi / Kelas | Catatan |
| :--- | :--- |
| `StatisticalAdapter.__init__(dim, hidden_dim=8, theta=0.7)` | Membuat: proyeksi turun `C→8`, konv 3×3, parameter histogram `μ` (center) & `γ` (width), *avg-pool* 3×3, proyeksi naik `8→C`. **Proyeksi naik diinisialisasi nol** sehingga di awal training adapter belum mengubah keluaran backbone. |
| `StatisticalAdapter._statistik(z)` | Inti S-Adapter: konvolusi **central difference** (`conv3x3(z) − θ·Σw·z`) → histogram lunak `exp(−(γ(z−μ))²)` → rata-rata jendela 3×3. Input & output `(B,8,H,W)`. |
| `StatisticalAdapter.forward_tokens(tokens, grid_hw)` | Untuk token `(B,N,C)` (dipakai ViT, grid 14×14): proyeksi turun → bentuk ulang jadi peta 2D → `_statistik` → ratakan → proyeksi naik. **Belum ditambahkan** ke input (residual dilakukan pemanggil). |
| `StatisticalAdapter.forward_map(fmap)` | Untuk peta fitur `(B,C,H,W)` (dipakai ConvNeXt, grid 7×7): ubah jadi token → `forward_tokens` → kembalikan ke bentuk peta. |
| `ViTInputRenorm.forward(x)` | Mengubah normalisasi input dari ImageNet (mean 0.485…) ke normalisasi ViT timm (mean/std 0.5). Tanpa parameter yang dilatih. |
| `vit_forward_dengan_s_adapter(vit, adapters_msa, adapters_mlp, x)` | Forward ViT manual: patch embed → pos embed → untuk tiap blok: `x += MHSA` lalu `x += S-Adapter`, `x += MLP` lalu `x += S-Adapter`. Token CLS tidak diubah adapter. Return token setelah LayerNorm akhir `(B,197,d)`. |

#### [`models/hybrid_convnext_vit_s_adapter.py`](models/hybrid_convnext_vit_s_adapter.py) — template induk H1–H9 + FocalLoss
| Fungsi / Kelas | Catatan |
| :--- | :--- |
| `ConvNeXtTokenBranch.__init__` | Mengambil ConvNeXt dari `timm` (pretrained ImageNet). Mode freeze: semua dibekukan **kecuali stage 4**. Menambah 1 S-Adapter (grid 7×7) + `token_proj` (C4→d) + `token_norm`. |
| `ConvNeXtTokenBranch.forward(x)` | `stem → stages → +S-Adapter → final_norm → 49 token → Linear → LayerNorm` ⇒ `Tc (B,49,d)`. |
| `ViTWithSAdapter.__init__` | Mengambil ViT dari `timm`, membuat 12 adapter MSA + 12 adapter MLP (= 24 S-Adapter). Mode freeze: seluruh ViT dibekukan. |
| `ViTWithSAdapter.forward(x, return_cls)` | Renorm input → `vit_forward_dengan_s_adapter` → buang CLS ⇒ `Tv (B,196,d)`. |
| `BidirectionalTokenCrossAttention.forward(Tc, Tv)` | Dua arah perhatian: lokal→global (`Q=Tc, K=V=Tv`) dan global→lokal (`Q=Tv, K=V=Tc`), masing-masing + residual + LayerNorm. Return `T'c (B,49,d)`, `T'v (B,196,d)`. |
| `TokenRefinementBlock.forward(x)` | Satu blok Transformer (Self-Attention + MLP, masing-masing residual) atas gabungan 245 token. |
| `TokenAntiSpoofingClassifier.forward(x)` | `Linear(d→256) → ReLU → Dropout(0.3) → Linear(256→2)`. |
| `HybridTokenSAdapterConvNeXt.__init__(vit_name, convnext_name, num_heads, ...)` | Merakit kedua cabang + fusi + classifier. `d` diambil otomatis dari ViT; ConvNeXt diproyeksikan ke `d` yang sama. Jika `num_heads` tidak membagi `d`, otomatis dicari yang cocok. |
| `HybridTokenSAdapterConvNeXt.forward(x)` | Alur penuh (lihat diagram tensor di Bagian 5). Return dict: `logits`, `probs`, `Tc`, `Tv`, `Tr`, `pooled`. **Kode lain mengambil `out["logits"]`.** |
| `HybridSAdapterConvNeXt` | Alias untuk kompatibilitas skrip lama. |
| `FocalLoss.forward(logits, targets)` | `α·(1−pt)^γ·CE`. Menurunkan bobot sampel yang sudah mudah ditebak. Dipakai oleh `train.py`. |
| `get_optimizer(model, lr_adapter, lr_head)` | Versi lama pembuat optimizer (2 grup). **Training sekarang memakai `buat_optimizer` di `common.py`.** |
| blok `if __name__ == "__main__"` | Uji cepat: bangun H1 tanpa pretrained, forward input acak, cetak bentuk setiap tensor. Jalankan `python -m models.hybrid_convnext_vit_s_adapter`. |

#### [`models/convnext_s_adapter.py`](models/convnext_s_adapter.py) — template baseline C1–C3
| Fungsi / Kelas | Catatan |
| :--- | :--- |
| `ConvNeXtSAdapter.__init__(variant, ...)` | ConvNeXt timm; freeze stage 1–3; 1 S-Adapter 7×7; classifier `C4→256→2` (init trunc-normal). |
| `ConvNeXtSAdapter.forward_features(x)` | `stem → stages → +S-Adapter → final_norm` ⇒ `(B,C4,7,7)`. |
| `ConvNeXtSAdapter.forward(x)` | Rata-rata 49 posisi → classifier. Return `logits`, `probs`, `features`. |
| `print_parameter_summary()` | Cetak total & persentase parameter dilatih. |
| `build_convnext_{tiny,small,base}_s_adapter()` | Pintasan pembuat varian. |

#### [`models/vit_s_adapter.py`](models/vit_s_adapter.py) — template baseline V4–V6
| Fungsi / Kelas | Catatan |
| :--- | :--- |
| `ViTSAdapter.__init__(variant, ...)` | ViT timm dibekukan penuh + 24 S-Adapter + classifier `d→256→2`. |
| `ViTSAdapter.forward_features(x)` | Renorm → `vit_forward_dengan_s_adapter` ⇒ `(B,197,d)`. |
| `ViTSAdapter.forward(x)` | Rata-rata 196 token patch (CLS tidak dipakai) → classifier. |
| `print_parameter_summary()`, `build_vit_{tiny,small,base}_s_adapter()` | Sama seperti versi ConvNeXt. |

#### [`models/ablasi/`](models/ablasi/) — 15 konfigurasi model
| File / Fungsi | Catatan |
| :--- | :--- |
| `h1..h9_*.py` → `build(pretrained)` | Mengisi `vit_name`, `convnext_name`, `num_heads` (3 / 6 / 12 untuk ViT Tiny / Small / Base) ke `HybridTokenSAdapterConvNeXt`, `freeze_backbone=True`. Konstanta `KODE`, `NAMA`, `KELOMPOK`, `CONVNEXT`, `VIT`, `NUM_HEADS` dibaca oleh skrip tabel. |
| `c1..c3_*.py` → `build()` | Membangun `ConvNeXtSAdapter(variant=tiny/small/base)`. |
| `v4..v6_*.py` → `build()` | Membangun `ViTSAdapter(variant=tiny/small/base)`. |
| `__init__.py` → `DAFTAR_MODEL` | Kamus `"h1".."v6"` → modul file. |
| `__init__.py` → `ALIAS` | Nama lama di server → kode resmi (mis. `c_tiny_v_base` → `h3`, `hybrid` → `h5`, `convnext` → `c2`). |
| `kode_resmi(nama)` | Mengubah nama lama/alias jadi kode resmi. |
| `buat_model(nama, pretrained)` | **Dispatcher**: `kode_resmi` → cari di `DAFTAR_MODEL` → panggil `build()`. Dipanggil oleh `common.py`, `generate_tabel.py`, `api_server.py`. |
| `keterangan(nama)` | String `"H3 - Hybrid ConvNeXt-Tiny + ViT-Base ..."` untuk log. |

---

### 6.3 Tahap 3 — Komponen Bersama Training (`common.py`)

#### [`eksperimen_split_resmi/common.py`](eksperimen_split_resmi/common.py)
Berisi dataset, transformasi, metrik, pembuat model & optimizer, dan grafik. Di-*import* oleh `train.py`.

| Objek / Fungsi | Catatan |
| :--- | :--- |
| `train_transform` | Resize 256 → RandomCrop 224 → flip horizontal → ColorJitter → normalisasi ImageNet → RandomErasing (p=0.1). **Hanya untuk train.** |
| `eval_transform` | Resize 224 → normalisasi ImageNet. Untuk val/test (server memakai transformasi yang setara). |
| `SplitDataset.__init__(df, data_dir, transform, use_bbox)` | Menyimpan baris `split.csv`; citra dibaca *lazy* (saat dibutuhkan). |
| `SplitDataset.__getitem__(idx)` | Baca citra → baca `<nama>_BB.txt` → koordinat BB (dalam grid 224) diskalakan ke ukuran asli → **crop wajah** → transformasi. Jika gagal dibaca, diganti citra hitam dan `n_gagal` bertambah. Return `(img, label, idx)`. |
| `make_weighted_sampler(df, seed)` | Bobot tiap citra = `N / jumlah kelasnya`, sehingga batch train berisi live & spoof seimbang. |
| `hitung_metrik(y_true, y_score, threshold=0.5)` | Hitung TP/TN/FP/FN, accuracy, balanced accuracy, precision/recall/F1 per kelas & macro, **APCER** (spoof lolos), **BPCER** (live ditolak), **HTER/ACER**, **AUC**, **EER** + threshold EER. |
| `KONFIG_MODEL` | Semua nama yang boleh dipakai di `--model` (kode resmi + alias) → deskripsi. |
| `buat_model(jenis, mode, pretrained)` | Memanggil `models.ablasi.buat_model`. Jika `mode="fullft"`, semua parameter dibuka (tidak dipakai di 15 model). |
| `kelompok_parameter(model)` | Membagi parameter yang dilatih ke 3 grup: **adapter** (nama mengandung `adapter` atau `stages.3`), **backbone** (awalan di `AWALAN_BACKBONE`, hanya terisi saat fullft), **head** (sisanya: cross-attention, refinement, token_proj, classifier). |
| `buat_optimizer(model, lr_backbone, lr_adapter, lr_head)` | AdamW 3 grup dengan LR & weight decay berbeda (adapter 1e-4 wd; head 1e-2 wd). Return `(optimizer, jumlah_param_per_grup)`. |
| `statistik_parameter(model)` | Total, dilatih, dibekukan, % dilatih. |
| `plot_confusion_matrix(m, judul, path)` | Simpan PNG confusion matrix (proporsi + jumlah citra). |
| `plot_roc(y_true, y_score, m, judul, path)` | Simpan PNG kurva ROC + titik threshold 0.5 + zoom FPR 0–5% (jika AUC ≥ 0.95). |
| `plot_history(hist, judul, path)` | Simpan PNG 6 panel (loss, acc, AUC, HTER, APCER/BPCER val & test) per epoch. |

---

### 6.4 Tahap 4 — Training

#### [`eksperimen_split_resmi/train.py`](eksperimen_split_resmi/train.py)

**Alur `main()`:**
1. Baca argumen → tentukan folder output `hasil/split_<split>/<model>_<mode>/` → semua print juga ditulis ke `log_training.txt` (`Tee`).
2. `set_seed` → pilih device & presisi (bf16 jika didukung).
3. Baca `split.csv` → pisah train/val/test → **assert** tidak ada subjek tumpang tindih.
4. Buat `SplitDataset` + `DataLoader` (train memakai `make_weighted_sampler`, val/test batch ×2).
5. `buat_model` → `buat_optimizer` → `CosineAnnealingLR` → `FocalLoss` → `EarlyStopping`. Simpan `config.json`.
6. Jika `--resume` dan `last_checkpoint.pth` ada → lanjutkan dari epoch terakhir.
7. **Loop epoch:** `jalankan_epoch` train → val → test (test hanya untuk kurva) → `scheduler.step()` → `es.check(val)` → jika terbaik simpan `best_checkpoint.pth` → tulis `training_history.csv/.json` → simpan `last_checkpoint.pth` → cetak ringkasan → berhenti jika *early stop*.
8. **Evaluasi akhir:** muat `best_checkpoint.pth` → jalankan val & test → simpan `predictions_*.csv`, `confusion_matrix_*.png`, `roc_curve_*.png`, `training_history.png`, `final_summary.json`.

| Fungsi / Kelas | Catatan |
| :--- | :--- |
| `Tee` | Menulis output ke terminal **dan** file log sekaligus. |
| `set_seed(seed)` | Seed `random`, `numpy`, `torch`, CUDA agar hasil bisa diulang. |
| `sinkron(device)` | `cuda.synchronize()` agar pengukuran waktu akurat. |
| `fmt_waktu(detik)` | Format `HH:MM:SS`. |
| `EarlyStopping.skor(m)` | Skor komposit `AUC + Accuracy − HTER − Loss` (validasi). |
| `EarlyStopping.check(m, epoch)` | Menandai epoch terbaik (untuk checkpoint) dan menaikkan `counter` jika skor tidak naik ≥ `min_delta`; `early_stop=True` bila `counter ≥ patience`. |
| `EarlyStopping.state_dict / load_state_dict` | Agar status early stopping ikut tersimpan saat `--resume`. |
| `jalankan_epoch(model, loader, criterion, device, amp_dtype, optimizer=None)` | Satu putaran data. **Jika `optimizer` diberikan → mode train** (backward + clip grad 1.0 + step), jika tidak → evaluasi `no_grad`. Forward dengan autocast bf16, ambil `prob_live = softmax[:,1]`, lalu `hitung_metrik`. Return `(metrik, idx, y, skor)`. |
| `simpan_prediksi(df, idx, y, s, path)` | Simpan per-citra: path, subjek, label asli, `prob_live`, prediksi, benar/salah. File ini dipakai `rekap_grid_search.py` dan `kirim_wa.py`. |
| `bulatkan(m)` | Bulatkan float ke 6 desimal untuk JSON. |
| `main()` | Lihat alur di atas. |

Argumen penting: `--model` (h1..v6 / alias), `--batch_size`, `--lr_adapter`, `--lr_head`, `--epochs`, `--patience`, `--workers`, `--resume`, `--out_dir`, `--max_per_split` (uji cepat).

#### Skrip runner (`.sh`) — dijalankan di server
| File | Catatan |
| :--- | :--- |
| [`run_conv_tiny.sh`](eksperimen_split_resmi/run_conv_tiny.sh) | Buat split jika belum ada → latih H1, H2, H3 (nama alias `c_tiny_v_*`) berurutan dengan `--resume`, log ke `training_<model>_<mode>.log`. `WORKERS=2` agar hemat RAM. |
| [`run_conv_small.sh`](eksperimen_split_resmi/run_conv_small.sh) | Sama untuk H4, H5, H6 (`c_small_v_*`); melewati H5 jika hasil `hybrid_freeze` sudah ada. |
| [`run_semua.sh`](eksperimen_split_resmi/run_semua.sh) | Runner awal: `hybrid` & `convnext` dalam mode freeze dan fullft. |
| `run_grid_search.sh`, `run_15_model.sh` | **Saat ini kosong (0 byte)** di repo — lihat Bagian 8. |

#### [`eksperimen_split_resmi/kirim_wa.py`](eksperimen_split_resmi/kirim_wa.py) — notifikasi WhatsApp (opsional)
| Fungsi | Catatan |
| :--- | :--- |
| `load_env(env_path)` | Baca `FONNTE_TOKEN` & `WA_TARGET` dari `~/.fonnte_env` atau environment variable. |
| `format_summary(out_dir, tag)` | Susun pesan dari `final_summary.json`, `training_history.csv` (metrik train di epoch terbaik), `config.json` (LR & batch), dan `predictions_test.csv` (metrik dengan threshold validasi). |
| `send_fonnte(token, target, message)` | POST ke `https://api.fonnte.com/send`. |
| `main()` | Jika token tidak ada → keluar diam-diam (tidak menggagalkan training). Gagal kirim hanya dicetak. |

---

### 6.5 Tahap 5 — Rekap Hasil Grid Search

#### [`eksperimen_split_resmi/rekap_grid_search.py`](eksperimen_split_resmi/rekap_grid_search.py)
**Alur:** cari semua `hasil_grid/split_<split>/*/final_summary.json` → baca `config.json` (LR, batch) → ambil metrik val & test → hitung metrik test dengan **threshold EER validasi** → urutkan → simpan CSV → pilih 1 konfigurasi terbaik per model.

| Fungsi | Catatan |
| :--- | :--- |
| `hitung_val_thr_metrics(pred_csv, val_thr)` | Protokol paper: threshold dikunci dari validation (`eer_threshold`), lalu diterapkan ke `predictions_test.csv` → `test_acc/apcer/bpcer/hter_valthr`. |
| `main()` | Simpan `rekap_grid_search.csv` (semua skenario, urut AUC desc, EER asc) dan `rekap_grid_best_per_model.csv` (terbaik per arsitektur). |

---

### 6.6 Tahap 6 — Tabel & Gambar Arsitektur (untuk laporan)

Skrip ini **tidak dibutuhkan** untuk training/deploy; hanya untuk menghasilkan tabel & gambar di laporan TA.

#### [`arsitektur_baru/generate_tabel.py`](arsitektur_baru/generate_tabel.py)
| Fungsi | Catatan |
| :--- | :--- |
| `n(params)`, `m_(x)` | Hitung jumlah parameter; format "x,xx M". |
| `kelompok(model)` | Rincian parameter dilatih per bagian (S-Adapter, stage 4, proyeksi token, fusi, classifier). |
| `gflops(model)` | Hitung GFLOPs untuk 1 citra 224×224 dengan `FlopCounterMode`. |
| `info_dimensi(kode, mod)` | Isi tabel dimensi (C4, d, head, jumlah token, jumlah S-Adapter). |
| `main()` | Bangun ke-15 model (tanpa pretrained), simpan `tabel_1..5_*.csv` dan `TABEL_LENGKAP.md` di `arsitektur_baru/tabel/`. |

#### [`arsitektur_baru/_helpers_fusion.py`](arsitektur_baru/_helpers_fusion.py) dan [`arsitektur_baru/generate_gambar.py`](arsitektur_baru/generate_gambar.py)
- `_helpers_fusion.py`: fungsi gambar dasar matplotlib — `canvas`, `t` (teks), `slab` (blok), `arr`/`ln` (panah/garis), `plus`, `skip` (koneksi residual), `frame`/`panel`, `vstack` (tumpukan token), `cube`, `face`, `legend`, `chain`, `save`, dan `fusion()` (gambar modul fusi).
- `generate_gambar.py`: `convnext_baru()`, `vit_baru()`, `s_adapter_detail()`, `gambaran_umum()` → menghasilkan `00_Arsitektur_TA_Baru.png`, `10_…`, `11_…`, `12_…`, `13_S_Adapter_Detail.png` di `arsitektur_baru/gambar/`.

#### [`generate_arsitektur_detail.py`](generate_arsitektur_detail.py) dan [`generate_arsitektur_landscape.py`](generate_arsitektur_landscape.py) (versi lama)
- `generate_arsitektur_detail.py`: `draw_convnext()`, `draw_vit()`, `draw_fusion()` → diagram vertikal detail H5 di `assets/Arsitektur_Detail/01-03_*.png`.
- `generate_arsitektur_landscape.py`: `convnext()`, `vit()`, `fusion()` → diagram horizontal gaya paper `04-06_*.png`.
- Keduanya memakai angka adapter lama (bottleneck r = 64); arsitektur terbaru (r = 8) ada di `arsitektur_baru/`.

---

### 6.7 Tahap 7 — Uji Model Secara Lokal (tanpa server)

Ketiga skrip memiliki `load_trained_model(checkpoint_path)` yang serupa: muat `.pth` → tebak arsitektur dari `training_config.json` di folder checkpoint **atau** dari nama path (`c_small`, `v_base`, …) → bangun `HybridTokenSAdapterConvNeXt` → `load_state_dict` → `eval()`.

| File | Fungsi | Catatan |
| :--- | :--- | :--- |
| [`evaluation/test_image.py`](evaluation/test_image.py) | `predict_face(image_path, model)` | Uji 1 foto (tanpa deteksi wajah): transformasi 224 → model → cetak % live/spoof → simpan `hasil_prediksi.png`. |
| [`evaluation/test_webcam.py`](evaluation/test_webcam.py) | `main()` | Webcam + Haar Cascade. Jika tidak ada wajah, area tengah layar yang diuji. Gambar kotak hijau (LIVE) / merah (SPOOF) + FPS. Tekan `q` untuk keluar. |
| [`evaluation/test_webcam_mediapipe.py`](evaluation/test_webcam_mediapipe.py) | `get_mediapipe_detector()` | Unduh model BlazeFace (jika belum ada) lalu buat detector MediaPipe; jika gagal → `None` (fallback Haar). |
| | `find_default_checkpoint()` | Cari checkpoint pertama yang ada dari daftar kandidat. |
| | `main()` | Webcam 1280×720 → MediaPipe (fallback Haar) → crop wajah margin 12% → model → kotak warna + confidence bar + FPS. |

---

### 6.8 Tahap 8 — Deploy Server API (`api_server.py`)

#### [`api_server.py`](api_server.py)
Server **FastAPI** yang dipanggil oleh aplikasi mobile.

**Alur saat server dinyalakan** (`python api_server.py --checkpoint <file.pth>`):
1. `init_face_detector()` → siapkan OpenCV **YuNet** (`evaluation/face_detection_yunet_2023mar.onnx`, skor ≥ 0.75).
2. `load_h5_model(checkpoint)` → bangun model & muat bobot ke `MODEL` (global).
3. `uvicorn.run(app, host="0.0.0.0", port=8000)`.
4. Port 8000 diekspos ke internet lewat tunnel (URL `trycloudflare.com` yang tertulis di aplikasi mobile & skrip benchmark) atau lewat Tailscale/LAN.

**Alur satu request** `POST /predict`:
```text
predict_image() ─ baca file upload → PIL.Image
   └─ run_inference(image)
        ├─ detect_and_crop_face(image)
        │     exif_transpose → RGB → skala ke ≤640 px → YuNet.detect
        │     → pilih wajah terbesar → margin 15% → crop (min 24×24 px)
        ├─ tidak ada wajah → {"prediction": "NO_FACE", "face_detected": false, ...}
        └─ ada wajah → transform (resize 224, normalisasi ImageNet)
              → MODEL(...)["logits"] → softmax → [spoof, live]
              → is_live = live ≥ spoof → JSON
```

| Fungsi | Catatan |
| :--- | :--- |
| `init_face_detector()` | Membuat `cv2.FaceDetectorYN` (threshold 0.75, NMS 0.3). Error jika file ONNX tidak ada. |
| `detect_and_crop_face(pil_img)` | Lihat alur di atas. Return `(crop_wajah, [x1,y1,x2,y2], True)` atau `(None, None, False)`. Koordinat box dalam ukuran **gambar asli** (setelah rotasi EXIF). |
| `load_h5_model(checkpoint_path)` | Ambil `state_dict` dari key `model_state_dict` / `model_state` / `model` (format `train.py` = `model`). **Jika path mengandung `h3`** → bangun H3 lewat `models.ablasi`; selain itu → bangun H5 (ConvNeXt-Small + ViT-Small, 6 head). Isi `MODEL_INFO`. |
| `read_root()` — `GET /` | Status server + `MODEL_INFO` (nama model, device, akurasi). |
| `ping()` — `GET /ping` | Cek koneksi cepat dari HP. |
| `run_inference(image)` | Dua tahap: deteksi wajah → klasifikasi. Mengukur `latency_ms` (tanpa waktu jaringan). |
| `predict_image(image)` — `POST /predict` | Terima `multipart/form-data` field **`image`**. **Endpoint yang dipakai aplikasi mobile.** 503 jika model belum siap, 400 jika file bukan gambar. |
| `predict_base64(payload)` — `POST /predict_base64` | Sama, tetapi menerima JSON `{"image_base64": "..."}` (boleh berawalan `data:image/...;base64,`). |

**Contoh respons `/predict`:**
```json
{
  "status": "success",
  "filename": "scaled_123.jpg",
  "prediction": "LIVE",
  "face_detected": true,
  "box": [120, 80, 410, 430],
  "is_live": true,
  "confidence_live": 99.12,
  "confidence_spoof": 0.88,
  "latency_ms": 48.3,
  "device": "CUDA"
}
```
`prediction` bernilai `LIVE`, `SPOOF`, atau `NO_FACE`. `confidence_*` dalam **persen (0–100)**.

---

### 6.9 Tahap 9 — Aplikasi Mobile Flutter (`mobile_app/lib/main.dart`)

#### [`mobile_app/lib/main.dart`](mobile_app/lib/main.dart)
Satu file berisi seluruh aplikasi. Dependensi (lihat [`pubspec.yaml`](mobile_app/pubspec.yaml)): `camera`, `google_mlkit_face_detection`, `http`, `image_picker`. Izin Android: `INTERNET`, `CAMERA`.

**Alamat server** ditulis di konstanta `_serverUrl` (di dalam `_FaceAntiSpoofingHomeScreenState`). **Ganti nilai ini setiap URL tunnel berubah**, lalu build ulang APK.

**Alur mode Live (tab Kamera):**
```text
_onTabSelected(1) → _initCamera() → _startCamera(depan) → _startStream()
   ├─ startImageStream berhasil → setiap frame: _processCameraImage(frame)
   │     ├─ _cameraImageToInputImage() (YUV420 → NV21 via _yuv420ToNv21 di Android)
   │     ├─ ML Kit FaceDetector.processImage()
   │     ├─ tidak ada wajah → hapus kotak & hasil, TIDAK kirim ke server
   │     └─ ada wajah → simpan kotak wajah terbesar (_faceBox)
   │                   → jika ≥1200 ms sejak kiriman terakhir: _captureAndVerifyLive()
   │                        stop stream → takePicture → start stream lagi
   │                        → _sendImageToServer(foto, source:"Live", silent:true)
   └─ stream tidak didukung → _startFallbackLoop()
         tiap 900 ms: takePicture → ML Kit dari file → ada wajah? → _sendImageToServer()
```

**Alur mode Foto:** tombol galeri → `_pickFromGallery()` → `_sendImageToServer(file, source:"Foto")` → kotak wajah diambil dari `box` hasil YuNet di server. `_backToLiveMode()` kembali ke kamera.

| Fungsi / Kelas | Catatan |
| :--- | :--- |
| `main()` | Ambil daftar kamera (`availableCameras`) lalu `runApp`. |
| `FaceAntiSpoofingApp.build()` | `MaterialApp` + tema warna. |
| `ScanHistoryItem` | Satu baris riwayat: waktu, label, live/spoof, confidence, latensi, sumber (`Live`/`Foto`). |
| `_isFrontCamera` (getter) | Apakah kamera aktif kamera depan (dipakai untuk *mirror* kotak). |
| `_onTabSelected(idx)` | Pindah tab; masuk tab Kamera → nyalakan kamera/stream; keluar → hentikan stream. |
| `_initCamera()` | Pilih kamera depan (jika ada) lalu `_startCamera`. |
| `_startCamera(index)` | Buat `CameraController` (resolusi medium, format NV21 di Android / BGRA di iOS), inisialisasi, mulai stream jika di tab Kamera. |
| `_startStream()` | `startImageStream(_processCameraImage)`; jika error → `_startFallbackLoop()`. |
| `_startFallbackLoop()` | Mode cadangan untuk HP yang tidak mendukung image stream (`Timer` 900 ms). |
| `_stopStream()` | Hentikan timer & image stream. |
| `_processCameraImage(image)` | Deteksi wajah di HP (ML Kit) untuk setiap frame; memberi jeda 1,2 detik antar kiriman ke server. Flag `_isMlKitBusy` mencegah frame menumpuk. |
| `_cameraImageToInputImage(image)` | Ubah `CameraImage` ke `InputImage` ML Kit beserta rotasi sensor. |
| `_yuv420ToNv21(image)` | Konversi 3 plane YUV_420_888 → NV21 (format yang diterima ML Kit Android). |
| `_captureAndVerifyLive()` | Ambil foto resolusi penuh dari kamera dan kirim ke server. Flag `_isSendingServer` mencegah dua kiriman bersamaan. |
| `_switchCamera()` | Ganti kamera depan/belakang. |
| `_pickFromGallery()` | Pilih foto dari galeri → mode Foto → kirim ke server. |
| `_backToLiveMode()` | Kembali dari mode Foto ke kamera Live. |
| `_toPct(v)` | Normalisasi confidence: jika ≤1 dianggap pecahan lalu dikali 100. |
| `_sendImageToServer(file, source, silent)` | **Titik pertemuan HP ↔ server.** `MultipartRequest POST {_serverUrl}/predict` field `image`, timeout 10 detik → parse JSON → isi `_scanResult` → (mode Foto) pakai `box` dari server → tambah ke `_history` (maks 30). Jika `silent=false`, error ditampilkan via snackbar. |
| `_showSnackbar(msg)` | Tampilkan pesan singkat di bawah layar. |
| `dispose()` | Matikan stream, kamera, dan ML Kit. |
| `build()` | `IndexedStack` 4 tab + bottom navigation. |
| `_buildBerandaTab()` | Tab 0: ringkasan & hasil scan terakhir. |
| `_buildKameraTab()` | Tab 1: preview kamera/foto + kotak wajah + judul status (`Wajah Asli (LIVE)` / `Terdeteksi Spoof` / `Wajah Tidak Terdeteksi`) + confidence & latensi. |
| `_buildRiwayatTab()` | Tab 2: daftar `_history`. |
| `_buildProfilTab()` | Tab 3: info profil/aplikasi. |
| `_buildBottomNav()`, `_navItem()` | Bar navigasi bawah. |
| `_FaceBoxPainter.paint()` | Menggambar kotak + label di atas preview; menskalakan koordinat dari ukuran gambar ke ukuran layar (*cover*) dan me-*mirror* untuk kamera depan. |

---

### 6.10 Tahap 10 — Benchmark Latensi Server

#### [`evaluation/benchmark_api_fps.py`](evaluation/benchmark_api_fps.py)
Mengukur latensi **end-to-end** (jaringan + server) seperti yang dialami HP.

| Fungsi | Catatan |
| :--- | :--- |
| `collect_images(data_dir, mode, limit)` | Ambil 1 citra per subjek dari `CelebA_Spoof/Data/test` (live / spoof / selang-seling). |
| `encode_jpeg(img_path, max_size=640, quality=85)` | Kecilkan & kompres seperti foto dari HP. |
| `send_predict(base_url, img_bytes, filename, session)` | POST ke `/predict` (pakai `requests.Session` keep-alive jika ada, jika tidak `urllib`). Return `(latensi_ms, json)`. |
| `main()` | Kirim `--n` request ke `--url`, lalu cetak statistik latensi & FPS. |

---

## 7. Cara Menjalankan (Urutan Lengkap)

```bash
# 0. Install dependensi Python
pip install -r requirements.txt

# 1. Buat split data (sekali saja)
python eksperimen_split_resmi/buat_split.py --data_dir ./CelebA_Spoof --cek_file

# 2. (opsional) uji cepat bahwa model bisa dibangun & forward
python -m models.hybrid_convnext_vit_s_adapter

# 3. Training satu model (contoh H3, satu kombinasi grid search)
python eksperimen_split_resmi/train.py --model h3 --batch_size 32 \
    --lr_adapter 5e-5 --lr_head 1e-3 --data_dir ./CelebA_Spoof --workers 2 --resume
#    atau beberapa model sekaligus:
bash eksperimen_split_resmi/run_conv_tiny.sh

# 4. Rekap hasil grid search (membaca hasil_grid/split_80_10_10/*)
python eksperimen_split_resmi/rekap_grid_search.py

# 5. (opsional) tabel parameter & gambar arsitektur untuk laporan
python arsitektur_baru/generate_tabel.py
python arsitektur_baru/generate_gambar.py

# 6. Uji lokal sebelum deploy
python evaluation/test_image.py --image foto.jpg --checkpoint <file.pth>
python evaluation/test_webcam_mediapipe.py --checkpoint <file.pth>

# 7. Jalankan server API (di mesin GPU)
python api_server.py --checkpoint <path/ke/best_checkpoint.pth> --port 8000
#    lalu buka tunnel agar bisa diakses HP, contoh Cloudflare quick tunnel:
cloudflared tunnel --url http://localhost:8000
#    cek: buka https://<url-tunnel>/ping di browser

# 8. Aplikasi mobile: ganti _serverUrl di mobile_app/lib/main.dart dengan URL tunnel, lalu
cd mobile_app
flutter pub get
flutter run            # atau: flutter build apk --release

# 9. (opsional) benchmark latensi server dari laptop
python evaluation/benchmark_api_fps.py --url https://<url-tunnel> --n 20 --mode mixed
```

---

## 8. Catatan Penting & Hal yang Perlu Diperhatikan

Hal-hal berikut ditemukan saat menyusun dokumentasi ini. Kodenya **belum diubah**; catatan ini supaya tidak bingung saat membaca atau menjalankan.

1. **URL server di-*hardcode*.** `_serverUrl` di `mobile_app/lib/main.dart` dan `DEFAULT_URL` di `evaluation/benchmark_api_fps.py` memakai URL *Cloudflare quick tunnel* yang **berubah setiap kali tunnel dibuat ulang**. Setiap ganti URL, aplikasi harus di-build ulang.
2. **Docstring `api_server.py` sudah tidak sesuai kode.** Docstring menyebut MediaPipe BlazeFace / Haar Cascade, padahal kode memakai **OpenCV YuNet**. Komentar di `run_inference` ("Multi-Rotasi + Alt2 + Contrast Equalization") juga tidak lagi ada di kode.
3. **Pemilihan model di server berdasarkan nama file.** `load_h5_model` hanya membangun **H3** jika path checkpoint mengandung teks `h3`; selain itu selalu membangun **H5**. Angka `test_accuracy`/`test_hter` di `MODEL_INFO` diketik manual, bukan dibaca dari checkpoint.
4. **Skrip `evaluation/test_*.py` belum membaca format checkpoint `train.py`.** `train.py` menyimpan bobot di key `"model"`, sedangkan ketiga skrip ini hanya mencari `model_state_dict` / `model_state`, sehingga `load_state_dict` akan gagal untuk `best_checkpoint.pth` hasil `train.py`. (`api_server.py` sudah menangani key `"model"`.) Skrip ini juga hanya mendukung model **Hybrid**, bukan baseline C/V.
5. **`run_grid_search.sh` dan `run_15_model.sh` kosong (0 byte)** di repo, walaupun disebut di dokumentasi lama. Hasil grid search dibaca dari `eksperimen_split_resmi/hasil_grid/`, sedangkan `train.py` secara default menulis ke `eksperimen_split_resmi/hasil/`; gunakan `--out_dir hasil_grid/split_80_10_10/<nama_run>` saat grid search.
6. **Deteksi wajah berbeda antara HP dan server.** HP memakai ML Kit hanya untuk memutuskan *kapan* mengirim foto. Server tetap mendeteksi ulang dengan YuNet dan meng-crop sendiri, jadi kotak di layar (ML Kit) bisa sedikit berbeda dari area yang dinilai model.
7. **Crop saat training vs saat inferensi berbeda.** Training memakai bounding box resmi CelebA-Spoof (`*_BB.txt`); server memakai box YuNet + margin 15%. Perbedaan ini wajar, tetapi perlu disebut di laporan jika membahas performa di dunia nyata.

---

## Referensi Dataset

> Y. Zhang, Z. Yin, Y. Li, G. Yin, J. Yan, J. Shao, and Z. Liu, *"CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations,"* in **Proceedings of the European Conference on Computer Vision (ECCV)**, 2020. [[arXiv:2007.12342](https://arxiv.org/abs/2007.12342)] [[CUHK MMLab](https://mmlab.ie.cuhk.edu.hk/projects/CelebA/CelebA_Spoof.html)]

> R. Cai et al., *"S-Adapter: Generalizing Vision Transformer for Face Anti-Spoofing with Statistical Tokens,"* **IEEE Transactions on Information Forensics and Security**, 2024. [[arXiv:2309.04038](https://arxiv.org/abs/2309.04038)]
