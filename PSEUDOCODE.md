# Pseudocode Implementasi Utama
## Hybrid ConvNeXt + ViT dengan S-Adapter untuk Face Anti-Spoofing

Pseudocode ini disusun langsung dari kode program:

| Algoritma | Sumber kode |
|---|---|
| 1. Pembagian data per subjek | `eksperimen_split_resmi/buat_split.py` |
| 2. Pemuatan data & praproses | `eksperimen_split_resmi/common.py` (`SplitDataset`, transform) |
| 3. S-Adapter (Statistical Adapter) | `models/s_adapter.py` |
| 4. Cabang ConvNeXt (token lokal) | `models/hybrid_convnext_vit_s_adapter.py` (`ConvNeXtTokenBranch`) |
| 5. Cabang ViT (token global) | `models/s_adapter.py`, `models/hybrid_convnext_vit_s_adapter.py` (`ViTWithSAdapter`) |
| 6. Fusi & klasifikasi (forward model hybrid) | `models/hybrid_convnext_vit_s_adapter.py` (`HybridTokenSAdapterConvNeXt`) |
| 7. Focal Loss | `models/hybrid_convnext_vit_s_adapter.py` (`FocalLoss`) |
| 8. Training & early stopping | `eksperimen_split_resmi/train.py` |
| 9. Perhitungan metrik | `eksperimen_split_resmi/common.py` (`hitung_metrik`) |
| 10. Inferensi (API server) | `api_server.py` |

Notasi:
- `B` = ukuran batch.
- `d` = dimensi token ViT: 192 (Tiny), 384 (Small), atau 768 (Base).
- `C4` = kanal ConvNeXt stage 4: 768 (Tiny/Small) atau 1024 (Base).
- Label proyek: **1 = live**, **0 = spoof**.

---

### Algoritma 1 — Pembagian Data 80:10:10 Berbasis Subjek

```
INPUT : anotasi resmi CelebA-Spoof (train_label.txt, test_label.txt), seed = 42
OUTPUT: split.csv (setiap citra diberi bagian train / val / test)

1.  semua ← BACA(train_label.txt) ∪ BACA(test_label.txt)
2.  UNTUK setiap baris di semua:
3.      subject ← ID folder subjek pada path            ▷ Data/train/<subject>/live/xxx.jpg
4.      label   ← 1 JIKA label_resmi = 0 SELAIN ITU 0     ▷ balik ke konvensi 1 = live
5.  per_subjek ← KELOMPOKKAN semua menurut subject → (n_citra, n_live)
6.  N ← total citra ; L ← total live
7.  UNTUK bagian k ∈ {train: 0.8, val: 0.1, test: 0.1}:
8.      target_n[k] ← rasio_k × N ; target_l[k] ← rasio_k × L
9.      isi_n[k] ← 0 ; isi_l[k] ← 0
10. UNTUK setiap sid dalam PERMUTASI_ACAK(per_subjek, seed):
11.     k* ← argmax_k [ (target_n[k] − isi_n[k]) / target_n[k]
                      + (target_l[k] − isi_l[k]) / target_l[k] ]   ▷ bagian paling "kurang"
12.     bagian[sid] ← k*
13.     isi_n[k*] += n_citra(sid) ; isi_l[k*] += n_live(sid)
14. split ← bagian[subject] untuk setiap citra
15. PASTIKAN tidak ada subjek yang muncul di lebih dari satu bagian   ▷ anti data leakage
16. SIMPAN split.csv
```

---

### Algoritma 2 — Pemuatan Data & Praproses

```
INPUT : baris (path, label) dari split.csv, mode ∈ {train, eval}
OUTPUT: tensor citra (3, 224, 224), label

1.  img ← BACA_RGB(path)
2.  JIKA berkas <path>_BB.txt ada:
3.      (bx, by, bw, bh) ← BACA(BB.txt)                    ▷ koordinat pada grid 224
4.      skala ← (lebar_asli / 224, tinggi_asli / 224)
5.      (x1, y1, x2, y2) ← konversi bbox ke resolusi asli, dibatasi ke tepi citra
6.      JIKA lebar > 10 DAN tinggi > 10: img ← CROP(img, x1, y1, x2, y2)
7.  JIKA gagal membaca: img ← citra hitam 224×224
8.  JIKA mode = train:
9.      img ← Resize(256×256) → RandomCrop(224) → HorizontalFlip(p=0.5)
               → ColorJitter(0.2, 0.2, 0.2) → ToTensor → Normalize(ImageNet)
               → RandomErasing(p=0.1)
10. SELAIN ITU:
11.     img ← Resize(224×224) → ToTensor → Normalize(ImageNet)
12. KEMBALIKAN img, label

Sampler train: WeightedRandomSampler, bobot setiap citra = N / jumlah_kelasnya
               (live dan spoof terambil seimbang).
```

---

### Algoritma 3 — S-Adapter (Statistical Adapter)

Mengikuti Cai dkk., *S-Adapter*, IEEE TIFS 2024. Satu modul yang sama dipakai oleh kedua cabang.

```
PARAMETER: dim C, k = 8 (bottleneck), θ = 0.7
           down_proj: Linear(C → k), conv: Conv3×3(k → k, tanpa bias)
           μ, γ ∈ R^k (dipelajari), up_proj: Linear(k → C) diinisialisasi NOL

FUNGSI S_ADAPTER(tokens X ∈ R^{B×N×C}, grid (H, W)):     ▷ N = H × W, tanpa CLS
1.  Z  ← down_proj(X)                                  ▷ (B, N, k)
2.  Z  ← RESHAPE Z menjadi peta 2D (B, k, H, W)
3.  Zc ← conv3×3(Z)
4.  Z* ← Zc − θ · conv1×1(Z, Σ bobot kernel conv)        ▷ central difference convolution
5.  Hist ← AvgPool3×3( exp( −(γ · (Z* − μ))² ) )        ▷ histogram statistik lunak
6.  Y  ← up_proj( FLATTEN(Hist) )                      ▷ (B, N, C)
7.  KEMBALIKAN Y                                       ▷ residual X + Y dilakukan pemanggil

FUNGSI S_ADAPTER_MAP(F ∈ R^{B×C×H×W}):                 ▷ untuk peta fitur ConvNeXt
1.  X ← FLATTEN(F) menjadi (B, H·W, C)
2.  KEMBALIKAN RESHAPE( S_ADAPTER(X, (H, W)) ) ke (B, C, H, W)
```

---

### Algoritma 4 — Cabang ConvNeXt (Fitur Lokal) → Tc

```
INPUT : x ∈ R^{B×3×224×224} (normalisasi ImageNet)
OUTPUT: Tc ∈ R^{B×49×d}

Freeze: stem, stage 1–3, LayerNorm akhir DIBEKUKAN; stage 4 + S-Adapter + proyeksi DILATIH

1.  F ← Stem(x)                                        ▷ (B, C1, 56, 56)
2.  F ← Stage1 → Stage2 → Stage3 → Stage4 (F)          ▷ (B, C4, 7, 7)
3.  F ← F + S_ADAPTER_MAP(F)                           ▷ residual pada grid 7×7
4.  F ← LayerNorm_akhir_ConvNeXt(F)
5.  T ← FLATTEN(F) menjadi (B, 49, C4)
6.  Tc ← LayerNorm( Linear_{C4→d}(T) )                 ▷ samakan dimensi dengan ViT
7.  KEMBALIKAN Tc
```

---

### Algoritma 5 — Cabang ViT + S-Adapter (Fitur Global) → Tv

```
INPUT : x ∈ R^{B×3×224×224}
OUTPUT: Tv ∈ R^{B×196×d}

Freeze: SELURUH backbone ViT DIBEKUKAN; hanya 24 S-Adapter (2 per blok × 12 blok) DILATIH

1.  x ← (x · std_ImageNet + mean_ImageNet − 0.5) / 0.5  ▷ normalisasi ulang ke standar ViT timm
2.  X ← PatchEmbed16×16(x)                             ▷ (B, 196, d), grid 14×14
3.  X ← [CLS ; X] + PosEmbed                           ▷ (B, 197, d)
4.  UNTUK i ← 1 SAMPAI 12:
5.      X ← X + MHSA_i( LN(X) )
6.      X[:, 1:] ← X[:, 1:] + S_ADAPTER_msa_i( X[:, 1:], (14, 14) )   ▷ CLS tidak diubah
7.      X ← X + MLP_i( LN(X) )
8.      X[:, 1:] ← X[:, 1:] + S_ADAPTER_mlp_i( X[:, 1:], (14, 14) )
9.  X ← LayerNorm_akhir(X)
10. Tv ← X[:, 1:]                                      ▷ buang CLS → (B, 196, d)
11. KEMBALIKAN Tv
```

---

### Algoritma 6 — Forward Model Hybrid (Fusi & Klasifikasi)

```
INPUT : x ∈ R^{B×3×224×224}
OUTPUT: logits ∈ R^{B×2}, probs ∈ R^{B×2}

1.  Tc ← CABANG_CONVNEXT(x)                            ▷ (B, 49, d)   — Algoritma 4
2.  Tv ← CABANG_VIT(x)                                 ▷ (B, 196, d)  — Algoritma 5

    ▷ Bidirectional Cross-Attention (dropout 0.1)
3.  Ac ← MHA_lokal→global( Q = LN₁(Tc), K = V = LN₂(Tv) )
4.  T'c ← LN₃( Tc + Dropout(Ac) )                     ▷ (B, 49, d)
5.  Av ← MHA_global→lokal( Q = LN₂(Tv), K = V = LN₁(Tc) )
6.  T'v ← LN₄( Tv + Dropout(Av) )                     ▷ (B, 196, d)

    ▷ Penggabungan & Transformer Refinement Block
7.  Tr ← CONCAT(T'c, T'v) pada dimensi token          ▷ (B, 245, d)
8.  Tr ← Tr + MHSA( LN(Tr) )
9.  Tr ← Tr + MLP_{d→4d→d}( LN(Tr) )                  ▷ GELU, dropout 0.1

    ▷ Pooling & Classifier
10. z ← RATA-RATA(Tr) atas 245 token                   ▷ (B, d)
11. logits ← Linear_{256→2}( Dropout_0.3( ReLU( Linear_{d→256}(z) ) ) )
12. probs ← Softmax(logits)                            ▷ probs[:,1] = P(live)
13. KEMBALIKAN logits, probs
```

Varian ablasi (`models/ablasi/`): H1–H9 = kombinasi ConvNeXt {Tiny, Small, Base} × ViT {Tiny, Small, Base}
memakai Algoritma 6; baseline C1–C3 hanya cabang ConvNeXt + S-Adapter, V4–V6 hanya cabang ViT + S-Adapter.

---

### Algoritma 7 — Focal Loss

```
INPUT : logits, target y ; γ = 2.0, α = 0.25
1.  CE ← CrossEntropy(logits, y) per sampel
2.  p_t ← exp(−CE)
3.  L ← α · (1 − p_t)^γ · CE
4.  KEMBALIKAN RATA-RATA(L)
```

---

### Algoritma 8 — Training dengan Differential Learning Rate & Early Stopping

```
INPUT : split.csv, jenis model, epochs = 25, batch = 64,
        lr_adapter = 1e-4, lr_head = 1e-3, patience = 5, min_delta = 5e-4
OUTPUT: best_checkpoint.pth, final_summary.json, prediksi & grafik

1.  ATUR seed = 42
2.  train, val, test ← BACA split.csv
3.  ASSERT subjek(train) ∩ subjek(val) ∩ subjek(test) saling lepas
4.  model ← BUAT_MODEL(jenis)                          ▷ Algoritma 6 / baseline
5.  Kelompokkan parameter yang requires_grad:
        adapter ← parameter S-Adapter + ConvNeXt stage 4   (lr_adapter, weight_decay 1e-4)
        head    ← cross-attention, refinement, classifier  (lr_head,    weight_decay 1e-2)
6.  optimizer ← AdamW(adapter, head)
7.  scheduler ← CosineAnnealing(T_max = epochs, η_min = 1e-6)
8.  criterion ← FocalLoss(γ = 2, α = 0.25)
9.  skor_terbaik ← −∞ ; counter ← 0

10. UNTUK epoch ← 1 SAMPAI epochs:
11.     model.train()
12.     UNTUK setiap batch (x, y) dari train (WeightedRandomSampler):
13.         DENGAN autocast(bf16):
14.             logits ← model(x) ; loss ← criterion(logits, y)
15.         optimizer.zero_grad() ; loss.backward()
16.         clip_grad_norm(parameter, 1.0) ; optimizer.step()
17.     m_val  ← EVALUASI(model, val)                  ▷ Algoritma 9
18.     m_test ← EVALUASI(model, test)                 ▷ hanya untuk kurva, TIDAK untuk seleksi
19.     scheduler.step()
20.     skor ← m_val.AUC + m_val.Accuracy − m_val.HTER − m_val.Loss
21.     JIKA skor > skor_terbaik: SIMPAN best_checkpoint ; skor_terbaik ← skor
22.     JIKA skor > skor_ES + min_delta: skor_ES ← skor ; counter ← 0
23.     SELAIN ITU: counter ← counter + 1
24.     SIMPAN riwayat epoch & last_checkpoint (untuk resume)
25.     JIKA counter ≥ patience: BERHENTI                ▷ early stopping

26. model ← MUAT best_checkpoint                        ▷ dipilih berdasarkan VALIDATION
27. UNTUK bagian ∈ {val, test}:
28.     m ← EVALUASI(model, bagian)
29.     SIMPAN predictions_<bagian>.csv, confusion matrix, kurva ROC
30. SIMPAN final_summary.json (hasil test = hasil resmi)
```

---

### Algoritma 9 — Perhitungan Metrik (ISO/IEC 30107-3)

```
INPUT : y_true (1 = live, 0 = spoof), skor = P(live), threshold = 0.5
1.  y_pred ← 1 JIKA skor ≥ threshold SELAIN ITU 0
2.  TP ← live→live ; TN ← spoof→spoof
    FP ← spoof→live (serangan lolos) ; FN ← live→spoof (pengguna asli ditolak)
3.  Accuracy ← (TP + TN) / N
4.  APCER ← FP / (TN + FP)
5.  BPCER ← FN / (TP + FN)
6.  HTER = ACER ← (APCER + BPCER) / 2
7.  Precision, Recall, F1 per kelas dan rata-rata makro
8.  AUC ← luas di bawah kurva ROC(y_true, skor)
9.  EER ← titik pada ROC dengan |FNR − FPR| minimum, EER = (FPR + FNR) / 2
10. KEMBALIKAN semua metrik
```

---

### Algoritma 10 — Inferensi pada API Server

```
INPUT : citra dari aplikasi mobile (upload berkas atau base64)
OUTPUT: {face_detected, label LIVE/SPOOF, confidence_live, confidence_spoof, bbox}

SAAT START:
1.  model ← HybridTokenSAdapterConvNeXt(ViT-Small, ConvNeXt-Small, heads = 6)
2.  MUAT bobot checkpoint ; model.eval()
3.  Siapkan detektor wajah Haar Cascade

SAAT /predict:
4.  img ← koreksi orientasi EXIF, konversi ke RGB
5.  UNTUK rotasi ∈ {0°, 90°, 270°, 180°}:
6.      UNTUK setiap cascade DAN citra ∈ {gray, gray_equalized}:
7.          wajah ← detectMultiScale(...)
8.          JIKA ada wajah:
9.              ambil wajah terbesar, tambah margin 15%, CROP
10.             LANJUT ke langkah 12
11. JIKA tidak ada wajah: KEMBALIKAN {face_detected: false}
12. x ← Resize(224) → ToTensor → Normalize(ImageNet) (crop wajah)
13. probs ← Softmax( model(x).logits )
14. p_spoof ← probs[0] × 100 ; p_live ← probs[1] × 100
15. label ← "LIVE" JIKA p_live ≥ p_spoof SELAIN ITU "SPOOF"
16. KEMBALIKAN {face_detected: true, label, p_live, p_spoof, bbox}
```
