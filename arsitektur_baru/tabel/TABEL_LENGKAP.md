# Tabel Arsitektur Baru (S-Adapter sesuai paper Cai dkk., IEEE TIFS 2024)

Semua angka dihitung langsung dari kode model (`models/ablasi/`) oleh `arsitektur_baru/generate_tabel.py`. GFLOPs diukur dengan `torch.utils.flop_counter` untuk 1 citra 224×224 (1 multiply-add = 2 FLOPs).

## Tabel 1. Parameter dan kompleksitas 15 model (mode freeze)

| Kode   | Model                                                         | Kelompok          | Total Parameter   | Parameter Dilatih   | Parameter Dibekukan   | % Dilatih   | GFLOPs (1 citra 224×224)   |
|:-------|:--------------------------------------------------------------|:------------------|:------------------|:--------------------|:----------------------|:------------|:---------------------------|
| H1     | Hybrid ConvNeXt-Tiny + ViT-Tiny (S-Adapter di kedua cabang)   | Hybrid            | 34.391.738        | 16.517.786          | 17.873.952            | 48,03       | 11,46                      |
| H2     | Hybrid ConvNeXt-Tiny + ViT-Small (S-Adapter di kedua cabang)  | Hybrid            | 53.025.914        | 19.010.714          | 34.015.200            | 35,85       | 18,76                      |
| H3     | Hybrid ConvNeXt-Tiny + ViT-Base (S-Adapter di kedua cabang)   | Hybrid            | 126.568.442       | 28.420.250          | 98.148.192            | 22,45       | 47,65                      |
| H4     | Hybrid ConvNeXt-Small + ViT-Tiny (S-Adapter di kedua cabang)  | Hybrid            | 56.026.298        | 16.517.786          | 39.508.512            | 29,48       | 19,92                      |
| H5     | Hybrid ConvNeXt-Small + ViT-Small (S-Adapter di kedua cabang) | Hybrid            | 74.660.474        | 19.010.714          | 55.649.760            | 25,46       | 27,22                      |
| H6     | Hybrid ConvNeXt-Small + ViT-Base (S-Adapter di kedua cabang)  | Hybrid            | 148.203.002       | 28.420.250          | 119.782.752           | 19,18       | 56,11                      |
| H7     | Hybrid ConvNeXt-Base + ViT-Tiny (S-Adapter di kedua cabang)   | Hybrid            | 94.191.578        | 28.543.898          | 65.647.680            | 30,30       | 33,26                      |
| H8     | Hybrid ConvNeXt-Base + ViT-Small (S-Adapter di kedua cabang)  | Hybrid            | 112.874.906       | 31.085.978          | 81.788.928            | 27,54       | 40,57                      |
| H9     | Hybrid ConvNeXt-Base + ViT-Base (S-Adapter di kedua cabang)   | Hybrid            | 186.515.738       | 40.593.818          | 145.921.920           | 21,76       | 69,47                      |
| C1     | Baseline ConvNeXt-Tiny + S-Adapter (satu cabang)              | Baseline ConvNeXt | 28.031.162        | 15.681.626          | 12.349.536            | 55,94       | 8,91                       |
| C2     | Baseline ConvNeXt-Small + S-Adapter (satu cabang)             | Baseline ConvNeXt | 49.665.722        | 15.681.626          | 33.984.096            | 31,57       | 17,37                      |
| C3     | Baseline ConvNeXt-Base + S-Adapter (satu cabang)              | Baseline ConvNeXt | 87.847.386        | 27.724.122          | 60.123.264            | 31,56       | 30,71                      |
| V4     | Baseline ViT-Tiny + S-Adapter (satu cabang)                   | Baseline ViT      | 5.667.074         | 142.658             | 5.524.416             | 2,52        | 2,18                       |
| V5     | Baseline ViT-Small + S-Adapter (satu cabang)                  | Baseline ViT      | 21.935.810        | 270.146             | 21.665.664            | 1,23        | 8,55                       |
| V6     | Baseline ViT-Base + S-Adapter (satu cabang)                   | Baseline ViT      | 86.323.778        | 525.122             | 85.798.656            | 0,61        | 33,82                      |

## Tabel 2. Rincian parameter yang dilatih

| Kode   | S-Adapter   | ConvNeXt stage 4   | Proyeksi token ConvNeXt   | Fusi (cross-attn + refinement)   | Classifier   | Lainnya   | Total Dilatih   |
|:-------|:------------|:-------------------|:--------------------------|:---------------------------------|:-------------|:----------|:----------------|
| H1     | 106.392     | 15.470.592         | 148.032                   | 742.848                          | 49.922       | 0         | 16.517.786      |
| H2     | 184.728     | 15.470.592         | 296.064                   | 2.960.256                        | 99.074       | 0         | 19.010.714      |
| H3     | 341.400     | 15.470.592         | 592.128                   | 11.818.752                       | 197.378      | 0         | 28.420.250      |
| H4     | 106.392     | 15.470.592         | 148.032                   | 742.848                          | 49.922       | 0         | 16.517.786      |
| H5     | 184.728     | 15.470.592         | 296.064                   | 2.960.256                        | 99.074       | 0         | 19.010.714      |
| H6     | 341.400     | 15.470.592         | 592.128                   | 11.818.752                       | 197.378      | 0         | 28.420.250      |
| H7     | 110.744     | 27.443.200         | 197.184                   | 742.848                          | 49.922       | 0         | 28.543.898      |
| H8     | 189.080     | 27.443.200         | 394.368                   | 2.960.256                        | 99.074       | 0         | 31.085.978      |
| H9     | 345.752     | 27.443.200         | 788.736                   | 11.818.752                       | 197.378      | 0         | 40.593.818      |
| C1     | 13.656      | 15.470.592         | 0                         | 0                                | 197.378      | 0         | 15.681.626      |
| C2     | 13.656      | 15.470.592         | 0                         | 0                                | 197.378      | 0         | 15.681.626      |
| C3     | 18.008      | 27.443.200         | 0                         | 0                                | 262.914      | 0         | 27.724.122      |
| V4     | 92.736      | 0                  | 0                         | 0                                | 49.922       | 0         | 142.658         |
| V5     | 171.072     | 0                  | 0                         | 0                                | 99.074       | 0         | 270.146         |
| V6     | 327.744     | 0                  | 0                         | 0                                | 197.378      | 0         | 525.122         |

## Tabel 3. Dimensi dan token setiap model

| Kode   | Model                                                         | C4   | d   | head   | d_h   | token                   | s_adapter                                     | jumlah_s_adapter   |
|:-------|:--------------------------------------------------------------|:-----|:----|:-------|:------|:------------------------|:----------------------------------------------|:-------------------|
| H1     | Hybrid ConvNeXt-Tiny + ViT-Tiny (S-Adapter di kedua cabang)   | 768  | 192 | 3      | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H2     | Hybrid ConvNeXt-Tiny + ViT-Small (S-Adapter di kedua cabang)  | 768  | 384 | 6      | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H3     | Hybrid ConvNeXt-Tiny + ViT-Base (S-Adapter di kedua cabang)   | 768  | 768 | 12     | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H4     | Hybrid ConvNeXt-Small + ViT-Tiny (S-Adapter di kedua cabang)  | 768  | 192 | 3      | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H5     | Hybrid ConvNeXt-Small + ViT-Small (S-Adapter di kedua cabang) | 768  | 384 | 6      | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H6     | Hybrid ConvNeXt-Small + ViT-Base (S-Adapter di kedua cabang)  | 768  | 768 | 12     | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H7     | Hybrid ConvNeXt-Base + ViT-Tiny (S-Adapter di kedua cabang)   | 1024 | 192 | 3      | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H8     | Hybrid ConvNeXt-Base + ViT-Small (S-Adapter di kedua cabang)  | 1024 | 384 | 6      | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| H9     | Hybrid ConvNeXt-Base + ViT-Base (S-Adapter di kedua cabang)   | 1024 | 768 | 12     | 64    | Tc 49 + Tv 196 = Tr 245 | 24 (ViT, grid 14×14) + 1 (ConvNeXt, grid 7×7) | 25                 |
| C1     | Baseline ConvNeXt-Tiny + S-Adapter (satu cabang)              | 768  | -   | -      | -     | 49 (grid 7×7)           | 1 (grid 7×7)                                  | 1                  |
| C2     | Baseline ConvNeXt-Small + S-Adapter (satu cabang)             | 768  | -   | -      | -     | 49 (grid 7×7)           | 1 (grid 7×7)                                  | 1                  |
| C3     | Baseline ConvNeXt-Base + S-Adapter (satu cabang)              | 1024 | -   | -      | -     | 49 (grid 7×7)           | 1 (grid 7×7)                                  | 1                  |
| V4     | Baseline ViT-Tiny + S-Adapter (satu cabang)                   | -    | 192 | 3      | 64    | 196 (grid 14×14) + CLS  | 24 (grid 14×14)                               | 24                 |
| V5     | Baseline ViT-Small + S-Adapter (satu cabang)                  | -    | 384 | 6      | 64    | 196 (grid 14×14) + CLS  | 24 (grid 14×14)                               | 24                 |
| V6     | Baseline ViT-Base + S-Adapter (satu cabang)                   | -    | 768 | 12     | 64    | 196 (grid 14×14) + CLS  | 24 (grid 14×14)                               | 24                 |

## Tabel 4. Perbandingan jumlah parameter: arsitektur lama vs baru

Lama = adapter bottleneck 64 (sebelum perbaikan); baru = S-Adapter versi paper (bottleneck 8).

| Kode   | Total Lama   | Total Baru   | Selisih Total   | % Dilatih Lama   | % Dilatih Baru   |
|:-------|:-------------|:-------------|:----------------|:-----------------|:-----------------|
| H1     | 34.682.479   | 34.391.738   | -290.741        | 48,47            | 48,03            |
| H2     | 53.535.535   | 53.025.914   | -509.621        | 36,47            | 35,85            |
| H3     | 126.925.231  | 126.568.442  | -356.789        | 22,67            | 22,45            |
| H4     | 56.317.039   | 56.026.298   | -290.741        | 29,85            | 29,48            |
| H5     | 75.170.095   | 74.660.474   | -509.621        | 25,97            | 25,46            |
| H6     | 148.559.791  | 148.203.002  | -356.789        | 19,37            | 19,18            |
| H7     | 94.510.735   | 94.191.578   | -319.157        | 30,54            | 30,30            |
| H8     | 113.412.943  | 112.874.906  | -538.037        | 27,89            | 27,54            |
| H9     | 187.491.535  | 186.515.738  | -975.797        | 22,17            | 21,76            |
| C1     | 28.118.179   | 28.031.162   | -87.017         | 56,09            | 55,94            |
| C2     | 49.752.739   | 49.665.722   | -87.017         | 31,70            | 31,57            |
| C3     | 87.963.331   | 87.847.386   | -115.945        | 31,65            | 31,56            |
| V4     | 5.872.334    | 5.667.074    | -205.260        | 5,92             | 2,52             |
| V5     | 22.359.950   | 21.935.810   | -424.140        | 3,11             | 1,23             |
| V6     | 87.185.678   | 86.323.778   | -861.900        | 1,59             | 0,61             |

## Tabel 5. Jumlah parameter satu S-Adapter

| Dimensi masukan C   | Proyeksi turun C→8   | Conv 3×3 (8→8)   | Histogram (μ, γ)   | Proyeksi naik 8→C   | Total 1 S-Adapter   |
|:--------------------|:---------------------|:-----------------|:-------------------|:--------------------|:--------------------|
| 192                 | 1.544                | 576              | 16                 | 1.728               | 3.864               |
| 384                 | 3.080                | 576              | 16                 | 3.456               | 7.128               |
| 768                 | 6.152                | 576              | 16                 | 6.912               | 13.656              |
| 1.024               | 8.200                | 576              | 16                 | 9.216               | 18.008              |

Catatan: 24 S-Adapter pada ViT-Base (C = 768) = 24 × 13.656 = 327.744 parameter, sesuai tambahan ±0,33 M pada Tabel VII paper.