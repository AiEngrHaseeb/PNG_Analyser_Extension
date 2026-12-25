# Results

Output of `python main.py`, with a short explanation of each step.
For the method, see [README.md](README.md).

**In short:** 85 of 97 OS labels agree with their cluster, and 25 of 27 Apple devices
fall into Apple clusters. The brands of Windows PCs cannot be verified this way.

- [1. Preprocessing](#1-preprocessing)
- [2. Silhouette scores](#2-silhouette-scores)
- [3. Clusters](#3-clusters)
- [4. Label check](#4-label-check)
- [5. Rows to check by hand](#5-rows-to-check-by-hand)
- [Full terminal output](#full-terminal-output)

## 1. Preprocessing

| | |
|---|---|
| Submissions (one full screenshot each) | 97 |
| PNG features | 59 |
| `else` labels | 20 |
| `else` labels that now have a brand | 19 |
| OS groups | windows 55, apple_os 27, linux 8, android 7 |
| Brands | apple 27, lenovo 24, dell 8, custom_pc 7, hp 7, asus 6, msi 4, microsoft 4, samsung 3, motorola 2, schenker 1, xiaomi 1, huawei 1, unknown 1, google 1 |

## 2. Silhouette scores

The score runs from -1 to 1. Higher means the clusters are more clearly separated.

| Clusters | 4 | 5 | 6 | 7 | 8 | 9 | **10 (used)** | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Score | 0.52 | 0.57 | 0.57 | 0.61 | 0.62 | 0.63 | **0.63** | 0.65 | 0.48 | 0.51 | 0.57 |

Scores for 7 to 11 clusters are close, and they drop at 12. The score measures how
well the clusters are separated. It does not say whether the labels are correct.

## 3. Clusters

The labels were hidden during clustering and added afterwards.

| Group | Cluster | Rows | OS | Brands |
|---|---|---|---|---|
| Windows | 1 | 42 | windows 42 | lenovo 14, dell 7, asus 5, hp 5, microsoft 3, custom_pc 3, msi 2, huawei 1, samsung 1, unknown 1 |
| Windows | 0 | 12 | windows 12 | lenovo 5, msi 2, custom_pc 2, hp 1, dell 1, microsoft 1 |
| Apple | 2 | 11 | apple_os 11 | apple 11 |
| Apple | 5 | 9 | apple_os 9 | apple 9 |
| Apple | 7 | 7 | apple_os 5, linux 2 | apple 5, asus 1, lenovo 1 |
| Android + Linux | 6 | 11 | android 6, linux 5 | lenovo 3, motorola 2, schenker 1, custom_pc 1, xiaomi 1, samsung 1, hp 1, google 1 |
| Too small | 4 | 2 | apple_os 1, windows 1 | apple 1, lenovo 1 |
| Too small | 3 | 1 | linux 1 | custom_pc 1 |
| Too small | 8 | 1 | android 1 | samsung 1 |
| Too small | 9 | 1 | apple_os 1 | apple 1 |

Apple and Windows separate well. Dell, HP, Lenovo and Asus share the same clusters.
Cluster numbers have no meaning and may differ on another computer.

## 4. Label check

| Label | Consistent | Suspicious | Cannot tell |
|---|---|---|---|
| OS (97 rows) | **85** | 7 | 5 |
| Apple (27 rows) | **25** | 0 | 2 |
| Other brands | - | - | cannot be verified |

## 5. Rows to check by hand

**Suspicious: the OS label differs from the cluster.** All 7 are Linux, which has only
8 devices and forms no cluster of its own. We see no clear labeling error here.

| Submission | Model | OS label | Cluster OS |
|---|---|---|---|
| 1776324631286 | Schenker | linux | android |
| 1776688319539 | none | linux | android |
| 1776691789397 | ThinkPad | linux | android |
| 1779103828291 | T 460 | linux | android |
| 1781124609026 | Pavilion Laptop 15-eg2xxx | linux | android |
| 1781263686883 | ROG Zephyrus M16 (mit Linux) | linux | apple_os |
| 1781524238320 | ThinkPad E14 | linux | apple_os |

**Cannot tell: the cluster has fewer than 3 rows.**

| Submission | Model | OS label |
|---|---|---|
| 1780237755669 | - | linux |
| 1781084373075 | iPhone 14 | apple_os |
| 1781085564876 | Ipad Air M3 | apple_os |
| 1781087870891 | Think Pad T14 | windows |
| 1781093440545 | Galaxy S 22 plus | android |

The Galaxy S22 image is 800x675 pixels, which does not match the phone's screen. It may
be a downloaded image instead of a screenshot.

## Full terminal output

```text
======================================================================
STEP 1: PREPROCESSING
======================================================================
Submissions (full screenshots): 97
PNG features: 59
'else' labels: 20, now with a brand: 19
OS groups: windows 55, apple_os 27, linux 8, android 7
Brands: apple 27, lenovo 24, dell 8, custom_pc 7, hp 7, asus 6, msi 4, microsoft 4, samsung 3, motorola 2, schenker 1, xiaomi 1, huawei 1, unknown 1, google 1

======================================================================
STEP 2: CLUSTERING (labels hidden)
======================================================================
Silhouette score per number of clusters:
  k=4   0.52
  k=5   0.57
  k=6   0.57
  k=7   0.61
  k=8   0.62
  k=9   0.63
  k=10  0.63   <- used
  k=11  0.65
  k=12  0.48
  k=13  0.51
  k=14  0.57

Cluster 1 (42 rows)
  OS:     windows 42
  Brands: lenovo 14, dell 7, asus 5, hp 5, microsoft 3, custom_pc 3, msi 2, huawei 1, samsung 1, unknown 1

Cluster 0 (12 rows)
  OS:     windows 12
  Brands: lenovo 5, msi 2, custom_pc 2, hp 1, dell 1, microsoft 1

Cluster 2 (11 rows)
  OS:     apple_os 11
  Brands: apple 11

Cluster 6 (11 rows)
  OS:     android 6, linux 5
  Brands: lenovo 3, motorola 2, schenker 1, custom_pc 1, xiaomi 1, samsung 1, hp 1, google 1

Cluster 5 (9 rows)
  OS:     apple_os 9
  Brands: apple 9

Cluster 7 (7 rows)
  OS:     apple_os 5, linux 2
  Brands: apple 5, asus 1, lenovo 1

Cluster 4 (2 rows)
  OS:     apple_os 1, windows 1
  Brands: apple 1, lenovo 1

Cluster 3 (1 rows)
  OS:     linux 1
  Brands: custom_pc 1

Cluster 8 (1 rows)
  OS:     android 1
  Brands: samsung 1

Cluster 9 (1 rows)
  OS:     apple_os 1
  Brands: apple 1

======================================================================
STEP 3: LABEL CHECK
======================================================================
OS labels:    consistent 85, suspicious 7, cannot_tell 5
Apple labels: consistent 25, cannot_tell 2
Other brands: cannot be verified, they share the same clusters

Rows to look at by hand:
 submission_id                  label_model os_group cluster_os  cluster    os_check
 1776324631286                     Schenker    linux    android        6  suspicious
 1776688319539                         none    linux    android        6  suspicious
 1776691789397                     ThinkPad    linux    android        6  suspicious
 1779103828291                        T 460    linux    android        6  suspicious
 1781124609026    Pavilion Laptop 15-eg2xxx    linux    android        6  suspicious
 1781263686883 ROG Zephyrus M16 (mit Linux)    linux   apple_os        7  suspicious
 1781524238320                 ThinkPad E14    linux   apple_os        7  suspicious
 1780237755669                            -    linux      linux        3 cannot_tell
 1781084373075                    iPhone 14 apple_os   apple_os        4 cannot_tell
 1781085564876                  Ipad Air M3 apple_os   apple_os        9 cannot_tell
 1781087870891                Think Pad T14  windows   apple_os        4 cannot_tell
 1781093440545             Galaxy S 22 plus  android    android        8 cannot_tell

Saved: results/label_check.csv
```
