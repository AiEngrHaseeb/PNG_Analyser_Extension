# Feature Set Log: Four Pillars, Four Targets

Which added features help which target, and which do not. Base is the 59-feature PNG set
from Sharma's thesis.

## Decision per target

| Target | Feature set to use | Evidence |
|---|---|---|
| `capture_type` | **Base + P2** | better in 20 of 20 splits, +2.83 points |
| `platform` | **Base** | P3 is worse in 20 of 20 splits, -3.29 points |
| `label_category` | **Base** (P3 is a candidate) | P3 adds +1.76 on average, but only in 13 of 20 splits |
| `label_manufacturer` | **Base** | no pillar changes the result clearly |

## The four pillars (26 features)

| Pillar | Features | Kept for | Why it did not help elsewhere |
|---|---|---|---|
| P1 Metadata | 7: DPI, text and EXIF size | none | DPI repeats `pHYs`; the aspect ratio is always 1; EXIF and text exist in only about 30% of images and the base already has flags for them |
| P2 Sub-pixel | 6: colour differences at edges | `capture_type` | no clear change for the other three targets |
| P3 IDAT + zlib | 10: entropy and zlib header bytes | none yet | overlaps with the zlib and IDAT features in the base; hurts `platform` |
| P4 Post-IEND | 3: bytes after the end of the file | none | only 1 of 185 images has such bytes |

The reasons are our interpretation. The scores below are measured.

## Results

### label_category
| Feature set | Macro F1 (mean ± SD) | Accuracy | Change in F1 | Better than base |
|---|---|---|---|---|
| Base (59 features) | 64.17 ± 1.94 | 84.22 | - | - |
| Base + P1 | 64.41 ± 1.92 | 83.86 | +0.25 | 10 of 20 |
| Base + P2 | 64.67 ± 1.68 | 84.73 | +0.51 | 13 of 20 |
| Base + P3 | 65.92 ± 2.18 | 84.00 | +1.76 | 13 of 20 |
| Base + P4 | 64.37 ± 1.97 | 84.14 | +0.20 | 10 of 20 |
| Base + all four | 64.20 ± 1.66 | 84.08 | +0.03 | 12 of 20 |

### capture_type
| Feature set | Macro F1 (mean ± SD) | Accuracy | Change in F1 | Better than base |
|---|---|---|---|---|
| Base (59 features) | 82.73 ± 0.91 | 82.89 | - | - |
| Base + P1 | 82.66 ± 1.16 | 82.84 | -0.07 | 9 of 20 |
| Base + P2 | 85.56 ± 0.92 | 85.65 | +2.83 | 20 of 20 |
| Base + P3 | 82.53 ± 1.40 | 82.70 | -0.20 | 9 of 20 |
| Base + P4 | 82.50 ± 1.09 | 82.68 | -0.22 | 5 of 20 |
| Base + all four | 85.86 ± 0.88 | 85.95 | +3.13 | 20 of 20 |

### label_manufacturer
| Feature set | Macro F1 (mean ± SD) | Accuracy | Change in F1 | Better than base |
|---|---|---|---|---|
| Base (59 features) | 25.36 ± 1.27 | 45.66 | - | - |
| Base + P1 | 25.92 ± 1.09 | 46.34 | +0.55 | 13 of 20 |
| Base + P2 | 25.71 ± 1.57 | 46.28 | +0.35 | 12 of 20 |
| Base + P3 | 25.47 ± 2.02 | 45.57 | +0.10 | 10 of 20 |
| Base + P4 | 25.31 ± 1.65 | 45.05 | -0.05 | 8 of 20 |
| Base + all four | 25.69 ± 1.57 | 46.26 | +0.33 | 10 of 20 |

### platform
| Feature set | Macro F1 (mean ± SD) | Accuracy | Change in F1 | Better than base |
|---|---|---|---|---|
| Base (59 features) | 90.56 ± 1.87 | 94.57 | - | - |
| Base + P1 | 90.97 ± 2.44 | 94.76 | +0.41 | 12 of 20 |
| Base + P2 | 90.90 ± 2.11 | 94.57 | +0.34 | 10 of 20 |
| Base + P3 | 87.27 ± 2.24 | 93.04 | -3.29 | 0 of 20 |
| Base + P4 | 90.02 ± 2.45 | 94.27 | -0.54 | 6 of 20 |
| Base + all four | 88.78 ± 1.36 | 93.34 | -1.78 | 3 of 20 |

## Method

- 185 PNG screenshots, original labels (`else` kept as a class).
- Random Forest with the fixed settings from the thesis (200 trees, depth 8), untuned.
- 3-fold grouped cross-validation, repeated with 20 different splits. All feature sets use
  the same splits. Screenshots of one submission, identical files and probable repeat devices
  stay on the same side.
- Rule set before the run: 18 or more wins of 20 = clear, about 10 = chance, in between =
  no clear benefit.
- Check: with the earlier single split, the untuned base and P3 scores match the team's
  results for all four targets (within 0.01 points).

## Limits

- The 20 splits reuse the same 185 images. They show stability, not performance on new data.
- P2 may detect what is visible in a full or partial screenshot, not a property of the
  capture itself. This needs a test with other image content.
- Tuned models were not repeated here.
