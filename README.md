# PNG Source Attribution: Extension Work

Our extension of Eshani Sharma's bachelor thesis on PNG screenshot source attribution
(OVGU Magdeburg). Everything is in this one folder, one script per step.

| Step | Question | Run | Results |
|---|---|---|---|
| 1. Label validation | Can we trust the device labels? | `python main.py` | [RESULTS.md](RESULTS.md) |
| 2. Pillar test | Which added features help which target? | `python pillar_test.py` | [PILLAR_RESULTS.md](PILLAR_RESULTS.md) |

## Setup

Tested with Python 3.13.

```
pip install -r requirements.txt
```

Keep this repository private: the data contains device and browser details of the survey
participants.

## Step 1: Label validation

### Problem

Participants reported the manufacturer labels themselves, and nobody verified them.
Of the 97 submissions, 20 were labeled only `else`.

### Preprocessing

- Keep one full screenshot per submission: 97 rows.
- Read the brand from the reported model name, e.g. "Asus TUF F15" becomes `asus`.
  This gives 19 of the 20 `else` rows a brand. The last one (AOC, a monitor brand)
  stays `unknown`.
- Group the operating systems into `apple_os`, `windows`, `linux` and `android`.
- Scale the 59 PNG features from the thesis, one-hot encode the text columns and
  reduce them with PCA (90% of the variance).

### Clustering

K-Means with 10 clusters runs on the PNG features only. The labels are hidden from it
and compared with the clusters afterwards. Each row gets a status:

| Status | Meaning |
|---|---|
| `consistent` | the label matches the most common OS in its cluster |
| `suspicious` | the label does not match and should be checked by hand |
| `cannot_tell` | the cluster has fewer than 3 rows, or mixes brands |

We fixed 10 clusters before the label check. Silhouette scores for 7 to 11 clusters
are close (0.61 to 0.65), so 10 is a reasonable choice, not a uniquely best one.

### Results

- **OS:** 85 of 97 labels are consistent, 7 are suspicious and 5 cannot be judged.
  All 7 suspicious rows are Linux, which has only 8 devices and forms no cluster of
  its own. We found no clear OS labeling error.
- **Apple:** 25 of 27 devices fall into Apple clusters. The other 2 are in clusters
  too small to judge.
- **Windows brands:** Dell, HP, Lenovo, Asus and others share the same clusters, so
  this method cannot verify them.

Full results with all clusters and scores: **[RESULTS.md](RESULTS.md)**

### Limitations

- Clustering supports or questions a label. It does not prove one.
- The brands recovered from `else` also rely on self-reported model names.

## Step 2: Pillar test

We added 26 features in four groups ("pillars") to the 59 features from the thesis: P1
metadata, P2 sub-pixel, P3 IDAT and zlib, P4 bytes after the end of the file. Each pillar is
tested on four targets over 20 different splits.

- **P2** clearly helps `capture_type` (better in 20 of 20 splits).
- **P3** clearly hurts `platform` (worse in 20 of 20 splits).
- No other pillar gives a clear improvement.

The full test takes a few minutes. Other options:

| Command | What it does |
|---|---|
| `python pillar_test.py --splits 3` | quick check, does not replace the full results |
| `python pillar_test.py --targets platform` | only one target |
| `python pillar_test.py --images "..\data\data"` | extracts the 26 features from the PNG files first |

## Files

| File | Step | Purpose |
|---|---|---|
| `main.py` | 1 | runs the label validation |
| `preprocessing.py` | 1 | cleans the labels and prepares the 59 features |
| `clustering.py` | 1 | runs K-Means and compares clusters with labels |
| `pillar_test.py` | 2 | runs the pillar test |
| `pillar_features.py` | 2 | the 26 added features and how they are extracted |
| `pillar_experiment.py` | 2 | feature sets, splits and scoring |
| `data/output_enhanced_re.csv` | 1 | feature table exported by the thesis pipeline |
| `data/pillar_features.csv` | 2 | the same table with the 26 added features |
| `results/` | 1, 2 | output tables of both steps |
| `thesis/` | 2 | unchanged evaluation and parser code from the thesis project |
