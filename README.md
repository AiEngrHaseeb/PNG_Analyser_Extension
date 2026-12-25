# Label Validation by Clustering

First step of our extension of Eshani Sharma's bachelor thesis on PNG screenshot
source attribution (OVGU Magdeburg). Before training new models, we check whether
the existing device labels can be trusted.

## 1. Problem

Participants reported the manufacturer labels themselves, and nobody verified them.
Of the 97 submissions, 20 were labeled only `else`.

## 2. Preprocessing

- Keep one full screenshot per submission: 97 rows.
- Read the brand from the reported model name, e.g. "Asus TUF F15" becomes `asus`.
  This gives 19 of the 20 `else` rows a brand. The last one (AOC, a monitor brand)
  stays `unknown`.
- Group the operating systems into `apple_os`, `windows`, `linux` and `android`.
- Scale the 59 PNG features from the thesis, one-hot encode the text columns and
  reduce them with PCA (90% of the variance).

## 3. Clustering

K-Means with 10 clusters runs on the PNG features only. The labels are hidden from it
and compared with the clusters afterwards. Each row gets a status:

| Status | Meaning |
|---|---|
| `consistent` | the label matches the most common OS in its cluster |
| `suspicious` | the label does not match and should be checked by hand |
| `cannot_tell` | the cluster has fewer than 3 rows, or mixes brands |

We fixed 10 clusters before the label check. Silhouette scores for 7 to 11 clusters
are close (0.61 to 0.65), so 10 is a reasonable choice, not a uniquely best one.

## 4. Results

- **OS:** 85 of 97 labels are consistent, 7 are suspicious and 5 cannot be judged.
  All 7 suspicious rows are Linux, which has only 8 devices and forms no cluster of
  its own. We found no clear OS labeling error.
- **Apple:** 25 of 27 devices fall into Apple clusters. The other 2 are in clusters
  too small to judge.
- **Windows brands:** Dell, HP, Lenovo, Asus and others share the same clusters, so
  this method cannot verify them.

Full results with all clusters and scores: **[RESULTS.md](RESULTS.md)**

## Limitations

- Clustering supports or questions a label. It does not prove one.
- The brands recovered from `else` also rely on self-reported model names.

## Next step

Compare the reported Windows model names with the GPU and screen size recorded by
the browser.

## Run

Tested with Python 3.13.

```
pip install -r requirements.txt
python main.py
```

Results are printed in the terminal and saved to `results/label_check.csv`.

| File | Purpose |
|---|---|
| `preprocessing.py` | cleans the labels and prepares the 59 features |
| `clustering.py` | runs K-Means and compares clusters with labels |
| `main.py` | runs all steps and prints the results |
| `RESULTS.md` | all results and the terminal output, explained |
| `data/output_enhanced_re.csv` | feature table exported by the thesis pipeline |
