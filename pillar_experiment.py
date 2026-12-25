"""Compare the base feature set with each pillar, on the same repeated splits."""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "thesis"))
import evaluation as ev  # noqa: E402  (evaluation code from the thesis)

from pillar_features import PILLARS  # noqa: E402

TARGETS = ["label_category", "capture_type", "label_manufacturer", "platform"]
MIN_SPLITS = 10  # fewer splits are only a quick check
FEATURE_SETS = {"base": []} | PILLARS | {"all": sum(PILLARS.values(), [])}


def add_groups(table):
    """Keep one submission, identical files and probable repeat devices on the same side."""
    df, _ = ev.attach_groups(ev.prepare_frame(table))
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for device, group in zip(df["probable_device_group"], df["evaluation_group"].astype(str)):
        parent[root(device)] = root(group)
    df["evaluation_group"] = [root(g) for g in df["evaluation_group"].astype(str)]
    return df


def run_one(job):
    """One target, one feature set, one 3-fold split."""
    warnings.filterwarnings("ignore")
    df, target, name, seed = job
    data, labels, *_ = ev.cohort_and_splits(df, target=target)
    columns = ev.ENHANCED + FEATURE_SETS[name]
    y, predicted = data[target], np.empty(len(data), object)
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    for train, test in folds.split(data, y, data["evaluation_group"]):
        model = ev.make_model(columns)
        model.fit(data.iloc[train][columns], y.iloc[train])
        predicted[test] = model.predict(data.iloc[test][columns])
    return {"target": target, "set": name, "seed": seed,
            "f1": 100 * f1_score(y, predicted, average="macro", labels=labels, zero_division=0),
            "acc": 100 * accuracy_score(y, predicted)}


def run_all(table, splits, targets=TARGETS):
    df = add_groups(table)
    jobs = [(df, t, s, seed) for t in targets for s in FEATURE_SETS for seed in range(splits)]
    runs = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        for number, result in enumerate(pool.map(run_one, jobs), 1):
            runs.append(result)
            print(f"\r  {number}/{len(jobs)} runs", end="", flush=True)
    print()
    return pd.DataFrame(runs)


def summarize(runs):
    rows = []
    for target, part in runs.groupby("target", sort=False):
        f1 = part.pivot(index="seed", columns="set", values="f1")
        acc = part.pivot(index="seed", columns="set", values="acc")
        for name in FEATURE_SETS:
            change = f1[name] - f1["base"]
            rows.append({"target": target, "set": name, "f1": f1[name].mean(),
                         "f1_sd": f1[name].std(), "acc": acc[name].mean(),
                         "change": change.mean(), "wins": int((change > 0).sum()),
                         "losses": int((change < 0).sum())})
    return pd.DataFrame(rows).round(2)


def verdict(row, splits):
    """Rule fixed before the first run: at least 90% wins (or losses) = clear."""
    if row["set"] == "base":
        return ""
    if splits < MIN_SPLITS:
        return "too few splits to judge"
    if row["wins"] >= 0.9 * splits:
        return "clearly better"
    if row["losses"] >= 0.9 * splits:
        return "clearly worse"
    return "no clear change"
