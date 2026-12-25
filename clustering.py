"""Step 2: cluster the screenshots. Step 3: compare the clusters with the labels."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEED = 42
MIN_CLUSTER_SIZE = 3  # smaller clusters are not used to judge a label


def run_kmeans(X, k):
    return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)


def silhouette_by_k(X, k_values):
    """Higher silhouette = more clearly separated clusters."""
    return {k: silhouette_score(X, run_kmeans(X, k)) for k in k_values}


def check_labels(df, clusters):
    """Give every row a status by comparing its labels with its cluster."""
    out = df[["submission_id", "label_original", "label_model", "os_group", "brand"]].copy()
    out["cluster"] = clusters
    by_cluster = out.groupby("cluster")["os_group"]
    out["cluster_size"] = by_cluster.transform("size")
    out["cluster_os"] = by_cluster.transform(lambda s: s.mode()[0])  # most common OS

    too_small = out["cluster_size"] < MIN_CLUSTER_SIZE
    os_match = out["os_group"] == out["cluster_os"]
    out["os_check"] = np.select([too_small, os_match], ["cannot_tell", "consistent"], "suspicious")

    # Only Apple can be checked by brand: other brands share the same clusters.
    is_apple = out["brand"] == "apple"
    apple_cluster = out["cluster_os"] == "apple_os"
    out["brand_check"] = np.select(
        [too_small, is_apple & apple_cluster, is_apple != apple_cluster],
        ["cannot_tell", "consistent", "suspicious"], "cannot_tell",
    )
    return out
