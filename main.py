"""Label validation by clustering. Run: python main.py"""
from pathlib import Path

from clustering import check_labels, run_kmeans, silhouette_by_k
from preprocessing import CATEGORICAL, NUMERIC, build_features, load_data

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "output_enhanced_re.csv"
OUTPUT = HERE / "results" / "label_check.csv"
K = 10


def title(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def counts(series):
    return ", ".join(f"{name} {n}" for name, n in series.value_counts().items())


def main():
    title("STEP 1: PREPROCESSING")
    df = load_data(DATA)
    was_else = df["label_original"] == "else"
    print(f"Submissions (full screenshots): {len(df)}")
    print(f"PNG features: {len(NUMERIC + CATEGORICAL)}")
    print(f"'else' labels: {was_else.sum()}, "
          f"now with a brand: {(was_else & (df['brand'] != 'unknown')).sum()}")
    print(f"OS groups: {counts(df['os_group'])}")
    print(f"Brands: {counts(df['brand'])}")

    title("STEP 2: CLUSTERING (labels hidden)")
    X = build_features(df)
    print("Silhouette score per number of clusters:")
    for k, score in silhouette_by_k(X, range(4, 15)).items():
        print(f"  k={k:<3} {score:.2f}{'   <- used' if k == K else ''}")
    result = check_labels(df, run_kmeans(X, K))
    for cluster, rows in sorted(result.groupby("cluster"), key=lambda item: -len(item[1])):
        print(f"\nCluster {cluster} ({len(rows)} rows)")
        print(f"  OS:     {counts(rows['os_group'])}")
        print(f"  Brands: {counts(rows['brand'])}")

    title("STEP 3: LABEL CHECK")
    print(f"OS labels:    {counts(result['os_check'])}")
    apple = result[result["brand"] == "apple"]
    print(f"Apple labels: {counts(apple['brand_check'])}")
    print("Other brands: cannot be verified, they share the same clusters")
    print("\nRows to look at by hand:")
    review = result[result["os_check"] != "consistent"].sort_values("os_check", ascending=False)
    print(review[["submission_id", "label_model", "os_group", "cluster_os", "cluster",
                  "os_check"]].to_string(index=False))

    OUTPUT.parent.mkdir(exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(f"\nSaved: {OUTPUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
