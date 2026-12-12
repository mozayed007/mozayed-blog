# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.5", "pandas==2.3.3", "pyarrow==26.0.1",
#   "scipy==1.18.1", "scikit-learn==1.7.2", "threadpoolctl==3.6.0",
# ]
# ///
"""Offline Media Recommender experiments. No server, network or model calls.

Run with uv from the blog repository:
    uv run benchmarks/media_recommender.py PATH_TO_MEDIA_RECOMMENDER

Uses the local anime_Jan26.parquet and rating_complete.csv snapshots.
The public project code alone does not include the datasets. Writes only
aggregate JSON to stdout. Timings vary with hardware and system load.
"""
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

SEED = 20261212
K = 10


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timing(model):
    """Compare the repository method with three equivalent cosine scans."""
    frame = model.feature_matrix
    ids = frame.index.to_numpy()
    raw = frame.to_numpy()
    dense = normalize(raw)
    sparse = csr_matrix(dense)
    count = 100
    queries = np.random.default_rng(SEED).choice(len(ids), count + 5, replace=False)

    def baseline(i):
        return model.get_recommendations(ids[i], top_n=K)

    def ranked(scores, i):
        # Mirror the repository's pandas sort and explicit seed exclusion.
        ranked = pd.Series(scores, index=frame.index).sort_values(ascending=False)
        return list(ranked.drop(ids[i]).head(K).items())

    def array_cosine(i):
        return ranked(cosine_similarity(raw[[i]], raw)[0], i)

    def dense_scan(i):
        return ranked(dense @ dense[i], i)

    def sparse_scan(i):
        return ranked((sparse @ sparse.getrow(i).T).toarray().ravel(), i)

    methods = [baseline, array_cosine, dense_scan, sparse_scan]
    samples = {fn.__name__: [] for fn in methods}
    checks = {fn.__name__: [0, 0, 0.0] for fn in methods[1:]}
    for n, i in enumerate(queries):
        outputs = {}
        for j in range(len(methods)):
            fn = methods[(n + j) % len(methods)]
            start = perf_counter_ns()
            result = fn(i)
            elapsed = (perf_counter_ns() - start) / 1e6
            assert len(result) == K and ids[i] not in dict(result)
            outputs[fn.__name__] = result
            if n >= 5:
                samples[fn.__name__].append(elapsed)
        if n < 5:
            continue
        reference = dict(outputs["baseline"])
        for name, stats in checks.items():
            result = dict(outputs[name])
            stats[0] += int(list(reference) == list(result))
            stats[1] += int(reference.keys() == result.keys())
            delta = np.max(np.abs(np.array(list(reference.values())) - list(result.values())))
            stats[2] = max(float(delta), stats[2])
            assert delta < 1e-10

    # Score all candidates for a separate check, outside the timed loop.
    max_error = 0.0
    for i in queries[5:]:
        ref = cosine_similarity(frame.iloc[[i]], frame)[0]
        alt = (sparse @ sparse.getrow(i).T).toarray().ravel()
        max_error = max(max_error, float(np.abs(ref - alt).max()))
    assert max_error < 1e-10
    return {
        "shape": list(dense.shape),
        "dense_bytes": dense.nbytes,
        "csr_bytes": sparse.data.nbytes + sparse.indices.nbytes + sparse.indptr.nbytes,
        "nonzero": sparse.nnz,
        "queries": count,
        "milliseconds": {
            name: {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}
            for name, values in samples.items()
        },
        "checks": {
            name: {"same_order": order, "same_set": same, "max_top_score_error": delta}
            for name, (order, same, delta) in checks.items()
        },
        "max_sparse_score_error": max_error,
    }


def paired_delta(values):
    """Mean paired difference in hits per list with a user bootstrap interval."""
    rng = np.random.default_rng(SEED + 1)
    diff = np.array(values)
    means = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
    return [float(diff.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def evaluate(frame, ratings):
    ids = frame.index.to_numpy()
    matched = ratings[ratings.id.isin(ids)]
    assert not matched.duplicated(["user_id", "id"]).any()
    rng = np.random.default_rng(SEED)
    users = rng.permutation(np.sort(matched.user_id.unique()))
    test_users = users[: len(users) // 5]
    likes = matched[matched.rating >= 8]
    training = likes[~likes.user_id.isin(test_users)]
    pool = np.sort(training.id.unique())
    test = likes[likes.user_id.isin(test_users) & likes.id.isin(pool)]
    assert not set(training.user_id).intersection(test.user_id)

    # A row per anime and a column per training user with at least one like.
    rows = np.searchsorted(pool, training.id.to_numpy())
    cols = pd.factorize(training.user_id)[0]
    interactions = csr_matrix((np.ones(len(rows)), (rows, cols)))
    popular = np.asarray(interactions.sum(axis=1)).ravel()
    peers = normalize(interactions)
    features = normalize(csr_matrix(frame.loc[pool].to_numpy()))
    tags = normalize(csr_matrix(frame.loc[pool].iloc[:, :-1].to_numpy()))
    assert frame.columns[-1] == "score"
    groups = test.groupby("user_id", sort=True)
    cases = []
    for _, group in groups:
        if len(group) >= 10:
            cases.append(rng.permutation(np.sort(np.searchsorted(pool, group.id.to_numpy()))))
    assert cases

    def scores(matrix, seeds):
        # Cosine to each seed averaged over the profile.
        return np.asarray(matrix @ np.asarray(matrix[seeds].mean(axis=0)).ravel()).ravel()

    def run(profile_test):
        records = []
        covered = {}
        for history in cases:
            seeds = history[:5] if profile_test else history[:1]
            targets = set(history[len(seeds):])
            methods = {
                "popular": popular.copy(),
                "metadata": scores(features, seeds[:1]),
                "collaborative": scores(peers, seeds[:1]),
            }
            if profile_test:
                methods["metadata_5"] = scores(features, seeds)
                methods["collaborative_5"] = scores(peers, seeds)
            else:
                methods["without_rating"] = scores(tags, seeds)
            row = {"targets": len(targets)}
            for name, values in methods.items():
                values[seeds] = -np.inf
                # Scores descending, then catalog ID ascending for ties.
                top = np.argsort(-values, kind="stable")[:K]
                assert np.isfinite(values[top]).all() and not set(top).intersection(seeds)
                row[name] = len(targets.intersection(top))
                covered.setdefault(name, set()).update(top)
            records.append(row)
        data = pd.DataFrame(records)
        summary = {}
        for name, union in covered.items():
            hits = data[name]
            summary[name] = {
                "total_hits": int(hits.sum()),
                "hits_per_list": float(hits.mean()),
                "precision_at_10": float(hits.mean() / K),
                "mean_recall_at_10": float((hits / data.targets).mean()),
                "users_with_hit": int((hits > 0).sum()),
                "unique_titles": len(union),
            }
        pairs = (
            [("metadata_5", "metadata"), ("collaborative_5", "collaborative"),
             ("collaborative_5", "popular")] if profile_test
            else [("collaborative", "popular"), ("metadata", "without_rating")]
        )
        for a, b in pairs:
            diff = data[a] - data[b]
            summary[a + "_vs_" + b] = {
                "change_and_95pct_interval": paired_delta(diff),
                "won_tied_lost": [int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())],
            }
        return summary

    return {
        "rows": len(ratings),
        "matched_rows": len(matched),
        "users": len(users),
        "train_users": len(users) - len(test_users),
        "train_users_with_likes": interactions.shape[1],
        "test_users": len(test_users),
        "eligible_users": len(cases),
        "candidates": len(pool),
        "median_eligible_likes": float(np.median([len(case) for case in cases])),
        "one_seed": run(False),
        "fixed_five_excluded": run(True),
    }


def main(root):
    sys.path.insert(0, str(root / "backend"))
    from src.content_filtering import ContentBasedFilter

    catalog = root / "backend/data/raw/anime_Jan26.parquet"
    history = root / "data/data-history/ratings-2020/rating_complete.csv"
    data = pd.read_parquet(catalog).rename(columns={"id": "media_id", "mean": "score"})
    data = data.drop_duplicates("media_id").sort_values("media_id")
    ratings = pd.read_csv(history)
    model = ContentBasedFilter(data, id_col="media_id")
    with threadpool_limits(limits=1):
        results = {
            "seed": SEED,
            "python": platform.python_version(),
            "os": platform.system(),
            "catalog_sha256": digest(catalog),
            "ratings_sha256": digest(history),
            "performance": timing(model),
            "ranking": evaluate(model.feature_matrix, ratings),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
