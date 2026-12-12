---
title: "How I cut a cosine search from 158 ms to 2 ms"
description: "A CPU benchmark of four ways to rank 29,572 anime. All four returned the same ordered top ten on 100 sampled queries."
tags:
  - project
  - recommender
  - performance
  - anime
date: 2026-12-12
---

The [content filter](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/src/content_filtering.py) builds a matrix with 29,572 rows and 1,548 columns. Most of those columns represent words from genres and studio names. Pick any show and very few of those words apply.

I counted **151,853 nonzero entries** in a matrix with more than 45 million cells. That’s about five useful values per row. Yet every time I asked for ten neighbors, the filter passed the entire dense matrix to a cosine similarity function.

I tried keeping the same features and changing how the lookup runs. The median time fell from **157.81 ms to 1.95 ms** on my CPU. The prototype returned the same ten IDs in the same order on all 100 measured queries.

![Median lookup times in milliseconds. Project method 157.81, NumPy input 109.48, normalized dense 9.56, normalized sparse 1.95.](figures/cosine-timing.svg)

## Which change bought the most time?

I ran four versions of the same lookup. Each still scores every title, sorts the scores in pandas, removes the starting title, and returns ten ID and score pairs.

| Lookup                        |    Median | 95th percentile |
| ----------------------------- | --------: | --------------: |
| Existing Python method        | 157.81 ms |       181.33 ms |
| Cosine on NumPy arrays        | 109.48 ms |       123.97 ms |
| Cached normalized dense rows  |   9.56 ms |        12.04 ms |
| Cached normalized sparse rows |   1.95 ms |         2.35 ms |

**First I changed the input.** The project selects a DataFrame row by ID and passes it alongside the full DataFrame to `cosine_similarity`. I extracted a NumPy array in advance and looked up the query by row position. That version still asked the cosine function to process the whole catalog on each call. The timing difference includes both data handling and lookup overhead.

**Then I moved normalization out of the request.** Cosine similarity divides the dot product by both vector lengths. Once each nonzero row has unit length, the [dot product gives the same answer](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html). For a fixed catalog I can pay that cost once. This step produced the largest drop in median time.

**Finally I stopped storing the zeros.** Compressed sparse row storage, or CSR, keeps the nonzero values, their column positions, and an offset for each row. That brought the feature arrays from **349.25 MiB to 1.85 MiB**. The small dense array of final scores still contains one value per title.

## The core of the prototype

The benchmark starts with the existing filter so that every method sees the same features. The excerpt below maps the application’s public ID to a row position with `get_loc`. That distinction matters because the IDs can have gaps.

```python
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

frame = model.feature_matrix
matrix = csr_matrix(normalize(frame.to_numpy()))

def neighbors(media_id, k=10):
    row = frame.index.get_loc(media_id)
    scores = (matrix @ matrix.getrow(row).T).toarray().ravel()
    ranked = pd.Series(scores, index=frame.index).sort_values(ascending=False)
    return list(ranked.drop(media_id).head(k).items())
```

The benchmark precomputes row positions for the three alternatives. This excerpt adds the ID lookup so it’s easier to use.

There’s a catch in the memory figure. My experiment **still constructs the dense matrix first**. The 1.85 MiB counts the CSR data, column indices, and row pointers. It excludes the rest of the process and says nothing about peak memory during startup. For a production version I’d keep the TF-IDF output sparse and append the rating column before the dense conversion ever happens.

## How I checked the result

- I used the full January 2026 catalog after deduplication on an AMD Ryzen 7 9800X3D running Windows. I limited the numerical thread pools to one thread.
- I warmed up each method with five queries, then used 100 distinct randomly sampled titles. I rotated which method ran first. Each query ran once per method.
- I compared the ordered IDs for every top ten. I also compared all 29,572 scores per query between the original cosine calculation and the sparse version. The largest absolute difference was below `5 × 10⁻¹⁶`.

This measures a warm, single-request Python lookup. It excludes loading, building the index, the API, and the separate EmbeddingGemma and Qdrant text search. The sparse code lives in the benchmark. The app still uses its original [recommendation path](./General%20Plan.md#what-i-could-reproduce).

## What I’d try next

At this catalog size I’d keep exact search. Before adding an approximate index, I’d test the sparse version under concurrent load and include feature construction in the memory measurements. I’d also make tie-breaking explicit and add tests for duplicate scores, zero rows, and missing IDs. A hundred matching lists give me a useful regression check, with plenty of edge cases left.

## Run the experiments

From the blog checkout, run the script against a copy of [Media Recommender](https://github.com/mozayed007/Media-Recommender/tree/0de62b1869ae8b1c641f6073a198fe757cbdee8a). It pins its Python dependencies and runs the timing test plus both ranking comparisons.

```sh
uv run benchmarks/media_recommender.py /path/to/Media-Recommender
```

The script uses the local files `backend/data/raw/anime_Jan26.parquet` and `data/data-history/ratings-2020/rating_complete.csv`. The public repository doesn’t include these snapshots. The results file includes their SHA-256 hashes so anyone with a copy can check which versions I used.

[Benchmark code](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_recommender.py) · [Aggregate results](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_results.json) · [All Media Recommender notes](projects/Media-Recommender/index.md)
