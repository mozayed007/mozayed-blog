---
title: "Which anime make it into semantic search?"
description: "Following 29,573 catalog rows through duplicate removal, missing synopses, and vector indexing."
tags:
  - project
  - anime
  - recommender
  - data-quality
date: 2026-05-25
modified: 2026-12-12
---

<div id="data-management---initial-thoughts"></div>

An anime can appear in the catalog and still be missing from semantic search. I counted how often that happens before the embedding model even sees the data.

My local copy of `anime_Jan26.parquet` contained **29,573 rows**. After I applied the same duplicate and synopsis checks as the [serving code](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/app/services/recommender.py), **24,537 rows** were eligible for embedding.

![The catalog contains 29,573 rows. Removing one duplicate leaves 29,572 IDs. Of those, 5,035 lack a synopsis and 24,537 pass the ingestion check.](figures/catalog-coverage.svg)

<div id="record-management"></div>

## Where did the other rows go?

The loader renames `id` to `media_id` and `mean` to `score`. It keeps the first row for each ID. One ID appeared twice in this snapshot, leaving 29,572 distinct titles by ID.

The next step matters more. The ingestion job skips rows with a null synopsis. That rules out **5,035 titles**, about 17% of the catalog, even if they have a rating and useful tags. The [metadata comparison](./General%20Plan.md) can still use those rows.

Missing descriptions were unevenly distributed. Here are three formats from the same snapshot, after removing the duplicate.

| Format | Catalog IDs | Missing synopsis | Eligible |
| ------ | ----------: | ---------------: | -------: |
| TV     |       8,544 |            2,358 |    6,186 |
| Movie  |       4,961 |            1,092 |    3,869 |
| Music  |       4,186 |               81 |    4,105 |

About 28% of TV entries lost their chance to appear through this path, compared with about 2% of music entries. If a search returns too few TV titles, I’d check the candidate pool before changing the model.

<div id="simple-record-management"></div>

## Reproducing the count

This runs from the repository root with pandas, a Parquet reader, and the January snapshot. The file is local and isn’t bundled with the public repository.

```python
import pandas as pd

raw = pd.read_parquet("backend/data/raw/anime_Jan26.parquet")
catalog = raw.drop_duplicates("id", keep="first")
eligible = catalog.dropna(subset=["synopsis"])
blank = eligible["synopsis"].str.strip().eq("")

print(len(raw), len(catalog), len(eligible), blank.sum())
# 29573 29572 24537 6
print(pd.crosstab(catalog["media_type"], catalog["synopsis"].notna()))
```

The last count caught a small surprise. **Six descriptions were blank after trimming whitespace.** They pass the null check. If I required at least one non-space character, 24,531 rows would remain.

<div id="advanced-record-management"></div>

## What an index refresh actually does

The service builds text from the title, optional English title, media type, and synopsis. It embeds that text in batches and sends the numeric ID, vector, and metadata to the [Qdrant adapter](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/app/core/qdrant_db.py). The adapter uses an upsert, so sending the same ID again replaces its point.

That leaves a gap. Imagine a title has a synopsis in January and loses it in the next export. The new batch skips the row. The previous vector can survive because the ingestion loop never asks Qdrant to remove it.

For the next refresh, I’d compare the set of eligible IDs with the IDs actually stored in the collection. Equal counts can hide one stale title and one missing title. **24,537 is the number of eligible rows in this snapshot.** I haven’t verified the contents of a running collection.

## One field with two meanings

In this anime file, `media_type` describes a format such as `tv`, `ova`, or `movie`. In the [multi-source schema](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/src/data_processing/unified_schema.py), it describes categories such as anime, manga, and movies. Filtering the raw file for `media_type == "anime"` would return zero rows.

Before combining catalogs, I’d keep the category and format in separate fields. That way a search for anime can include both a TV series and a film, and a user can still narrow the results by format.
