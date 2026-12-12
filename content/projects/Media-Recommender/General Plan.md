---
title: "Why Planetes came first after Cowboy Bebop"
description: "A feature-by-feature test of the anime recommender, plus a look at how text search takes a different path."
tags:
  - project
  - anime
  - recommender
  - content-based-filtering
date: 2026-05-25
modified: 2026-12-12
---

<div id="initial-thoughts"></div>

Why would a show about collecting space debris rank ahead of another release from the same franchise? When I gave the [content filter](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/src/content_filtering.py) the ID for _Cowboy Bebop_, it put _Planetes_ first. _Cowboy Bebop: Yose Atsume Blues_ came third.

The filter never read either synopsis. So what did it see?

## What counts as similar?

The catalog tags both shows with _Adult Cast_, _Award Winning_, _Sci-Fi_, and _Space_. Both list Sunrise as their studio. Their ratings are fairly close, too, at 8.75 for _Cowboy Bebop_ and 8.24 for _Planetes_.

The filter joins the genre and studio fields into one string per title. TF-IDF gives more weight to words that occur in fewer titles. The filter fills missing ratings with the catalog mean, rescales ratings to the range from zero to one, and appends that value to the text features. It then ranks titles by cosine similarity and removes the starting title.

I rebuilt the feature matrix four times, each time asking where _Planetes_ ranked for _Cowboy Bebop_ (ID `1`).

| Features                   | Rank of _Planetes_ |
| -------------------------- | -----------------: |
| Genres                     |                  5 |
| Genres and rating          |                  4 |
| Genres and studio          |                  1 |
| Genres, studio, and rating |                  1 |

Adding the studio moved _Planetes_ to first place even when I left out the rating. Since studio names enter the same text field as genres, adding them also changes the relative weight of the genre terms.

## Does that happen for other shows?

I took the titles ranked 1 through 20 by popularity in the same [catalog snapshot](./Data%20Updates.md). For each one I retrieved ten neighbors with genres and ratings, then repeated the search with studios included. I kept sequels and specials in the candidate pool.

- **80 of 200** recommendations shared a studio with the starting title in the first run. That rose to **177 of 200** in the second.
- **99 of 200** stayed in the same starting title’s top ten, regardless of order.
- **13 of 20** starting titles kept the same first result.

I counted each starting title and neighbor as a pair. A show recommended for two different starting titles counts twice. For the studio check, I looked for at least one exact studio name in common.

The sample includes several seasons of the same series. It also skews toward popular shows. These counts measure how the lists changed. They tell me nothing about whether viewers liked the replacements.

My next test would hide entries from the same franchise and ask viewers to choose between the two lists without knowing which features produced them.

<details>
<summary>Reproduce the top-ten comparison in Python</summary>

Run this from the repository’s `backend` directory with the local January snapshot. The filter includes ratings by default in both runs.

```python
import pandas as pd
from src.content_filtering import ContentBasedFilter

raw = pd.read_parquet("data/raw/anime_Jan26.parquet")
df = raw.rename(columns={"id": "media_id", "mean": "score"})
df = df.drop_duplicates("media_id").set_index("media_id", drop=False).sort_index()
seeds = df.nsmallest(20, "popularity").index

def neighbors(columns):
    model = ContentBasedFilter(df, id_col="media_id", text_feature_cols=columns)
    return {
        i: [j for j, _ in model.get_recommendations(i, top_n=10)]
        for i in seeds
    }

def same_studio(lists):
    studios = df["studios"].map(set)
    return sum(
        bool(studios[i] & studios[j])
        for i in seeds for j in lists[i]
    )

before = neighbors(["genres"])
after = neighbors(["genres", "studios"])
print(same_studio(before), same_studio(after))  # 80 177
print(sum(len(set(before[i]) & set(after[i])) for i in seeds))  # 99
print(sum(before[i][0] == after[i][0] for i in seeds))  # 13
```

</details>

## What if I describe the show instead?

Suppose I type _a small crew scraping by in space_. The [search box](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/frontend/src/hooks/useAnimeSearch.ts) sends that text to `GET /api/v1/anime/search`. The [FastAPI service](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/app/services/recommender.py) follows a different route.

1. It extracts search terms and embeds them. The default encoder is `google/embeddinggemma-300m`.
2. It asks Qdrant for at least 50 candidates, subject to the supplied filters. Qdrant compares the query with vectors built from titles, media types, and synopses.
3. It adds a small rating bonus to each cosine score, sorts the candidates, and returns the requested page.

For example, a rating of 8 adds `0.05 × (8 / 10) = 0.04`. A candidate with similarity 0.80 and a rating of 8 would tie one with similarity 0.81 and a rating of 6. Those numbers illustrate the formula. I didn’t run a live vector search for this example.

If semantic search fails or returns no results, the search endpoint can look for matching text in the catalog. There’s another failure mode worth testing. If the encoder fails to load, the [mock encoder](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/app/core/embedding.py) can return random vectors. A nonempty result list alone tells me very little about search quality.

## What I could reproduce

I ran `ContentBasedFilter.get_recommendations()` directly with pandas 2.3.3 and scikit-learn 1.7.2. The [interface](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/frontend/src/app/page.tsx) sends `anime_id` to the recommendation endpoint. The [request model](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/app/models/media.py) rejected that payload and accepted the same request with `media_id`.

There’s a second issue after validation. The API calls `recommend()`, which indexes a pandas DataFrame by column and calls `reshape` on the resulting Series. I reproduced the resulting `AttributeError` with ID `1`. The standalone method selects the title’s row by ID, which is how I got the rankings above.
