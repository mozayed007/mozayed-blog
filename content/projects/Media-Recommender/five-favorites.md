---
title: "What changes when I ask for five favorite anime?"
description: "A controlled comparison of one favorite and five. Collaborative filtering gained 2.08 known likes per list, while the range of titles it showed narrowed."
tags:
  - project
  - recommender
  - anime
  - evaluation
date: 2026-12-12
---

If I tell a recommender I like _Cowboy Bebop_, what should it pick up on? The space setting, the adult cast, or the studio? A second favorite could point it in a different direction. Four more might help it find a pattern.

I tested that idea on 1,031 people with recorded ratings. **With five favorites, collaborative filtering recovered 5.49 known likes in a list of ten. With one, it recovered 3.41.** The extra information helped most people, but it made 129 lists worse by that measure.

![Five versus one favorite. Collaborative filtering gained hits for 754 users, tied for 148, and lost hits for 129. The metadata method gained for 556, tied for 292, and lost for 183.](figures/more-favorites.svg)

## Keep the answers fixed

In the [first benchmark](./beating-popularity.md), every liked title except one could count as a correct answer. Revealing four more would remove four potential hits. That would change the test at the same time as the model input.

For this comparison I drew five likes per user and removed **all five** from the candidates and answer key in every run. The one-favorite model saw only the first one. The five-favorite model saw all five. Popularity used the same exclusions.

For someone with 12 eligible likes, both versions now have seven possible hits. This is why the one-favorite numbers here differ from the first article.

## A profile can start with a mean

I kept the two representations from the first experiment. One describes a title by its genres, studios, and rating. The other describes it by the training users who liked it.

For each representation, I normalized each title vector to unit length. I averaged the vectors for the five favorites, then scored each candidate by its dot product with that average. This gives the same score as averaging the five individual cosine similarities.

```python
# X holds one normalized sparse row per title.
profile = np.asarray(X[favorites].mean(axis=0)).ravel()
scores = np.asarray(X @ profile).ravel()
scores[excluded] = -np.inf  # Same five rows in both runs
top_ten = np.argsort(-scores, kind="stable")[:10]
```

A title that matches several favorites moderately well can pass one that matches a single favorite closely. For example, five similarities of 0.30 average to 0.30. One match of 0.95 and four zeros average to 0.19.

## More hits, fewer distinct titles

| Method                        | Hits per ten | Titles shown |
| ----------------------------- | -----------: | -----------: |
| Popularity                    |         4.16 |           13 |
| Metadata, one favorite        |         1.36 |        3,094 |
| Metadata, five favorites      |         2.25 |        1,669 |
| Collaborative, one favorite   |         3.41 |        2,257 |
| Collaborative, five favorites |         5.49 |        1,005 |

The last column counts distinct titles across everyone’s lists. Collaborative filtering picked from less than half as many titles when it had five favorites. I’d want to know which shows disappeared before making that the default experience.

The five-favorite collaborative method beat popularity for 678 users, tied for 173, and lost for 180. Its average advantage was **1.33 hits per list**, with a 95% paired bootstrap interval from 1.19 to 1.47 across 2,000 resamples. The same method beat its one-favorite version by 2.08 hits per list, with an interval from 1.93 to 2.22.

## What I’d change in the app

**Make favorites optional.** The experiment draws from people with at least ten known likes. Someone opening the app for the first time may have trouble naming even one. I’d let them start with search, then offer a way to refine the list as they pick titles.

**Separate “want to watch” from “liked.”** The [current watchlist](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/frontend/src/hooks/useWatchlist.ts) saves titles locally. Saving a show for later says very little about whether the viewer enjoyed it. I’d add an explicit favorite action and use only those selections to build a profile.

**Test a discovery slot.** I’d keep nine results from the five-favorite profile and use the last slot for a title close to one individual favorite. I’d compare that version with the ten-result profile on a fresh split, tracking both hits and how many less popular shows get seen.

That last change is a proposal. The experiment used random historical likes, and it never asked real viewers to choose five favorites or judge the results. Before adding a five-title onboarding screen, I’d measure how many people finish it and whether they find something they want to watch.

[Next, I measured what one title lookup costs on the CPU.](./faster-cosine-search.md)

[Benchmark code](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_recommender.py) · [Aggregate results](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_results.json) · [All Media Recommender notes](projects/Media-Recommender/index.md)
