---
title: Media Recommender
description: "Anime recommendation experiments with real ratings, from popularity baselines to sparse cosine search."
tags:
  - project
  - anime
  - recommender
  - content-based-filtering
date: 2026-05-25
modified: 2026-12-12
---

How much does a recommender need to know about you before it can beat a list of popular shows?

I tested that question with 1,031 people’s rating histories. Given **one favorite**, my collaborative filter found fewer of their other highly rated anime than popularity did. Given **five favorites**, it pulled ahead.

## Start with the experiments

1. [Can my anime recommender beat a popularity list?](./beating-popularity.md) The highest-scoring method served just 11 distinct titles across 1,031 lists.
2. [What changes when I ask for five favorites?](./five-favorites.md) More context helped 754 people and hurt 129. I look at what that means for the watchlist.
3. [How I cut a cosine search from 158 ms to 2 ms](./faster-cosine-search.md) I timed four CPU implementations and checked every score for 100 queries.

The [benchmark code](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_recommender.py) and [aggregate results](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_results.json) are public. These are offline experiments. The [app](https://github.com/mozayed007/Media-Recommender) uses Next.js and FastAPI, with EmbeddingGemma and Qdrant for text search and a separate metadata filter for similar titles.

## Where this started

I gave the metadata filter the ID for _Cowboy Bebop_ and got _Planetes_ as the closest match. Both shows have adult casts, a science fiction setting, and the same studio, Sunrise. How much did that last detail matter?

I ran the ranking twice for the 20 most popular titles in my January 2026 catalog. Both runs used genres and ratings. The second also used studio names.

![Out of 200 recommendations across 20 starting titles, 80 shared a studio with the starting title before studio names were included. The count rose to 177 with studios included.](figures/studio-effect.svg)

Only 99 of 200 recommendations stayed in the same title’s top ten. I wrote up [why Planetes came first](./General%20Plan.md) and traced [which anime make it into semantic search](./Data%20Updates.md).
