---
title: "Can my anime recommender beat a popularity list?"
description: "A comparison of metadata, collaborative filtering, and popularity on 1,031 held-out users. The winner recommended just 11 distinct titles."
tags:
  - project
  - recommender
  - anime
  - evaluation
date: 2026-12-12
---

I gave three recommenders the same job. Take one anime someone rated highly and return ten more. How many of those ten did that person also rate highly?

The best average came from a list that could ignore the starting title entirely, except to keep it out of the results. **Popularity recovered 4.31 known likes per list.** Across 1,031 people, it used just **11 distinct titles**.

![Average hits per ten and distinct titles across all users. Popularity found 4.31 hits using 11 titles, collaborative filtering 3.58 using 2,253, and metadata 1.44 using 3,081.](figures/ranking-reach.svg)

There’s a simple reason for that eleven. Everyone starts with the same top ten. When someone gives me a favorite that’s already in the list, the eleventh title takes its place.

## Three ways to choose ten shows

**Popularity** counts how many training users gave each title at least 8 out of 10. The most frequent titles win. This is a benchmark baseline. The app’s [Trending route](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/app/services/recommender.py) sorts by catalog score and then popularity rank.

**Metadata** uses the [project’s content filter](https://github.com/mozayed007/Media-Recommender/blob/0de62b1869ae8b1c641f6073a198fe757cbdee8a/backend/src/content_filtering.py). It turns genres and studios into TF-IDF features and appends a scaled rating. Two shows can look similar because they share a studio, as I found with [Cowboy Bebop and Planetes](./General%20Plan.md).

**Collaborative filtering** uses a prototype I added to the benchmark. Each title gets a vector with one entry per training user. A one means that user liked it. The cosine similarity between two titles is the number of shared fans divided by the square root of the product of their fan counts.

For example, imagine 100 people liked one show and 25 liked another. If 20 liked both, the similarity is `20 / √(100 × 25) = 0.40`. The same 20 shared fans would count for less if the second show had 400 fans.

These last two methods use the same scoring rule with different evidence. Neither one needs a search prompt. I left the app’s text search out of this comparison because the ratings file contains no queries or judgments about which results answered them.

## What counted as a hit?

I used a local copy of `rating_complete.csv` with 1,048,575 ratings. Of those, 1,047,710 matched an ID in the [January 2026 catalog](./Data%20Updates.md). I treated scores of 8, 9, and 10 as likes.

1. I split by person, assigning 4,712 users to training and 1,178 to testing. The popularity counts and shared-fan vectors use training users only.
2. I kept the 8,463 titles with at least one training like. Every method ranked that same pool. This leaves the challenge of brand-new titles for a separate test.
3. I kept the 1,031 test users with at least ten likes in the pool. The median was 76 eligible likes per person.
4. I drew one liked title per person at random, hid their remaining likes, and excluded the starting title from the results. Lower catalog IDs broke score ties.

If four recommendations were in that person’s hidden set, the list scored four hits, or 40% precision at ten. A title with no rating earned zero credit. The viewer might still have loved it given the chance.

| Method                  | Precision at 10 | Users with a hit |
| ----------------------- | --------------: | ---------------: |
| Popularity              |           43.1% |              973 |
| Collaborative           |           35.8% |              916 |
| Metadata                |           14.4% |              630 |
| Metadata without rating |           13.6% |              601 |

Removing the rating left the hit count unchanged for 911 people. The rating helped 91 and hurt 29. I’d spend the next round of work on the information the recommender gets from the viewer.

## Whose recommendations improved?

Collaborative filtering beat popularity for **336 users**, tied for 184, and lost for 511. Its average deficit was 0.74 hits per list. Resampling the 1,031 paired results 2,000 times gave a 95% bootstrap interval of **0.57 to 0.91 fewer hits**. That interval covers variation across these users under a fixed split and choice of favorites.

I’d keep popularity as a baseline for every experiment. As a discovery feature, I’d be wary of showing nearly every visitor the same ten titles. Counting the distinct titles shown across all users makes that problem visible, though it says little about variety within any one list.

## What the ratings can’t tell me

The file has no timestamps. I can test how well each method reconstructs recorded likes, but I can’t tell what someone watched next. The catalog’s aggregate scores may also reflect later votes, including votes from test users. The no-rating comparison removes that particular feature. A [time-ordered evaluation](https://arxiv.org/abs/2010.11060) would need dated interactions and catalog snapshots from the same period.

The next question was whether one favorite gave collaborative filtering enough information. [I repeated the experiment with five favorites](./five-favorites.md) and kept the hidden answers identical between the two runs.

[Benchmark code](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_recommender.py) · [Aggregate results](https://github.com/mozayed007/mozayed-blog/blob/v5/benchmarks/media_results.json) · [All Media Recommender notes](projects/Media-Recommender/index.md)
