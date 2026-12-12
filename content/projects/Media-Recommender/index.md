---
title: Media Recommender
description: "How much does the studio behind an anime change what gets recommended next?"
tags:
  - project
  - anime
  - recommender
  - content-based-filtering
date: 2026-05-25
modified: 2026-12-12
---

What should I watch after _Cowboy Bebop_? I gave my anime recommender the show’s ID and got _Planetes_ as the closest match. Both shows have adult casts, a science fiction setting, and the same studio, Sunrise. How much did that last detail matter?

I ran the ranking twice for the 20 most popular titles in my January 2026 catalog. Both runs used genres and ratings. The second also used studio names. **Only 99 of the 200 recommendations stayed in the same title’s top ten.**

![Out of 200 recommendations across 20 starting titles, 80 shared a studio with the starting title before studio names were included. The count rose to 177 with studios included.](figures/studio-effect.svg)

That tells me how strongly the filter favors familiar studios. Whether that makes the list more useful depends on what I wanted from _Cowboy Bebop_ in the first place.

## Two ways to find a show

- **Describe it.** The Next.js search box sends text to FastAPI. The default search setup uses EmbeddingGemma and Qdrant to find titles with similar descriptions.
- **Start with a title.** A separate Python filter compares catalog features. I used that filter directly for the experiment above. The interface and API still disagree on how to pass a title ID.

The [project repository](https://github.com/mozayed007/Media-Recommender) also has routes for other media. These notes cover the anime catalog I could measure. The two articles below explain how the ranking changes and which titles make it into semantic search.
