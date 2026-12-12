---
title: "10 optimizations for faster LLM inference"
description: "From KV caching to continuous batching, what changes when you serve a model one token at a time?"
featured: chip
tags:
  - NLP
  - Attention
  - Optimization
  - Study-Notes
  - Inference
  - LLM
  - GPU
date: 2026-01-11
modified: 2026-12-12
---

<div id="10-key-optimizations-that-make-llm-inference-unique"></div>

# 10 optimizations for faster LLM inference

A chatbot can make you wait in two different ways. Sometimes the cursor blinks for seconds before the first word appears. Sometimes the reply starts immediately, then stalls halfway through a sentence.

I’d measure those delays separately before trying to speed up the model.

- **Time to first token (TTFT)** measures the wait from sending a request to receiving its first output token.
- **Inter-token latency** measures the gaps between successive output tokens.
- **Output throughput** tells you how many output tokens the server delivers per second across all requests.

A change that improves one [metric](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/metrics) can make another worse.

![Prefill processes “The sky is” and predicts “blue”. Two decode steps predict “today” and a period.](assets/first-token.svg)

For a decoder-only Transformer, **prefill** processes the prompt and produces the scores used to select the first output token. Each ordinary **decode** step then consumes the previous token and predicts the next. In this simplified example, the three output tokens take one prefill and two decode steps. Actual token boundaries depend on the tokenizer.

For a stream that delivers one token at a time, a first token at 400 ms followed by 100 gaps of 25 ms gives a total of **2.9 seconds for 101 tokens**. Halving those gaps saves 1.25 seconds. Halving the initial wait saves 200 ms. For a one-token classification answer, only the initial wait matters.

<div id="1-autoregressive-token-by-token-generation"></div>

## 1. Verify several draft tokens at once

Autoregressive generation has a dependency between successive tokens. If the model chooses “blue” instead of “gray”, that choice changes the probabilities for the next word.

[Speculative decoding](https://arxiv.org/abs/2211.17192) uses a cheaper model to propose several tokens. The target model can evaluate the proposals in one pass because it already has the proposed sequence. An acceptance and correction procedure preserves the target distribution.

If the first two proposals pass and the third fails, the decoder keeps the first two, samples a correction for the third, and discards the remaining proposals. The extra drafting work pays off only when enough proposals pass. Measure the number of tokens emitted per verification pass **and** the elapsed time per token.

<div id="2-variable-length-inputs-and-outputs"></div>

## 2. Pack prompts of different lengths

Suppose three prompts contain 2, 4, and 6 tokens. Padding every row to the longest prompt creates 18 positions for 12 real tokens. A kernel that processes all 18 spends a third of those positions on padding.

![Rows A, B, and C contain two, four, and six tokens. Six striped padding slots disappear in the packed layout.](assets/packed-prompts.svg)

A [packed layout](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/transformers-fused-attention.html) puts the tokens in one buffer. The offsets `[0, 2, 6, 12]` tell the kernel where each sequence starts and ends. Attention must respect those boundaries so one request cannot attend to another.

Packing addresses uneven **input** lengths. The server still has to handle requests that **finish** at different times.

<div id="3-distinct-prefill-and-decode-phases"></div>

## 3. Split long prefills into chunks

Imagine someone submits a long document while another user is reading a streamed reply. A single long prefill can delay the next decode step for that reply.

![One long prefill separates two decode steps. Splitting the prompt into three chunks creates extra opportunities to decode.](assets/chunked-prefill.svg)

[Chunked prefill](https://arxiv.org/abs/2403.02310) lets the scheduler process part of the document at a time. It can interleave those chunks with decode steps or combine both kinds of work in the same batch. The diagram shows one possible ordering, with no timing scale.

Long prefills often make good use of GPU compute because many prompt positions can run in parallel. At small batch sizes, decode often spends more time [moving weights and cached data](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) than doing arithmetic. Try different chunk sizes and track both the document’s TTFT and the gaps in the ongoing stream.

<div id="4-key-value-kv-caching"></div>

## 4. Cache keys and values during decoding

In causal attention, adding a token leaves the earlier tokens’ keys and values unchanged. A [key-value (KV) cache](https://huggingface.co/docs/transformers/en/cache_explanation) stores those vectors at each layer. On the next step, the model computes the new token’s query, key, and value and appends the new key and value.

![For each KV head in a layer, three stored keys and values are reused. Position four adds one new pair.](assets/kv-append.svg)

For dense attention over **n** visible positions, the new query still scores **n** keys. For **one cached decode step**, the attention work grows linearly with context length at fixed model dimensions. Recomputing attention for the entire prefix would entail quadratic work. The initial full prefill still has quadratic attention cost.

The tradeoff is memory. For a conventional full-context cache, count two vectors per KV head, multiply by the head dimension, then by the number of layers and bytes per element.

Take a model with 32 layers, 8 KV heads per layer, 128 elements per vector, and 2 bytes per element.

- Each token needs 2 × 32 × 8 × 128 × 2 = 131,072 bytes, or **128 KiB**.
- One sequence with 8,192 cached tokens needs **1 GiB** of KV data before allocation overhead.

Use the number of **KV heads** in that calculation. In [grouped-query attention](https://arxiv.org/abs/2305.13245), multiple query heads share one KV head.

<div id="5-optimized-attention-kernels-eg-flashattention"></div>

## 5. Reduce memory traffic with FlashAttention

A straightforward implementation writes the attention score matrix to GPU memory, applies softmax, then multiplies the probabilities by the values. For a long prompt, those intermediate reads and writes are expensive.

![The same causal query-key pairs appear in both triangles. The right triangle groups pairs into small tiles and highlights one tile.](assets/attention-tiles.svg)

[FlashAttention](https://arxiv.org/abs/2205.14135) processes smaller tiles in fast on-chip memory. It updates running softmax statistics and the output as it goes, avoiding the need to store the full score matrix in GPU high-bandwidth memory.

Dense FlashAttention still evaluates a quadratic number of query-key pairs during prefill. It computes the same attention operation up to floating-point rounding. Benchmark the prompt lengths and hardware you use before putting a speedup number on it.

<div id="6-continuous-in-flight-batching"></div>

## 6. Refill batch slots as requests finish

Suppose two slots are available. Request A needs four iterations. B and C each need two. A and B start first. Assume C can start as soon as a slot opens and ignore prefill costs for this example.

![A and B start together. A static batch leaves B’s slot idle for two iterations. Continuous batching starts C at iteration three.](assets/batch-slots.svg)

With fixed batch membership, C waits for A and finishes at iteration six. With [iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu), the scheduler replaces B with C after iteration two. Now C finishes at iteration four alongside A.

These are iteration counts. The elapsed time depends on batch composition, available KV memory, and how much work is waiting.

<div id="7-pagedattention-for-kv-cache-management"></div>

## 7. Allocate KV memory in blocks

Reserving space for the longest possible reply wastes memory when the reply ends early. [PagedAttention](https://arxiv.org/abs/2309.06180) lets a sequence grow in fixed-size blocks. A block table maps positions in the sequence to physical blocks that can be scattered across GPU memory.

![Ten tokens occupy physical blocks 4, 1, and 6 in that order. The last block has two unused slots.](assets/paged-kv.svg)

With four token slots per block, ten tokens occupy three blocks. Two slots in the last block remain unused. Paging reduces fragmentation, but a server can still run out of blocks.

The original vLLM paper reported **2–4× throughput at comparable latency** against systems including FasterTransformer and Orca in its experiments. That comparison measured complete serving systems. It does not isolate the effect of paging or predict a speedup for a different workload.

<div id="8-prefill-decode-disaggregation"></div>

## 8. Separate prefill and decode when interference is costly

If a shared pool still struggles to meet both latency targets after tuning the scheduler, try separate workers. [DistServe](https://arxiv.org/abs/2401.09670) places prefill and decode on different GPUs so each phase can scale independently.

![A shared worker reads local KV data. With separate pools, the prefill worker transfers the prompt cache to the decode worker.](assets/prefill-handoff.svg)

The cost is the handoff. For the 1 GiB cache above, an effective transfer rate of 50 GiB/s implies **20 ms** of data transfer before any overlap with other work. Measure how much of that time the user actually sees. A slow link or an idle decode pool can make a shared deployment preferable.

<div id="9-prefix-aware-cache-aware-routing"></div>

## 9. Route repeated prompts to a warm cache

When several requests begin with the same document, [prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) can reuse KV entries for the matching initial tokens. The model, token sequence, and other cache inputs must match. Two paraphrases with the same meaning do not qualify. Reuse saves prefill work while each new reply still needs decoding.

![Worker A has a prefix hit but takes 70 ms in queue plus 10 ms for prefill. Worker B takes 5 ms in queue plus 55 ms for prefill.](assets/prefix-routing.svg)

A [cache-aware router](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing) also considers the work already assigned to each replica. In this example, the cache hit on A saves 45 ms of prefill but adds 65 ms in the queue. Assuming other costs are equal, **B returns the first token 20 ms sooner**.

<div id="10-specialized-sharding-for-mixture-of-experts-moe-models"></div>

## 10. Distribute experts across GPUs

A mixture-of-experts (MoE) layer uses a learned router to select feed-forward networks for each token. [Mixtral 8×7B](https://arxiv.org/abs/2401.04088) selects two of eight experts per token at each layer. The smaller example below uses four experts so the routing is easy to follow.

![A router selects experts 2 and 3 on different GPUs. Their outputs are combined using the router weights.](assets/expert-routing.svg)

The model decides **which experts run**. The serving system decides **where those experts live**. [Expert parallelism](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) distributes experts across devices, which can require sending token representations to other GPUs and collecting the results. Attention layers can use a different parallelism strategy.

If one GPU gets most of the tokens, other GPUs may wait for it. Check per-expert token counts and communication time before adding more devices.

<div id="conclusion-why-specialized-engines-matter"></div>

## What I’d measure first

I’d start with a fixed set of prompts and replay the same arrival pattern for each configuration. Keep the model, hardware, output limits, and sampling settings fixed. Record actual input and output lengths, and run cold-cache and warm-cache tests separately.

| Symptom                              | First check                                                          |
| ------------------------------------ | -------------------------------------------------------------------- |
| Long wait for the first token        | Separate queue time from prefill time.                               |
| Pauses during a reply                | Compare the longest token gaps with incoming prefill requests.       |
| Memory runs out under load           | Count cached tokens, allocated blocks, and unused slots.             |
| Higher throughput but slower replies | Compare median and 95th-percentile latency at the same request rate. |

I’d report **goodput** here as the number of requests per second that meet both latency targets, one for the first token and one for the gaps that follow. That keeps a faster benchmark from hiding a worse experience for the person waiting for a reply.

_These notes grew out of Robert Nishihara’s explanation of LLM serving. The diagrams and worked examples are illustrative._
