# [Selective Embedding Retrieval for Latency-Constrained Click Prediction](https://github.com/shivraj-S-bhatti/EmbedServe)

Which embeddings are worth waiting for? In an offline replay, three
policies averaged **0.58 extra reads per prediction**. At the 99th
percentile they requested **two, four and seven**. Only the last preserved
the full model’s AUC on requests with many uncommon IDs.

A feed has a few slots to fill before the page loads. The ranker scores
candidates to decide what goes in them. A missed deadline can cost a candidate its slot.

We hold a [deep learning recommendation model](embedserve/model.py) fixed.
Each of its 26 categorical fields calls for an embedding. If the row is
missing from RAM, we can fetch it from RocksDB or use a default.

[Run it](docs/serving.md#quickstart) · [Serving benchmarks](docs/serving.md#results) · [Reproduce the comparison](#reproduce-the-comparison)

## Three ways to spend the same budget

Imagine a request with seven missing rows. We could fetch the two we
expect to matter most. We could always look up certain fields. Or we could
spend all seven reads here and save them on easier requests.

Offline replay on 500,000 held-out Criteo examples, with the most frequent
5% of rows assumed resident. Reads count only the extra rows requested.

| What gets fetched | Mean reads | p99 reads | AUC loss on rare requests |
|---|---:|---:|---:|
| Everything | 1.095 | 7 | 0 |
| Only the 13 highest-priority fields | 0.583 | 4 | 0.00137 |
| Up to two rows, in priority order | 0.586 | 2 | 0.00280 |
| All missing rows if at least five, else none | 0.581 | 7 | 0 |
| Nothing | 0 | 0 | 0.01411 |

“Rare” means at least five missing rows, about one request in ten.
Loss is relative to fetching everything.

Skipping all extra reads costs 0.00236 AUC overall. On those rare requests the drop is **six times as large**.
Giving them every read preserves their predictions by construction, at
the cost of leaving p99 unchanged.

## How did a limit of two turn into six?

The router assumed popular rows would stay in memory. The cache could evict them.

In a separate replay with a live [S3-FIFO cache](embedserve/_hot.cpp),
the two-row policy incurred **six cache misses at p99**. Even the policy
that requested no extra rows incurred five.

A hard bound belongs where the system knows what is resident. One option
is to pin the promised rows. Another is to let the cache spend the budget
as it discovers misses. A miss here counts a lookup in RocksDB. The OS
may still have the data in memory.

## What if we can’t wait at all?

With the same 5% row budget, we weighted popularity by how much predictive
accuracy each field lost per skipped read. With no extra reads, AUC loss on
rare requests fell from **0.01411 to 0.00969**. The choice of what to keep
in memory matters even when the lookup policy is fixed.

## Would the recommendation change?

Two candidates far apart in score can survive a poor approximation in
the same order. A tiny error near the last available slot can swap them.
The useful next experiment is to count those swaps under a deadline,
then ask which exposures disappear from tomorrow’s training data.

These logs let us measure click prediction and lookup cost. They cannot
tell us how someone would have responded to a different feed.

## Reproduce the comparison

Follow [setup through training](docs/serving.md#quickstart), then run from the repository root.

```bash
python scripts/exp_router.py
python scripts/exp_fanout.py
```

The [first script](scripts/exp_router.py) withholds each field’s uncommon
rows in turn on the first half of validation. The [second](scripts/exp_fanout.py)
ranks fields by AUC lost per avoided read and evaluates the policies on
the other half. See `points` in `experiments/results/fanout.json` for the
table, including overall log loss and calibration ratios.

The live replay uses INT8 rows, 50,000 warm-up requests and 30,000 measured
lookups per round over three rounds. Routing is precomputed. The
`system` section reports lookup times and cache misses separately.

[Original team repository](https://github.com/SuyashManiyar/EmbedServe) · [Cache and routing experiments](https://github.com/SuyashManiyar/EmbedServe/pull/3) · [MIT license](LICENSE) · [Data terms](docs/serving.md#data)
