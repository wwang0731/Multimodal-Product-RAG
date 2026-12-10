# Phase 4 — Retrieval Evaluation Report

## Setup
- Gallery: 9975 products with CLIP-ViT-B/32 embeddings (512-dim)
- Index: FAISS `IndexFlatIP` (exact cosine, since embeddings are L2-normalized)
- Test set: **all 9975 products**
- Category metadata available for 9148 queries; 827 have unknown top-level category

## Metrics
- **Strict Recall@K**: SELF (the exact paired product) in top-K
- **Category Hit@K (known only)**: any same-category product in top-K, evaluated only where category is known
- **Non-self Category Hit on strict misses**: among queries where SELF is absent from top-K, whether another same-category product is still retrieved

## Headline numbers

| Direction | Strict R@1 | Strict R@5 | Strict R@10 | Cat Hit@1 | Cat Hit@5 | Cat Hit@10 | Non-self Cat Hit@10 on strict misses |
|---|---|---|---|---|---|---|---|
| Text → Image | 36.0% | 60.4% | 69.6% | 82.9% | 97.6% | 98.9% | 96.6% |
| Image → Text | 40.8% | 65.2% | 74.1% | 84.0% | 96.5% | 98.0% | 92.4% |

## Category caveat
- Category metrics are looser semantic proxies, not the primary result.
- The dataset is imbalanced, so we also report macro averages and random baselines.
- Text→Image macro strict R@10: **0.711**
- Text→Image macro category hit@10: **0.861**
- Random category-hit baselines: {1: 0.497, 5: 0.784, 10: 0.832}

## Similarity separation
- Matched pairs: mean cosine = **0.341**
- Random pairs: mean cosine = **0.172**
- Δ (separation): **0.169**

## Per-category breakdown (top 10 most represented)
```
                              n  strict_R10  cat_hit_R10  nonself_cat_hit_R10
query_category                                                               
Toys & Games               6642    0.686390     0.999849             0.998946
Home & Kitchen              708    0.701977     0.981638             0.905367
Clothing, Shoes & Jewelry   626    0.765176     0.998403             0.976038
Sports & Outdoors           540    0.600000     0.975926             0.914815
Baby Products               214    0.724299     0.939252             0.841121
Arts, Crafts & Sewing       124    0.766129     0.943548             0.814516
Office Products              77    0.701299     0.870130             0.597403
Hobbies                      34    0.441176     0.852941             0.735294
Industrial & Scientific      29    0.793103     0.827586             0.551724
Health & Household           23    0.782609     0.782609             0.304348
```

## Files
- `faiss_text.index`, `faiss_image.index` — reusable FAISS indexes for Phase 5/6
- `retrieval_eval.csv` — per-query hit/miss log
- `eval_summary.json` — headline metrics, machine-readable
- `figures/recall_at_k.png`, `figures/per_category_recall.png`, `figures/similarity_distribution.png`, `figures/failure_cases.png`

## Interpretation guide
- Treat **Strict Recall@K** as the main retrieval metric.
- Treat category metrics as supporting evidence only, because category labels are coarse and imbalanced.
- Use the non-self category metric specifically when discussing whether retrieval remains semantically useful after the exact paired product is missed.
