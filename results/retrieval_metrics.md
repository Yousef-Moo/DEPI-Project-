# Retrieval metrics

| k | Hit Rate@k | Recall@k | Precision@k | MRR | n |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.480 | 0.433 | 0.480 | 0.480 | 25 |
| 3 | 0.840 | 0.793 | 0.307 | 0.633 | 25 |
| 5 | 0.960 | 0.913 | 0.208 | 0.659 | 25 |

Computed on answerable questions only. Recall@k = |relevant ∩ top-k| / |relevant|; MRR = mean reciprocal rank of the first relevant chunk (within top-k).
