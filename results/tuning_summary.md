# Retrieval tuning & error analysis

- Split: 18 validation / 14 test questions (stratified, seed=42, saved in `evaluation_split.json`)
- Selection metric: **mrr** (ties: recall, then smaller context)
- Retrieval metrics are computed on answerable questions only.

## 1. Configuration comparison (validation set)

| Config | top_k | neighbours | Hit Rate | Recall | Precision | MRR | Avg context chunks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k3 | 3 | 0 | 0.714 | 0.667 | 0.286 | 0.548 | 3.000 |
| k5 (baseline) | 5 | 0 | 0.929 | 0.881 | 0.214 | 0.594 | 5.000 |
| k8 | 8 | 0 | 0.929 | 0.905 | 0.143 | 0.594 | 8.000 |
| k3 + neighbours ±1 | 3 | 1 | 0.929 | 0.881 | 0.146 | 0.586 | 7.500 |

**Selected configuration:** `k8` (top_k=8, neighbour window=0).

> Caution: Recall/Hit Rate can only grow with larger k, so they are not a fair way to rank configs that retrieve different numbers of chunks. MRR rewards good *ranking*, and the tie-break prefers smaller contexts. With ~12 validation questions, small differences are noise - report them honestly.

## 2. Held-out test set

| Config | Hit Rate | Recall | Precision | MRR | n |
| --- | --- | --- | --- | --- | --- |
| k8 (winner) | 1.000 | 1.000 | 0.136 | 0.742 | 11 |
| k5 (baseline) (reference) | 1.000 | 0.955 | 0.200 | 0.742 | 11 |

### End-to-end generation on the test set (`k8`)

| Metric | Value | n |
| --- | --- | --- |
| Questions evaluated | 14 | 14 |
| Answer correctness (LLM judge) | 1.000 | 11 |
| Fully correct answers | 1.000 | 11 |
| Semantic similarity to reference | 0.874 | 11 |
| Citation validity | 0.941 | 17 |
| Answers with >=1 citation | 1.000 | 11 |
| Answers citing a gold page | 1.000 | 11 |
| Abstention accuracy (unanswerable) | 1.000 | 3 |
| False abstention rate (answerable) | 0.000 | 11 |
| Overall abstention accuracy | 1.000 | 14 |
| Unsupported-claim rate | 0.000 | 27 |
| Hallucinated-answer rate | 0.000 | 11 |

## 3. Auto-collected failure cases

**Validation - retrieval (first relevant chunk not ranked #1) with the winner config** (8)

| id | question | gold chunks | retrieved | first relevant rank | recall |
| --- | --- | --- | --- | --- | --- |
| q03 | What is a secondary concern of NLP? | 2 | 17, 4, 3, 15, 2, 98, 269, 11 | 5 | 1.000 |
| q06 | What additional challenges arise when processing spoken language? | 3 | 14, 15, 3, 5, 4, 11, 54, 2 | 3 | 1.000 |
| q11 | What are regular expressions used for in NLP? | 37 | 38, 36, 47, 37, 45, 35, 40, 48 | 4 | 1.000 |
| q12 | What is text normalization? | 37, 54, 59 | 53, 54, 59, 35, 67, 37, 36, 87 | 2 | 1.000 |
| q19 | What is hallucination in large language models? | 267 | 227, 258, 251, 253, 269, 248, 266, 97 | not retrieved | 0.000 |
| q23 | How does cosine similarity measure the similarity between two word vectors? | 179 | 177, 181, 178, 187, 179, 175, 224, 180 | 5 | 1.000 |
| q24 | What is the main idea behind Word2vec? | 198 | 194, 146, 198, 168, 197, 226, 176, 167 | 3 | 1.000 |
| q25 | How does the Skip-gram model learn word embeddings? | 199 | 206, 199, 205, 214, 215, 211, 226, 88 | 2 | 1.000 |

**Test - retrieval (first relevant chunk not ranked #1)** (5)

| id | question | gold chunks | retrieved | first relevant rank | recall |
| --- | --- | --- | --- | --- | --- |
| q02 | What is the primary concern of the NLP field? | 2 | 17, 4, 2, 3, 11, 98, 8, 269 | 3 | 1.000 |
| q14 | What is the difference between lemmatization and stemming? | 69 | 68, 69, 56, 37, 149, 163, 222, 147 | 2 | 1.000 |
| q15 | What is subword tokenization? | 72 | 71, 72, 73, 76, 35, 58, 59, 87 | 2 | 1.000 |
| q16 | What is a language model? | 97 | 96, 97, 251, 248, 100, 14, 145, 263 | 2 | 1.000 |
| q22 | What is vector semantics? | 165 | 161, 169, 165, 194, 166, 146, 220, 167 | 3 | 1.000 |

**Test - generation** (1)

| id | question | problem | detail |
| --- | --- | --- | --- |
| q20 | What are transformers, and what mechanism do they use? | invalid citation | The candidate accurately identifies transformers as non-recurrent networks using self-attention, capturing all key elements of the reference answer while adding relevant details. |


## Qualitative error analysis (fill in)

Use the auto-collected failure cases above (and `results/per_question_results.csv`) to categorise
every failure. Aim for 3-5 representative examples and one concrete fix for each category.

| # | Question id | Failure category | What happened (evidence) | Root cause | Proposed fix |
|---|-------------|------------------|--------------------------|------------|--------------|
| 1 | | Retrieval miss | _e.g. gold chunk not in top-k; retrieved chunks share keywords only_ | _e.g. short slide text, vocabulary mismatch_ | _e.g. neighbour expansion, larger k, hybrid BM25_ |
| 2 | | Ranking error | | | |
| 3 | | Fragmented evidence (answer spans several slides) | | | |
| 4 | | False abstention (over-cautious) | | | |
| 5 | | Failed abstention / hallucination | | | |
| 6 | | Citation error (wrong or invalid page) | | | |
| 7 | | Judge disagreement / reference answer too narrow | | | |

**Failure categories to consider**

- *Retrieval*: relevant chunk missing from top-k, ranked too low, or diluted by near-duplicate slides.
- *Context*: slide text is fragmentary (bullets only, formulas lost in PDF extraction), so the answer needs adjacent slides.
- *Generation*: over-abstention, partially correct answers, claims that go beyond the slides.
- *Attribution*: citation present but pointing at the wrong page; right fact, missing citation.
- *Evaluation*: LLM-judge or reference-answer issues (judge too strict/lenient).

**Summary of findings** (3-5 sentences):

> _TODO: which failure category dominates, what the tuning comparison showed, what you would change next._
