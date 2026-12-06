# Generation metrics

| Metric | Value | n | Definition |
| --- | --- | --- | --- |
| Questions evaluated | 32 | 32 | answerable=25, unanswerable=7, errors=0 |
| Answer correctness (LLM judge) | 0.960 | 25 | answerable Qs; correct=1, partial=0.5, incorrect/abstained=0 |
| Fully correct answers | 0.960 | 25 | share of answerable Qs judged 'correct' |
| Semantic similarity to reference | 0.853 | 24 | cosine sim (MiniLM) between answer and reference; answered Qs only |
| Citation validity | 0.975 | 40 | cited (file, page) pairs that exist in the retrieved chunks |
| Answers with >=1 citation | 1.000 | 24 | non-abstained answers containing a citation |
| Answers citing a gold page | 1.000 | 24 | answerable Qs whose citations include the annotated source page |
| Abstention accuracy (unanswerable) | 1.000 | 7 | unanswerable Qs where the system abstained |
| False abstention rate (answerable) | 0.040 | 25 | answerable Qs where the system wrongly abstained |
| Overall abstention accuracy | 0.969 | 32 | abstain on unanswerable AND answer on answerable |
| Unsupported-claim rate | 0.000 | 57 | unsupported claims / all claims in non-abstained answers (LLM judge) |
| Hallucinated-answer rate | 0.000 | 24 | non-abstained answers with >=1 unsupported claim |

Model: gemini-2.5-flash, top_k=5. LLM judge = gemini-2.5-flash (temperature 0).
