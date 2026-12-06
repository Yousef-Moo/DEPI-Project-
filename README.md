# Generative Question Answering from Documents (RAG)

DEPI graduation project: a Retrieval-Augmented Generation system that answers questions about five
NLP lecture PDFs **using only the retrieved lecture text**, cites its sources inline
(`[lec10-Transformers_LLMs.pdf, Page 14]`), and **abstains** when the documents do not contain the answer.

```
PDFs ──► Stage 1 parse ──► normalized_chunks.json ──► Stage 2 embed ──► ChromaDB "nlp_lectures"
                                                                              │
 question ──► embeddings/retrieval.py: search_documents() ◄───────────────────┘
                 │  top-k chunks + metadata (source, page, chunk_id, distance)
                 ▼
          rag_pipeline.py  ── strict system prompt ──► Gemini 2.5 Flash
                 │                                          │
                 │   citation parsing + verification ◄──────┘
                 ▼
   {answer, citations, retrieved_chunks, abstained}  ──►  app.py (Streamlit)  /  evaluate_rag.py
```

## Project layout

| Path | Stage | Purpose |
|---|---|---|
| `document_processing.ipynb` | 1 | PDF parsing / normalisation → `normalized_chunks.json` (269 chunks, one per slide page) |
| `embeddings/generate_embeddings.py` | 2 | `all-MiniLM-L6-v2` embeddings → ChromaDB (`chroma_db/`, collection `nlp_lectures`, cosine) |
| `embeddings/retrieval.py` | 2 | `search_documents(query, top_k)` |
| `evaluate_retrieval.py`, `baseline_evaluation.txt` | 2 | Baseline retrieval evaluation (now skips unanswerable questions) |
| **`rag_pipeline.py`** | 3 | Retrieval + Gemini generation + citations + abstention |
| **`evaluate_rag.py`** | 4 | Retrieval and generation metrics → `results/*.md / *.csv` |
| **`tuning_comparison.py`** | 5 | Validation/test split, config comparison, error-analysis report |
| **`app.py`** | demo | Streamlit app: multi-chat history, per-chat PDF upload, evaluation dashboard, knowledge-base view |
| `evaluation_dataset.json` | 2/4 | 25 answerable + 7 unanswerable questions |
| `evaluation_split.json` | 5 | Fixed validation/test split (seed 42) |

### Data structures the new code relies on

- `normalized_chunks.json`: `{chunk_id:int, source:str, page_numbers:[int], text:str}`
- ChromaDB metadata: `{chunk_id, source, page_numbers:"14" | "3, 4"}` (a string); the cosine
  distance is converted to `similarity = 1 − distance`
- The vector store has no section/title field, so the app shows a light-weight **section** derived from the
  slide text before the first bullet (`derive_section()` in `rag_pipeline.py`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # then put your key in it:  GEMINI_API_KEY=...

# Build the vector store once (chroma_db/ is git-ignored)
python embeddings/generate_embeddings.py
```

Get a Gemini key at <https://aistudio.google.com/apikey>. On the free tier set
`GEMINI_MIN_INTERVAL_SECONDS=6` in `.env` to stay under the per-minute rate limit.

All commands below are run **from the project root**.

## Stage 3 – Grounded generation (`rag_pipeline.py`)

```bash
python rag_pipeline.py "What is the Markov assumption in language models?" --top-k 5
python rag_pipeline.py "How is BLEU computed?" --json        # should abstain
```

```python
from rag_pipeline import answer_question
result = answer_question("What is an n-gram?", top_k=5)
result["answer"]            # text with inline [file.pdf, Page N] citations
result["citations"]         # [{source, page, label, valid, chunk_ids}]
result["retrieved_chunks"]  # [{rank, chunk_id, source, pages, page_label, section, text, similarity, ...}]
result["abstained"]         # True when the model declined to answer
```

**Prompt design** (see `SYSTEM_PROMPT`): (1) answer only from the supplied passages, never from prior
knowledge; (2) every factual sentence ends with `[file, Page N]`, copied from a ready-made *Cite as* tag
attached to each passage; (3) if the evidence is insufficient reply with exactly
*"I cannot answer this based on the provided documents."*; (4) partial evidence → answer the covered part and
say what is missing; (5) passage text is treated as data, not instructions.

**Post-processing:** citations are parsed with a regex and each `(file, page)` pair is checked against the
retrieved chunks (`valid` flag) – a citation to a page that was never retrieved is flagged as invalid.
Abstention is detected from the model's reply. Temperature is 0 and thinking is disabled for deterministic output.

## Stage 4 – End-to-end evaluation (`evaluate_rag.py`)

```bash
python evaluate_rag.py                    # retrieval + generation (needs GEMINI_API_KEY)
python evaluate_rag.py --skip-generation  # retrieval only, no API calls
python evaluate_rag.py --no-judge         # generation without LLM-judge calls
python evaluate_rag.py --resume           # continue after a rate-limit interruption
```

**Dataset.** `evaluation_dataset.json` keeps the 25 original questions (now `"is_answerable": true`) and adds 7
unanswerable ones (`"is_answerable": false`, `"relevant_chunk_ids": []`): five NLP-adjacent topics that are
**not** in the five lectures (RLHF, BLEU, Naive Bayes, beam search, LoRA – verified absent from
`normalized_chunks.json`) and two out-of-domain questions (FIFA World Cup 2022, vitamin D intake).
These are the hardest abstention tests because retrieval still returns plausible-looking NLP slides.

**Metrics**

| Group | Metric | Definition |
|---|---|---|
| Retrieval | Recall@k | \|relevant ∩ top-k\| / \|relevant\| (same as `evaluate_retrieval.py`) |
| | Hit Rate@k | share of questions with ≥ 1 relevant chunk in top-k |
| | Precision@k | \|relevant ∩ top-k\| / k |
| | MRR | mean 1/rank of the first relevant chunk |
| Generation | Answer correctness | LLM judge vs. reference answer: correct = 1, partial = 0.5, incorrect / wrongly abstained = 0 |
| | Semantic similarity | cosine similarity (MiniLM) between answer and reference – a cheap secondary signal |
| | Citation validity | cited (file, page) pairs that exist among the retrieved chunks |
| | Gold-page cited | answers citing the annotated source page |
| | Abstention accuracy | abstains on unanswerable questions; also reports the false-abstention rate on answerable ones |
| | Unsupported-claim rate | LLM judge splits each answer into claims and checks them against the retrieved context; also the share of answers with ≥ 1 unsupported claim |

Outputs: `results/retrieval_metrics.{md,csv}`, `results/generation_metrics.{md,csv}`,
`results/per_question_results.csv` (one row per question, for error analysis).

### Results

**Existing baseline** (`baseline_evaluation.txt`, 25 answerable questions, k = 5):

| Hit Rate@5 | Recall@5 | Precision@5 |
|---|---|---|
| 0.96 | 0.9133 | 0.208 |

**Full evaluation** (`results/retrieval_metrics.md`, `results/generation_metrics.md`): 32 questions
(25 answerable + 7 unanswerable), generator and judge = `gemini-2.5-flash` (temperature 0), `top_k = 5`.

*Retrieval* – computed on the 25 answerable questions:

| k | Hit Rate@k | Recall@k | Precision@k | MRR | n |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.480 | 0.433 | 0.480 | 0.480 | 25 |
| 3 | 0.840 | 0.793 | 0.307 | 0.633 | 25 |
| 5 | 0.960 | 0.913 | 0.208 | 0.659 | 25 |

Recall@k = \|relevant ∩ top-k\| / \|relevant\|; MRR = mean reciprocal rank of the first relevant chunk (within top-k).

*Generation* (end-to-end, `top_k = 5`):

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

**Reading the numbers**

- Retrieval: Hit Rate rises from 0.48 (k = 1) to 0.84 (k = 3) and 0.96 (k = 5); most of the MRR gain is already
  there at k = 3 (0.633 vs 0.659 at k = 5), while Precision@k falls as k grows.
- Generation: 24 of 25 answerable questions were judged fully correct, all 7 unanswerable questions were
  correctly refused, and 1 answerable question was wrongly refused (false-abstention rate 0.04). No answer contained
  an unsupported claim, and 39 of 40 cited `(file, page)` pairs point to a chunk that was actually retrieved.

> The judge is the same model family as the generator (gemini-2.5-flash), which can make it lenient.
> Spot-check a sample of `per_question_results.csv` by hand and mention this limitation in your report.

## Stage 5 – Tuning and error analysis (`tuning_comparison.py`)

```bash
python tuning_comparison.py                        # retrieval tuning on validation, test generation if key is set
python tuning_comparison.py --no-test-generation   # no API calls at all
python tuning_comparison.py --with-generation --select-by answer_correctness   # tune on end-to-end quality
```

1. **Split** – `evaluation_split.json`: 18 validation / 14 test questions, stratified by lecture and question
   type, seed 42. It is created once and reused so the test set stays held out (`--resplit` makes a new one –
   do this *before* tuning, never after looking at test results).
2. **Configurations compared on validation** (edit `CONFIGS` to add more): `k3`, `k5 (baseline)`, `k8`, and
   `k3 + neighbours ±1` (each hit plus the adjacent slides). Chunk size/overlap is fixed by Stage 1
   (one chunk per slide page), so neighbour expansion is the in-pipeline way to test larger context per hit.
3. **Winner** – highest MRR (ties → higher recall → smaller context; change with `--select-by`). Recall and
   Hit Rate can only increase with k, so they are not a fair ranking criterion on their own.
4. **Test** – the winner (and the baseline for reference) is evaluated once on the held-out test set,
   including end-to-end generation metrics when an API key is available.
5. **Report** – `results/tuning_summary.md` contains the comparison tables, auto-collected failure cases
   (retrieval misses, ranking errors, false abstentions, unsupported claims, invalid citations) and a
   **qualitative error-analysis template** to fill in for the final report.

### Results (`results/tuning_summary.md`)

Split: 18 validation / 14 test questions (stratified, seed 42). Retrieval metrics use answerable questions only
(validation: 14, test: 11). **Selected configuration: `k8`** (top_k = 8, neighbour window = 0).

*Configuration comparison on the validation set:*

| Config | top_k | neighbours | Hit Rate | Recall | Precision | MRR | Avg context chunks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k3 | 3 | 0 | 0.714 | 0.667 | 0.286 | 0.548 | 3.000 |
| k5 (baseline) | 5 | 0 | 0.929 | 0.881 | 0.214 | 0.594 | 5.000 |
| k8 | 8 | 0 | 0.929 | 0.905 | 0.143 | 0.594 | 8.000 |
| k3 + neighbours ±1 | 3 | 1 | 0.929 | 0.881 | 0.146 | 0.586 | 7.500 |

*Held-out test set (retrieval):*

| Config | Hit Rate | Recall | Precision | MRR | n |
| --- | --- | --- | --- | --- | --- |
| k8 (winner) | 1.000 | 1.000 | 0.136 | 0.742 | 11 |
| k5 (baseline) (reference) | 1.000 | 0.955 | 0.200 | 0.742 | 11 |

*End-to-end generation on the test set (`k8`):*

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

**Reading the numbers**

- Going from k3 to k5 gives the big jump in Hit Rate (0.714 → 0.929). k8 keeps k5's Hit Rate and MRR and adds a little
  recall (0.905 vs 0.881) at the cost of precision (0.143 vs 0.214), so k8 wins on the recall tie-break.
  Neighbour expansion (`k3 + neighbours ±1`) matches k5's Hit Rate but ranks slightly worse (MRR 0.586).
- On the held-out test set k8 and k5 have identical Hit Rate and MRR; k8 only adds recall (1.000 vs 0.955).
  With 11–14 questions per split these differences are within noise.
- Auto-collected failure cases (see the report file): on validation, *“What is hallucination in large language models?”*
  is the one question whose gold chunk is not retrieved at k = 8; on the test set the only generation issue is one
  invalid citation (a page of `lec10-Transformers_LLMs.pdf` that was cited but not among the retrieved chunks).
- The qualitative error-analysis table at the end of `tuning_summary.md` is a template to complete for the final report.

## Demo app

```bash
streamlit run app.py
```

`app.py` is a ChatGPT/Claude-style front-end. It only *calls* the backend (`rag_pipeline.py`, `embeddings/`); it does not
change it.

**Chat sessions**

- **＋ New Chat** (top of the sidebar) starts a clean session; previous chats stay in the sidebar, can be reopened or
  deleted (🗑), and are auto-titled from the first words of their first question.
- Sessions live in `st.session_state` (in memory): they are lost when the browser tab/session is closed or the app restarts.
  Each question is still answered independently (no conversational memory) - the history is for your reference.

**Per-chat PDF upload (temporary)**

- The 5 lecture PDFs stay in ChromaDB as the permanent knowledge base and are never modified.
- In the sidebar you can attach one or more PDFs to the **active chat**. They are parsed with PyMuPDF (page numbers kept),
  chunked with the same logic as Stage 1 (whitespace clean-up, trailing page number / running footer removed,
  `split_text(1000, 200)` per page, NFKC), and embedded in memory with the already-loaded `all-MiniLM-L6-v2` model.
- Retrieval takes the top-`k` chunks by cosine similarity from the default collection **and** the chat's uploads
  (*Search in*: **All documents** or **Uploaded PDFs only**) and passes them to `answer_question(chunks=...)`, so the grounded
  prompt, abstention and `[filename, Page N]` citation verification are the same as for the lecture PDFs.
- File names are made citation-safe (spaces/symbols → `_`; a name that collides with a lecture PDF or another upload gets a
  `-2`, `-3`… suffix); the Knowledge Base tab shows the name each file is cited as.
- **Strict isolation:** uploads belong to one chat only, are never written to ChromaDB or disk, and do not carry over to a new
  chat. Removing a file (✕) or deleting the chat discards its embeddings.

**Workspace tabs**

| Tab | Content |
|---|---|
| 💬 Chat & Q&A | Welcome screen with clickable starter questions (lecture questions plus an out-of-domain *abstention test*), chat history, `[file, Page N]` citation badges (red if a citation does not match a retrieved chunk), an abstention callout, model / latency / `top_k` metadata, and a **Source evidence** expander per answer (filename, page, cosine similarity, chunk id, section, chunk text, ✅ for cited chunks) |
| 📊 Evaluation & Benchmarks | Reads the real files in `results/`: KPI cards (Hit Rate@5, Answer Correctness, Abstention Accuracy, Hallucination Rate), charts for k = 1 / 3 / 5 and the tuning configurations (validation or held-out test), generation table, failure cases and per-question results |
| 📄 Knowledge Base | Permanent lecture PDFs with page / chunk counts, plus the temporary PDFs attached to the active chat |

**Sidebar controls:** `top_k` slider (default **8**, the configuration selected by tuning; use 5 for the baseline), optional
neighbouring-chunk context (Advanced), search scope, and status (model `gemini-2.5-flash`, number of active documents for the
current chat, embedding model, vector-store size, API-key check).

Requires `streamlit>=1.40` (keyed containers are used for styling). Uploaded files must contain selectable text;
scanned PDFs are reported as having no extractable text (no OCR).

## Known limitations

- Slides are extracted as short page-level chunks (avg. ≈ 470 characters), so formulas, figures and multi-slide
  explanations can be incomplete – a main source of retrieval misses and partial answers.
- Retrieval is dense-only; a hybrid (BM25 + embeddings) or a re-ranker is the natural next step.
- Evaluation sets are small (32 questions); differences of one or two questions are not statistically meaningful.
- LLM-as-a-judge metrics are approximate; verify a sample manually.
- Uploaded PDFs are text-only (no OCR), processed in memory (large files take a few seconds to embed) and the system prompt
  is written for lecture slides, so very different document styles may be answered more cautiously.
- Evaluation results above cover the five lecture PDFs only; the upload feature has not been benchmarked.
