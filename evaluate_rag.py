"""
Stage 4 - End-to-end evaluation of the RAG system.

Retrieval metrics  (answerable questions only, no LLM needed)
    Hit Rate@k, Recall@k, Precision@k, MRR
Generation metrics (all questions, uses Gemini + an LLM judge)
    Answer Correctness   LLM-as-a-judge vs. the reference answer (+ embedding similarity)
    Citation Correctness cited (file, page) pairs that really exist in the retrieved chunks
    Abstention Accuracy  abstains on unanswerable questions (and does NOT abstain otherwise)
    Hallucination        share of answer claims NOT supported by the retrieved context

Outputs (results/):
    retrieval_metrics.md / .csv       retrieval table(s)
    generation_metrics.md / .csv      generation summary
    per_question_results.csv          one row per question (for error analysis)
    rag_eval_raw.json                 raw rows, reused with --resume

Usage (from the project root):
    python evaluate_rag.py                       # everything
    python evaluate_rag.py --skip-generation     # retrieval only (no API key needed)
    python evaluate_rag.py --no-judge            # generation without LLM judge calls
    python evaluate_rag.py --resume              # continue after a rate-limit interruption
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from rag_pipeline import (
    DEFAULT_TOP_K,
    PROJECT_ROOT,
    _load_retriever,
    answer_question,
    generate_text,
    get_chunk_index,
    have_api_key,
    parse_pages,
    retrieve,
)

DATASET_FILE = PROJECT_ROOT / "evaluation_dataset.json"
RESULTS_DIR = PROJECT_ROOT / "results"


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
def load_dataset(path: Path = DATASET_FILE) -> list[dict[str, Any]]:
    """Load evaluation_dataset.json and normalise fields (adds `id`, defaults is_answerable)."""
    with open(path, "r", encoding="utf-8") as file:
        raw = json.load(file)
    items = []
    for index, entry in enumerate(raw, start=1):
        item = dict(entry)
        item["id"] = item.get("id") or f"q{index:02d}"
        item["is_answerable"] = bool(item.get("is_answerable", True))
        item["relevant_chunk_ids"] = [str(c) for c in item.get("relevant_chunk_ids", [])]
        items.append(item)
    return items


# --------------------------------------------------------------------------------------
# Markdown helpers
# --------------------------------------------------------------------------------------
def _fmt(value: Any, float_fmt: str = "{:.3f}") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return float_fmt.format(value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    if not rows:
        return "_(no data)_"
    columns = columns or list(rows[0].keys())
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(col)) for col in columns) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Retrieval evaluation
# --------------------------------------------------------------------------------------
def evaluate_retrieval(
    items: list[dict[str, Any]], top_k: int, neighbor_window: int = 0
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Evaluate retrieval for one configuration on the ANSWERABLE questions.

    Metrics are computed on the final context list given to the LLM (vector hits followed by
    neighbour chunks when neighbor_window > 0):
        Recall@k    |relevant ∩ context| / |relevant|    (same definition as evaluate_retrieval.py)
        Precision@k |relevant ∩ context| / |context|
        Hit Rate    1 if at least one relevant chunk is in the context
        MRR         1 / rank of the first relevant chunk in the context (0 if absent)
    """
    rows = []
    for item in items:
        if not item["is_answerable"]:
            continue
        context = retrieve(item["question"], top_k=top_k, neighbor_window=neighbor_window)
        ids = [c["chunk_id"] for c in context]
        relevant = set(item["relevant_chunk_ids"])
        matched = relevant & set(ids)
        first_rank = next((i for i, cid in enumerate(ids, start=1) if cid in relevant), None)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "relevant_chunk_ids": sorted(relevant),
                "retrieved_chunk_ids": ids,
                "matched_chunk_ids": sorted(matched),
                "first_relevant_rank": first_rank,
                "hit": float(bool(matched)),
                "recall": len(matched) / len(relevant) if relevant else 0.0,
                "precision": len(matched) / len(ids) if ids else 0.0,
                "rr": 1.0 / first_rank if first_rank else 0.0,
                "top1_similarity": context[0]["similarity"] if context else None,
            }
        )

    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows) / n if n else float("nan")  # noqa: E731
    summary = {
        "top_k": top_k,
        "neighbor_window": neighbor_window,
        "n_questions": n,
        "hit_rate": mean("hit"),
        "recall": mean("recall"),
        "precision": mean("precision"),
        "mrr": mean("rr"),
        "avg_context_chunks": (sum(len(r["retrieved_chunk_ids"]) for r in rows) / n)
        if n
        else float("nan"),
    }
    return summary, rows


# --------------------------------------------------------------------------------------
# LLM-as-a-judge
# --------------------------------------------------------------------------------------
CORRECTNESS_PROMPT = """You are a strict but fair grader for a question-answering system.
Compare the CANDIDATE ANSWER with the REFERENCE ANSWER for the QUESTION.

Verdicts:
- "correct": the candidate conveys the same key facts as the reference (extra correct detail or
  different wording is fine; it must not contradict the reference).
- "partially_correct": it contains some key facts of the reference but misses an important part
  or includes a notable error.
- "incorrect": it contradicts the reference, misses the main point, or is unrelated.

Ignore citation tags such as [file.pdf, Page 3] and formatting.

QUESTION: {question}
REFERENCE ANSWER: {reference}
CANDIDATE ANSWER: {candidate}

Return ONLY JSON: {{"verdict": "correct" | "partially_correct" | "incorrect", "reason": "<one short sentence>"}}"""

FAITHFULNESS_PROMPT = """You are checking an answer for unsupported claims (hallucinations).

CONTEXT (the only allowed source of truth):
{context}

ANSWER TO CHECK:
{answer}

Task:
1. Split the ANSWER into atomic factual claims. Ignore citation tags like [file.pdf, Page 3],
   and ignore sentences that only say some information is missing/not covered.
2. For each claim decide whether it is directly supported by the CONTEXT.
   A claim that is true in the real world but NOT stated in the context counts as unsupported.

Return ONLY JSON:
{{"claims": [{{"claim": "<text>", "supported": true | false}}]}}"""

_VERDICT_SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def _parse_json(text: str) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"[\{\[].*[\}\]]", text, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if isinstance(parsed, list):
        if parsed and isinstance(parsed[0], dict):
            return parsed[0]
        return {"claims": parsed}
    return parsed

def strip_citations(text: str) -> str:
    return re.sub(r"\[[^\[\]]*\.pdf[^\[\]]*\]", "", text, flags=re.IGNORECASE).strip()


def judge_correctness(question: str, reference: str, candidate: str) -> dict[str, Any]:
    raw = generate_text(
        CORRECTNESS_PROMPT.format(
            question=question, reference=reference, candidate=strip_citations(candidate)
        ),
        json_output=True,
        max_output_tokens=300,
    )
    data = _parse_json(raw)
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in _VERDICT_SCORES:
        raise ValueError(f"Unexpected judge verdict: {verdict!r}")
    return {"verdict": verdict, "score": _VERDICT_SCORES[verdict], "reason": data.get("reason", "")}


def judge_faithfulness(answer: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    context = "\n\n".join(
        f"[{c['source']}, Page {c['page_label']}]\n{c['text']}" for c in chunks
    )
    raw = generate_text(
        FAITHFULNESS_PROMPT.format(context=context, answer=strip_citations(answer)),
        json_output=True,
        max_output_tokens=1500,
    )
    claims = _parse_json(raw).get("claims", [])
    unsupported = [c["claim"] for c in claims if not c.get("supported", False)]
    return {"n_claims": len(claims), "n_unsupported": len(unsupported), "unsupported": unsupported}


_similarity_model = None


def semantic_similarity(candidate: str, reference: str) -> float | None:
    """Cosine similarity between answer and reference using the project's embedding model."""
    global _similarity_model
    try:
        if _similarity_model is None:
            _similarity_model = _load_retriever().model
        vectors = _similarity_model.encode(
            [strip_citations(candidate), reference], normalize_embeddings=True
        )
        return float(vectors[0] @ vectors[1])
    except Exception:  # noqa: BLE001 - similarity is a secondary metric
        return None


# --------------------------------------------------------------------------------------
# Generation evaluation
# --------------------------------------------------------------------------------------
def _gold_pages(item: dict[str, Any]) -> set[tuple[str, int]]:
    index = get_chunk_index()
    gold = set()
    for cid in item["relevant_chunk_ids"]:
        chunk = index.get(str(cid))
        if chunk:
            gold.update((chunk["source"], p) for p in parse_pages(chunk["page_numbers"]))
    return gold


def score_item(item: dict[str, Any], result: dict[str, Any], use_judge: bool) -> dict[str, Any]:
    answerable = item["is_answerable"]
    abstained = result["abstained"]
    citations = result["citations"]
    row: dict[str, Any] = {
        "id": item["id"],
        "question": item["question"],
        "is_answerable": answerable,
        "category": item.get("category", ""),
        "reference_answer": item["answer"],
        "answer": result["answer"],
        "abstained": abstained,
        "abstention_correct": abstained == (not answerable),
        "n_citations": len(citations),
        "n_valid_citations": sum(c["valid"] for c in citations),
        "cited": [c["label"] for c in citations],
        "invalid_citations": [c["label"] for c in citations if not c["valid"]],
        "cites_gold_page": None,
        "semantic_similarity": None,
        "correctness_verdict": None,
        "correctness_score": None,
        "correctness_reason": None,
        "n_claims": None,
        "n_unsupported": None,
        "unsupported_claims": None,
        "retrieved_chunk_ids": [c["chunk_id"] for c in result["retrieved_chunks"]],
        "error": None,
    }

    if answerable and abstained:  # over-abstention counts as a wrong answer
        row["correctness_verdict"], row["correctness_score"] = "abstained", 0.0
        return row
    if abstained:
        return row

    if answerable:
        gold = _gold_pages(item)
        row["cites_gold_page"] = bool(gold & {(c["source"], c["page"]) for c in citations})
        row["semantic_similarity"] = semantic_similarity(result["answer"], item["answer"])

    if use_judge:
        if answerable:
            verdict = judge_correctness(item["question"], item["answer"], result["answer"])
            row["correctness_verdict"] = verdict["verdict"]
            row["correctness_score"] = verdict["score"]
            row["correctness_reason"] = verdict["reason"]
        faith = judge_faithfulness(result["answer"], result["retrieved_chunks"])
        row["n_claims"] = faith["n_claims"]
        row["n_unsupported"] = faith["n_unsupported"]
        row["unsupported_claims"] = faith["unsupported"]
    return row


def evaluate_generation(
    items: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
    neighbor_window: int = 0,
    use_judge: bool = True,
    cache_path: Path | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run the full RAG pipeline on every item and score it. Returns one row per question."""
    cache: dict[str, Any] = {}
    if cache_path and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    rows = []
    for i, item in enumerate(items, start=1):
        key = f"{item['id']}|k={top_k}|w={neighbor_window}|judge={use_judge}"
        if key in cache:
            rows.append(cache[key])
            continue
        try:
            result = answer_question(item["question"], top_k=top_k, neighbor_window=neighbor_window)
            row = score_item(item, result, use_judge)
        except Exception as exc:  # noqa: BLE001 - keep going, record the failure
            row = {
                "id": item["id"],
                "question": item["question"],
                "is_answerable": item["is_answerable"],
                "category": item.get("category", ""),
                "reference_answer": item["answer"],
                "error": repr(exc),
            }
        rows.append(row)
        if verbose:
            status = row.get("error") or (
                "ABSTAIN" if row.get("abstained") else row.get("correctness_verdict") or "answered"
            )
            print(f"  [{i:>2}/{len(items)}] {item['id']} {status:<18} {item['question'][:70]}")
        if cache_path and not row.get("error"):
            cache[key] = row
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def summarize_generation(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-question rows into the metric table (metric / value / n / definition)."""
    ok = [r for r in rows if not r.get("error")]
    errors = len(rows) - len(ok)
    ans = [r for r in ok if r["is_answerable"]]
    unans = [r for r in ok if not r["is_answerable"]]
    answered = [r for r in ok if not r["abstained"]]  # any answer that was actually given
    answered_ans = [r for r in ans if not r["abstained"]]

    def ratio(num: float, den: float) -> float | None:
        return num / den if den else None

    def mean(values: list[float]) -> float | None:
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    judged_correct = [r for r in ans if r.get("correctness_score") is not None]
    judged_faith = [r for r in answered if r.get("n_claims") is not None]
    total_claims = sum(r["n_claims"] for r in judged_faith)
    total_cites = sum(r["n_citations"] for r in answered)

    table = [
        ("Questions evaluated", len(ok), len(rows),
         f"answerable={len(ans)}, unanswerable={len(unans)}, errors={errors}"),
        ("Answer correctness (LLM judge)", mean([r["correctness_score"] for r in judged_correct]),
         len(judged_correct), "answerable Qs; correct=1, partial=0.5, incorrect/abstained=0"),
        ("Fully correct answers", ratio(sum(r["correctness_verdict"] == "correct" for r in judged_correct), len(judged_correct)),
         len(judged_correct), "share of answerable Qs judged 'correct'"),
        ("Semantic similarity to reference", mean([r["semantic_similarity"] for r in answered_ans]),
         len(answered_ans), "cosine sim (MiniLM) between answer and reference; answered Qs only"),
        ("Citation validity", ratio(sum(r["n_valid_citations"] for r in answered), total_cites),
         total_cites, "cited (file, page) pairs that exist in the retrieved chunks"),
        ("Answers with >=1 citation", ratio(sum(r["n_citations"] > 0 for r in answered), len(answered)),
         len(answered), "non-abstained answers containing a citation"),
        ("Answers citing a gold page", ratio(sum(bool(r["cites_gold_page"]) for r in answered_ans), len(answered_ans)),
         len(answered_ans), "answerable Qs whose citations include the annotated source page"),
        ("Abstention accuracy (unanswerable)", ratio(sum(r["abstained"] for r in unans), len(unans)),
         len(unans), "unanswerable Qs where the system abstained"),
        ("False abstention rate (answerable)", ratio(sum(r["abstained"] for r in ans), len(ans)),
         len(ans), "answerable Qs where the system wrongly abstained"),
        ("Overall abstention accuracy", ratio(sum(r["abstention_correct"] for r in ok), len(ok)),
         len(ok), "abstain on unanswerable AND answer on answerable"),
        ("Unsupported-claim rate", ratio(sum(r["n_unsupported"] for r in judged_faith), total_claims),
         total_claims, "unsupported claims / all claims in non-abstained answers (LLM judge)"),
        ("Hallucinated-answer rate", ratio(sum(r["n_unsupported"] > 0 for r in judged_faith), len(judged_faith)),
         len(judged_faith), "non-abstained answers with >=1 unsupported claim"),
    ]
    return [{"Metric": m, "Value": v, "n": n, "Definition": d} for m, v, n, d in table]


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def retrieval_table(items: list[dict[str, Any]], ks: list[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    table, per_question = [], []
    for k in ks:
        summary, rows = evaluate_retrieval(items, top_k=k)
        table.append(
            {
                "k": k,
                "Hit Rate@k": summary["hit_rate"],
                "Recall@k": summary["recall"],
                "Precision@k": summary["precision"],
                "MRR": summary["mrr"],
                "n": summary["n_questions"],
            }
        )
        if k == max(ks):
            per_question = rows
    return table, per_question


def save_table(rows: list[dict[str, Any]], out_dir: Path, stem: str, title: str, note: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False)
    text = f"# {title}\n\n{md_table(rows)}\n"
    if note:
        text += f"\n{note}\n"
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and generation.")
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="k used for generation")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5], help="k values for retrieval table")
    parser.add_argument("--skip-generation", action="store_true", help="retrieval metrics only")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM-judge calls")
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N questions")
    parser.add_argument("--resume", action="store_true", help="reuse rows from rag_eval_raw.json")
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    if args.limit:
        items = items[: args.limit]
    n_ans = sum(i["is_answerable"] for i in items)
    print(f"Loaded {len(items)} questions ({n_ans} answerable, {len(items) - n_ans} unanswerable)")

    # ---- retrieval ------------------------------------------------------------------
    print("\n[1/2] Retrieval evaluation")
    ret_table, ret_rows = retrieval_table(items, sorted(set(args.ks)))
    save_table(
        ret_table, args.output_dir, "retrieval_metrics", "Retrieval metrics",
        "Computed on answerable questions only. Recall@k = |relevant ∩ top-k| / |relevant|; "
        "MRR = mean reciprocal rank of the first relevant chunk (within top-k).",
    )
    print(md_table(ret_table))
    pd.DataFrame(ret_rows).to_csv(args.output_dir / "retrieval_per_question.csv", index=False)

    # ---- generation -----------------------------------------------------------------
    if args.skip_generation:
        print("\nSkipping generation evaluation (--skip-generation).")
        return
    if not have_api_key():
        print("\nGEMINI_API_KEY not set -> skipping generation evaluation. See .env.example.")
        return

    print(f"\n[2/2] Generation evaluation (top_k={args.top_k}, judge={'off' if args.no_judge else 'on'})")
    cache_path = args.output_dir / "rag_eval_raw.json"
    if not args.resume and cache_path.exists():
        cache_path.unlink()  # fresh run; --resume keeps finished rows
    rows = evaluate_generation(items, top_k=args.top_k, use_judge=not args.no_judge, cache_path=cache_path)
    summary = summarize_generation(rows)
    save_table(
        summary, args.output_dir, "generation_metrics", "Generation metrics",
        f"Model: gemini-2.5-flash, top_k={args.top_k}. LLM judge = gemini-2.5-flash (temperature 0).",
    )
    pd.DataFrame(rows).to_csv(args.output_dir / "per_question_results.csv", index=False)
    print("\n" + md_table(summary, ["Metric", "Value", "n"]))
    print(f"\nSaved tables to {args.output_dir}/")


if __name__ == "__main__":
    main()
