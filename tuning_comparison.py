"""
Stage 5 - Retrieval configuration tuning and error analysis.

Protocol
    1. Split evaluation_dataset.json into a VALIDATION set and a held-out TEST set
       (stratified by lecture / question type, fixed seed, saved to evaluation_split.json so the
       test set stays untouched between runs).
    2. Compare several retrieval configurations on the VALIDATION set only.
    3. Pick the winner, then evaluate it ONCE on the held-out TEST set (baseline shown for reference).
    4. Write results/tuning_summary.md: comparison tables + auto-collected failure cases +
       a template for the qualitative error analysis.

Usage (from the project root):
    python tuning_comparison.py                       # retrieval tuning + test generation (if API key)
    python tuning_comparison.py --no-test-generation  # retrieval only, no API calls at all
    python tuning_comparison.py --with-generation --select-by answer_correctness
    python tuning_comparison.py --resplit --seed 7    # create a new split (do this BEFORE tuning)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from evaluate_rag import (
    RESULTS_DIR,
    evaluate_generation,
    evaluate_retrieval,
    load_dataset,
    md_table,
    summarize_generation,
)
from rag_pipeline import PROJECT_ROOT, have_api_key

SPLIT_FILE = PROJECT_ROOT / "evaluation_split.json"

# Retrieval configurations to compare.
#   top_k           number of chunks returned by the vector search
#   neighbor_window also add the +/- N adjacent chunks (slides) of each hit (0 = off)
# Chunk size/overlap lives in Stage 1 (normalized_chunks.json = one chunk per slide page), so
# changing it would require re-parsing and re-embedding; neighbour expansion is the in-pipeline
# way to test "bigger context per hit".
CONFIGS: list[dict[str, Any]] = [
    {"name": "k3", "top_k": 3, "neighbor_window": 0},
    {"name": "k5 (baseline)", "top_k": 5, "neighbor_window": 0},
    {"name": "k8", "top_k": 8, "neighbor_window": 0},
    {"name": "k3 + neighbours ±1", "top_k": 3, "neighbor_window": 1},
]
BASELINE_NAME = "k5 (baseline)"


# --------------------------------------------------------------------------------------
# Validation / test split
# --------------------------------------------------------------------------------------
def make_split(items: list[dict[str, Any]], val_ratio: float, seed: int) -> dict[str, list[str]]:
    """Stratified split: groups = (lecture file) for answerable, (category) for unanswerable."""
    groups: dict[str, list[str]] = defaultdict(list)
    for item in items:
        key = item["source"] if item["is_answerable"] else f"unanswerable:{item.get('category', '')}"
        groups[key].append(item["id"])

    rng = random.Random(seed)
    val_ids, test_ids = [], []
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        n_val = max(1, math.ceil(len(ids) * val_ratio))
        val_ids += ids[:n_val]
        test_ids += ids[n_val:]
    return {"seed": seed, "val_ratio": val_ratio, "validation": sorted(val_ids), "test": sorted(test_ids)}


def load_or_create_split(items, val_ratio: float, seed: int, resplit: bool) -> dict[str, list[str]]:
    current_ids = {i["id"] for i in items}
    if SPLIT_FILE.exists() and not resplit:
        split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
        if set(split["validation"]) | set(split["test"]) == current_ids:
            return split
        print("evaluation_dataset.json changed since the split was created -> creating a new split.")
    split = make_split(items, val_ratio, seed)
    SPLIT_FILE.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


# --------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------
SELECT_KEYS = {
    "mrr": "mrr",
    "recall": "recall",
    "hit_rate": "hit_rate",
    "answer_correctness": "answer_correctness",
}


def selection_key(row: dict[str, Any], metric: str):
    # Primary metric, then Recall, then the SMALLER context (cheaper/faster) wins ties.
    return (round(row[SELECT_KEYS[metric]] or 0.0, 6), round(row["recall"], 6), -row["avg_context_chunks"])


def compare_configs(
    items: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    with_generation: bool,
    cache_path: Path | None,
) -> list[dict[str, Any]]:
    out = []
    for cfg in configs:
        print(f"  config {cfg['name']}")
        summary, rows = evaluate_retrieval(items, cfg["top_k"], cfg["neighbor_window"])
        entry = {**cfg, **summary, "retrieval_rows": rows}
        if with_generation:
            gen_rows = evaluate_generation(
                items, cfg["top_k"], cfg["neighbor_window"], use_judge=True, cache_path=cache_path
            )
            gen = {r["Metric"]: r["Value"] for r in summarize_generation(gen_rows)}
            entry["answer_correctness"] = gen["Answer correctness (LLM judge)"]
            entry["abstention_accuracy"] = gen["Overall abstention accuracy"]
            entry["hallucinated_answer_rate"] = gen["Hallucinated-answer rate"]
            entry["generation_rows"] = gen_rows
        out.append(entry)
    return out


def comparison_rows(results: list[dict[str, Any]], with_generation: bool) -> list[dict[str, Any]]:
    rows = []
    for r in results:
        row = {
            "Config": r["name"],
            "top_k": r["top_k"],
            "neighbours": r["neighbor_window"],
            "Hit Rate": r["hit_rate"],
            "Recall": r["recall"],
            "Precision": r["precision"],
            "MRR": r["mrr"],
            "Avg context chunks": r["avg_context_chunks"],
        }
        if with_generation:
            row["Answer correctness"] = r["answer_correctness"]
            row["Abstention acc."] = r["abstention_accuracy"]
            row["Halluc. rate"] = r["hallucinated_answer_rate"]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Error analysis helpers
# --------------------------------------------------------------------------------------
def retrieval_failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Questions where the first relevant chunk is missing or not ranked first."""
    failures = []
    for r in rows:
        if r["first_relevant_rank"] != 1:
            failures.append(
                {
                    "id": r["id"],
                    "question": r["question"],
                    "gold chunks": ", ".join(r["relevant_chunk_ids"]),
                    "retrieved": ", ".join(r["retrieved_chunk_ids"]),
                    "first relevant rank": r["first_relevant_rank"] or "not retrieved",
                    "recall": r["recall"],
                }
            )
    return failures


def generation_failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures = []
    for r in rows:
        if r.get("error"):
            failures.append({"id": r["id"], "question": r["question"], "problem": f"error: {r['error'][:80]}", "detail": ""})
            continue
        problems = []
        if r["is_answerable"] and r["abstained"]:
            problems.append("false abstention")
        if not r["is_answerable"] and not r["abstained"]:
            problems.append("failed to abstain")
        if r.get("correctness_verdict") in ("partially_correct", "incorrect"):
            problems.append(r["correctness_verdict"])
        if r.get("n_unsupported"):
            problems.append("unsupported claims")
        if r.get("invalid_citations"):
            problems.append("invalid citation")
        if problems:
            detail = r.get("correctness_reason") or "; ".join(r.get("unsupported_claims") or [])
            failures.append({"id": r["id"], "question": r["question"], "problem": ", ".join(problems), "detail": detail})
    return failures


ERROR_ANALYSIS_TEMPLATE = """## Qualitative error analysis (fill in)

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
"""


def render_failures(title: str, failures: list[dict[str, Any]]) -> str:
    if not failures:
        return f"**{title}:** none 🎉\n"
    return f"**{title}** ({len(failures)})\n\n{md_table(failures)}\n"


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Tune retrieval configs on validation, confirm on test.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resplit", action="store_true", help="discard the saved split and make a new one")
    parser.add_argument("--select-by", choices=list(SELECT_KEYS), default="mrr")
    parser.add_argument("--with-generation", action="store_true",
                        help="also run generation + judge for every config on validation (many API calls)")
    parser.add_argument("--no-test-generation", action="store_true",
                        help="evaluate the test set with retrieval metrics only")
    parser.add_argument("--resume", action="store_true", help="reuse cached generation rows")
    args = parser.parse_args()

    if args.select_by == "answer_correctness" and not args.with_generation:
        parser.error("--select-by answer_correctness requires --with-generation")
    if (args.with_generation or not args.no_test_generation) and not have_api_key():
        if args.with_generation:
            parser.error("--with-generation needs GEMINI_API_KEY in .env")
        print("GEMINI_API_KEY not set -> test-set generation will be skipped.")
        args.no_test_generation = True

    items = load_dataset()
    by_id = {i["id"]: i for i in items}
    split = load_or_create_split(items, args.val_ratio, args.seed, args.resplit)
    val_items = [by_id[i] for i in split["validation"]]
    test_items = [by_id[i] for i in split["test"]]
    print(f"Validation: {len(val_items)} questions ({sum(i['is_answerable'] for i in val_items)} answerable)")
    print(f"Test      : {len(test_items)} questions ({sum(i['is_answerable'] for i in test_items)} answerable)")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "tuning_raw.json"
    if not args.resume and cache_path.exists():
        cache_path.unlink()

    # ---- 1. compare configs on the validation set ---------------------------------------
    print("\n[1/3] Comparing configurations on the validation set")
    val_results = compare_configs(val_items, CONFIGS, args.with_generation, cache_path)
    val_table = comparison_rows(val_results, args.with_generation)
    winner = max(val_results, key=lambda r: selection_key(r, args.select_by))
    print(md_table(val_table))
    print(f"\nWinner (by {args.select_by}, ties -> recall, then smaller context): {winner['name']}")

    # ---- 2. evaluate winner (and baseline) once on the held-out test set ----------------
    print("\n[2/3] Held-out test evaluation")
    test_configs = [c for c in CONFIGS if c["name"] == winner["name"]]
    if winner["name"] != BASELINE_NAME:
        test_configs.append(next(c for c in CONFIGS if c["name"] == BASELINE_NAME))
    test_results = []
    for cfg in test_configs:
        summary, rows = evaluate_retrieval(test_items, cfg["top_k"], cfg["neighbor_window"])
        test_results.append({**cfg, **summary, "retrieval_rows": rows})

    gen_rows: list[dict[str, Any]] = []
    gen_summary: list[dict[str, Any]] = []
    if not args.no_test_generation:
        print(f"  generation on test set with '{winner['name']}'")
        gen_rows = evaluate_generation(
            test_items, winner["top_k"], winner["neighbor_window"], use_judge=True, cache_path=cache_path
        )
        gen_summary = summarize_generation(gen_rows)
        pd.DataFrame(gen_rows).to_csv(out_dir / "tuning_test_generation.csv", index=False)

    test_table = []
    for r in test_results:
        tag = " (winner)" if r["name"] == winner["name"] else " (reference)"
        test_table.append(
            {
                "Config": r["name"] + tag,
                "Hit Rate": r["hit_rate"],
                "Recall": r["recall"],
                "Precision": r["precision"],
                "MRR": r["mrr"],
                "n": r["n_questions"],
            }
        )
    print(md_table(test_table))

    # ---- 3. write the report -------------------------------------------------------------
    print("\n[3/3] Writing report")
    pd.DataFrame(val_table).to_csv(out_dir / "tuning_validation.csv", index=False)
    pd.DataFrame(test_table).to_csv(out_dir / "tuning_test.csv", index=False)

    winner_test = next(r for r in test_results if r["name"] == winner["name"])
    report = [
        "# Retrieval tuning & error analysis",
        "",
        f"- Split: {len(val_items)} validation / {len(test_items)} test questions "
        f"(stratified, seed={split['seed']}, saved in `evaluation_split.json`)",
        f"- Selection metric: **{args.select_by}** (ties: recall, then smaller context)",
        "- Retrieval metrics are computed on answerable questions only.",
        "",
        "## 1. Configuration comparison (validation set)",
        "",
        md_table(val_table),
        "",
        f"**Selected configuration:** `{winner['name']}` (top_k={winner['top_k']}, neighbour window={winner['neighbor_window']}).",
        "",
        "> Caution: Recall/Hit Rate can only grow with larger k, so they are not a fair way to rank "
        "configs that retrieve different numbers of chunks. MRR rewards good *ranking*, and the tie-break "
        "prefers smaller contexts. With ~12 validation questions, small differences are noise - report "
        "them honestly.",
        "",
        "## 2. Held-out test set",
        "",
        md_table(test_table),
        "",
    ]
    if gen_summary:
        report += [
            f"### End-to-end generation on the test set (`{winner['name']}`)",
            "",
            md_table(gen_summary, ["Metric", "Value", "n"]),
            "",
        ]
    report += [
        "## 3. Auto-collected failure cases",
        "",
        render_failures("Validation - retrieval (first relevant chunk not ranked #1) with the winner config",
                        retrieval_failures(next(r for r in val_results if r["name"] == winner["name"])["retrieval_rows"])),
        render_failures("Test - retrieval (first relevant chunk not ranked #1)", retrieval_failures(winner_test["retrieval_rows"])),
    ]
    if gen_rows:
        report.append(render_failures("Test - generation", generation_failures(gen_rows)))
    report += ["", ERROR_ANALYSIS_TEMPLATE]

    (out_dir / "tuning_summary.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved {out_dir / 'tuning_summary.md'}")


if __name__ == "__main__":
    main()
