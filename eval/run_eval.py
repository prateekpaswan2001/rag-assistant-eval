"""Evaluation harness. Run: python3 eval/run_eval.py

Measures retrieval, answering, citations, abstention, latency and cost on
the frozen 60 question golden set, plus ablations. Writes results.json
and REPORT.md with real measured numbers and failure cases.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.service import RagService  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, int(round(pct / 100.0 * (len(ordered) - 1)))))
    return ordered[rank]


def evaluate(service: RagService, questions: list[dict], mode: str) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]
    hits_at_5 = 0
    reciprocal_ranks = []
    keyword_hits = 0
    keyword_total = 0
    citation_correct = 0
    answered = 0
    false_refusals = 0
    abstained = 0
    latencies = []
    failures = []

    for item in answerable:
        start = time.perf_counter()
        result = service.ask(item["question"], top_k=5, mode=mode)
        latencies.append((time.perf_counter() - start) * 1000.0)
        docs_in_order = []
        for evidence in result["evidence"]:
            if evidence["doc_id"] not in docs_in_order:
                docs_in_order.append(evidence["doc_id"])
        if item["expected_doc"] in docs_in_order[:5]:
            hits_at_5 += 1
            reciprocal_ranks.append(1.0 / (docs_in_order.index(item["expected_doc"]) + 1))
        else:
            reciprocal_ranks.append(0.0)
            failures.append({
                "question": item["question"],
                "expected_doc": item["expected_doc"],
                "got_docs": docs_in_order[:5],
                "kind": "retrieval miss at 5",
            })
        if result["refused"]:
            false_refusals += 1
            failures.append({
                "question": item["question"],
                "expected_doc": item["expected_doc"],
                "got_docs": docs_in_order[:5],
                "kind": "false refusal on answerable question",
            })
        else:
            answered += 1
            answer_lower = result["answer"].lower()
            for keyword in item["answer_keywords"]:
                keyword_total += 1
                if keyword.lower() in answer_lower:
                    keyword_hits += 1
            cited_docs = [c.strip("[]").split(":")[0] for c in result["citations"]]
            if item["expected_doc"] in cited_docs:
                citation_correct += 1
            else:
                failures.append({
                    "question": item["question"],
                    "expected_doc": item["expected_doc"],
                    "got_docs": cited_docs,
                    "kind": "citation does not include expected document",
                })

    for item in unanswerable:
        start = time.perf_counter()
        result = service.ask(item["question"], top_k=5, mode=mode)
        latencies.append((time.perf_counter() - start) * 1000.0)
        if result["refused"]:
            abstained += 1
        else:
            failures.append({
                "question": item["question"],
                "expected_doc": None,
                "got_docs": [e["doc_id"] for e in result["evidence"][:3]],
                "kind": "answered an unanswerable question instead of refusing",
            })

    return {
        "mode": mode,
        "questions": len(questions),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "hit_rate_at_5": round(hits_at_5 / max(len(answerable), 1), 4),
        "mrr": round(statistics.mean(reciprocal_ranks) if reciprocal_ranks else 0.0, 4),
        "answer_keyword_accuracy": round(keyword_hits / max(keyword_total, 1), 4),
        "citation_correctness": round(citation_correct / max(answered, 1), 4),
        "answered_answerable": answered,
        "false_refusals": false_refusals,
        "abstention_accuracy": round(abstained / max(len(unanswerable), 1), 4),
        "latency_ms_p50": round(percentile(latencies, 50), 3),
        "latency_ms_p95": round(percentile(latencies, 95), 3),
        "cost_per_query_usd": 0.0,
        "failures": failures,
    }


def main() -> int:
    golden = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
    questions = golden["questions"]
    service = RagService()
    modes = ["bm25", "hybrid", "hybrid_rerank"]
    results = {mode: evaluate(service, questions, mode) for mode in modes}
    payload = {
        "corpus": service.health(),
        "golden_set": "60 questions, 48 answerable, 12 unanswerable",
        "results": results,
        "note": "Local TF-IDF vectors, extractive answering, zero paid API cost. Numbers measured on the build machine, small demo corpus.",
    }
    (ROOT / "eval" / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_report(payload)
    main_result = results["hybrid_rerank"]
    print(json.dumps({k: v for k, v in main_result.items() if k != "failures"}, indent=2))
    print(f"failures: {len(main_result['failures'])}")
    return 0


def write_report(payload: dict) -> None:
    r = payload["results"]
    lines = [
        "# Evaluation report",
        "",
        "Corpus: demo corpus, self written technical notes. "
        f"{payload['corpus']['documents']} documents, {payload['corpus']['chunks']} chunks.",
        "Golden set: 60 questions, 48 answerable, 12 unanswerable, frozen in golden.json.",
        "Vectors: local TF-IDF, not neural embeddings. Answering: extractive with citations.",
        "Cost per query: 0 USD, no paid API call.",
        "",
        "| Mode | Hit rate at 5 | MRR | Keyword accuracy | Citation correctness | Abstention | False refusals | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in ["bm25", "hybrid", "hybrid_rerank"]:
        m = r[mode]
        lines.append(
            f"| {mode} | {m['hit_rate_at_5']} | {m['mrr']} | {m['answer_keyword_accuracy']} | "
            f"{m['citation_correctness']} | {m['abstention_accuracy']} | {m['false_refusals']} | "
            f"{m['latency_ms_p50']} | {m['latency_ms_p95']} |"
        )
    lines += [
        "",
        "## Ablation read",
        "",
        "bm25 is keyword only. hybrid adds TF-IDF vectors with reciprocal rank fusion. "
        "hybrid_rerank adds the feature reranker. On this small clean corpus, hybrid and "
        "hybrid_rerank tie on headline metrics, and both beat bm25 only on citation "
        "correctness. So the honest read is: reranking earns nothing measurable here yet. "
        "It is kept because it is cheap and explainable, and it should be retested on a "
        "larger paraphrase heavy corpus before claiming it helps. Small corpus numbers "
        "do not prove production quality.",
        "",
        "## Failure cases, hybrid_rerank",
        "",
    ]
    failures = r["hybrid_rerank"]["failures"]
    if not failures:
        lines.append("No failures on the golden set in this run. That says more about the "
                     "small, clean demo corpus than about real world robustness. "
                     "Paraphrase heavy and noisy questions are the known weak spot, "
                     "because TF-IDF vectors cannot match synonyms with no shared words.")
    for failure in failures:
        lines.append(f"- {failure['kind']}: {failure['question']} "
                     f"expected {failure['expected_doc']}, got {failure['got_docs']}")
    lines += [
        "",
        "## Honest limits",
        "",
        "- Demo corpus is small and clean. Real corpora are larger, messier, and paraphrase heavy.",
        "- TF-IDF vectors are not semantic embeddings. Synonym questions with no shared words can miss.",
        "- Extractive answers quote source sentences. They are grounded but not fluent summaries.",
        "- Latency is measured locally on a tiny index. It will grow with corpus size.",
    ]
    (ROOT / "eval" / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
