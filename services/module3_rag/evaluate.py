"""Module 3 60-Question Ablation & Grounding Evaluation Harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent
ROOT_DIR = SERVICE_DIR.parent.parent
sys.path.insert(0, str(SERVICE_DIR))

from corpus_loader import load_corpus_chunks  # noqa: E402
from retriever import HybridLegalRetriever  # noqa: E402
from verifier import verify_and_enforce_grounding  # noqa: E402


def _matches_expected(expected_ref: str, chunk_text: str, chunk_cit: str, chunk_title: str) -> bool:
    hay = f"{chunk_cit} {chunk_title} {chunk_text}".lower()
    tokens = [t for t in expected_ref.lower().split() if t not in ("of", "the", "section")]
    return all(tok in hay for tok in tokens)


def run_ablation() -> dict[str, object]:
    corpus_dir = ROOT_DIR / "data" / "corpus"
    questions = json.loads((SERVICE_DIR / "eval_questions.json").read_text(encoding="utf-8"))

    plain_chunks = load_corpus_chunks(corpus_dir, plain_baseline=True)
    struc_chunks = load_corpus_chunks(corpus_dir, plain_baseline=False)

    ret_plain = HybridLegalRetriever(collection_name="eval_plain", use_ephemeral_chroma=True)
    ret_plain.add_chunks(plain_chunks)

    ret_struc = HybridLegalRetriever(collection_name="eval_struc", use_ephemeral_chroma=True)
    ret_struc.add_chunks(struc_chunks)

    configs = [
        ("plain_fixed", ret_plain, "dense_only"),
        ("struc_dense", ret_struc, "dense_only"),
        ("hybrid_no_filters", ret_struc, "hybrid_no_filters"),
        ("hybrid_full", ret_struc, "hybrid_full"),
    ]

    report: dict[str, object] = {"total_questions": len(questions), "ablations": {}}

    for cfg_name, ret, mode in configs:
        answerable_total = 0
        hit_at_5 = 0
        mrr_sum = 0.0
        counsel_leak_count = 0
        faithful_grounded = 0

        unanswerable_total = 0
        abstained_correct = 0

        for q in questions:
            chunks, _ = ret.search(
                query=q["question"],
                top_k=5,
                offence_date=q["offence_date"],
                speaker_filter="court_and_statute" if mode == "hybrid_full" else "all",
                mode=mode,
            )

            if q["unanswerable"]:
                unanswerable_total += 1
                ver = verify_and_enforce_grounding(
                    raw_answer=(
                        f"Based on {chunks[0].citation_ref}: {chunks[0].text[:150]}"
                        if chunks
                        else "not found in sources"
                    ),
                    retrieved_chunks=chunks,
                )
                if ver.abstained:
                    abstained_correct += 1
                continue

            answerable_total += 1
            expected = q["expected_ref"]
            first_rank = None
            for idx, ch in enumerate(chunks, start=1):
                if _matches_expected(expected, ch.text, ch.citation_ref, ch.title):
                    first_rank = idx
                    break
            if first_rank is not None:
                hit_at_5 += 1
                mrr_sum += 1.0 / first_rank

            if any(ch.speaker_role == "counsel_submission" for ch in chunks):
                counsel_leak_count += 1

            # Deterministic grounded draft check
            if chunks:
                draft = f"Under {chunks[0].citation_ref}, {chunks[0].text[:240]}"
            else:
                draft = "not found in sources"
            ver = verify_and_enforce_grounding(raw_answer=draft, retrieved_chunks=chunks)
            if ver.grounded and first_rank is not None:
                faithful_grounded += 1

        report["ablations"][cfg_name] = {
            "chunks_indexed": ret.count(),
            "answerable_count": answerable_total,
            "retrieval_hit_rate_at_5": round(hit_at_5 / max(1, answerable_total), 4),
            "mrr_at_5": round(mrr_sum / max(1, answerable_total), 4),
            "counsel_leakage_rate": round(counsel_leak_count / max(1, answerable_total), 4),
            "answer_faithfulness_rate": round(faithful_grounded / max(1, answerable_total), 4),
            "unanswerable_count": unanswerable_total,
            "abstention_accuracy": round(abstained_correct / max(1, unanswerable_total), 4),
        }

    eval_out = ROOT_DIR / "data" / "eval"
    eval_out.mkdir(parents=True, exist_ok=True)
    out_file = eval_out / "module3_ablation_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_ablation()
    print(json.dumps(res, indent=2))
