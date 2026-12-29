"""End-to-End Downstream Benchmark: Base SraVaani vs. Fine-Tuned SraVaani-Legal-IN -> Module 1 / 2 / 3.

Quantifies ASR-to-RAG/Citation error propagation across all 40 held-out Indian legal utterances:
  1. Module 1 Deterministic Citation Registry (`evaluate_citations_against_db`)
  2. Module 2 Custom Transformer Domain & Statutory Section Classifier (`/m2/classify`)
  3. Module 3 StrucChunk Hybrid RAG Retrieval Recall@5 & Verifier Grounding (`/m3/query`)

Run after `train_and_eval.py` completes and Docker services are running:
  /home/sai-nikhil/Genai_Project/.venv/bin/python services/sravani_asr/benchmark_downstream.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path("/home/sai-nikhil/Genai_Project")
for p in (ROOT, ROOT / "shared"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nyayasetu_shared.legal_asr_norm import restore_legal_citations  # noqa: E402
from services.module1_multimodal.citations import evaluate_citations_against_db  # noqa: E402

REPORT_IN = ROOT / "models" / "sravani_legal" / "eval_report.json"
REPORT_OUT = ROOT / "models" / "sravani_legal" / "downstream_benchmark.json"
GATEWAY_URL = "http://127.0.0.1"


def _login_student(client: httpx.Client) -> dict[str, str]:
    resp = client.post(
        f"{GATEWAY_URL}/api/auth/login",
        json={"email": "student@nyayasetu.in", "password": "Student@2026"},
        timeout=15.0,
    )
    resp.raise_for_status()
    tok = resp.json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def main() -> None:
    if not REPORT_IN.exists():
        raise FileNotFoundError(f"Missing {REPORT_IN}. Run train_and_eval.py first.")

    eval_data = json.loads(REPORT_IN.read_text(encoding="utf-8"))
    rows = eval_data["all_heldout_predictions"]

    variants = {
        "reference_oracle": [restore_legal_citations(r["ref"]) for r in rows],
        "base_sravani_raw": [r["base_rnnt"] for r in rows],
        "base_sravani_restored": [restore_legal_citations(r["base_rnnt"]) for r in rows],
        "finetuned_sravani_raw": [r["finetuned_rnnt"] for r in rows],
        "finetuned_sravani_restored": [restore_legal_citations(r["finetuned_rnnt"]) for r in rows],
    }

    # 1. Deterministic Citation Registry Verification (Module 1 citations.py)
    ref_citations = [set(evaluate_citations_against_db(t)["verified"]) for t in variants["reference_oracle"]]
    total_ref_cites = sum(len(s) for s in ref_citations)

    citation_summary = {}
    for name, texts in variants.items():
        hits = 0
        scores = []
        for idx, t in enumerate(texts):
            res = evaluate_citations_against_db(t)
            ver_set = set(res["verified"])
            hits += len(ver_set & ref_citations[idx])
            scores.append(float(res["citation_accuracy"]))
        citation_summary[name] = {
            "citation_recall_vs_ref": round(hits / max(1, total_ref_cites), 4),
            "verified_hits": f"{hits}/{total_ref_cites}",
            "mean_citation_score_0_10": round(sum(scores) / max(1, len(scores)), 3),
        }

    # 2. Live Module 2 & Module 3 Downstream Evaluation (if gateway is up)
    m2_summary = {}
    m3_summary = {}
    with httpx.Client(timeout=30.0) as client:
        try:
            headers = _login_student(client)
            gateway_ok = True
        except Exception as exc:
            print(f"[Downstream] Gateway not reachable ({exc}); skipping live M2/M3 HTTP checks.", flush=True)
            gateway_ok = False

        if gateway_ok:
            # Module 2: domain & statutory-provision agreement vs reference oracle
            ref_domains = []
            ref_provisions = []
            for t in variants["reference_oracle"]:
                r = client.post(f"{GATEWAY_URL}/api/m2/classify", json={"query": t}, headers=headers)
                r.raise_for_status()
                d = r.json()
                ref_domains.append(d.get("domain"))
                ref_provisions.append(d.get("predicted_provision"))

            for name in ["base_sravani_raw", "base_sravani_restored", "finetuned_sravani_raw", "finetuned_sravani_restored"]:
                dom_match = 0
                prov_top1 = 0
                prov_top3 = 0
                for idx, t in enumerate(variants[name]):
                    r = client.post(f"{GATEWAY_URL}/api/m2/classify", json={"query": t}, headers=headers)
                    r.raise_for_status()
                    d = r.json()
                    if d.get("domain") == ref_domains[idx]:
                        dom_match += 1
                    if d.get("predicted_provision") == ref_provisions[idx]:
                        prov_top1 += 1
                    top3_set = {p.get("provision") for p in d.get("top_provisions", [])}
                    if ref_provisions[idx] in top3_set:
                        prov_top3 += 1
                m2_summary[name] = {
                    "domain_agreement_vs_oracle": round(dom_match / len(rows), 4),
                    "provision_top1_agreement_vs_oracle": round(prov_top1 / len(rows), 4),
                    "provision_top3_agreement_vs_oracle": round(prov_top3 / len(rows), 4),
                }

            # Module 3: StrucChunk Hybrid Retrieval + Deterministic Grounding Verifier
            ref_m3_cites = []
            ref_chunk_refs = []
            for t in variants["reference_oracle"]:
                r = client.get(
                    f"{GATEWAY_URL}/api/m3/verify-citation",
                    params={"citation": t},
                    headers=headers,
                )
                r.raise_for_status()
                body = r.json()
                ref_m3_cites.append(set(body.get("matched_citations", [])))
                ref_chunk_refs.append(
                    {c.get("citation_ref", "") for c in body.get("supporting_chunks", []) if c.get("citation_ref")}
                )

            for name in ["base_sravani_raw", "base_sravani_restored", "finetuned_sravani_raw", "finetuned_sravani_restored"]:
                top_overlap = 0
                cite_match = 0
                verified_cnt = 0
                for idx, t in enumerate(variants[name]):
                    r = client.get(
                        f"{GATEWAY_URL}/api/m3/verify-citation",
                        params={"citation": t},
                        headers=headers,
                    )
                    r.raise_for_status()
                    body = r.json()
                    if body.get("verified"):
                        verified_cnt += 1
                    got_chunks = {c.get("citation_ref", "") for c in body.get("supporting_chunks", []) if c.get("citation_ref")}
                    if got_chunks & ref_chunk_refs[idx]:
                        top_overlap += 1
                    got_cites = set(body.get("matched_citations", []))
                    if ref_m3_cites[idx] and (got_cites & ref_m3_cites[idx]):
                        cite_match += 1
                non_empty_cites = sum(1 for s in ref_m3_cites if s)
                m3_summary[name] = {
                    "strucchunk_retrieval_match_vs_oracle": round(top_overlap / len(rows), 4),
                    "matched_citation_overlap_vs_oracle": round(cite_match / max(1, non_empty_cites), 4),
                    "rag_verified_rate": round(verified_cnt / len(rows), 4),
                }

    out = {
        "n_heldout_utterances": len(rows),
        "module1_citation_fidelity": citation_summary,
        "module2_transformer_consistency": m2_summary,
        "module3_strucchunk_rag_fidelity": m3_summary,
    }
    REPORT_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
