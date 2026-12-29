"""End-to-End Downstream Benchmark for Stage-2 SraVaani-Legal-IN-v3 across Real SC Gold + BNS Held-Out.

Evaluates reference oracle vs. v3 (raw & legal-restored) through:
  1. Module 1 Deterministic Citation Registry (`evaluate_citations_against_db`)
  2. Module 2 Custom Transformer Classifier (`/api/m2/classify`)
  3. Module 3 StrucChunk Hybrid RAG Verifier (`/api/m3/verify-citation`)

Run after `train_v3_stage2.py` finishes and Docker stack is running:
  /home/sai-nikhil/Genai_Project/.venv/bin/python services/sravani_asr/benchmark_v3_downstream.py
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

REPORT_IN = ROOT / "models" / "sravani_trilingual_v3" / "eval_report.json"
REPORT_OUT = ROOT / "models" / "sravani_trilingual_v3" / "downstream_benchmark.json"
GATEWAY_URL = "http://127.0.0.1"


def _login_student(client: httpx.Client) -> dict[str, str]:
    resp = client.post(
        f"{GATEWAY_URL}/api/auth/login",
        json={"email": "student@nyayasetu.in", "password": "Student@2026"},
        timeout=15.0,
    )
    resp.raise_for_status()
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _eval_split(rows: list[dict], client: httpx.Client | None, headers: dict[str, str]) -> dict:
    variants = {
        "reference_oracle": [restore_legal_citations(r["ref"]) for r in rows],
        "v3_raw": [r["v3_rnnt"] for r in rows],
        "v3_restored": [restore_legal_citations(r["v3_rnnt"]) for r in rows],
    }

    # 1. Module 1 Citation Registry
    ref_cites = [set(evaluate_citations_against_db(t)["verified"]) for t in variants["reference_oracle"]]
    tot_cites = sum(len(s) for s in ref_cites)
    m1 = {}
    for name, texts in variants.items():
        hits = 0
        scores = []
        for idx, t in enumerate(texts):
            res = evaluate_citations_against_db(t)
            hits += len(set(res["verified"]) & ref_cites[idx])
            scores.append(float(res["citation_accuracy"]))
        m1[name] = {
            "citation_recall_vs_ref": round(hits / max(1, tot_cites), 4) if tot_cites else None,
            "verified_hits": f"{hits}/{tot_cites}",
            "mean_citation_score_0_10": round(sum(scores) / max(1, len(scores)), 3),
        }

    m2 = {}
    m3 = {}
    if client is not None:
        ref_doms, ref_provs = [], []
        for t in variants["reference_oracle"]:
            d = client.post(f"{GATEWAY_URL}/api/m2/classify", json={"query": t}, headers=headers).json()
            ref_doms.append(d.get("domain"))
            ref_provs.append(d.get("predicted_provision"))

        ref_chunks, ref_m3_cites = [], []
        for t in variants["reference_oracle"]:
            b = client.get(f"{GATEWAY_URL}/api/m3/verify-citation", params={"citation": t}, headers=headers).json()
            ref_m3_cites.append(set(b.get("matched_citations", [])))
            ref_chunks.append({c.get("citation_ref", "") for c in b.get("supporting_chunks", []) if c.get("citation_ref")})

        for name in ("v3_raw", "v3_restored"):
            dom_hit = p1_hit = p3_hit = 0
            chunk_hit = cite_hit = ver_hit = 0
            for idx, t in enumerate(variants[name]):
                d = client.post(f"{GATEWAY_URL}/api/m2/classify", json={"query": t}, headers=headers).json()
                if d.get("domain") == ref_doms[idx]:
                    dom_hit += 1
                if d.get("predicted_provision") == ref_provs[idx]:
                    p1_hit += 1
                if ref_provs[idx] in {p.get("provision") for p in d.get("top_provisions", [])}:
                    p3_hit += 1

                b = client.get(f"{GATEWAY_URL}/api/m3/verify-citation", params={"citation": t}, headers=headers).json()
                if b.get("verified"):
                    ver_hit += 1
                got_chunks = {c.get("citation_ref", "") for c in b.get("supporting_chunks", []) if c.get("citation_ref")}
                if got_chunks & ref_chunks[idx]:
                    chunk_hit += 1
                if ref_m3_cites[idx] and (set(b.get("matched_citations", [])) & ref_m3_cites[idx]):
                    cite_hit += 1

            n = len(rows)
            non_empty_c = sum(1 for s in ref_m3_cites if s)
            m2[name] = {
                "domain_agreement_vs_oracle": round(dom_hit / n, 4),
                "provision_top1_agreement_vs_oracle": round(p1_hit / n, 4),
                "provision_top3_agreement_vs_oracle": round(p3_hit / n, 4),
            }
            m3[name] = {
                "strucchunk_retrieval_match_vs_oracle": round(chunk_hit / n, 4),
                "matched_citation_overlap_vs_oracle": round(cite_hit / max(1, non_empty_c), 4),
                "rag_verified_rate": round(ver_hit / n, 4),
            }

    return {"n": len(rows), "module1_citations": m1, "module2_transformers": m2, "module3_strucchunk_rag": m3}


def main() -> None:
    if not REPORT_IN.exists():
        raise FileNotFoundError(f"Missing {REPORT_IN}")
    rep = json.loads(REPORT_IN.read_text(encoding="utf-8"))

    with httpx.Client(timeout=30.0) as client:
        try:
            headers = _login_student(client)
            c_use = client
        except Exception as exc:
            print(f"[v3 Downstream] Gateway unavailable ({exc}); running Module 1 local only.", flush=True)
            headers = {}
            c_use = None

        out = {
            "sc_gold_103": _eval_split(rep["full_sc_gold_preds"], c_use, headers),
            "bns_heldout_36": _eval_split(rep["full_bns_preds"], c_use, headers),
        }

    REPORT_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
