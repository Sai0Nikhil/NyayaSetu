"""Build 100% Indian, case-split Module 2 datasets & custom Indian-legal BPE tokenizer."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT_DIR / "data" / "module2"

PROVISION_PATTERNS: list[tuple[str, str, str]] = [
    # (label, regex, domain)
    ("Article 14 COI", r"\barticle\s+14\b", "constitutional"),
    ("Article 19 COI", r"\barticle\s+19\b", "constitutional"),
    ("Article 20 COI", r"\barticle\s+20\b", "constitutional"),
    ("Article 21 COI", r"\barticle\s+21\b", "constitutional"),
    ("Article 22 COI", r"\barticle\s+22\b", "constitutional"),
    ("Article 32 COI", r"\barticle\s+32\b", "constitutional"),
    ("Article 136 COI", r"\barticle\s+136\b", "constitutional"),
    ("Article 141 COI", r"\barticle\s+141\b", "constitutional"),
    ("Article 226 COI", r"\barticle\s+226\b", "constitutional"),
    ("Article 300A COI", r"\barticle\s+300a\b", "constitutional"),
    ("Article 311 COI", r"\barticle\s+311\b", "constitutional"),
    ("Section 103 BNS", r"\bsection\s+103\b.*?\bbns\b|\bbns\b.*?\b103\b", "criminal"),
    ("Section 318 BNS", r"\bsection\s+318\b.*?\bbns\b|\bbns\b.*?\b318\b", "criminal"),
    ("Section 303 BNS", r"\bsection\s+303\b.*?\bbns\b|\bbns\b.*?\b303\b", "criminal"),
    ("Section 35 BNSS", r"\bsection\s+35\b.*?\bbnss\b|\bbnss\b.*?\b35\b", "criminal"),
    ("Section 173 BNSS", r"\bsection\s+173\b.*?\bbnss\b|\bbnss\b.*?\b173\b", "criminal"),
    ("Section 482 BNSS", r"\bsection\s+482\b.*?\bbnss\b|\bbnss\b.*?\b482\b", "criminal"),
    ("Section 63 BSA", r"\bsection\s+63\b.*?\bbsa\b|\bbsa\b.*?\b63\b", "criminal"),
    ("Section 302 IPC", r"\bsection\s+302\b", "criminal"),
    ("Section 304 IPC", r"\bsection\s+304\b", "criminal"),
    ("Section 307 IPC", r"\bsection\s+307\b", "criminal"),
    ("Section 376 IPC", r"\bsection\s+376\b", "criminal"),
    ("Section 420 IPC", r"\bsection\s+420\b", "criminal"),
    ("Section 498A IPC", r"\bsection\s+498a\b", "criminal"),
    ("Section 120B IPC", r"\bsection\s+120b\b", "criminal"),
    ("Section 34 IPC", r"\bsection\s+34\b", "criminal"),
    ("Section 438 CrPC", r"\bsection\s+438\b", "criminal"),
    ("Section 482 CrPC", r"\bsection\s+482\b", "criminal"),
    ("Section 154 CrPC", r"\bsection\s+154\b", "criminal"),
    ("Section 9 CPC", r"\bsection\s+9\b", "civil"),
    ("Section 11 CPC", r"\bsection\s+11\b", "civil"),
    ("Section 100 CPC", r"\bsection\s+100\b", "civil"),
    ("Order 7 Rule 11 CPC", r"\border\s+(?:vii|7)\s+rule\s+11\b", "civil"),
    ("Order 39 CPC", r"\border\s+(?:xxxix|39)\b", "civil"),
    ("Section 73 Contract Act", r"\bsection\s+73\b", "civil"),
    ("Section 23 Contract Act", r"\bsection\s+23\b", "civil"),
    ("Section 138 NI Act", r"\bsection\s+138\b", "civil"),
    ("Specific Relief Act", r"\bspecific\s+relief\s+act\b", "civil"),
    ("Arbitration Act S.34", r"\barbitration.*?\bsection\s+34\b|\bsection\s+34\b.*?\barbitration", "civil"),
    ("Transfer of Property Act", r"\btransfer\s+of\s+property\s+act\b", "civil"),
]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", _clean(text)) if len(s.strip()) > 25]


def _case_split(case_id: str) -> str:
    h = int(hashlib.md5(case_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def _detect_provision_and_domain(text: str) -> tuple[str, str] | None:
    low = text.lower()
    for label, pat, dom in PROVISION_PATTERNS:
        if re.search(pat, low):
            return dom, label
    return None


def _extract_decision(text: str) -> str:
    tail = text[-2000:].lower()
    if "appeal is dismissed" in tail or "appeals are dismissed" in tail or "appeal dismissed" in tail:
        return "Appeal dismissed."
    if "appeal is allowed" in tail or "appeals are allowed" in tail or "appeal allowed" in tail:
        return "Appeal allowed."
    if "petition is dismissed" in tail or "petitions are dismissed" in tail or "writ petition dismissed" in tail:
        return "Petition dismissed."
    if "petition is allowed" in tail or "petitions are allowed" in tail:
        return "Petition allowed."
    if "dismissed" in tail:
        return "Dismissed."
    if "allowed" in tail:
        return "Allowed."
    return "Disposed of."


def _mine_counter_pairs(text: str, max_pairs: int = 3) -> list[tuple[str, str]]:
    """Extract up to `max_pairs` distinct petitioner-submission -> court/respondent rebuttal exchanges."""
    sents = _split_sentences(text[:48000])
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(sents) and len(pairs) < max_pairs:
        s = sents[i]
        low = s.lower()
        is_pet = any(
            k in low
            for k in (
                "counsel for the appellant",
                "counsel for the petitioner",
                "learned counsel submitted",
                "submitted that",
                "contended that",
                "argued that",
                "urged that",
            )
        )
        if is_pet and 30 <= len(s) <= 550:
            found_j = None
            for j in range(i + 1, min(len(sents), i + 22)):
                rlow = sents[j].lower()
                if any(
                    k in rlow
                    for k in (
                        "on the other hand",
                        "per contra",
                        "counsel for the respondent",
                        "counsel for the state",
                        "in reply",
                        "unable to accept",
                        "cannot accept",
                        "no merit",
                        "we hold",
                        "we are of the view",
                        "cannot be accepted",
                        "repelled",
                        "however,",
                    )
                ) and 30 <= len(sents[j]) <= 550:
                    ctx = " ".join(sents[max(0, i - 1) : i + 1])
                    resp = " ".join(sents[j : min(len(sents), j + 2)])
                    pairs.append((_clean(ctx)[:440], _clean(resp)[:440]))
                    found_j = j
                    break
            i = (found_j + 18) if found_j is not None else (i + 8)
            continue
        i += 1
    return pairs


def _strip_sc_header(text: str) -> str:
    """Skip Supreme Court title/bench/date header boilerplate so encoder sees facts and legal issues."""
    cleaned = re.sub(
        r"^(?:CASE NO\.?:|APPEAL\s*\(.*?\)|PETITIONER:|RESPONDENT:|DATE OF JUDGMENT:|BENCH:|JUDGMENT:).*?(?=\b(?:The|This|Leave|Heard|Brief|Facts|1\.))",
        " ",
        text[:2600],
        flags=re.IGNORECASE | re.DOTALL,
    )
    return _clean(cleaned if len(cleaned) > 300 else text[:2200])[:1800]


def _mine_issue_ratio_decision(text: str, summary: str) -> tuple[str, str] | None:
    sum_sents = _split_sentences(summary)
    if len(sum_sents) < 2:
        return None
    issue = sum_sents[0][:240]
    ratio = " ".join(sum_sents[1:3])[:380]
    decision = _extract_decision(text)
    excerpt = _strip_sc_header(text)
    if len(excerpt) < 200 or len(ratio) < 40:
        return None
    target = f"Issue: {issue} | Ratio: {ratio} | Decision: {decision}"
    return excerpt, target


def build_all() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    sc_ds = load_dataset("ninadn/indian-legal", split="train")
    bns_path = hf_hub_download(
        "GSMS-B/Indian-Legal-QA-BNS-BNSS-BSA",
        "bns_bnss_bsa_combined_legal_qa.jsonl",
        repo_type="dataset",
    )

    enc_rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    s2s_rows: list[dict[str, Any]] = []

    bns_map = {
        ("BNS 2023", "103"): "Section 103 BNS",
        ("BNS 2023", "105"): "Section 304 IPC",
        ("BNS 2023", "303"): "Section 303 BNS",
        ("BNS 2023", "318"): "Section 318 BNS",
        ("BNSS 2023", "35"): "Section 35 BNSS",
        ("BNSS 2023", "173"): "Section 173 BNSS",
        ("BNSS 2023", "482"): "Section 482 BNSS",
        ("BSA 2023", "63"): "Section 63 BSA",
    }
    bns_per_sec_idx: dict[tuple[str, str], int] = {}
    with open(bns_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = (row.get("act", ""), str(row.get("section_number", "")))
            if key in bns_map:
                q = _clean(row.get("question", ""))
                if len(q) >= 15:
                    k_idx = bns_per_sec_idx.get(key, 0)
                    bns_per_sec_idx[key] = k_idx + 1
                    sp = "train" if (k_idx % 6) < 4 else ("val" if (k_idx % 6) == 4 else "test")
                    enc_rows.append(
                        {
                            "case_id": f"bns_qa_{key[0]}_{key[1]}_{k_idx}",
                            "split": sp,
                            "text": q,
                            "domain": "criminal",
                            "provision": bns_map[key],
                        }
                    )

    # Mine ALL 7,030 ninadn/indian-legal Supreme Court judgments
    for idx, row in enumerate(sc_ds):
        case_id = f"sc_{idx}"
        split = _case_split(case_id)
        text = row["Text"] or ""
        summary = row["Summary"] or ""
        if not text:
            continue

        # Encoder: extract summary window AND (if distinct) a body-text window containing statutory provisions
        det_sum = _detect_provision_and_domain(summary[:1400]) if len(summary) > 80 else None
        if det_sum is not None:
            dom, prov = det_sum
            enc_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "text": _clean(summary[:400]),
                    "domain": dom,
                    "provision": prov,
                }
            )
        body_win = _clean(text[1200:5200])
        det_body = _detect_provision_and_domain(body_win) if len(body_win) > 120 else None
        if det_body is not None:
            dom_b, prov_b = det_body
            enc_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "text": body_win[:400],
                    "domain": dom_b,
                    "provision": prov_b,
                }
            )

        # Decoder: extract up to 3 distinct submission -> rebuttal pairs per judgment
        for pair in _mine_counter_pairs(text, max_pairs=3):
            dec_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "prompt": pair[0],
                    "counter_argument": pair[1],
                }
            )

        # Seq2Seq: extract all valid Issue | Ratio | Decision triples across the 7,030 SC corpus
        triple = _mine_issue_ratio_decision(text, summary)
        if triple is not None:
            s2s_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "excerpt": triple[0],
                    "structured_summary": triple[1],
                }
            )

    # Keep all BNS/BNSS/BSA 2023 provisions plus high-signal SC provisions (>= 20 samples), cap at 240
    bns_provs = set(bns_map.values())
    prov_counts = Counter(r["provision"] for r in enc_rows)
    valid_provs = {p for p, c in prov_counts.items() if c >= 20 or (p in bns_provs and c >= 6)}
    capped_enc: list[dict[str, Any]] = []
    per_prov_counter: Counter[str] = Counter()
    rng.shuffle(enc_rows)
    for r in enc_rows:
        p = r["provision"]
        if p in valid_provs and per_prov_counter[p] < 240:
            capped_enc.append(r)
            per_prov_counter[p] += 1

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, int]:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return dict(Counter(r["split"] for r in rows))

    enc_splits = _write_jsonl(OUT_DIR / "encoder_classify.jsonl", capped_enc)
    dec_splits = _write_jsonl(OUT_DIR / "decoder_counter_arg.jsonl", dec_rows)
    s2s_splits = _write_jsonl(OUT_DIR / "seq2seq_issue_ratio_decision.jsonl", s2s_rows)

    # Train custom 12,000-vocab Indian-legal ByteLevel BPE tokenizer on TRAIN split only (no leakage!)
    train_texts: list[str] = []
    for r in capped_enc:
        if r["split"] == "train":
            train_texts.append(r["text"])
    for r in dec_rows:
        if r["split"] == "train":
            train_texts.append(r["prompt"])
            train_texts.append(r["counter_argument"])
    for r in s2s_rows:
        if r["split"] == "train":
            train_texts.append(r["excerpt"])
            train_texts.append(r["structured_summary"])

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=12000,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>", "<sep>"],
    )
    tokenizer.train_from_iterator(train_texts, trainer=trainer)
    tok_path = OUT_DIR / "indian_legal_bpe.json"
    tokenizer.save(str(tok_path))

    manifest = {
        "sources": [
            {
                "name": "ninadn/indian-legal",
                "scope": "7,030 Indian Supreme Court judgments + practitioner summaries",
                "license": "Open HuggingFace research dataset (public SC judgments)",
            },
            {
                "name": "GSMS-B/Indian-Legal-QA-BNS-BNSS-BSA",
                "scope": "BNS 2023 / BNSS 2023 / BSA 2023 structured Q&A",
                "license": "Apache-2.0",
            },
        ],
        "cleaning_and_splitting": (
            "SC header boilerplate stripping; multi-window mining strictly grouped by MD5 case-ID hashing "
            "(80% train / 10% val / 10% test) for zero judgment leakage across splits; provision tags filtered to >=20 samples (cap 240)."
        ),
        "tokenizer": {
            "type": "Custom ByteLevel BPE trained strictly on train split",
            "vocab_size": tokenizer.get_vocab_size(),
            "path": str(tok_path),
        },
        "tasks": {
            "encoder_classify": {
                "total": len(capped_enc),
                "splits": enc_splits,
                "domains": dict(Counter(r["domain"] for r in capped_enc)),
                "num_provisions": len(valid_provs),
                "provisions": sorted(valid_provs),
            },
            "decoder_counter_arg": {"total": len(dec_rows), "splits": dec_splits},
            "seq2seq_issue_ratio_decision": {"total": len(s2s_rows), "splits": s2s_splits},
        },
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_all()
    print(json.dumps(info, indent=2))
