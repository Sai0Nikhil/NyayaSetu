"""Expand Trilingual Real-Human training pool with SC shards 4..6 (~1.2 GB -> ~2,700 extra real SC clips) for Stage-2 v3."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.build_trilingual_dataset import (  # noqa: E402
    MAX_TRAIN_DUR,
    MIN_DUR,
    _write_wav16k,
    expand_english_numbers_for_sravani,
)

V2_DIR = ROOT / "data" / "sravani_trilingual"
V3_DIR = ROOT / "data" / "sravani_trilingual_v3"
SC_WAV_DIR = V2_DIR / "wav" / "sc"


def main() -> None:
    V3_DIR.mkdir(parents=True, exist_ok=True)
    SC_WAV_DIR.mkdir(parents=True, exist_ok=True)

    base_train = [json.loads(l) for l in (V2_DIR / "train_manifest.json").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Collect held-out hearing IDs / texts so zero test/val leakage can enter train
    blocked_texts: set[str] = set()
    for fn in ("val_manifest.json", "test_sc_gold.json", "test_sc_disjoint.json", "test_bns_heldout.json"):
        p = V2_DIR / fn
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    blocked_texts.add(json.loads(l)["text"])

    repo = "kirandevraj/supreme-court-hearings-asr"
    extra_sc: list[dict] = []
    for shard_idx in (4, 5, 6):
        if len(extra_sc) >= 2700:
            break
        pq = hf_hub_download(repo, f"data/train-0000{shard_idx}-of-00009.parquet", repo_type="dataset")
        ds = load_dataset("parquet", data_files={"tr": pq}, split="tr").cast_column("audio", Audio(decode=False))
        for i, r in enumerate(ds):
            if len(extra_sc) >= 2700:
                break
            raw_t = r.get("text", "")
            if "[" in raw_t or "inaudible" in raw_t.lower():
                continue
            txt = expand_english_numbers_for_sravani(raw_t)
            if len(txt.split()) < 4 or txt in blocked_texts:
                continue
            wav = SC_WAV_DIR / f"sc_tr{shard_idx}_{i:05d}.wav"
            dur = _write_wav16k(r["audio"]["bytes"], wav)
            if MIN_DUR <= dur <= MAX_TRAIN_DUR:
                extra_sc.append(
                    {
                        "audio_filepath": str(wav),
                        "duration": dur,
                        "text": txt,
                        "lang": "en_sc",
                        "source": f"sc_hearings_train_{shard_idx}",
                        "hearing_id": r.get("hearing_id", ""),
                    }
                )

    combined = base_train + extra_sc
    random.Random(42).shuffle(combined)
    with (V3_DIR / "train_manifest.json").open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "v2_train_clips": len(base_train),
        "extra_sc_clips_shards_4_to_6": len(extra_sc),
        "v3_train_total_clips": len(combined),
        "v3_train_hours": round(sum(r["duration"] for r in combined) / 3600.0, 2),
    }
    (V3_DIR / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[V3 Expand DONE]:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
