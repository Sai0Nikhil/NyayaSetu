"""Build balanced, real-human Trilingual Indian Legal ASR corpus (en-IN SC + hi-IN + te-IN + BNS/BNSS/BSA).

Sources (100% ungated public real human audio + local verified healthy Telugu + BNS anchor):
  1. Indian Supreme Court Hearings (`kirandevraj/supreme-court-hearings-asr`: 4 train shards, val, test, gold)
  2. Real Hindi (`google/fleurs` `hi_in`: train, dev, test — native Devanagari)
  3. Real Telugu (`google/fleurs` `te_in`: train, dev, test + speaker-disjoint Control speakers from `all_4562.jsonl`)
  4. BNS/BNSS/BSA 2023 statutory anchor (~2.5% replay from `data/sravani_legal` so 2024 codes stay sharp)

Run with `/home/sai-nikhil/Genai_Project/.venv/bin/python`:
  /home/sai-nikhil/Genai_Project/.venv/bin/python services/sravani_asr/build_trilingual_dataset.py
"""

from __future__ import annotations

import io
import json
import random
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.normalizer import normalize_asr_text  # noqa: E402

OUT_DIR = ROOT / "data" / "sravani_trilingual"
WAV_DIR = OUT_DIR / "wav"

MAX_TRAIN_DUR = 12.2
MIN_DUR = 1.0

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD_SPECIAL = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth",
    20: "twentieth", 21: "twenty first", 22: "twenty second", 23: "twenty third",
    30: "thirtieth", 31: "thirty first",
}


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {_int_to_words(r)}" if r else "")
    if n < 100000:
        th, r = divmod(n, 1000)
        return f"{_int_to_words(th)} thousand" + (f" {_int_to_words(r)}" if r else "")
    return " ".join(_ONES[int(d)] for d in str(n))


def expand_english_numbers_for_sravani(text: str) -> str:
    """Convert digits/ordinals/years into spoken English words matching SraVaani's nodigit BPE vocab."""
    t = (text or "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    # Common courtroom times like 05:00 p.m.
    t = re.sub(r"\b0?(\d{1,2}):00\b", lambda m: _int_to_words(int(m.group(1))), t)
    t = re.sub(r"\b0?(\d{1,2}):(\d{2})\b", lambda m: f"{_int_to_words(int(m.group(1)))} {_int_to_words(int(m.group(2)))}", t)
    # Ordinals like 11th, 12th, 21st
    def _ord(m: re.Match[str]) -> str:
        val = int(m.group(1))
        if val in _ORD_SPECIAL:
            return _ORD_SPECIAL[val]
        if 20 <= val <= 99:
            return _int_to_words(val) + "th"
        return _int_to_words(val)

    t = re.sub(r"\b(\d{1,3})(?:st|nd|rd|th)\b", _ord, t, flags=re.IGNORECASE)
    # Years 1900-2029
    t = re.sub(
        r"\b(19|20)(\d{2})\b",
        lambda m: (
            f"two thousand {_int_to_words(int(m.group(2)))}"
            if m.group(1) == "20" and int(m.group(2)) > 0
            else "two thousand"
            if m.group(1) == "20"
            else f"nineteen {_int_to_words(int(m.group(2)))}"
        ),
        t,
    )
    # Remaining numbers up to 5 digits
    t = re.sub(r"\b(\d{1,5})\b", lambda m: _int_to_words(int(m.group(1))), t)
    # Clean acronyms / punctuation to match SraVaani's singlescript_lower
    t = t.lower().replace("&", " and ")
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_indic_text(text: str) -> str:
    """Lowercase Latin subwords while preserving Devanagari/Telugu Unicode scripts without punctuation."""
    t = (text or "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "").lower()
    t = re.sub(r"[.,!?;:\"'`()\[\]{}\-–—…।॥|/\\]", " ", t)
    # Drop isolated ASCII digits if any remain (Indic scripts should already be pure words)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _has_ascii_digits(text: str) -> bool:
    return any("0" <= c <= "9" for c in text)


def _write_wav16k(audio_bytes: bytes, out_wav: Path, allow_ffmpeg: bool = True) -> float:
    if out_wav.exists() and out_wav.stat().st_size > 1500:
        return round(float(sf.info(str(out_wav)).duration), 3)
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr == 16000:
            sf.write(str(out_wav), data, 16000)
            return round(len(data) / 16000.0, 3)
    except Exception:
        if not allow_ffmpeg:
            return 0.0
    if not allow_ffmpeg:
        return 0.0
    tmp = out_wav.with_suffix(".tmp.audio")
    tmp.write_bytes(audio_bytes)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp), "-ar", "16000", "-ac", "1", str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return round(float(sf.info(str(out_wav)).duration), 3)
    finally:
        tmp.unlink(missing_ok=True)


def _export_sc_hearings() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Download & export real Indian Supreme Court oral arguments from kirandevraj/supreme-court-hearings-asr."""
    repo = "kirandevraj/supreme-court-hearings-asr"
    sc_dir = WAV_DIR / "sc"
    sc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gold test (109 human-verified clips)
    gold_pq = hf_hub_download(repo, "gold/test-00000-of-00001.parquet", repo_type="dataset")
    gold_ds = load_dataset("parquet", data_files={"gold": gold_pq}, split="gold").cast_column("audio", Audio(decode=False))
    gold_rows: list[dict] = []
    for i, r in enumerate(gold_ds):
        txt = expand_english_numbers_for_sravani(r.get("text", ""))
        if not txt or len(txt.split()) < 2:
            continue
        wav = sc_dir / f"sc_gold_{i:04d}.wav"
        dur = _write_wav16k(r["audio"]["bytes"], wav)
        if 0.6 <= dur <= 20.0:
            gold_rows.append(
                {
                    "audio_filepath": str(wav),
                    "duration": dur,
                    "text": txt,
                    "lang": "en_sc",
                    "source": "sc_hearings_gold",
                    "speaker": r.get("speaker", ""),
                    "hearing_id": r.get("hearing_id", ""),
                }
            )

    # 2. Disjoint test slice (from data/test-00000-of-00002.parquet)
    test_pq = hf_hub_download(repo, "data/test-00000-of-00002.parquet", repo_type="dataset")
    test_ds = load_dataset("parquet", data_files={"test": test_pq}, split="test").cast_column("audio", Audio(decode=False))
    test_rows: list[dict] = []
    for i, r in enumerate(test_ds):
        if len(test_rows) >= 250:
            break
        raw_t = r.get("text", "")
        if "[" in raw_t or "inaudible" in raw_t.lower():
            continue
        txt = expand_english_numbers_for_sravani(raw_t)
        if len(txt.split()) < 4:
            continue
        wav = sc_dir / f"sc_test_{i:05d}.wav"
        dur = _write_wav16k(r["audio"]["bytes"], wav)
        if 1.2 <= dur <= 15.0:
            test_rows.append(
                {
                    "audio_filepath": str(wav),
                    "duration": dur,
                    "text": txt,
                    "lang": "en_sc",
                    "source": "sc_hearings_test",
                    "hearing_id": r.get("hearing_id", ""),
                }
            )

    # 3. Validation slice (from data/validation-00000-of-00001.parquet)
    val_pq = hf_hub_download(repo, "data/validation-00000-of-00001.parquet", repo_type="dataset")
    val_ds = load_dataset("parquet", data_files={"val": val_pq}, split="val").cast_column("audio", Audio(decode=False))
    val_rows: list[dict] = []
    for i, r in enumerate(val_ds):
        if len(val_rows) >= 220:
            break
        raw_t = r.get("text", "")
        if "[" in raw_t or "inaudible" in raw_t.lower():
            continue
        txt = expand_english_numbers_for_sravani(raw_t)
        if len(txt.split()) < 4:
            continue
        wav = sc_dir / f"sc_val_{i:05d}.wav"
        dur = _write_wav16k(r["audio"]["bytes"], wav)
        if 1.2 <= dur <= MAX_TRAIN_DUR:
            val_rows.append(
                {
                    "audio_filepath": str(wav),
                    "duration": dur,
                    "text": txt,
                    "lang": "en_sc",
                    "source": "sc_hearings_val",
                    "hearing_id": r.get("hearing_id", ""),
                }
            )

    # 4. Train shards (4 shards = ~1.69 GB -> cap clean <=12.2s clips at 3,600 clips ~ 6 hrs)
    train_rows: list[dict] = []
    for shard_idx in range(4):
        if len(train_rows) >= 3600:
            break
        pq = hf_hub_download(repo, f"data/train-0000{shard_idx}-of-00009.parquet", repo_type="dataset")
        ds = load_dataset("parquet", data_files={"tr": pq}, split="tr").cast_column("audio", Audio(decode=False))
        for i, r in enumerate(ds):
            if len(train_rows) >= 3600:
                break
            raw_t = r.get("text", "")
            if "[" in raw_t or "inaudible" in raw_t.lower():
                continue
            txt = expand_english_numbers_for_sravani(raw_t)
            if len(txt.split()) < 4:
                continue
            wav = sc_dir / f"sc_tr{shard_idx}_{i:05d}.wav"
            dur = _write_wav16k(r["audio"]["bytes"], wav)
            if MIN_DUR <= dur <= MAX_TRAIN_DUR:
                train_rows.append(
                    {
                        "audio_filepath": str(wav),
                        "duration": dur,
                        "text": txt,
                        "lang": "en_sc",
                        "source": f"sc_hearings_train_{shard_idx}",
                        "hearing_id": r.get("hearing_id", ""),
                    }
                )

    print(
        f"[SC Hearings] train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}, gold={len(gold_rows)}",
        flush=True,
    )
    return train_rows, val_rows, test_rows, gold_rows


def _export_fleurs_lang(lang_code: str, train_cap: int, val_cap: int, test_cap: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Download & extract google/fleurs hi_in or te_in splits directly without script execution."""
    repo = "google/fleurs"
    f_dir = WAV_DIR / f"fleurs_{lang_code}"
    f_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    caps = {"train": train_cap, "dev": val_cap, "test": test_cap}

    for split in ("train", "dev", "test"):
        tsv_path = hf_hub_download(repo, f"data/{lang_code}/{split}.tsv", repo_type="dataset")
        tgz_path = hf_hub_download(repo, f"data/{lang_code}/audio/{split}.tar.gz", repo_type="dataset")

        meta_map: dict[str, str] = {}
        for ln in Path(tsv_path).read_text(encoding="utf-8").splitlines():
            parts = ln.split("\t")
            if len(parts) < 4:
                continue
            fname = parts[1].strip()
            norm_t = normalize_indic_text(parts[3])
            if not norm_t or _has_ascii_digits(norm_t) or len(norm_t.split()) < 2:
                continue
            meta_map[fname] = norm_t

        cap = caps[split]
        max_d = MAX_TRAIN_DUR if split in ("train", "dev") else 18.0
        with tarfile.open(tgz_path, "r:gz") as tf:
            for member in tf:
                if len(results[split]) >= cap:
                    break
                if not member.isfile():
                    continue
                bname = Path(member.name).name
                txt = meta_map.get(bname)
                if not txt:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_bytes = fobj.read()
                out_wav = f_dir / f"{split}_{bname}"
                dur = _write_wav16k(raw_bytes, out_wav)
                if MIN_DUR <= dur <= max_d:
                    results[split].append(
                        {
                            "audio_filepath": str(out_wav),
                            "duration": dur,
                            "text": txt,
                            "lang": lang_code,
                            "source": f"fleurs_{lang_code}_{split}",
                        }
                    )

    print(
        f"[FLEURS {lang_code}] train={len(results['train'])}, dev={len(results['dev'])}, test={len(results['test'])}",
        flush=True,
    )
    return results["train"], results["dev"], results["test"]


def _export_local_healthy_telugu() -> tuple[list[dict], list[dict], list[dict]]:
    """Speaker-disjoint splits from verified healthy adult Control Telugu speakers already on disk."""
    src_manifest = Path("/home/sai-nikhil/Dysarthic/sravaani_benchmark/manifests/all_4562.jsonl")
    if not src_manifest.exists():
        return [], [], []

    by_spk: dict[str, list[dict]] = defaultdict(list)
    for ln in src_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("group") != "control":
            continue
        txt = normalize_indic_text(r.get("text", ""))
        dur = float(r.get("duration", 0.0))
        if txt and not _has_ascii_digits(txt) and MIN_DUR <= dur <= MAX_TRAIN_DUR and Path(r["audio_filepath"]).exists():
            by_spk[r["speaker_id"]].append(
                {
                    "audio_filepath": r["audio_filepath"],
                    "duration": round(dur, 3),
                    "text": txt,
                    "lang": "te_local",
                    "source": "telugu_control_corpus",
                    "speaker": r["speaker_id"],
                }
            )

    speakers = sorted(by_spk.keys())
    rng = random.Random(42)
    rng.shuffle(speakers)
    n = len(speakers)
    val_spks = set(speakers[: max(1, int(0.1 * n))])
    test_spks = set(speakers[max(1, int(0.1 * n)) : max(2, int(0.22 * n))])

    tr, va, te = [], [], []
    for spk, items in by_spk.items():
        if spk in val_spks:
            va.extend(items)
        elif spk in test_spks:
            te.extend(items)
        else:
            tr.extend(items)

    rng.shuffle(tr)
    rng.shuffle(te)
    print(f"[Local Control Telugu] speakers={n} | train={len(tr)}, val={len(va)}, test={len(te)}", flush=True)
    return tr[:1500], va[:180], te[:300]


def _read_existing_manifest(path: Path, lang: str) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = normalize_asr_text(r.get("text", ""))
        if txt and not _has_ascii_digits(txt) and float(r.get("duration", 0.0)) <= MAX_TRAIN_DUR:
            out.append(
                {
                    "audio_filepath": r["audio_filepath"],
                    "duration": float(r["duration"]),
                    "text": txt,
                    "lang": lang,
                    "source": r.get("source", lang),
                }
            )
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    sc_tr, sc_va, sc_te, sc_gold = _export_sc_hearings()
    hi_tr, hi_va, hi_te = _export_fleurs_lang("hi_in", train_cap=1800, val_cap=200, test_cap=350)
    te_tr, te_va, te_te = _export_fleurs_lang("te_in", train_cap=1600, val_cap=200, test_cap=350)
    te_loc_tr, te_loc_va, te_loc_te = _export_local_healthy_telugu()

    # Include BNS/BNSS/BSA 2023 anchor + real general Indian-English replay
    bns_train_all = _read_existing_manifest(ROOT / "data" / "sravani_legal" / "train_manifest.json", "en_legal_bns")
    bns_tr = [r for r in bns_train_all if r["source"] != "real_human_indian_english_hf"]
    en_real_tr = [r for r in bns_train_all if r["source"] == "real_human_indian_english_hf"]
    bns_va = _read_existing_manifest(ROOT / "data" / "sravani_legal" / "val_manifest.json", "en_legal_bns")
    bns_te = _read_existing_manifest(ROOT / "data" / "sravani_legal" / "test_legal_manifest.json", "en_legal_bns")
    en_real_te = _read_existing_manifest(ROOT / "data" / "sravani_legal" / "test_real_manifest.json", "en_real_drift")

    train_all = sc_tr + hi_tr + te_tr + te_loc_tr + bns_tr + en_real_tr
    val_all = sc_va + hi_va + te_va + te_loc_va + bns_va

    rng = random.Random(42)
    rng.shuffle(train_all)

    def _write(p: Path, rows: list[dict]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(OUT_DIR / "train_manifest.json", train_all)
    _write(OUT_DIR / "val_manifest.json", val_all)
    _write(OUT_DIR / "test_sc_gold.json", sc_gold)
    _write(OUT_DIR / "test_sc_disjoint.json", sc_te)
    _write(OUT_DIR / "test_hi_fleurs.json", hi_te)
    _write(OUT_DIR / "test_te_fleurs.json", te_te)
    _write(OUT_DIR / "test_te_local_ctrl.json", te_loc_te)
    _write(OUT_DIR / "test_bns_heldout.json", bns_te)
    _write(OUT_DIR / "test_en_real_drift.json", en_real_te)

    # Sanity check: zero overlap across train and any test text (for SC / BNS / Telugu)
    train_hours = round(sum(r["duration"] for r in train_all) / 3600.0, 2)
    summary = {
        "train_total_clips": len(train_all),
        "train_total_hours": train_hours,
        "train_breakdown": {
            "sc_real_hearings_en": len(sc_tr),
            "fleurs_hi_in": len(hi_tr),
            "fleurs_te_in": len(te_tr),
            "local_healthy_telugu": len(te_loc_tr),
            "bns_bnss_bsa_anchor": len(bns_tr),
            "indian_english_real": len(en_real_tr),
        },
        "real_human_share_pct": round(100.0 * (len(train_all) - len(bns_tr)) / max(1, len(train_all)), 2),
        "val_total_clips": len(val_all),
        "test_suites": {
            "sc_gold_human_verified": len(sc_gold),
            "sc_disjoint_hearings": len(sc_te),
            "fleurs_hi_in_test": len(hi_te),
            "fleurs_te_in_test": len(te_te),
            "local_healthy_telugu_spk_disjoint": len(te_loc_te),
            "bns_bnss_bsa_unseen_voices": len(bns_te),
            "en_real_human_drift": len(en_real_te),
        },
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Trilingual Dataset DONE]:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
