"""Fast concurrent builder for 15-Year Supreme Court (2012–2026) SraVaani-v4 dataset."""

from __future__ import annotations

import asyncio
import json
import random
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import edge_tts
import soundfile as sf

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.build_trilingual_dataset import expand_english_numbers_for_sravani  # noqa: E402

V3_TRAIN = ROOT / "data" / "sravani_trilingual_v3" / "train_manifest.json"
V4_DATA = ROOT / "data" / "sravani_sc15y_v4"
V4_WAV = V4_DATA / "wav"
V4_TMP = V4_DATA / "_tmp_mp3"
VOICES = ("en-IN-NeerjaNeural", "en-IN-PrabhatNeural", "en-IN-NeerjaExpressiveNeural", "hi-IN-SwaraNeural")


def _clean_legal_utterance(raw: str) -> str:
    txt = re.sub(r"\bv\.\s+", "versus ", raw)
    txt = re.sub(r"\bOrs\.?\b", "others", txt, flags=re.I)
    txt = re.sub(r"\bAnr\.?\b", "another", txt, flags=re.I)
    txt = re.sub(r"\bPvt\.?\s*Ltd\.?\b", "private limited", txt, flags=re.I)
    txt = re.sub(r"[^A-Za-z0-9\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return expand_english_numbers_for_sravani(txt)


async def _build_async() -> None:
    V4_DATA.mkdir(parents=True, exist_ok=True)
    V4_WAV.mkdir(parents=True, exist_ok=True)
    V4_TMP.mkdir(parents=True, exist_ok=True)
    for old_w in V4_WAV.glob("*.wav"):
        old_w.unlink(missing_ok=True)

    conn = sqlite3.connect(ROOT / "data" / "cases" / "sc_cases.sqlite")
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT case_id, case_title, judgment_year, judge, sections_cited
        FROM cases
        WHERE court_level = 'supreme_court' AND judgment_year BETWEEN 2012 AND 2026
        ORDER BY judgment_year DESC, case_id ASC
        LIMIT 600
        """
    ).fetchall()
    conn.close()

    rng = random.Random(2026)
    picked = list(rows)
    rng.shuffle(picked)

    prompts: list[tuple[str, str]] = []
    seen: set[str] = set()
    for r in picked:
        title = str(r["case_title"] or "").strip()
        if not title or title.startswith("Supreme Court Ruling") or len(title) > 72:
            continue
        yr = r["judgment_year"] or 2024
        try:
            secs = json.loads(r["sections_cited"] or "[]")
        except ValueError:
            secs = []
        sec_str = secs[0] if secs else "Article 21 of the Constitution"
        templates = [
            f"Find Supreme Court judgment {title} decided in {yr} regarding {sec_str}",
            f"What did the Supreme Court hold in {title} under {sec_str}",
        ]
        if r["judge"] and len(str(r["judge"])) < 38:
            templates.append(f"Explain the ratio by Justice {r['judge']} in {title} {yr}")
        raw_sent = rng.choice(templates)
        norm_sent = _clean_legal_utterance(raw_sent)
        if 6 <= len(norm_sent.split()) <= 24 and norm_sent not in seen:
            seen.add(norm_sent)
            prompts.append((raw_sent, norm_sent))
        if len(prompts) >= 132:
            break

    sem = asyncio.Semaphore(8)

    async def _one(idx: int, spoken_raw: str, ref_norm: str) -> dict | None:
        voice = VOICES[idx % len(VOICES)]
        wav_p = V4_WAV / f"sc15y_{idx:04d}.wav"
        mp3_p = V4_TMP / f"sc15y_{idx:04d}.mp3"
        async with sem:
            try:
                comm = edge_tts.Communicate(spoken_raw, voice=voice, rate="+0%")
                await asyncio.wait_for(comm.save(str(mp3_p)), timeout=20.0)
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_p), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)],
                    check=True,
                )
                info = sf.info(str(wav_p))
                dur = round(float(info.frames) / float(info.samplerate), 3)
                if 1.0 <= dur <= 12.2:
                    return {
                        "audio_filepath": str(wav_p),
                        "duration": dur,
                        "text": ref_norm,
                        "lang": "en_sc15y",
                        "voice": voice,
                    }
            except Exception:
                return None
        return None

    results = await asyncio.gather(*[_one(i, raw_s, ref_s) for i, (raw_s, ref_s) in enumerate(prompts)])
    synth_rows = [r for r in results if r is not None]
    rng.shuffle(synth_rows)
    heldout = synth_rows[:24]
    sc_train = synth_rows[24:]

    v3_lines = [json.loads(l) for l in V3_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    combined = v3_lines + sc_train
    random.Random(15).shuffle(combined)

    (V4_DATA / "train_manifest.json").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n",
        encoding="utf-8",
    )
    (V4_DATA / "test_sc15y_heldout.json").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in heldout) + "\n",
        encoding="utf-8",
    )
    print(f"Built v4 dataset: +{len(sc_train)} SC-15Y train, {len(heldout)} heldout, total={len(combined)}", flush=True)


if __name__ == "__main__":
    asyncio.run(_build_async())
