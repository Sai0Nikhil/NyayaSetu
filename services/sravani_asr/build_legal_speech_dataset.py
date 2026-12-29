"""Build zero-leakage Indian Legal Moot-Court speech dataset + Real-Human Indian-English drift split.

Uses:
  - NyayaSetu Indian-only legal corpus (Constitution, BNS/BNSS/BSA 2023, IPC/CrPC/IEA legacy, SC landmarks)
  - Multi-voice en-IN & hi-IN neural renders via edge-tts + ffmpeg 16kHz mono + acoustic perturbation
  - Disjoint utterance + unseen-voice held-out test split (zero train/test leakage)
  - Real human Indian-English speech from `theothertom/indian_english_audio_2` for acoustic regularization & drift guard

Run with `/home/sai-nikhil/Genai_Project/.venv/bin/python` (audio prep + edge-tts + datasets).
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.normalizer import normalize_asr_text

OUT_DIR = ROOT / "data" / "sravani_legal"
WAV_DIR = OUT_DIR / "wav"
RAW_DIR = OUT_DIR / "_tmp_mp3"

# Spoken Indian legal moot-court prompt bank (Constitution, BNS/BNSS/BSA 2023, IPC/CrPC/IEA, SC Landmarks, Writs, Maxims)
TRAIN_VAL_UTT_BANK: list[str] = [
    # Constitutional & Fundamental Rights
    "My Lord, under Article twenty one of the Constitution of India, the right to life and personal liberty includes informational privacy as affirmed in Justice K S Puttaswamy versus Union of India.",
    "May it please this Honourable Court, any state action restricting personal liberty must satisfy the triple test of legality, legitimate state aim, and proportionality under Article twenty one.",
    "Your Lordship, Maneka Gandhi versus Union of India established that procedure established by law under Article twenty one must be fair, just, and reasonable, not arbitrary.",
    "Under Article fourteen of the Constitution of India, any classification must rest on intelligible differentia having a rational nexus to the statutory object sought to be achieved.",
    "The impugned executive order suffers from manifest arbitrariness under Article fourteen as laid down in E P Royappa and Shayara Bano.",
    "Under Article nineteen clause one sub clause a, freedom of speech and expression may only be restricted on the exhaustive grounds enumerated in Article nineteen clause two.",
    "In Shreya Singhal versus Union of India, this Court struck down vague restrictions on online speech as overbroad and chilling under Article nineteen clause one sub clause a.",
    "In Anuradha Bhasin versus Union of India, indefinite internet suspension was held impermissible without periodic review and strict proportionality.",
    "Under Article thirty two of the Constitution, a citizen may directly approach the Supreme Court of India for enforcement of fundamental rights through appropriate writs.",
    "The High Court exercises plenary writ jurisdiction under Article two twenty six both for fundamental rights and for any other legal purpose.",
    "Under Article thirteen clause two, the State shall not make any law which takes away or abridges fundamental rights, and any such law is void to that extent.",
    "Article twenty clause one protects against ex post facto criminal legislation, while Article twenty clause two bars double jeopardy.",
    "Under Article twenty clause three, no person accused of an offence shall be compelled to be a witness against himself.",
    "Article twenty two requires that every arrested person be informed of the grounds of arrest and produced before the nearest magistrate within twenty four hours.",
    "In Kesavananda Bharati versus State of Kerala, a thirteen judge bench propounded the basic structure doctrine limiting the amending power under Article three sixty eight.",
    "Minerva Mills versus Union of India reaffirmed that judicial review and the harmony between fundamental rights and directive principles form part of the basic structure.",
    "In S R Bommai versus Union of India, secularism and federalism were recognized as inviolable features of the Constitution.",
    "In Navtej Singh Johar versus Union of India, constitutional morality prevailed over social morality to protect individual dignity and autonomy under Articles fourteen, fifteen, and twenty one.",
    "Indra Sawhney versus Union of India clarified that reservations under Article sixteen generally cannot breach the fifty percent ceiling absent extraordinary circumstances.",
    "A writ of habeas corpus commands the detaining authority to produce the corpus before the Court and justify lawful detention.",
    "A writ of certiorari quashes quasi judicial orders passed without jurisdiction or in violation of principles of natural justice.",
    "A writ of mandamus compels a public authority to perform a statutory duty which it has failed or refused to discharge.",
    "The doctrine of audi alteram partem mandates that no person shall be condemned unheard in judicial or administrative proceedings.",
    "Any subordinate legislation exceeding the parent enactment is ultra vires and void ab initio.",
    "Under the doctrine of stare decisis, the ratio decidendi of a larger bench of the Supreme Court binds all subordinate courts under Article one forty one.",
    "Distinguishing ratio decidendi from obiter dicta is essential when citing precedent before a Constitutional Bench.",
    # BNS / BNSS / BSA 2023 & IPC / CrPC / IEA Crosswalks
    "Because the alleged offence occurred after first July two thousand twenty four, prosecution is governed by the Bharatiya Nyaya Sanhita and the Bharatiya Nagarik Suraksha Sanhita.",
    "For offences committed prior to first July two thousand twenty four, the trial continues under the Indian Penal Code and the Code of Criminal Procedure.",
    "Under Section three sub section five of the Bharatiya Nyaya Sanhita, corresponding to Section thirty four of the Indian Penal Code, common intention creates joint criminal liability.",
    "Criminal conspiracy under Section sixty one of the Bharatiya Nyaya Sanhita replaces Section one twenty A and one twenty B of the Indian Penal Code.",
    "Section one zero zero and Section one zero one of the Bharatiya Nyaya Sanhita define culpable homicide and murder, incorporating the Virsa Singh bodily injury test.",
    "Section one zero three of the Bharatiya Nyaya Sanhita prescribes punishment for murder, with sub section two specifically addressing mob lynching.",
    "In Bachan Singh versus State of Punjab, the Supreme Court restricted the death penalty to the rarest of rare cases after weighing aggravating and mitigating circumstances.",
    "Under Section three eighteen of the Bharatiya Nyaya Sanhita, corresponding to Section four twenty of the Indian Penal Code, dishonest inducement from inception is necessary to prove cheating.",
    "Criminal breach of trust under Section three sixteen of the Bharatiya Nyaya Sanhita requires prior entrustment of property rather than initial deception.",
    "The essential elements of an offence require both actus reus and mens rea unless strict statutory liability is expressly enacted by Parliament.",
    "Under Section one seventy three of the Bharatiya Nagarik Suraksha Sanhita, corresponding to Section one fifty four of the Code of Criminal Procedure, registration of an FIR is mandatory for cognizable offences.",
    "Lalita Kumari versus Government of Uttar Pradesh held that police officers cannot refuse to register an FIR when information discloses a cognizable offence.",
    "Under Section thirty five of the Bharatiya Nagarik Suraksha Sanhita, formerly Section forty one A of the Code of Criminal Procedure, notice of appearance must precede arrest for offences punishable up to seven years.",
    "Arnesh Kumar versus State of Bihar mandates strict compliance with arrest checklists to prevent mechanical and unnecessary detention.",
    "Under Section four eighty two of the Bharatiya Nagarik Suraksha Sanhita, formerly Section four thirty eight of the Code of Criminal Procedure, anticipatory bail protects against motivated arrest.",
    "Sushila Aggarwal versus State of NCT of Delhi ruled that anticipatory bail need not ordinarily be limited to a fixed temporal period.",
    "Under Section five twenty eight of the Bharatiya Nagarik Suraksha Sanhita, preserving inherent powers formerly under Section four eighty two of the Code of Criminal Procedure, the High Court may quash abuse of process.",
    "In State of Haryana versus Bhajan Lal, the Supreme Court enumerated illustrative categories where quashing of criminal proceedings is warranted.",
    "Under Section sixty three of the Bharatiya Sakshya Adhiniyam, replacing Section sixty five B of the Indian Evidence Act, admissibility of electronic records requires a mandatory hash certificate.",
    "Arjun Panditrao Khotkar versus Kailash Kushanrao Gorantyal clarified that certificate compliance is a condition precedent for secondary electronic evidence.",
    "Under Section twenty three of the Bharatiya Sakshya Adhiniyam, custodial confessions to a police officer are inadmissible save for discovery of a distinct fact.",
    "Res judicata bars re litigation of an issue directly and substantially decided between the same parties by a court of competent jurisdiction.",
    "The petitioner lacks locus standi unless public interest litigation is bona fide and invokes genuine constitutional injury.",
    "Prima facie, the charge sheet discloses no ingredient of dishonest inducement at the time of transaction, warranting quashing under Section five twenty eight BNSS.",
    # Oral Moot Advocacy / Counsel Submissions
    "Your Lordships, with utmost respect, the respondent conflates mere breach of contract with criminal cheating under Section three eighteen BNS.",
    "Counsel submits that bail is the rule and jail is the exception where investigation relies purely on documentary and electronic records.",
    "May I invite Your Lordships attention to paragraph forty two of the judgment in Justice K S Puttaswamy regarding informational self determination.",
    "The prosecution failed to establish chain of custody or submit the mandatory Section sixty three BSA certificate for the seized server logs.",
    "If it pleases the Bench, our alternative submission is that even on admitted facts, culpable homicide does not amount to murder under Section one zero one BNS.",
    "The learned trial magistrate ignored the Arnesh Kumar guidelines while remanding the accused without recording independent satisfaction.",
    "Under BNSS Section one ninety three, supplementary investigation cannot be used as a pretext to defeat statutory default bail.",
    "We humbly pray that this Honourable High Court allow the petition and quash the FIR as an abuse of criminal process.",
    "The distinction between freedom of speech under Article nineteen clause one a and incitement to violence under clause two is dispositive here.",
    "Without proof of mens rea and common intention under Section three sub section five BNS, vicarious criminal liability cannot be fastened.",
]

# Completely UNSEEN held-out utterances for rigorous test evaluation (never appear in train or val!)
HELD_OUT_LEGAL_TEST_BANK: list[str] = [
    "My Lord, the impugned detention order violates Article twenty one and Article twenty two because grounds of arrest were never supplied in writing.",
    "In Justice K S Puttaswamy versus Union of India, informational privacy was anchored in human dignity under Article twenty one of the Constitution of India.",
    "The petitioner seeks quashing of the criminal complaint under Section five twenty eight of the Bharatiya Nagarik Suraksha Sanhita, corresponding to Section four eighty two CrPC.",
    "Under Section sixty three of the Bharatiya Sakshya Adhiniyam, electronic WhatsApp transcripts without a valid certificate are inadmissible under Arjun Panditrao.",
    "Your Lordship, Kesavananda Bharati versus State of Kerala bars Parliament from abrogating judicial review through any constitutional amendment.",
    "Following Lalita Kumari, the station house officer had no discretion to conduct a roving preliminary inquiry once a cognizable offence was disclosed under Section one seventy three BNSS.",
    "The arresting officer bypassed notice of appearance under Section thirty five of the Bharatiya Nagarik Suraksha Sanhita in flagrant violation of Arnesh Kumar versus State of Bihar.",
    "Under Section four eighty two of the Bharatiya Nagarik Suraksha Sanhita, the High Court may grant anticipatory bail following Sushila Aggarwal.",
    "Because the disputed transaction occurred in December two thousand twenty four, the charge must be framed under Section three eighteen of the Bharatiya Nyaya Sanhita, not Section four twenty IPC.",
    "Counsel submits that Maneka Gandhi versus Union of India infused substantive due process into Article twenty one alongside Articles fourteen and nineteen.",
    "In Shreya Singhal versus Union of India, vagueness in criminalizing speech violated both Article nineteen clause one a and Article fourteen.",
    "Under Anuradha Bhasin versus Union of India, restrictions on telecom and internet services must satisfy the proportionality standard laid down in Puttaswamy.",
    "The death sentence imposed by the sessions court disregards Bachan Singh versus State of Punjab because mitigating circumstances were never weighed.",
    "Under Section one zero three of the Bharatiya Nyaya Sanhita, the prosecution must prove intention or Virsa Singh sufficiency of bodily injury beyond reasonable doubt.",
    "Navtej Singh Johar versus Union of India held that privacy, dignity, and equality under Articles fourteen and twenty one protect consensual autonomy.",
    "In Minerva Mills versus Union of India, limited amending power itself was declared an essential feature of the basic structure.",
    "Indra Sawhney versus Union of India reaffirmed that equality under Article fourteen and Article sixteen demands exclusion of the creamy layer.",
    "A writ of certiorari lies under Article two twenty six where a tribunal acts in breach of audi alteram partem and natural justice.",
    "Without proving mens rea at the inception of the agreement, civil commercial default cannot be prosecuted under the Bharatiya Nyaya Sanhita.",
    "Your Honour, the respondent relies on obiter dicta while ignoring the binding ratio decidendi of the five judge Constitution Bench.",
    "The subordinate rule is ultra vires Article thirteen clause two and Article fourteen of the Constitution of India.",
    "We pray for a writ of habeas corpus directing immediate release from preventive detention for non compliance with statutory safeguards.",
    "The High Court dismissed the plea on threshold locus standi without examining the prima facie violation of Article twenty one.",
    "Since the alleged defamation occurred prior to first July two thousand twenty four, Section four ninety nine of the Indian Penal Code governs over Section three fifty six BNS.",
    "Under Section sixty one of the Bharatiya Nyaya Sanhita, mere association without proof of agreement does not constitute criminal conspiracy.",
    "Res judicata applies to writ petitions under Article two twenty six when the same constitutional challenge was adjudicated on merits earlier.",
    "Counsel invokes the writ of mandamus to compel compliance with statutory timelines under the Bharatiya Nagarik Suraksha Sanhita.",
    "Under Section twenty three of the Bharatiya Sakshya Adhiniyam, no part of a custodial statement except actual discovery of physical fact is admissible.",
    "Proportionality requires that the state adopt the least intrusive measure capable of achieving a legitimate constitutional objective.",
    "Your Lordships, Section one seven three BNSS zero FIR jurisdiction allows immediate registration regardless of territorial police station limits.",
    "Under Article twenty clause three, compelling an accused to disclose a device password raises serious self incrimination concerns.",
    "The trial court failed to separate counsel submissions from the court ratio decidendi when invoking precedent under Article one forty one.",
    "In S R Bommai versus Union of India, proclamation under Article three fifty six was held subject to substantive judicial review.",
    "Strict scrutiny under Article fourteen invalidates arbitrary classifications lacking rational nexus to public welfare.",
    "The prosecution cited IPC Section three zero two despite an offence date in August two thousand twenty four, misapplying the Bharatiya Nyaya Sanhita.",
    "Under Article thirty two, the Supreme Court acts as sentinel on the qui vive for enforcement of fundamental freedoms.",
    "Electronic CCTV footage requires strict hash verification under Section sixty three BSA to prevent tampering.",
    "Bail cancellation requires supervening circumstances rather than mechanical re appreciation of merits under Sushila Aggarwal.",
    "The impugned takedown direction violates Shreya Singhal procedural safeguards and Article nineteen clause one a.",
    "In absence of common intention under Section three sub section five BNS, mere presence at the scene cannot sustain conviction.",
]


_NUM_WORDS_0_19 = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
_NUM_WORDS_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _int_to_spoken(n: int) -> str:
    if n < 20:
        return _NUM_WORDS_0_19[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _NUM_WORDS_TENS[t] + (f" {_NUM_WORDS_0_19[o]}" if o else "")
    if n < 1000:
        h, rem = divmod(n, 100)
        if rem == 0:
            return f"{_NUM_WORDS_0_19[h]} hundred"
        if rem < 10:
            return f"{_NUM_WORDS_0_19[h]} zero {_NUM_WORDS_0_19[rem]}"
        return f"{_NUM_WORDS_0_19[h]} {_int_to_spoken(rem)}"
    return " ".join(_NUM_WORDS_0_19[int(d)] for d in str(n))


def _speakable_corpus_line(text: str) -> str:
    """Convert short legal corpus lines (bare acts / QA) into unambiguous spoken Indian legal sentences."""
    t = re.sub(r"\([^)]*\)", " ", text)
    t = t.replace("Section ", "Section ").replace("Article ", "Article ")
    t = re.sub(r"\b(\d{1,3})\b", lambda m: _int_to_spoken(int(m.group(1))), t)
    t = re.sub(r"\b2023\b", "two thousand twenty three", t)
    t = re.sub(r"\b2024\b", "two thousand twenty four", t)
    t = re.sub(r"\b1860\b", "eighteen sixty", t)
    t = re.sub(r"\b1872\b", "eighteen seventy two", t)
    t = re.sub(r"\b1973\b", "nineteen seventy three", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _mine_corpus_utterances() -> list[str]:
    """Extract clean, high-signal Indian legal sentences from NyayaSetu bare acts, QA, judgments, and Module 4."""
    extra: list[str] = []
    # Bare acts
    for fn in ["constitution_key_articles.json", "bns_bnss_bsa_2023.json", "ipc_crpc_iea_legacy.json"]:
        p = ROOT / "data" / "corpus" / "bare_acts" / fn
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for sec in data.get("sections", []):
            heading = sec.get("heading", "").strip()
            ref = sec.get("citation_ref", "").strip()
            body = re.sub(r"^\(\d+\)\s*", "", sec.get("text", "").split(".")[0].strip())
            if ref and heading and body and len(body) < 170:
                sent = f"Under {ref}, dealing with {heading}, {body}."
                extra.append(_speakable_corpus_line(sent))

    # QA records (strip trailing [Source: ...] bracket tags)
    qa_path = ROOT / "data" / "corpus" / "qa_records" / "bns_bnss_bsa_qa.csv"
    if qa_path.exists():
        with qa_path.open(encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if idx >= 60:
                    break
                ans = re.sub(r"\[Source:[^\]]+\]", "", row.get("answer") or "").strip()
                first_sent = ans.split(".")[0].strip()
                if 35 <= len(first_sent) <= 170:
                    extra.append(_speakable_corpus_line(first_sent))

    # SC landmark judgments (.txt)
    jdir = ROOT / "data" / "corpus" / "judgments"
    if jdir.exists():
        for jp in sorted(jdir.glob("*.txt")):
            txt = jp.read_text(encoding="utf-8", errors="ignore")
            for sent in re.split(r"(?<=[.!?])\s+", txt):
                sent = re.sub(r"\s+", " ", sent).strip()
                if 45 <= len(sent) <= 165 and any(
                    k in sent.lower()
                    for k in ["article", "section", "constitution", "court", "privacy", "bail", "liberty", "bns", "bnss", "bsa", "ipc", "crpc"]
                ):
                    extra.append(_speakable_corpus_line(sent))
                    if len(extra) > 140:
                        break

    # Module 4 student moot arguments (train split ONLY — zero test leakage!)
    m4_train = ROOT / "data" / "module4" / "train.jsonl"
    if m4_train.exists():
        for idx, ln in enumerate(m4_train.read_text(encoding="utf-8").splitlines()):
            if idx >= 40 or not ln.strip():
                break
            obj = json.loads(ln)
            arg = (obj.get("argument") or "").split(".")[0].strip()
            if 40 <= len(arg) <= 165:
                extra.append(_speakable_corpus_line(arg))

    # Deduplicate by normalized text & ensure no overlap with held-out test bank
    held_norms = {normalize_asr_text(x) for x in HELD_OUT_LEGAL_TEST_BANK}
    seen: set[str] = set()
    clean: list[str] = []
    for item in extra:
        norm = normalize_asr_text(item)
        wc = len(norm.split())
        if norm and norm not in seen and norm not in held_norms and 7 <= wc <= 34:
            seen.add(norm)
            clean.append(item)
    return clean[:120]


async def _synth_clip(
    sem: asyncio.Semaphore,
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    mp3_path: Path,
    wav_path: Path,
    augment_mode: str = "clean",
) -> float:
    if wav_path.exists() and wav_path.stat().st_size > 2000:
        return round(float(sf.info(str(wav_path)).duration), 3)

    tts_text = re.sub(r"[^A-Za-z0-9 ,.\-']", " ", text)
    tts_text = re.sub(r"\s+", " ", tts_text).strip()
    if not tts_text:
        return 0.0

    voices_to_try = [voice, "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"]
    ok = False
    async with sem:
        for attempt in range(5):
            v = voices_to_try[min(attempt, len(voices_to_try) - 1)]
            try:
                comm = edge_tts.Communicate(text=tts_text, voice=v, rate=rate, pitch=pitch)
                await comm.save(str(mp3_path))
                ok = True
                await asyncio.sleep(0.18)
                break
            except Exception:
                await asyncio.sleep(1.0 * (attempt + 1))

    if not ok or not mp3_path.exists() or mp3_path.stat().st_size < 500:
        return 0.0

    cmd = ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "16000", "-ac", "1"]
    if augment_mode == "room_mic":
        # Simulate courtroom / laptop microphone slight bandpass
        cmd += ["-af", "highpass=f=120,lowpass=f=6800"]
    cmd.append(str(wav_path))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if augment_mode == "room_mic":
        rng = np.random.default_rng(abs(hash(wav_path.name)) % (2**32))
        rms = float(np.sqrt(np.mean(audio**2)) + 1e-8)
        noise_std = rms * 0.035  # ~29 dB SNR realistic courtroom room floor
        audio = np.clip(audio + rng.normal(0.0, noise_std, size=audio.shape).astype(np.float32), -0.99, 0.99)
        sf.write(str(wav_path), audio, sr)
    return round(len(audio) / float(sr), 3)


def _export_real_human_indian_english() -> tuple[list[dict], list[dict]]:
    """Export real human Indian-English audio from theothertom/indian_english_audio_2 via HF cache."""
    from datasets import Audio, load_dataset

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for split_name, bucket in [("train", train_rows), ("validation", val_rows)]:
        ds = load_dataset("theothertom/indian_english_audio_2", split=split_name).cast_column(
            "audio", Audio(decode=False)
        )
        for i, row in enumerate(ds):
            raw_bytes = row["audio"].get("bytes")
            txt = normalize_asr_text(row.get("text", ""))
            if not raw_bytes or len(txt.split()) < 3:
                continue
            wav_path = WAV_DIR / f"real_{split_name}_{i:03d}.wav"
            if wav_path.exists() and wav_path.stat().st_size > 2000:
                dur = round(float(sf.info(str(wav_path)).duration), 3)
            else:
                data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                if sr != 16000:
                    tmp_wav = RAW_DIR / f"real_{split_name}_{i:03d}_orig.wav"
                    sf.write(str(tmp_wav), data, sr)
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(tmp_wav), "-ar", "16000", "-ac", "1", str(wav_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    data, sr = sf.read(str(wav_path), dtype="float32")
                else:
                    sf.write(str(wav_path), data, 16000)
                dur = round(len(data) / 16000.0, 3)
            if 0.6 <= dur <= 18.0:
                bucket.append(
                    {
                        "audio_filepath": str(wav_path),
                        "duration": dur,
                        "text": txt,
                        "raw_text": row.get("text", ""),
                        "source": "real_human_indian_english_hf",
                        "voice": f"human_{split_name}",
                    }
                )
    return train_rows, val_rows


async def main() -> None:
    import hashlib

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    extra_corpus = _mine_corpus_utterances()
    all_tv_texts = list(TRAIN_VAL_UTT_BANK) + extra_corpus
    held_norms = {normalize_asr_text(x) for x in HELD_OUT_LEGAL_TEST_BANK}
    dedup_tv: list[str] = []
    seen_tv: set[str] = set()
    for t in all_tv_texts:
        n = normalize_asr_text(t)
        if n and n not in seen_tv and n not in held_norms:
            seen_tv.add(n)
            dedup_tv.append(t)

    rng.shuffle(dedup_tv)
    val_count = 28
    val_texts = dedup_tv[:val_count]
    train_texts = dedup_tv[val_count:]

    print(
        f"[Dataset] Unique legal utterances -> train={len(train_texts)}, val={len(val_texts)}, heldout_test={len(HELD_OUT_LEGAL_TEST_BANK)}",
        flush=True,
    )

    sem = asyncio.Semaphore(2)
    tasks = []
    records_meta = []

    def _hashed_paths(split: str, txt: str, voice: str, rate: str, pitch: str, aug: str) -> tuple[Path, Path]:
        key = hashlib.sha1(f"{split}|{txt}|{voice}|{rate}|{pitch}|{aug}".encode()).hexdigest()[:12]
        return RAW_DIR / f"{split}_{key}.mp3", WAV_DIR / f"{split}_{key}.wav"

    # 1. Train renders: 2 diverse en-IN renders per utterance
    train_profiles = [
        ("en-IN-NeerjaNeural", "+0%", "+0Hz", "clean"),
        ("en-IN-PrabhatNeural", "-6%", "-2Hz", "clean"),
        ("en-IN-NeerjaNeural", "+8%", "+2Hz", "room_mic"),
        ("en-IN-PrabhatNeural", "+6%", "+0Hz", "room_mic"),
    ]
    for idx, txt in enumerate(train_texts):
        p1 = train_profiles[idx % len(train_profiles)]
        p2 = train_profiles[(idx + 2) % len(train_profiles)]
        for voice, rate, pitch, aug in [p1, p2]:
            mp3, wav = _hashed_paths("train", txt, voice, rate, pitch, aug)
            tasks.append(_synth_clip(sem, txt, voice, rate, pitch, mp3, wav, aug))
            records_meta.append(("train", wav, txt, voice, aug))

    # 2. Val renders (unseen legal sentences, alternating voices)
    for idx, txt in enumerate(val_texts):
        voice = "en-IN-NeerjaNeural" if idx % 2 == 0 else "en-IN-PrabhatNeural"
        mp3, wav = _hashed_paths("val", txt, voice, "+0%", "+0Hz", "clean")
        tasks.append(_synth_clip(sem, txt, voice, "+0%", "+0Hz", mp3, wav, "clean"))
        records_meta.append(("val", wav, txt, voice, "clean"))

    # 3. Held-out Test renders: UNSEEN utterances AND UNSEEN voices (NeerjaExpressive + hi-IN-Swara!)
    test_profiles = [
        ("en-IN-NeerjaExpressiveNeural", "+0%", "+0Hz", "clean"),
        ("en-IN-NeerjaExpressiveNeural", "+8%", "-2Hz", "room_mic"),
        ("hi-IN-SwaraNeural", "-4%", "+0Hz", "clean"),
        ("en-IN-NeerjaExpressiveNeural", "-6%", "+2Hz", "room_mic"),
    ]
    for idx, txt in enumerate(HELD_OUT_LEGAL_TEST_BANK):
        voice, rate, pitch, aug = test_profiles[idx % len(test_profiles)]
        mp3, wav = _hashed_paths("test", txt, voice, rate, pitch, aug)
        tasks.append(_synth_clip(sem, txt, voice, rate, pitch, mp3, wav, aug))
        records_meta.append(("test_legal", wav, txt, voice, aug))

    print(f"[Dataset] Synthesizing {len(tasks)} multi-voice Indian legal WAV clips via edge-tts + ffmpeg...", flush=True)
    durations = await asyncio.gather(*tasks)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test_legal": []}
    for (split_name, wav, raw_txt, voice, aug), dur in zip(records_meta, durations):
        norm_txt = normalize_asr_text(raw_txt)
        if 0.6 <= dur <= 20.0 and norm_txt:
            splits[split_name].append(
                {
                    "audio_filepath": str(wav),
                    "duration": dur,
                    "text": norm_txt,
                    "raw_text": raw_txt,
                    "source": "nyayasetu_indian_legal_tts",
                    "voice": voice,
                    "augment": aug,
                }
            )

    # 4. Real human Indian-English acoustic regularizer & drift guard
    real_train, real_val = _export_real_human_indian_english()
    train_combined = splits["train"] + real_train
    rng.shuffle(train_combined)

    def _write_manifest(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_manifest(OUT_DIR / "train_manifest.json", train_combined)
    _write_manifest(OUT_DIR / "val_manifest.json", splits["val"])
    _write_manifest(OUT_DIR / "test_legal_manifest.json", splits["test_legal"])
    _write_manifest(OUT_DIR / "test_real_manifest.json", real_val)

    # Clean up temporary mp3 files
    for p in RAW_DIR.glob("*"):
        p.unlink(missing_ok=True)
    RAW_DIR.rmdir()

    summary = {
        "train_total_clips": len(train_combined),
        "train_legal_clips": len(splits["train"]),
        "train_real_human_clips": len(real_train),
        "train_unique_legal_utterances": len(train_texts),
        "val_legal_clips": len(splits["val"]),
        "test_legal_heldout_clips": len(splits["test_legal"]),
        "test_real_human_drift_clips": len(real_val),
        "train_hours": round(sum(r["duration"] for r in train_combined) / 3600.0, 3),
        "test_legal_minutes": round(sum(r["duration"] for r in splits["test_legal"]) / 60.0, 2),
        "heldout_test_voices": sorted({r["voice"] for r in splits["test_legal"]}),
        "zero_text_overlap_verified": len(
            {r["text"] for r in train_combined} & {r["text"] for r in splits["test_legal"]}
        ) == 0,
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Dataset] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
