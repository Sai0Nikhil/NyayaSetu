"""Stage-3 SraVaani-Legal-IN-v4: Adapt SraVaani-Legal-IN-v3 on clean 15-Year Supreme Court (2012–2026) vocabulary.

Synthesizes multi-speaker Indian-accented clips from real 2012–2026 SC case titles, INSC neutral
citations, Judge names, and BNS/BNSS/BSA statutory holdings in `data/cases/sc_cases.sqlite`,
mixed with real-human SC hearings + Hindi + Telugu replay from `data/sravani_trilingual_v3`,
then evaluates across all 7 held-out benchmarks + a new held-out `sc_15y_heldout` benchmark.

Run inside NeMo venv (after freeing GPU from serve_sravani.py):
  /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/train_sc15y_v4.py
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import lightning.pytorch as pl
import soundfile as sf
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf, open_dict

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.build_trilingual_dataset import expand_english_numbers_for_sravani  # noqa: E402
from services.sravani_asr.train_trilingual import (  # noqa: E402
    FreezeEncoderBNCallback,
    ValProgressPrinter,
    _patch_numba_tdt_minmax,
    _read_manifest,
    evaluate_suites,
)
from services.sravani_asr.train_v3_stage2 import _eval_beam  # noqa: E402

V3_CKPT = ROOT / "models" / "sravani_trilingual_v3" / "SraVaani-Legal-IN-v3.nemo"
V2_DATA = ROOT / "data" / "sravani_trilingual"
V3_DATA = ROOT / "data" / "sravani_trilingual_v3"
V4_DATA = ROOT / "data" / "sravani_sc15y_v4"
V4_WAV = V4_DATA / "wav"
V4_TMP = V4_DATA / "_tmp_mp3"
MODEL_DIR = ROOT / "models" / "sravani_sc15y_v4"
CKPT_DIR = MODEL_DIR / "pl_ckpts"
OUT_NEMO = MODEL_DIR / "SraVaani-Legal-IN-v4.nemo"
REPORT_PATH = MODEL_DIR / "eval_report.json"

VOICES = ("en-IN-NeerjaNeural", "en-IN-PrabhatNeural", "en-IN-NeerjaExpressiveNeural", "hi-IN-SwaraNeural")
EDGE_PY = str(ROOT / ".venv" / "bin" / "python")


def _synth_clip_sync(text: str, voice: str, out_wav: Path, tmp_mp3: Path) -> float:
    subprocess.run(
        [EDGE_PY, "-m", "edge_tts", "--voice", voice, "--text", text, "--write-media", str(tmp_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_mp3), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
    )
    info = sf.info(str(out_wav))
    return round(float(info.frames) / float(info.samplerate), 3)


def _clean_legal_utterance(raw: str) -> str:
    txt = re.sub(r"\bv\.\s+", "versus ", raw)
    txt = re.sub(r"\bOrs\.?\b", "others", txt, flags=re.I)
    txt = re.sub(r"\bAnr\.?\b", "another", txt, flags=re.I)
    txt = re.sub(r"\bPvt\.?\s*Ltd\.?\b", "private limited", txt, flags=re.I)
    txt = re.sub(r"[^A-Za-z0-9\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return expand_english_numbers_for_sravani(txt)


def _build_sc15y_audio_dataset() -> tuple[Path, Path]:
    V4_DATA.mkdir(parents=True, exist_ok=True)
    V4_WAV.mkdir(parents=True, exist_ok=True)
    V4_TMP.mkdir(parents=True, exist_ok=True)

    train_out = V4_DATA / "train_manifest.json"
    heldout_out = V4_DATA / "test_sc15y_heldout.json"

    if train_out.exists() and heldout_out.exists() and len(list(V4_WAV.glob("*.wav"))) >= 100:
        print(f"[SraVaani-v4] Reusing cached {V4_DATA}", flush=True)
        return train_out, heldout_out

    db_path = ROOT / "data" / "cases" / "sc_cases.sqlite"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT case_title, file_number, judgment_year, judge, sections_cited
        FROM cases
        WHERE court_level = 'supreme_court' AND judgment_year BETWEEN 2012 AND 2026
        ORDER BY RANDOM()
        LIMIT 260
        """
    ).fetchall()
    conn.close()

    prompts: list[str] = []
    seen: set[str] = set()
    for r in rows:
        title = str(r["case_title"] or "").strip()
        if not title or title.startswith("Supreme Court Ruling") or len(title) > 75:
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
        if r["judge"] and len(str(r["judge"])) < 40:
            templates.append(f"Explain the ratio by Justice {r['judge']} in {title} {yr}")
        raw_sent = random.Random(title).choice(templates)
        norm_sent = _clean_legal_utterance(raw_sent)
        if 6 <= len(norm_sent.split()) <= 24 and norm_sent not in seen:
            seen.add(norm_sent)
            prompts.append((raw_sent, norm_sent))
        if len(prompts) >= 180:
            break

    synth_rows: list[dict] = []
    for idx, (spoken_raw, ref_norm) in enumerate(prompts):
        voice = VOICES[idx % len(VOICES)]
        wav_p = V4_WAV / f"sc15y_{idx:04d}.wav"
        mp3_p = V4_TMP / f"sc15y_{idx:04d}.mp3"
        if not wav_p.exists():
            try:
                dur = _synth_clip_sync(spoken_raw, voice, wav_p, mp3_p)
            except Exception:
                continue
        else:
            info = sf.info(str(wav_p))
            dur = round(float(info.frames) / float(info.samplerate), 3)
        if 1.0 <= dur <= 12.2:
            synth_rows.append(
                {
                    "audio_filepath": str(wav_p),
                    "duration": dur,
                    "text": ref_norm,
                    "lang": "en_sc15y",
                    "voice": voice,
                }
            )
    random.Random(2026).shuffle(synth_rows)
    heldout = synth_rows[:24]
    sc_train = synth_rows[24:]

    v3_train = _read_manifest(V3_DATA / "train_manifest.json")
    # Keep 100% real-speech replay alongside 15-year SC vocabulary pack
    combined = v3_train + sc_train
    random.Random(15).shuffle(combined)

    train_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")
    heldout_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in heldout) + "\n", encoding="utf-8")
    print(f"[SraVaani-v4] Built dataset: +{len(sc_train)} SC-15Y train clips, {len(heldout)} heldout, total={len(combined)}", flush=True)
    return train_out, heldout_out


def main() -> None:
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nl

    nl.setLevel(logging.ERROR)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _patch_numba_tdt_minmax()

    train_manifest, sc15y_heldout = _build_sc15y_audio_dataset()
    val_manifest = V2_DATA / "val_manifest.json"
    train_rows = _read_manifest(train_manifest)
    val_rows = _read_manifest(val_manifest)

    suites = {
        "sc_gold": (_read_manifest(V2_DATA / "test_sc_gold.json"), False),
        "sc_15y_heldout": (_read_manifest(sc15y_heldout), False),
        "hi_fleurs": (_read_manifest(V2_DATA / "test_hi_fleurs.json"), True),
        "te_fleurs": (_read_manifest(V2_DATA / "test_te_fleurs.json"), True),
        "te_local_ctrl": (_read_manifest(V2_DATA / "test_te_local_ctrl.json"), True),
        "bns_heldout": (_read_manifest(V2_DATA / "test_bns_heldout.json"), False),
        "en_real_drift": (_read_manifest(V2_DATA / "test_en_real_drift.json"), False),
    }

    print(f"[SraVaani-v4] Warm-starting from {V3_CKPT.name} | Train={len(train_rows)}, Val={len(val_rows)}", flush=True)
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(V3_CKPT), map_location="cpu")

    # Fine-tune top 3 Conformer blocks (14..16) + decoder + joint + ctc_decoder; keep BatchNorm frozen
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for idx in range(14, len(model.encoder.layers)):
        for p in model.encoder.layers[idx].parameters():
            p.requires_grad_(True)
    for mod in model.encoder.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
    for sub in [model.decoder, model.joint, model.ctc_decoder]:
        for p in sub.parameters():
            p.requires_grad_(True)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    total_opt_steps = int(os.getenv("SRAVANI_V4_MAX_STEPS", "200"))
    print(f"[SraVaani-v4] Trainable: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M | steps={total_opt_steps}", flush=True)

    with open_dict(model.cfg):
        model.cfg.joint.fused_batch_size = 1
        model.cfg.train_ds.manifest_filepath = str(train_manifest)
        model.cfg.train_ds.batch_size = 1
        model.cfg.train_ds.num_workers = 0
        model.cfg.train_ds.pin_memory = False
        model.cfg.train_ds.is_tarred = False
        model.cfg.train_ds.max_duration = 12.5
        model.cfg.train_ds.min_duration = 0.8

        model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        model.cfg.validation_ds.batch_size = 2
        model.cfg.validation_ds.num_workers = 0
        model.cfg.validation_ds.pin_memory = False
        model.cfg.validation_ds.is_tarred = False
        model.cfg.validation_ds.max_duration = 12.5
        model.cfg.validation_ds.min_duration = 0.8

        model.cfg.optim = OmegaConf.create(
            {
                "name": "adamw",
                "lr": 1.0e-5,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-4,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": min(24, max(8, total_opt_steps // 10)),
                    "max_steps": total_opt_steps,
                    "min_lr": 1e-6,
                },
            }
        )

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(CKPT_DIR),
        filename="sravani-v4-{epoch:02d}-{step}-{val_wer:.4f}",
        monitor="val_wer",
        mode="min",
        save_top_k=1,
        save_weights_only=True,
    )
    val_printer = ValProgressPrinter()

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        max_steps=total_opt_steps,
        val_check_interval=0.25,
        accumulate_grad_batches=32,
        gradient_clip_val=1.0,
        logger=False,
        callbacks=[ckpt_cb, val_printer, FreezeEncoderBNCallback()],
        enable_model_summary=False,
        log_every_n_steps=200,
        num_sanity_val_steps=0,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.fit(model)
    train_sec = round(time.time() - t0, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)

    if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
        state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)

    model.eval()
    with open_dict(model.cfg):
        model.cfg.train_ds.manifest_filepath = None
        model.cfg.validation_ds.manifest_filepath = None
        model.cfg.test_ds.manifest_filepath = None
    model.save_to(str(OUT_NEMO))

    model.cuda()
    v4_eval = evaluate_suites(model, suites, "V4_SC15Y_STAGE3")
    beam_sc_gold = _eval_beam(model, suites["sc_gold"][0], beam_size=4)
    beam_sc15y = _eval_beam(model, suites["sc_15y_heldout"][0], beam_size=4)

    report = {
        "model_architecture": "IISc SraVaani-1.0 Stage-3 SC-15Y Legal Adaptation (v4, layers 14..16 + heads)",
        "hardware": torch.cuda.get_device_name(0),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_opt_steps": total_opt_steps,
        "train_seconds": train_sec,
        "peak_vram_mib": peak_vram_mb,
        "best_val_wer": round(float(ckpt_cb.best_model_score), 4) if ckpt_cb.best_model_score is not None else None,
        "v4_metrics": v4_eval["metrics"],
        "v4_beam4": {"sc_gold": beam_sc_gold, "sc_15y_heldout": beam_sc15y},
        "samples": v4_eval["samples"],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SraVaani-v4] Saved {OUT_NEMO} & {REPORT_PATH} in {train_sec}s (peak {peak_vram_mb} MiB)", flush=True)


if __name__ == "__main__":
    main()
