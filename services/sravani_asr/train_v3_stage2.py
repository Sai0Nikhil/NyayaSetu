"""Stage-2 warm-start training for SraVaani-Legal-IN-v3 (layers 13..16 + TDT/CTC heads) + beam=4 eval.

Run with:
  /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/train_v3_stage2.py
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf, open_dict

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.train_trilingual import (  # noqa: E402
    FreezeEncoderBNCallback,
    ValProgressPrinter,
    _lev,
    _norm_eval,
    _patch_numba_tdt_minmax,
    _read_manifest,
    evaluate_suites,
)

V2_CKPT = ROOT / "models" / "sravani_trilingual" / "SraVaani-Legal-IN-v2.nemo"
V2_DATA = ROOT / "data" / "sravani_trilingual"
V3_DATA = ROOT / "data" / "sravani_trilingual_v3"
MODEL_DIR = ROOT / "models" / "sravani_trilingual_v3"
CKPT_DIR = MODEL_DIR / "pl_ckpts"
OUT_NEMO = MODEL_DIR / "SraVaani-Legal-IN-v3.nemo"
REPORT_PATH = MODEL_DIR / "eval_report.json"


def _eval_beam(model, rows: list[dict], beam_size: int = 4) -> dict:
    wavs = [r["audio_filepath"] for r in rows]
    refs = [_norm_eval(r["text"], is_indic=False) for r in rows]
    model.eval()
    model.change_decoding_strategy(
        OmegaConf.create({"strategy": "beam", "beam": {"beam_size": beam_size, "return_best_hypothesis": True, "score_norm": True}}),
        decoder_type="rnnt",
    )
    with torch.no_grad():
        out = model.transcribe(wavs, batch_size=4, verbose=False)
    hyps = [_norm_eval(getattr(h, "text", str(h)), is_indic=False) for h in out]
    model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="rnnt")
    wed = sum(_lev(r.split(), h.split()) for r, h in zip(refs, hyps))
    wref = sum(len(r.split()) for r in refs)
    ced = sum(_lev(r, h) for r, h in zip(refs, hyps))
    cref = sum(len(r) for r in refs)
    exact = sum(1 for r, h in zip(refs, hyps) if r == h)
    return {
        "n": len(refs),
        "beam_size": beam_size,
        "wer": round(wed / max(1, wref), 4),
        "cer": round(ced / max(1, cref), 4),
        "exact_acc": round(exact / max(1, len(refs)), 4),
    }


def main() -> None:
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nl

    nl.setLevel(logging.ERROR)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _patch_numba_tdt_minmax()

    train_manifest = V3_DATA / "train_manifest.json"
    val_manifest = V2_DATA / "val_manifest.json"
    train_rows = _read_manifest(train_manifest)
    val_rows = _read_manifest(val_manifest)

    suites = {
        "sc_gold": (_read_manifest(V2_DATA / "test_sc_gold.json"), False),
        "sc_disjoint": (_read_manifest(V2_DATA / "test_sc_disjoint.json"), False),
        "hi_fleurs": (_read_manifest(V2_DATA / "test_hi_fleurs.json"), True),
        "te_fleurs": (_read_manifest(V2_DATA / "test_te_fleurs.json"), True),
        "te_local_ctrl": (_read_manifest(V2_DATA / "test_te_local_ctrl.json"), True),
        "bns_heldout": (_read_manifest(V2_DATA / "test_bns_heldout.json"), False),
        "en_real_drift": (_read_manifest(V2_DATA / "test_en_real_drift.json"), False),
    }

    print(f"[SraVaani-v3] Warm-starting from {V2_CKPT.name} | Train={len(train_rows)}, Val={len(val_rows)}", flush=True)
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(V2_CKPT), map_location="cpu")

    # Stage-2: Unfreeze layers 13..16 (top 4 Conformer blocks) + decoder + joint + ctc_decoder; keep BatchNorm frozen
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for idx in range(13, len(model.encoder.layers)):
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

    if getattr(model, "spec_augmentation", None) is not None:
        model.spec_augmentation.freq_masks = 2
        model.spec_augmentation.freq_width = 20
        model.spec_augmentation.time_masks = 4
        model.spec_augmentation.time_width = 0.03

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[SraVaani-v3] Trainable params: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M | layers 13..16 + heads (bs=1, accum=32)", flush=True)

    batch_size = 1
    accum_steps = 32
    total_opt_steps = int(os.getenv("SRAVANI_V3_MAX_STEPS", "480"))

    with open_dict(model.cfg):
        model.cfg.joint.fused_batch_size = 1
        model.cfg.train_ds.manifest_filepath = str(train_manifest)
        model.cfg.train_ds.batch_size = batch_size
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
                "lr": 1.5e-5,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-4,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": min(48, max(10, total_opt_steps // 10)),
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
        filename="sravani-v3-{epoch:02d}-{step}-{val_wer:.4f}",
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
        accumulate_grad_batches=accum_steps,
        gradient_clip_val=1.0,
        logger=False,
        callbacks=[ckpt_cb, val_printer, FreezeEncoderBNCallback()],
        enable_model_summary=False,
        log_every_n_steps=250,
        num_sanity_val_steps=0,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.fit(model)
    train_sec = round(time.time() - t0, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    print(f"[SraVaani-v3] Training done in {train_sec}s ({train_sec/60:.1f} min) | Peak VRAM: {peak_vram_mb} MiB | Best: {ckpt_cb.best_model_path}", flush=True)

    if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
        state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)

    model.eval()
    with open_dict(model.cfg):
        model.cfg.train_ds.manifest_filepath = None
        model.cfg.validation_ds.manifest_filepath = None
        model.cfg.test_ds.manifest_filepath = None
    model.save_to(str(OUT_NEMO))
    print(f"[SraVaani-v3] Saved -> {OUT_NEMO}", flush=True)

    model.cuda()
    v3_eval = evaluate_suites(model, suites, "V3_STAGE2_DEEP")
    beam_sc_gold = _eval_beam(model, suites["sc_gold"][0], beam_size=4)
    beam_bns = _eval_beam(model, suites["bns_heldout"][0], beam_size=4)
    print("[SraVaani-v3] Beam-4 SC Gold:", beam_sc_gold, "| BNS Held-out:", beam_bns, flush=True)

    # Save full sc_gold & bns_heldout predictions for downstream Module 1/2/3 comparison
    def _full_preds(rows: list[dict]) -> list[dict]:
        wavs = [r["audio_filepath"] for r in rows]
        with torch.no_grad():
            hyps = [_norm_eval(getattr(h, "text", str(h)), is_indic=False) for h in model.transcribe(wavs, batch_size=8, verbose=False)]
        return [{"ref": _norm_eval(r["text"], is_indic=False), "v3_rnnt": h} for r, h in zip(rows, hyps)]

    v2_report = json.loads((ROOT / "models" / "sravani_trilingual" / "eval_report.json").read_text(encoding="utf-8"))
    report = {
        "model_architecture": "IISc SraVaani-1.0 Trilingual Legal Adaptation Stage-2 (v3, layers 13..16)",
        "hardware": torch.cuda.get_device_name(0),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_opt_steps": total_opt_steps,
        "train_seconds": train_sec,
        "peak_vram_mib": peak_vram_mb,
        "best_val_wer": round(float(ckpt_cb.best_model_score), 4) if ckpt_cb.best_model_score is not None else None,
        "val_logs": val_printer.logs,
        "base_sravani": v2_report["base_sravani"],
        "v2_trilingual_real": v2_report["v2_trilingual_real"],
        "v3_stage2_deep": v3_eval["metrics"],
        "v3_beam4": {"sc_gold": beam_sc_gold, "bns_heldout": beam_bns},
        "sample_predictions_v3": v3_eval["samples"],
        "full_sc_gold_preds": _full_preds(suites["sc_gold"][0]),
        "full_bns_preds": _full_preds(suites["bns_heldout"][0]),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SraVaani-v3] Saved report -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
