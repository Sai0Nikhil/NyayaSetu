"""Train & evaluate Trilingual Real-Human IISc SraVaani-Legal-IN-v2 on RTX 3050 6GB.

Evaluates Base SraVaani-1.0, v1 (3.4m synthetic POC if present), and v2 (Trilingual Real-Human) across:
  1. test_sc_gold.json         (109 human-verified Indian Supreme Court oral-argument clips)
  2. test_sc_disjoint.json     (250 disjoint Supreme Court hearing clips)
  3. test_hi_fleurs.json       (Real Hindi FLEURS test set, Devanagari)
  4. test_te_fleurs.json       (Real Telugu FLEURS test set, Telugu script)
  5. test_te_local_ctrl.json   (Speaker-disjoint real healthy Telugu speakers)
  6. test_bns_heldout.json     (40 held-out BNS/BNSS/BSA 2023 statutory clips, unseen voices)
  7. test_en_real_drift.json   (9 real-human Indian-English storytelling clips)

Run with:
  /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/train_trilingual.py
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from omegaconf import OmegaConf, open_dict

ROOT = Path("/home/sai-nikhil/Genai_Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.sravani_asr.normalizer import (  # noqa: E402
    CRITICAL_LEGAL_ENTITIES,
    normalize_asr_text,
    restore_legal_citations,
)

BASE_CKPT = Path(os.getenv("BASE_SRAVANI_CKPT", "/home/sai-nikhil/Dysthric_1/SraVaani-nemo-checkpoint.nemo"))
V1_CKPT = ROOT / "models" / "sravani_legal" / "SraVaani-Legal-IN.nemo"
DATA_DIR = ROOT / "data" / "sravani_trilingual"
MODEL_DIR = ROOT / "models" / "sravani_trilingual"
CKPT_DIR = MODEL_DIR / "pl_ckpts"
OUT_NEMO = MODEL_DIR / "SraVaani-Legal-IN-v2.nemo"
REPORT_PATH = MODEL_DIR / "eval_report.json"


def _patch_numba_tdt_minmax() -> None:
    """Fix Numba 0.68.1 CUDA JIT Signature mismatch on min()/max() across RNNT/TDT grad kernels in memory."""
    from nemo.collections.asr.parts.numba.rnnt_loss.utils.cuda_utils import gpu_rnnt_kernel

    ns = dict(gpu_rnnt_kernel.__dict__)
    for fn_name in ("compute_grad_kernel", "compute_multiblank_grad_kernel", "compute_tdt_grad_kernel"):
        fn = getattr(gpu_rnnt_kernel, fn_name, None)
        if fn is None:
            continue
        src = inspect.getsource(fn)
        if "min(g, clamp)" in src:
            src = src.replace("g = min(g, clamp)", "g = clamp if g > clamp else g")
            src = src.replace("g = max(g, -clamp)", "g = -clamp if g < -clamp else g")
            exec(compile(src, f"<patched_{fn_name}>", "exec"), ns)
            setattr(gpu_rnnt_kernel, fn_name, ns[fn_name])


def _norm_eval(text: str, is_indic: bool) -> str:
    if is_indic:
        t = (text or "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "").lower()
        t = re.sub(r"[.,!?;:\"'`()\[\]{}\-–—…।॥|/\\]", " ", t)
        return re.sub(r"\s+", " ", t).strip()
    return normalize_asr_text(text)


def _lev(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def _read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_suites(model, suites: dict[str, tuple[list[dict], bool]], tag: str) -> dict:
    """Evaluate a checkpoint across all English-Legal, Hindi, and Telugu test suites."""
    model.eval()
    out: dict[str, dict] = {}
    samples: dict[str, list[dict]] = {}

    for suite_name, (rows, is_indic) in suites.items():
        if not rows:
            continue
        wavs = [r["audio_filepath"] for r in rows]
        refs = [_norm_eval(r["text"], is_indic=is_indic) for r in rows]

        model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="rnnt")
        with torch.no_grad():
            rnnt_out = model.transcribe(wavs, batch_size=8, verbose=False)
        rnnt_hyps = [_norm_eval(getattr(h, "text", str(h)), is_indic=is_indic) for h in rnnt_out]

        model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="ctc")
        with torch.no_grad():
            ctc_out = model.transcribe(wavs, batch_size=8, verbose=False)
        ctc_hyps = [_norm_eval(getattr(h, "text", str(h)), is_indic=is_indic) for h in ctc_out]

        def _agg(hyps: list[str]) -> dict:
            wed = wref = ced = cref = exact = ent_hits = ent_tot = 0
            for ref, hyp in zip(refs, hyps):
                rw, hw = ref.split(), hyp.split()
                wed += _lev(rw, hw)
                wref += len(rw)
                ced += _lev(ref, hyp)
                cref += len(ref)
                if ref == hyp:
                    exact += 1
                if not is_indic:
                    for ent in CRITICAL_LEGAL_ENTITIES:
                        if ent in ref:
                            ent_tot += 1
                            if ent in hyp:
                                ent_hits += 1
            res = {
                "n": len(refs),
                "wer": round(wed / max(1, wref), 4),
                "cer": round(ced / max(1, cref), 4),
                "exact_acc": round(exact / max(1, len(refs)), 4),
            }
            if ent_tot > 0:
                res["raw_legal_entity_recall"] = round(ent_hits / ent_tot, 4)
                res["raw_legal_entity_hits"] = f"{ent_hits}/{ent_tot}"
            return res

        out[suite_name] = {"rnnt_tdt": _agg(rnnt_hyps), "ctc": _agg(ctc_hyps)}
        samples[suite_name] = [
            {"ref": r, "rnnt_hyp": rh, "restored": (rh if is_indic else restore_legal_citations(rh))}
            for r, rh in list(zip(refs, rnnt_hyps))[:6]
        ]

    model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="rnnt")
    print(f"[{tag}] Metrics:", json.dumps(out, indent=2), flush=True)
    return {"metrics": out, "samples": samples}


class ValProgressPrinter(Callback):
    def __init__(self) -> None:
        self.logs: list[dict] = []

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        m = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items() if "val_" in k}
        if m:
            entry = {"step": int(trainer.global_step), "epoch": int(trainer.current_epoch), **m}
            self.logs.append(entry)
            print(f"[Val step={trainer.global_step} ep={trainer.current_epoch}] {entry}", flush=True)


class FreezeEncoderBNCallback(Callback):
    """Freeze Conformer BatchNorm running stats during small-batch adaptation."""

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        for mod in pl_module.encoder.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                mod.eval()
                for p in mod.parameters():
                    p.requires_grad_(False)


def main() -> None:
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nl

    nl.setLevel(logging.ERROR)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _patch_numba_tdt_minmax()

    train_manifest = DATA_DIR / "train_manifest.json"
    val_manifest = DATA_DIR / "val_manifest.json"
    train_rows = _read_manifest(train_manifest)
    val_rows = _read_manifest(val_manifest)

    suites = {
        "sc_gold": (_read_manifest(DATA_DIR / "test_sc_gold.json"), False),
        "sc_disjoint": (_read_manifest(DATA_DIR / "test_sc_disjoint.json"), False),
        "hi_fleurs": (_read_manifest(DATA_DIR / "test_hi_fleurs.json"), True),
        "te_fleurs": (_read_manifest(DATA_DIR / "test_te_fleurs.json"), True),
        "te_local_ctrl": (_read_manifest(DATA_DIR / "test_te_local_ctrl.json"), True),
        "bns_heldout": (_read_manifest(DATA_DIR / "test_bns_heldout.json"), False),
        "en_real_drift": (_read_manifest(DATA_DIR / "test_en_real_drift.json"), False),
    }

    print(f"[SraVaani-v2] Train={len(train_rows)}, Val={len(val_rows)}", flush=True)

    # 1. Baseline Base SraVaani-1.0
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(BASE_CKPT), map_location="cuda")
    base_eval = evaluate_suites(model, suites, "BASE_SRAVANI_1.0")

    # Optional v1 audit if present
    v1_eval = None
    if V1_CKPT.exists():
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        v1_m = EncDecHybridRNNTCTCBPEModel.restore_from(str(V1_CKPT), map_location="cuda")
        v1_eval = evaluate_suites(v1_m, suites, "V1_TTS_3MIN")
        del v1_m
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Prepare v2 training on RTX 3050 6GB
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for idx in range(15, len(model.encoder.layers)):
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

    # Light SpecAugment for multi-hour real human speech regularization
    if getattr(model, "spec_augmentation", None) is not None:
        model.spec_augmentation.freq_masks = 2
        model.spec_augmentation.freq_width = 20
        model.spec_augmentation.time_masks = 4
        model.spec_augmentation.time_width = 0.03

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[SraVaani-v2] Trainable params: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M | BN frozen",
        flush=True,
    )

    max_epochs = int(os.getenv("SRAVANI_V2_EPOCHS", "3"))
    batch_size = int(os.getenv("SRAVANI_V2_BATCH_SIZE", "2"))
    accum_steps = int(os.getenv("SRAVANI_V2_ACCUM", "16"))
    steps_per_epoch = max(1, (len(train_rows) + batch_size * accum_steps - 1) // (batch_size * accum_steps))
    total_opt_steps = steps_per_epoch * max_epochs

    with open_dict(model.cfg):
        model.cfg.joint.fused_batch_size = 2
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
                "lr": 2e-5,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-4,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": min(80, max(10, total_opt_steps // 10)),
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
        filename="sravani-v2-{epoch:02d}-{step}-{val_wer:.4f}",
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
        max_epochs=max_epochs,
        val_check_interval=0.5,
        accumulate_grad_batches=accum_steps,
        gradient_clip_val=1.0,
        logger=False,
        callbacks=[ckpt_cb, val_printer, FreezeEncoderBNCallback()],
        enable_model_summary=False,
        log_every_n_steps=100,
        num_sanity_val_steps=0,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.fit(model)
    train_sec = round(time.time() - t0, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    print(
        f"[SraVaani-v2] Training finished in {train_sec}s ({train_sec/60:.1f} min) | Peak VRAM: {peak_vram_mb} MiB | Best: {ckpt_cb.best_model_path}",
        flush=True,
    )

    if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
        state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)

    model.eval()
    with open_dict(model.cfg):
        model.cfg.train_ds.manifest_filepath = None
        model.cfg.validation_ds.manifest_filepath = None
        model.cfg.test_ds.manifest_filepath = None
    model.save_to(str(OUT_NEMO))
    print(f"[SraVaani-v2] Saved portable .nemo checkpoint -> {OUT_NEMO}", flush=True)

    model.cuda()
    v2_eval = evaluate_suites(model, suites, "V2_TRILINGUAL_REAL")

    report = {
        "model_architecture": "IISc SraVaani-1.0 Trilingual Legal Adaptation (v2)",
        "hardware": torch.cuda.get_device_name(0),
        "precision": "16-mixed",
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_params_m": round(total_params / 1e6, 2),
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "effective_batch_size": batch_size * accum_steps,
        "train_seconds": train_sec,
        "peak_vram_mib": peak_vram_mb,
        "best_val_wer": round(float(ckpt_cb.best_model_score), 4) if ckpt_cb.best_model_score is not None else None,
        "val_logs": val_printer.logs,
        "base_sravani": base_eval["metrics"],
        "v1_tts_poc": v1_eval["metrics"] if v1_eval else None,
        "v2_trilingual_real": v2_eval["metrics"],
        "sample_predictions_v2": v2_eval["samples"],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SraVaani-v2] Saved report -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
