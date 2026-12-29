"""Fine-tune IISc SraVaani-1.0 (FastConformer-TDT-CTC) for Indian Legal Moot-Court Speech on RTX 3050 6GB.

Run with:
  /home/sai-nikhil/Dysthric_1/.venv_nemo/bin/python services/sravani_asr/train_and_eval.py
"""

from __future__ import annotations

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

from services.sravani_asr.normalizer import (
    CRITICAL_LEGAL_ENTITIES,
    normalize_asr_text,
    restore_legal_citations,
)

BASE_CKPT = Path(os.getenv("BASE_SRAVANI_CKPT", "/home/sai-nikhil/Dysthric_1/SraVaani-nemo-checkpoint.nemo"))
DATA_DIR = ROOT / "data" / "sravani_legal"
MODEL_DIR = ROOT / "models" / "sravani_legal"
CKPT_DIR = MODEL_DIR / "pl_ckpts"
OUT_NEMO = MODEL_DIR / "SraVaani-Legal-IN.nemo"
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


def _lev_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def _read_manifest(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_legal_markers(text: str) -> set[str]:
    """Extract canonical Indian statutory/article/case markers matching Module 1/3 citation logic."""
    restored = restore_legal_citations(text)
    markers: set[str] = set()
    for pat in [
        r"\b(?:Article|Section)\s+\d+(?:\([0-9A-Za-z]+\))?",
        r"\b(?:BNS|BNSS|BSA|IPC|CrPC|IEA)\b",
        r"\b(?:Kesavananda Bharati|K\.S\. Puttaswamy|Maneka Gandhi|Arnesh Kumar|Lalita Kumari|Sushila Aggarwal|Shreya Singhal|Arjun Panditrao|Anuradha Bhasin|Bachan Singh|Navtej Singh Johar|Indra Sawhney|Minerva Mills|Virsa Singh|Shayara Bano|S\.R\. Bommai)\b",
    ]:
        for m in re.findall(pat, restored):
            markers.add(m.strip())
    return markers


def evaluate_model(model, manifest_rows: list[dict], label: str) -> tuple[dict, list[dict]]:
    """Evaluate a SraVaani model with both RNNT-TDT greedy and CTC greedy decoders."""
    wavs = [r["audio_filepath"] for r in manifest_rows]
    refs = [normalize_asr_text(r["text"]) for r in manifest_rows]

    model.eval()
    # 1. RNNT-TDT greedy
    model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="rnnt")
    with torch.no_grad():
        rnnt_out = model.transcribe(wavs, batch_size=4, verbose=False)
    rnnt_hyps = [normalize_asr_text(getattr(h, "text", str(h))) for h in rnnt_out]

    # 2. CTC greedy
    model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="ctc")
    with torch.no_grad():
        ctc_out = model.transcribe(wavs, batch_size=4, verbose=False)
    ctc_hyps = [normalize_asr_text(getattr(h, "text", str(h))) for h in ctc_out]

    # Restore default RNNT decoder
    model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": {}}), decoder_type="rnnt")

    def _agg(hyps: list[str]) -> dict:
        w_ed = w_ref = c_ed = c_ref = 0
        ent_hits = ent_total = 0
        marker_hits_raw = marker_hits_restored = marker_total = 0
        exact_sent = 0
        for ref, hyp in zip(refs, hyps):
            rw, hw = ref.split(), hyp.split()
            w_ed += _lev_distance(rw, hw)
            w_ref += len(rw)
            c_ed += _lev_distance(ref, hyp)
            c_ref += len(ref)
            if ref == hyp:
                exact_sent += 1

            # Raw legal entity recall (pure ASR spelling fidelity without post-normalizer)
            for ent in CRITICAL_LEGAL_ENTITIES:
                if ent in ref:
                    ent_total += 1
                    if ent in hyp:
                        ent_hits += 1

            # Canonical legal citation markers (what Module 1 & Module 3 index)
            ref_m = _extract_legal_markers(ref)
            if ref_m:
                marker_total += len(ref_m)
                raw_m = set()
                for m in ref_m:
                    if m.lower() in hyp:
                        raw_m.add(m)
                restored_m = _extract_legal_markers(hyp)
                marker_hits_raw += len(ref_m & raw_m)
                marker_hits_restored += len(ref_m & restored_m)

        return {
            "n": len(refs),
            "wer": round(w_ed / max(1, w_ref), 4),
            "cer": round(c_ed / max(1, c_ref), 4),
            "exact_utterance_acc": round(exact_sent / max(1, len(refs)), 4),
            "raw_legal_entity_recall": round(ent_hits / max(1, ent_total), 4) if ent_total else None,
            "raw_legal_entity_hits": f"{ent_hits}/{ent_total}",
            "citation_marker_recall_after_restorer": round(marker_hits_restored / max(1, marker_total), 4) if marker_total else None,
            "citation_marker_hits": f"{marker_hits_restored}/{marker_total}",
        }

    metrics = {
        "label": label,
        "rnnt_tdt": _agg(rnnt_hyps),
        "ctc": _agg(ctc_hyps),
    }

    per_clip = []
    for r, rh, ch in zip(manifest_rows, rnnt_hyps, ctc_hyps):
        per_clip.append(
            {
                "voice": r.get("voice"),
                "augment": r.get("augment"),
                "ref": normalize_asr_text(r["text"]),
                "rnnt_hyp": rh,
                "rnnt_restored": restore_legal_citations(rh),
                "ctc_hyp": ch,
            }
        )
    return metrics, per_clip


class ValProgressPrinter(Callback):
    def __init__(self) -> None:
        self.epoch_logs: list[dict] = []

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        m = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items() if "val_" in k}
        if m:
            entry = {"epoch": int(trainer.current_epoch), **m}
            self.epoch_logs.append(entry)
            print(f"[Val Epoch {trainer.current_epoch}] {entry}", flush=True)


class FreezeEncoderBNCallback(Callback):
    """Keep Conformer BatchNorm running stats frozen during small-batch (bs=1) adaptation."""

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
    test_legal_manifest = DATA_DIR / "test_legal_manifest.json"
    test_real_manifest = DATA_DIR / "test_real_manifest.json"

    train_rows = _read_manifest(train_manifest)
    val_rows = _read_manifest(val_manifest)
    test_legal_rows = _read_manifest(test_legal_manifest)
    test_real_rows = _read_manifest(test_real_manifest)

    print(
        f"[SraVaani-FT] Splits: train={len(train_rows)}, val={len(val_rows)}, test_legal={len(test_legal_rows)}, test_real={len(test_real_rows)}",
        flush=True,
    )

    t0 = time.time()
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(BASE_CKPT), map_location="cuda")
    print(f"[SraVaani-FT] Restored base SraVaani-1.0 in {time.time() - t0:.1f}s", flush=True)

    # 1. Baseline evaluation
    base_legal_metrics, base_legal_preds = evaluate_model(model, test_legal_rows, "base_sravani_legal_heldout")
    base_real_metrics, _ = evaluate_model(model, test_real_rows, "base_sravani_real_drift")
    print("[SraVaani-FT] Base Legal Held-Out:", json.dumps(base_legal_metrics, indent=2), flush=True)
    print("[SraVaani-FT] Base Real-Human Drift:", json.dumps(base_real_metrics, indent=2), flush=True)

    # 2. Freeze lower 15 encoder layers (0..14) + all encoder BatchNorms; adapt upper blocks (15..16) + heads
    import gc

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

    # Disable heavy SpecAugment so small-batch legal phonetic adaptation preserves crisp distinctions
    if getattr(model, "spec_augmentation", None) is not None:
        model.spec_augmentation.freq_masks = 0
        model.spec_augmentation.time_masks = 0

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[SraVaani-FT] Trainable params: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M "
        f"({100.0*trainable_params/total_params:.1f}%) | Encoder BatchNorms frozen",
        flush=True,
    )

    max_epochs = int(os.getenv("SRAVANI_MAX_EPOCHS", "5"))
    batch_size = int(os.getenv("SRAVANI_BATCH_SIZE", "1"))
    accum_steps = int(os.getenv("SRAVANI_ACCUM_STEPS", "16"))
    steps_per_epoch = max(1, (len(train_rows) + batch_size * accum_steps - 1) // (batch_size * accum_steps))
    total_opt_steps = steps_per_epoch * max_epochs

    with open_dict(model.cfg):
        model.cfg.joint.fused_batch_size = 1
        model.cfg.train_ds.manifest_filepath = str(train_manifest)
        model.cfg.train_ds.batch_size = batch_size
        model.cfg.train_ds.num_workers = 0
        model.cfg.train_ds.pin_memory = False
        model.cfg.train_ds.is_tarred = False
        model.cfg.train_ds.max_duration = 18.5
        model.cfg.train_ds.min_duration = 0.3

        model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        model.cfg.validation_ds.batch_size = 1
        model.cfg.validation_ds.num_workers = 0
        model.cfg.validation_ds.pin_memory = False
        model.cfg.validation_ds.is_tarred = False
        model.cfg.validation_ds.max_duration = 18.5
        model.cfg.validation_ds.min_duration = 0.3

        model.cfg.optim = OmegaConf.create(
            {
                "name": "adamw",
                "lr": 2.5e-5,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-4,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": min(12, max(2, total_opt_steps // 10)),
                    "max_steps": total_opt_steps,
                    "min_lr": 2e-6,
                },
            }
        )

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(CKPT_DIR),
        filename="sravani-legal-{epoch:02d}-{val_wer:.4f}",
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
        accumulate_grad_batches=accum_steps,
        gradient_clip_val=1.0,
        logger=False,
        callbacks=[ckpt_cb, val_printer, FreezeEncoderBNCallback()],
        enable_model_summary=False,
        log_every_n_steps=25,
        num_sanity_val_steps=0,
    )

    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    trainer.fit(model)
    train_sec = round(time.time() - t_train, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    print(
        f"[SraVaani-FT] Training finished in {train_sec}s | Peak VRAM: {peak_vram_mb} MiB | Best ckpt: {ckpt_cb.best_model_path}",
        flush=True,
    )

    # 3. Load best checkpoint weights and save portable .nemo archive
    if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
        state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)

    model.eval()
    # Keep dataset paths portable inside saved .nemo config
    with open_dict(model.cfg):
        model.cfg.train_ds.manifest_filepath = None
        model.cfg.validation_ds.manifest_filepath = None
        model.cfg.test_ds.manifest_filepath = None
    model.save_to(str(OUT_NEMO))
    print(f"[SraVaani-FT] Saved fine-tuned NeMo checkpoint -> {OUT_NEMO}", flush=True)

    # 4. Final held-out evaluation on CUDA
    model.cuda()
    ft_legal_metrics, ft_legal_preds = evaluate_model(model, test_legal_rows, "finetuned_sravani_legal_heldout")
    ft_real_metrics, _ = evaluate_model(model, test_real_rows, "finetuned_sravani_real_drift")

    print("[SraVaani-FT] Fine-Tuned Legal Held-Out:", json.dumps(ft_legal_metrics, indent=2), flush=True)
    print("[SraVaani-FT] Fine-Tuned Real-Human Drift:", json.dumps(ft_real_metrics, indent=2), flush=True)

    comparisons = []
    for b, f in zip(base_legal_preds, ft_legal_preds):
        comparisons.append(
            {
                "voice": b["voice"],
                "augment": b["augment"],
                "ref": b["ref"],
                "base_rnnt": b["rnnt_hyp"],
                "finetuned_rnnt": f["rnnt_hyp"],
                "finetuned_restored": f["rnnt_restored"],
                "base_ctc": b["ctc_hyp"],
                "finetuned_ctc": f["ctc_hyp"],
            }
        )

    report = {
        "model_architecture": "IISc SraVaani-1.0 (EncDecHybridRNNTCTCBPEModel, 17-layer FastConformer + TDT + CTC)",
        "hardware": torch.cuda.get_device_name(0),
        "precision": "16-mixed",
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_params_m": round(total_params / 1e6, 2),
        "frozen_encoder_layers": "0..14",
        "adapted_modules": "encoder.layers[15..16] + decoder + joint(TDT) + ctc_decoder",
        "max_epochs": max_epochs,
        "effective_batch_size": batch_size * accum_steps,
        "train_seconds": train_sec,
        "peak_vram_mib": peak_vram_mb,
        "best_val_wer": round(float(ckpt_cb.best_model_score), 4) if ckpt_cb.best_model_score is not None else None,
        "val_epoch_logs": val_printer.epoch_logs,
        "base_legal_heldout": base_legal_metrics,
        "finetuned_legal_heldout": ft_legal_metrics,
        "base_real_human_drift": base_real_metrics,
        "finetuned_real_human_drift": ft_real_metrics,
        "sample_comparisons": comparisons[:12],
        "all_heldout_predictions": comparisons,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SraVaani-FT] Wrote evaluation report -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
