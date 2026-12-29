"""Train & evaluate all 3 custom Module 2 Indian Legal Transformers on RTX 3050 / CPU."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, f1_score
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from architectures import (
    IndianLegalCounterGPT,
    IndianLegalEncoderClassifier,
    IndianLegalSeq2SeqSummarizer,
    count_parameters,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "module2"
MODEL_DIR = ROOT_DIR / "models" / "module2"

DOMAINS = ["constitutional", "criminal", "civil"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _pad_batch(seqs: list[list[int]], max_len: int, pad_id: int = 0) -> torch.Tensor:
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        trunc = s[:max_len]
        out[i, : len(trunc)] = torch.tensor(trunc, dtype=torch.long)
    return out


# ---------------------------------------------------------------------------
# 1. Encoder-Only Training & Evaluation
# ---------------------------------------------------------------------------


class _EncoderDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tok: Tokenizer,
        dom2id: dict[str, int],
        prov2id: dict[str, int],
        max_len: int = 160,
    ) -> None:
        self.samples = []
        bos = tok.token_to_id("<bos>")
        eos = tok.token_to_id("<eos>")
        for r in rows:
            ids = [bos] + tok.encode(r["text"]).ids[: max_len - 2] + [eos]
            self.samples.append((ids, dom2id[r["domain"]], prov2id[r["provision"]]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def _warmup_cosine_scheduler(opt: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = float(ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def _inverse_sqrt_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = [0] * num_classes
    for y in labels:
        counts[y] += 1
    mean_c = sum(counts) / max(1, num_classes)
    weights = [min(3.0, max(0.6, math.sqrt(mean_c / max(1, c)))) for c in counts]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_encoder(tok: Tokenizer, manifest: dict[str, Any], device: torch.device) -> dict[str, Any]:
    rows = _load_jsonl(DATA_DIR / "encoder_classify.jsonl")
    provisions = manifest["tasks"]["encoder_classify"]["provisions"]
    dom2id = {d: i for i, d in enumerate(DOMAINS)}
    prov2id = {p: i for i, p in enumerate(provisions)}

    train_r = [r for r in rows if r["split"] == "train"]
    val_r = [r for r in rows if r["split"] == "val"]
    test_r = [r for r in rows if r["split"] == "test"]

    max_len = 192
    collate = lambda b: (
        _pad_batch([x[0] for x in b], max_len),
        torch.tensor([x[1] for x in b], dtype=torch.long),
        torch.tensor([x[2] for x in b], dtype=torch.long),
    )
    train_dl = DataLoader(_EncoderDataset(train_r, tok, dom2id, prov2id, max_len), batch_size=32, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(_EncoderDataset(val_r, tok, dom2id, prov2id, max_len), batch_size=32, collate_fn=collate)
    test_dl = DataLoader(_EncoderDataset(test_r, tok, dom2id, prov2id, max_len), batch_size=32, collate_fn=collate)

    model = IndianLegalEncoderClassifier(
        vocab_size=tok.get_vocab_size(),
        num_domains=len(DOMAINS),
        num_provisions=len(provisions),
        d_model=256,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        max_len=max_len,
        dropout=0.25,
    ).to(device)

    lr = 4e-4
    epochs = 18
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
    sched = _warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)
    dom_weights = _inverse_sqrt_weights([dom2id[r["domain"]] for r in train_r], len(DOMAINS), device)
    prov_weights = _inverse_sqrt_weights([prov2id[r["provision"]] for r in train_r], len(provisions), device)
    ce_dom = nn.CrossEntropyLoss(weight=dom_weights, label_smoothing=0.08)
    ce_prov = nn.CrossEntropyLoss(weight=prov_weights, label_smoothing=0.08)

    train_losses, val_losses = [], []
    best_score = -1.0
    ckpt_path = MODEL_DIR / "encoder_classifier.pt"

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        for x, y_dom, y_prov in train_dl:
            x, y_dom, y_prov = x.to(device), y_dom.to(device), y_prov.to(device)
            opt.zero_grad()
            d_log, p_log = model(x)
            loss = ce_dom(d_log, y_dom) + ce_prov(p_log, y_prov)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item()
            steps += 1
        sched.step()
        tr_l = tot_loss / max(1, steps)

        model.eval()
        v_loss, v_steps = 0.0, 0
        v_dom_t, v_dom_p, v_prov_t, v_prov_p = [], [], [], []
        with torch.no_grad():
            for x, y_dom, y_prov in val_dl:
                x, y_dom, y_prov = x.to(device), y_dom.to(device), y_prov.to(device)
                d_log, p_log = model(x)
                v_loss += (ce_dom(d_log, y_dom) + ce_prov(p_log, y_prov)).item()
                v_steps += 1
                v_dom_t.extend(y_dom.cpu().tolist())
                v_dom_p.extend(d_log.argmax(dim=-1).cpu().tolist())
                v_prov_t.extend(y_prov.cpu().tolist())
                v_prov_p.extend(p_log.argmax(dim=-1).cpu().tolist())
        va_l = v_loss / max(1, v_steps)
        val_score = accuracy_score(v_dom_t, v_dom_p) + accuracy_score(v_prov_t, v_prov_p)
        train_losses.append(round(tr_l, 4))
        val_losses.append(round(va_l, 4))
        if val_score > best_score:
            best_score = val_score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "vocab_size": tok.get_vocab_size(),
                        "num_domains": len(DOMAINS),
                        "num_provisions": len(provisions),
                        "d_model": 256,
                        "nhead": 4,
                        "num_layers": 4,
                        "dim_feedforward": 512,
                        "max_len": max_len,
                    },
                    "domains": DOMAINS,
                    "provisions": provisions,
                },
                ckpt_path,
            )

    # Evaluate best checkpoint on held-out test set
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    dom_true, dom_pred, prov_true, prov_pred, prov_top3_hits = [], [], [], [], 0
    with torch.no_grad():
        for x, y_dom, y_prov in test_dl:
            x = x.to(device)
            d_log, p_log = model(x)
            dom_true.extend(y_dom.tolist())
            dom_pred.extend(d_log.argmax(dim=-1).cpu().tolist())
            prov_true.extend(y_prov.tolist())
            prov_pred.extend(p_log.argmax(dim=-1).cpu().tolist())
            top3 = p_log.topk(min(3, p_log.size(-1)), dim=-1).indices.cpu().tolist()
            for yt, t3 in zip(y_prov.tolist(), top3):
                if yt in t3:
                    prov_top3_hits += 1

    return {
        "architecture": "BERT-style Encoder-only (4L, 4H, d=256, class-weighted)",
        "params": count_parameters(model),
        "epochs": epochs,
        "batch_size": 32,
        "lr": lr,
        "max_len": max_len,
        "train_loss_curve": train_losses,
        "val_loss_curve": val_losses,
        "test_metrics": {
            "test_samples": len(test_r),
            "domain_accuracy": round(float(accuracy_score(dom_true, dom_pred)), 4),
            "domain_macro_f1": round(float(f1_score(dom_true, dom_pred, average="macro")), 4),
            "provision_accuracy": round(float(accuracy_score(prov_true, prov_pred)), 4),
            "provision_macro_f1": round(float(f1_score(prov_true, prov_pred, average="macro", zero_division=0)), 4),
            "provision_top3_recall": round(prov_top3_hits / max(1, len(prov_true)), 4),
        },
    }


# ---------------------------------------------------------------------------
# 2. Decoder-Only Counter-Argument GPT Training & Sampling Tests
# ---------------------------------------------------------------------------


class _DecoderDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok: Tokenizer, max_len: int = 224) -> None:
        self.samples: list[tuple[list[int], int]] = []
        bos = tok.token_to_id("<bos>")
        sep = tok.token_to_id("<sep>")
        eos = tok.token_to_id("<eos>")
        for r in rows:
            p_ids = tok.encode(r["prompt"]).ids[:100]
            c_ids = tok.encode(r["counter_argument"]).ids[: max_len - len(p_ids) - 3]
            seq = [bos] + p_ids + [sep] + c_ids + [eos]
            prompt_len = 1 + len(p_ids) + 1
            self.samples.append((seq, prompt_len))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def train_decoder(tok: Tokenizer, device: torch.device) -> dict[str, Any]:
    rows = _load_jsonl(DATA_DIR / "decoder_counter_arg.jsonl")
    train_r = [r for r in rows if r["split"] == "train"]
    val_r = [r for r in rows if r["split"] == "val"]
    test_r = [r for r in rows if r["split"] == "test"]

    max_len = 256
    def collate(b):
        seqs = [x[0] for x in b]
        p_lens = [x[1] for x in b]
        x = _pad_batch(seqs, max_len, pad_id=0)
        y = x.clone()
        # Mask padding and prompt tokens from CE loss so model trains purely on counter-argument generation
        for i, pl in enumerate(p_lens):
            y[i, :pl] = -100
        y[y == 0] = -100
        return x[:, :-1], y[:, 1:]

    batch_size = 32
    train_dl = DataLoader(_DecoderDataset(train_r, tok, max_len), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(_DecoderDataset(val_r, tok, max_len), batch_size=batch_size, collate_fn=collate)
    test_dl = DataLoader(_DecoderDataset(test_r, tok, max_len), batch_size=batch_size, collate_fn=collate)

    model = IndianLegalCounterGPT(
        vocab_size=tok.get_vocab_size(),
        d_model=384,
        nhead=6,
        num_layers=6,
        dim_feedforward=1024,
        max_len=max_len,
    ).to(device)

    lr = 4e-4
    epochs = 20
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = _warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)
    ce_train = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
    ce_eval = nn.CrossEntropyLoss(ignore_index=-100)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    train_losses, val_losses = [], []
    best_val = float("inf")
    ckpt_path = MODEL_DIR / "decoder_counter_gpt.pt"

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = ce_train(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
            steps += 1
        sched.step()
        tr_l = tot_loss / max(1, steps)

        model.eval()
        v_loss, v_steps = 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                v_loss += ce_eval(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
                v_steps += 1
        va_l = v_loss / max(1, v_steps)
        train_losses.append(round(tr_l, 4))
        val_losses.append(round(va_l, 4))
        if va_l < best_val:
            best_val = va_l
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "vocab_size": tok.get_vocab_size(),
                        "d_model": 384,
                        "nhead": 6,
                        "num_layers": 6,
                        "dim_feedforward": 1024,
                        "max_len": max_len,
                    },
                },
                ckpt_path,
            )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    t_loss, t_steps = 0.0, 0
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            t_loss += ce_eval(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
            t_steps += 1
    test_ce = t_loss / max(1, t_steps)
    ppl = round(math.exp(min(15.0, test_ce)), 2)

    # Sampling tests across temperature, top_k, and top_p on 15 held-out test prompts
    bos = tok.token_to_id("<bos>")
    sep = tok.token_to_id("<sep>")
    eos = tok.token_to_id("<eos>")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    sampling_configs = [
        {"temperature": 0.3, "top_k": 10, "top_p": 0.85},
        {"temperature": 0.7, "top_k": 40, "top_p": 0.90},
        {"temperature": 1.0, "top_k": 40, "top_p": 0.95},
    ]
    sampling_results = []
    sample_subset = test_r[:15]
    for sc in sampling_configs:
        rouge_scores = []
        distinct_bigrams: set[tuple[str, str]] = set()
        total_bigrams = 0
        example_out = ""
        for idx, r in enumerate(sample_subset):
            p_ids = [bos] + tok.encode(r["prompt"]).ids[:100] + [sep]
            gen_ids = model.generate(
                p_ids,
                max_new_tokens=56,
                temperature=sc["temperature"],
                top_k=sc["top_k"],
                top_p=sc["top_p"],
                eos_id=eos,
                device=device,
            )
            gen_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            if idx == 0:
                example_out = gen_txt
            rouge_scores.append(scorer.score(r["counter_argument"], gen_txt)["rougeL"].fmeasure)
            words = gen_txt.split()
            for a, b in zip(words, words[1:]):
                distinct_bigrams.add((a, b))
                total_bigrams += 1
        sampling_results.append(
            {
                **sc,
                "rougeL_f1": round(sum(rouge_scores) / max(1, len(rouge_scores)), 4),
                "distinct_2": round(len(distinct_bigrams) / max(1, total_bigrams), 4),
                "sample_generation": example_out[:220],
            }
        )

    return {
        "architecture": "GPT-style Causal Decoder (6L, 6H, d=384, weight-tied)",
        "params": count_parameters(model),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "max_len": max_len,
        "train_loss_curve": train_losses,
        "val_loss_curve": val_losses,
        "test_metrics": {
            "test_samples": len(test_r),
            "test_loss": round(test_ce, 4),
            "perplexity": ppl,
            "sampling_tests": sampling_results,
        },
    }


# ---------------------------------------------------------------------------
# 3. Encoder-Decoder Summarizer (Issue | Ratio | Decision)
# ---------------------------------------------------------------------------


class _Seq2SeqDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok: Tokenizer, max_src: int = 256, max_tgt: int = 128) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        bos = tok.token_to_id("<bos>")
        eos = tok.token_to_id("<eos>")
        for r in rows:
            src = [bos] + tok.encode(r["excerpt"]).ids[: max_src - 2] + [eos]
            tgt = [bos] + tok.encode(r["structured_summary"]).ids[: max_tgt - 2] + [eos]
            self.samples.append((src, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def train_seq2seq(tok: Tokenizer, device: torch.device) -> dict[str, Any]:
    rows = _load_jsonl(DATA_DIR / "seq2seq_issue_ratio_decision.jsonl")
    train_r = [r for r in rows if r["split"] == "train"]
    val_r = [r for r in rows if r["split"] == "val"]
    test_r = [r for r in rows if r["split"] == "test"]

    max_src, max_tgt = 320, 144
    def collate(b):
        src = _pad_batch([x[0] for x in b], max_src, pad_id=0)
        tgt = _pad_batch([x[1] for x in b], max_tgt, pad_id=0)
        return src, tgt

    batch_size = 24
    train_dl = DataLoader(_Seq2SeqDataset(train_r, tok, max_src, max_tgt), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(_Seq2SeqDataset(val_r, tok, max_src, max_tgt), batch_size=batch_size, collate_fn=collate)
    test_dl = DataLoader(_Seq2SeqDataset(test_r, tok, max_src, max_tgt), batch_size=batch_size, collate_fn=collate)

    model = IndianLegalSeq2SeqSummarizer(
        vocab_size=tok.get_vocab_size(),
        d_model=384,
        nhead=6,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=1024,
        max_len=max_src,
    ).to(device)

    lr = 4e-4
    epochs = 20
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = _warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)
    ce_train = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)
    ce_eval = nn.CrossEntropyLoss(ignore_index=0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    train_losses, val_losses = [], []
    best_val = float("inf")
    ckpt_path = MODEL_DIR / "seq2seq_summarizer.pt"

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        for src, tgt in train_dl:
            src, tgt = src.to(device), tgt.to(device)
            tgt_in, tgt_lbl = tgt[:, :-1], tgt[:, 1:]
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(src, tgt_in)
                loss = ce_train(logits.reshape(-1, logits.size(-1)), tgt_lbl.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
            steps += 1
        sched.step()
        tr_l = tot_loss / max(1, steps)

        model.eval()
        v_loss, v_steps = 0.0, 0
        with torch.no_grad():
            for src, tgt in val_dl:
                src, tgt = src.to(device), tgt.to(device)
                logits = model(src, tgt[:, :-1])
                v_loss += ce_eval(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item()
                v_steps += 1
        va_l = v_loss / max(1, v_steps)
        train_losses.append(round(tr_l, 4))
        val_losses.append(round(va_l, 4))
        if va_l < best_val:
            best_val = va_l
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "vocab_size": tok.get_vocab_size(),
                        "d_model": 384,
                        "nhead": 6,
                        "num_encoder_layers": 4,
                        "num_decoder_layers": 4,
                        "dim_feedforward": 1024,
                        "max_len": max_src,
                    },
                },
                ckpt_path,
            )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    t_loss, t_steps = 0.0, 0
    with torch.no_grad():
        for src, tgt in test_dl:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            t_loss += ce_eval(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item()
            t_steps += 1

    # Generate on 30 held-out test cases for ROUGE + structure adherence
    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl, structured_ok = [], [], [], 0
    sample_pred = ""
    eval_subset = test_r[:30]
    for idx, r in enumerate(eval_subset):
        src_ids = [bos] + tok.encode(r["excerpt"]).ids[: max_src - 2] + [eos]
        out_ids = model.generate(src_ids, bos_id=bos, eos_id=eos, max_new_tokens=110, device=device)
        pred = tok.decode(out_ids, skip_special_tokens=True).strip()
        if idx == 0:
            sample_pred = pred
        sc = scorer.score(r["structured_summary"], pred)
        r1.append(sc["rouge1"].fmeasure)
        r2.append(sc["rouge2"].fmeasure)
        rl.append(sc["rougeL"].fmeasure)
        low = pred.lower()
        if "issue:" in low and "ratio:" in low and "decision:" in low:
            structured_ok += 1

    return {
        "architecture": "Encoder-Decoder Seq2Seq Transformer (4L Enc + 4L Dec, 6H, d=384)",
        "params": count_parameters(model),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "max_src": max_src,
        "max_tgt": max_tgt,
        "train_loss_curve": train_losses,
        "val_loss_curve": val_losses,
        "test_metrics": {
            "test_samples": len(test_r),
            "test_loss": round(t_loss / max(1, t_steps), 4),
            "rouge1_f1": round(sum(r1) / max(1, len(r1)), 4),
            "rouge2_f1": round(sum(r2) / max(1, len(r2)), 4),
            "rougeL_f1": round(sum(rl) / max(1, len(rl)), 4),
            "structure_adherence_rate": round(structured_ok / max(1, len(eval_subset)), 4),
            "sample_prediction": sample_pred[:240],
        },
    }


def _plot_curves(report: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    titles = [
        ("encoder", "Encoder-Only (Classify + Tag)"),
        ("decoder", "Decoder-Only (Counter-Argument)"),
        ("seq2seq", "Encoder-Decoder (Issue/Ratio/Decision)"),
    ]
    for ax, (key, title) in zip(axes, titles):
        tr = report["models"][key]["train_loss_curve"]
        va = report["models"][key]["val_loss_curve"]
        xs = list(range(1, len(tr) + 1))
        ax.plot(xs, tr, marker="o", label="Train Loss", color="#22D3EE")
        ax.plot(xs, va, marker="s", label="Val Loss", color="#FFB000")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((DATA_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(DATA_DIR / "indian_legal_bpe.json"))

    t0 = time.perf_counter()
    enc_res = train_encoder(tok, manifest, device)
    dec_res = train_decoder(tok, device)
    s2s_res = train_seq2seq(tok, device)
    elapsed = round(time.perf_counter() - t0, 1)

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_training_sec": elapsed,
        "tokenizer_vocab_size": tok.get_vocab_size(),
        "models": {
            "encoder": enc_res,
            "decoder": dec_res,
            "seq2seq": s2s_res,
        },
    }
    _plot_curves(report)
    (MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
