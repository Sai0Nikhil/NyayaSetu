"""Module 4: Benchmark Base Qwen3-1.7B (Apache-2.0) -> 4-bit QLoRA Fine-Tune -> Prove Improvement."""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from rouge_score import rouge_scorer
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "module4"
MODEL_DIR = ROOT_DIR / "models" / "module4"

BASE_MODEL_ID = os.getenv("MODULE4_BASE_MODEL", "Qwen/Qwen3-1.7B")

SYSTEM_PROMPT = (
    "You are an Indian Law Faculty Moot-Court Evaluator. Critique the student's oral submission "
    "strictly under Indian law (Constitution of India, BNS/BNSS/BSA 2023, IPC/CrPC/IEA, SC/HC precedents). "
    "Return ONLY valid JSON with exact keys: "
    "{\"strengths\": [str], \"gaps\": [str], \"missing_precedent\": str, \"faculty_rubric_score\": float (0-10)}."
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _format_user_prompt(row: dict[str, Any]) -> str:
    return (
        f"Topic: {row['topic']}\n"
        f"Relevant Indian Statute(s): {row['statute']}\n"
        f"Student Argument: {row['student_argument']}"
    )


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    # Strip <think>...</think> if emitted
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _build_chat_messages(row: dict[str, Any], include_answer: bool) -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_user_prompt(row)},
    ]
    if include_answer:
        msgs.append(
            {"role": "assistant", "content": json.dumps(row["faculty_critique"], ensure_ascii=False)}
        )
    return msgs


def _apply_chat(tokenizer, msgs: list[dict[str, str]], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def evaluate_model(
    model,
    tokenizer,
    test_rows: list[dict[str, Any]],
    *,
    label: str,
) -> dict[str, Any]:
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    json_ok = 0
    score_errs: list[float] = []
    rouge_sims: list[float] = []
    precedent_hits = 0
    examples: list[dict[str, Any]] = []

    for idx, row in enumerate(test_rows):
        prompt_txt = _apply_chat(
            tokenizer, _build_chat_messages(row, include_answer=False), add_generation_prompt=True
        )
        inputs = tokenizer(prompt_txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        gen_txt = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        parsed = _extract_json_dict(gen_txt)

        gold = row["faculty_critique"]
        gold_comment = " ".join(gold["strengths"] + gold["gaps"] + [gold["missing_precedent"]])

        if parsed is not None and all(
            k in parsed for k in ("strengths", "gaps", "missing_precedent", "faculty_rubric_score")
        ):
            json_ok += 1
            try:
                pred_score = float(parsed["faculty_rubric_score"])
            except (TypeError, ValueError):
                pred_score = 5.0
            score_errs.append(abs(pred_score - float(gold["faculty_rubric_score"])))

            s_list = parsed["strengths"] if isinstance(parsed["strengths"], list) else [str(parsed["strengths"])]
            g_list = parsed["gaps"] if isinstance(parsed["gaps"], list) else [str(parsed["gaps"])]
            pred_comment = " ".join([str(x) for x in s_list + g_list] + [str(parsed["missing_precedent"])])
            rouge_sims.append(scorer.score(gold_comment, pred_comment)["rougeL"].fmeasure)

            # Check missing_precedent match on weak/moderate cases
            gold_mp = gold["missing_precedent"].lower()
            pred_mp = str(parsed["missing_precedent"]).lower()
            key_words = [w for w in re.findall(r"[a-z]{4,}", gold_mp) if w not in ("none", "optionally", "cite", "union", "india", "state")]
            if key_words and any(kw in pred_mp for kw in key_words[:3]):
                precedent_hits += 1
            elif "none" in gold_mp and "none" in pred_mp:
                precedent_hits += 1
        else:
            score_errs.append(5.0)
            rouge_sims.append(scorer.score(gold_comment, gen_txt)["rougeL"].fmeasure)

        if idx < 6:
            examples.append(
                {
                    "id": row["id"],
                    "topic": row["topic"],
                    "tier": row["tier"],
                    "student_argument": row["student_argument"],
                    "gold_score": gold["faculty_rubric_score"],
                    "gold_missing_precedent": gold["missing_precedent"],
                    "raw_output": gen_txt[:450],
                    "parsed": parsed,
                }
            )

    n = max(1, len(test_rows))
    return {
        "label": label,
        "heldout_cases": len(test_rows),
        "json_schema_compliance": round(json_ok / n, 4),
        "faculty_score_mae": round(sum(score_errs) / n, 4),
        "faculty_comment_rougeL": round(sum(rouge_sims) / n, 4),
        "missing_precedent_accuracy": round(precedent_hits / n, 4),
        "sample_outputs": examples,
    }


class _SFTDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_len: int = 416) -> None:
        self.items: list[tuple[list[int], list[int]]] = []
        for row in rows:
            prompt_txt = _apply_chat(
                tokenizer, _build_chat_messages(row, include_answer=False), add_generation_prompt=True
            )
            full_txt = _apply_chat(
                tokenizer, _build_chat_messages(row, include_answer=True), add_generation_prompt=False
            )
            p_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
            f_ids = tokenizer.encode(full_txt, add_special_tokens=False)[:max_len]
            labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
            if len(labels) < len(f_ids):
                labels = [-100] * len(f_ids)
            self.items.append((f_ids, labels[: len(f_ids)]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def _load_4bit_base():
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return model, tokenizer


def _plot_curve(train_losses: list[float], val_losses: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = list(range(1, len(train_losses) + 1))
    ax.plot(xs, train_losses, marker="o", label="Train Loss", color="#22D3EE")
    ax.plot(xs, val_losses, marker="s", label="Val Loss", color="#FFB000")
    ax.set_title("Module 4 QLoRA Training Curve (Qwen3-1.7B)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "loss_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = _load_jsonl(DATA_DIR / "val.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test_heldout.jsonl")

    t0 = time.perf_counter()
    print(f"Loading base model {BASE_MODEL_ID} in 4-bit NF4...")
    model, tokenizer = _load_4bit_base()

    print(f"Benchmarking BASE model on {len(test_rows)} held-out cases...")
    base_eval = evaluate_model(model, tokenizer, test_rows, label="base_qwen3_1.7b_4bit")
    gc.collect()
    torch.cuda.empty_cache()

    # Enable gradient checkpointing without upcasting 151k-vocab lm_head to fp32 (saves ~1.2 GiB on 6GB GPU)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    pad_id = tokenizer.pad_token_id
    def collate(b):
        max_l = max(len(x[0]) for x in b)
        in_ids = torch.full((len(b), max_l), pad_id, dtype=torch.long)
        lbls = torch.full((len(b), max_l), -100, dtype=torch.long)
        attn = torch.zeros((len(b), max_l), dtype=torch.long)
        for i, (f_ids, l_ids) in enumerate(b):
            n = len(f_ids)
            in_ids[i, :n] = torch.tensor(f_ids, dtype=torch.long)
            lbls[i, :n] = torch.tensor(l_ids, dtype=torch.long)
            attn[i, :n] = 1
        return in_ids, lbls, attn

    train_dl = DataLoader(_SFTDataset(train_rows, tokenizer), batch_size=1, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(_SFTDataset(val_rows, tokenizer), batch_size=1, collate_fn=collate)

    epochs = 6
    grad_accum = 4
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    train_losses, val_losses = [], []
    best_val = float("inf")
    best_lora_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        opt.zero_grad()
        for step_idx, (in_ids, lbls, attn) in enumerate(train_dl, start=1):
            in_ids, lbls, attn = in_ids.to(model.device), lbls.to(model.device), attn.to(model.device)
            out = model(input_ids=in_ids, attention_mask=attn, labels=lbls)
            loss = out.loss / grad_accum
            loss.backward()
            tot_loss += out.loss.item()
            steps += 1
            if step_idx % grad_accum == 0 or step_idx == len(train_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        sched.step()
        tr_l = tot_loss / max(1, steps)

        model.eval()
        v_loss, v_steps = 0.0, 0
        with torch.no_grad():
            for in_ids, lbls, attn in val_dl:
                in_ids, lbls, attn = in_ids.to(model.device), lbls.to(model.device), attn.to(model.device)
                out = model(input_ids=in_ids, attention_mask=attn, labels=lbls)
                v_loss += out.loss.item()
                v_steps += 1
        va_l = v_loss / max(1, v_steps)
        train_losses.append(round(tr_l, 4))
        val_losses.append(round(va_l, 4))
        if va_l < best_val:
            best_val = va_l
            best_lora_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k
            }
        print(f"Epoch {ep}/{epochs} | train_loss={tr_l:.4f} | val_loss={va_l:.4f}")

    if best_lora_state is not None:
        model.load_state_dict(best_lora_state, strict=False)

    adapter_dir = MODEL_DIR / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    _plot_curve(train_losses, val_losses)

    # Cleanly evaluate best fine-tuned adapter on held-out cases
    gc.collect()
    torch.cuda.empty_cache()
    model.config.use_cache = True
    print(f"Benchmarking FINE-TUNED model on {len(test_rows)} held-out cases...")
    ft_eval = evaluate_model(model, tokenizer, test_rows, label="finetuned_qwen3_1.7b_qlora")

    side_by_side = []
    for b_ex, f_ex in zip(base_eval["sample_outputs"], ft_eval["sample_outputs"]):
        side_by_side.append(
            {
                "id": b_ex["id"],
                "topic": b_ex["topic"],
                "tier": b_ex["tier"],
                "student_argument": b_ex["student_argument"],
                "gold_score": b_ex["gold_score"],
                "gold_missing_precedent": b_ex["gold_missing_precedent"],
                "base_parsed": b_ex["parsed"],
                "base_raw": b_ex["raw_output"],
                "finetuned_parsed": f_ex["parsed"],
                "finetuned_raw": f_ex["raw_output"],
            }
        )

    report = {
        "base_model": BASE_MODEL_ID,
        "license": "Apache-2.0",
        "quantization": "4-bit NF4 bfloat16 (bitsandbytes)",
        "peft_method": "QLoRA (r=16, alpha=32, 6 epochs cosine, all linear projections)",
        "total_time_sec": round(time.perf_counter() - t0, 1),
        "train_loss_curve": train_losses,
        "val_loss_curve": val_losses,
        "base_metrics": {k: v for k, v in base_eval.items() if k != "sample_outputs"},
        "finetuned_metrics": {k: v for k, v in ft_eval.items() if k != "sample_outputs"},
        "side_by_side_examples": side_by_side,
    }
    (MODEL_DIR / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "side_by_side_examples"}, indent=2))

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
