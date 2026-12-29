"""Custom from-scratch PyTorch Transformer architectures for Module 2."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class IndianLegalEncoderClassifier(nn.Module):
    """BERT-style Encoder-only Transformer for (domain, provision) dual-head classification."""

    def __init__(
        self,
        *,
        vocab_size: int,
        num_domains: int,
        num_provisions: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        max_len: int = 192,
        dropout: float = 0.15,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.domain_head = nn.Linear(d_model, num_domains)
        self.provision_head = nn.Linear(d_model, num_provisions)
        self.apply(_init_transformer_weights)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        pad_mask = input_ids.eq(self.pad_id)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)

        # Masked mean pooling
        valid = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.domain_head(pooled), self.provision_head(pooled)


def _init_transformer_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()


class CausalSelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x


class IndianLegalCounterGPT(nn.Module):
    """GPT-style Decoder-only Causal Transformer for Indian legal counter-argument drafting."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        max_len: int = 256,
        dropout: float = 0.15,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [CausalSelfAttentionBlock(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(_init_transformer_weights)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device),
            diagonal=1,
        )
        for blk in self.blocks:
            x = blk(x, causal)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.25,
        eos_id: int = 2,
        device: Optional[torch.device] = None,
    ) -> list[int]:
        self.eval()
        dev = device or next(self.parameters()).device
        ids = list(prompt_ids[-(self.max_len - 1) :])
        for _ in range(max_new_tokens):
            ctx = torch.tensor([ids[-self.max_len :]], dtype=torch.long, device=dev)
            logits = self.forward(ctx)[0, -1, :].clone()

            # Apply repetition penalty over recently generated tokens
            gen_so_far = ids[len(prompt_ids) :]
            if repetition_penalty > 1.0 and gen_so_far:
                for prev_id in set(gen_so_far[-24:]):
                    if logits[prev_id] > 0:
                        logits[prev_id] /= repetition_penalty
                    else:
                        logits[prev_id] *= repetition_penalty

            if temperature <= 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[-1]] = float("-inf")
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[1:] = remove_mask[:-1].clone()
                    remove_mask[0] = False
                    logits[sorted_idx[remove_mask]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            ids.append(next_id)
            if next_id == eos_id:
                break
        return ids[len(prompt_ids) :]


class IndianLegalSeq2SeqSummarizer(nn.Module):
    """Encoder-Decoder Transformer summarizing Indian judgments into Issue | Ratio | Decision."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 512,
        max_len: int = 384,
        dropout: float = 0.15,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(_init_transformer_weights)
        self.lm_head.weight = self.tok_emb.weight

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = ids.shape
        pos = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        return self.drop(self.tok_emb(ids) + self.pos_emb(pos))

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        src_pad = src_ids.eq(self.pad_id)
        tgt_pad = tgt_ids.eq(self.pad_id)
        t_len = tgt_ids.size(1)
        tgt_causal = torch.triu(
            torch.full((t_len, t_len), float("-inf"), device=tgt_ids.device),
            diagonal=1,
        )
        out = self.transformer(
            src=self._embed(src_ids),
            tgt=self._embed(tgt_ids),
            tgt_mask=tgt_causal,
            src_key_padding_mask=src_pad,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.lm_head(out)

    @torch.no_grad()
    def generate(
        self,
        src_ids: list[int],
        *,
        bos_id: int = 1,
        eos_id: int = 2,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.25,
        device: Optional[torch.device] = None,
    ) -> list[int]:
        self.eval()
        dev = device or next(self.parameters()).device
        src = torch.tensor([src_ids[: self.max_len]], dtype=torch.long, device=dev)
        src_pad = src.eq(self.pad_id)
        memory = self.transformer.encoder(self._embed(src), src_key_padding_mask=src_pad)

        dec_ids = [bos_id]
        for _ in range(max_new_tokens):
            tgt = torch.tensor([dec_ids], dtype=torch.long, device=dev)
            t_len = tgt.size(1)
            tgt_causal = torch.triu(
                torch.full((t_len, t_len), float("-inf"), device=dev),
                diagonal=1,
            )
            dec_out = self.transformer.decoder(
                self._embed(tgt),
                memory,
                tgt_mask=tgt_causal,
                memory_key_padding_mask=src_pad,
            )
            logits = self.lm_head(dec_out[0, -1, :]).clone()
            if repetition_penalty > 1.0 and len(dec_ids) > 1:
                for prev_id in set(dec_ids[-20:]):
                    if prev_id in (bos_id, eos_id):
                        continue
                    if logits[prev_id] > 0:
                        logits[prev_id] /= repetition_penalty
                    else:
                        logits[prev_id] *= repetition_penalty
            next_id = int(torch.argmax(logits).item())
            dec_ids.append(next_id)
            if next_id == eos_id or len(dec_ids) >= self.max_len:
                break
        return dec_ids[1:]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
