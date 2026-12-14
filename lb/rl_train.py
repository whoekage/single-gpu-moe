"""Multi-step GRPO/DAPO + Cold-SFT trainer for Inkling-2-Mini using native InklingLoRA.

Fixes every flaw of the legacy 1-step row-scale trainer:
  1. Expressive Attention+Gate (r=16) + MoE Expert (r=4) LoRA exported directly to `*.lora.gguf` in ~2s.
  2. Exact per-token `old_logprobs` + `ref_logprobs` (`k3` KL on rollouts) + Tmax sampler-mismatch masking.
  3. DAPO dynamic group filtering (`0 < pass_rate < 1`), Dr. GRPO advantage (`R - mean(R)`),
     asymmetric clip-higher (`[1 - 0.20, 1 + 0.28]`), and true token-mean aggregation across macro-steps.
  4. Overlong truncation masking (truncated sequences excluded from policy loss, NO `-1.0` brevity trap).
  5. Multi-step `AdamW` with separate parameter-group learning rates (`lr_attn`, `lr_moe`) and grad clipping.
  6. Supports 4096-8192 token trajectories on a single 24 GB RTX 4090 via chunked attention + checkpointing.

Usage:
    .venv/bin/python3 -m lb.rl_train test-loss
    .venv/bin/python3 -m lb.rl_train grpo --model gg/vq_G10_v31.gguf --rollouts run/rollouts.jsonl --out-dir runs/rl_v1
    .venv/bin/python3 -m lb.rl_train sft  --model gg/vq_G10_v31.gguf --data run/sft.jsonl --out-dir runs/sft_v1
"""
import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'lb'))

import ink_lora as L
import ink_model as M


# ------------------------------------------------------------------ pure math core (unit-tested)

# Exact token sequence injected by llama.cpp --reasoning-budget when budget expires
# (`\nOkay, I have thought enough. Time to answer.\n</think>`). Must be masked from policy loss.
FORCED_BUDGET_TOKENS = (198, 36792, 11, 149904, 149952, 151994, 152188, 13, 152367, 149882, 150893, 13, 198, 200010)


def _find_subseq_indices(seq: list[int], sub: tuple[int, ...]) -> set[int]:
    """Return all element indices inside `seq` belonging to exact occurrences of `sub`."""
    m = len(sub)
    if m == 0 or len(seq) < m:
        return set()
    first = sub[0]
    hits = set()
    for i in range(len(seq) - m + 1):
        if seq[i] == first and tuple(seq[i:i + m]) == sub:
            hits.update(range(i, i + m))
    return hits


def _select_balanced_trainable(items: list[dict], max_k: int) -> list[dict]:
    """Deterministically keep up to `max_k` trainable items per group balanced across pos/neg advantages."""
    if max_k <= 0 or len(items) <= max_k:
        return items
    pos = sorted([x for x in items if x['adv'] > 0.0], key=lambda x: x['prompt_id'])
    neg = sorted([x for x in items if x['adv'] < 0.0], key=lambda x: x['prompt_id'])
    neu = sorted([x for x in items if x['adv'] == 0.0], key=lambda x: x['prompt_id'])
    chosen, pi, ni = [], 0, 0
    while len(chosen) < max_k and (pi < len(pos) or ni < len(neg)):
        if pi < len(pos) and (len(chosen) % 2 == 0 or ni >= len(neg)):
            chosen.append(pos[pi])
            pi += 1
        elif ni < len(neg):
            chosen.append(neg[ni])
            ni += 1
    for x in neu:
        if len(chosen) >= max_k:
            break
        chosen.append(x)
    return chosen


def prepare_grpo_samples(
    rows: list[dict],
    max_seq_len: int = 4096,
    mask_truncated: bool = True,
    soft_len_budget: int = 0,
    max_gen_len: int = 4096,
    len_penalty: float = 0.0,
    baseline_include_truncated: bool = False,
    forced_close_penalty: float = 0.0,
    baseline_include_too_long: bool = False,
    max_trainable_per_group: int = 0,
    max_total_samples: int = 0,
) -> tuple[list[dict], dict]:
    """Filter rollout rows into valid DAPO groups and assign Dr. GRPO advantages.

    Each output item has:
        tokens: list[int]         full token sequence [prompt + gen]
        mask:   list[int]         1 on model-generated tokens (aligned to tokens[1:]), 0 on prompt/tools
        adv:    float             Dr. GRPO advantage (R_eff - group_mean)
        sampler_logprobs: list[float] | None   aligned to mask==1 tokens
    """
    stats = {
        'total_rows': len(rows),
        'truncated_dropped': 0,
        'too_long_dropped': 0,
        'empty_dropped': 0,
        'forced_budget_seqs': 0,
        'forced_budget_tokens_masked': 0,
        'forced_penalized_seqs': 0,
        'groups_total': 0,
        'groups_zero_var': 0,
        'groups_kept': 0,
        'samples_kept': 0,
        'samples_before_cap': 0,
        'mean_reward_all': 0.0,
        'mean_reward_kept': 0.0,
    }
    by_group = collections.defaultdict(list)
    rewards_all = []
    for idx_r, r in enumerate(rows):
        pid = str(r.get('prompt_id') or r.get('id') or f"{r.get('group_id')}#{idx_r}")
        raw_rew = float(r['reward'])
        rewards_all.append(raw_rew)
        is_trunc = bool(r.get('truncated', False))
        if mask_truncated and is_trunc and not baseline_include_truncated:
            stats['truncated_dropped'] += 1
            continue
        pt = r.get('prompt_tokens') or []
        gt = r.get('gen_tokens') or []
        if not gt or not pt:
            stats['empty_dropped'] += 1
            continue
        toks = pt + gt
        if len(toks) > max_seq_len:
            stats['too_long_dropped'] += 1
            if baseline_include_too_long:
                eff_rew = 0.0 if (mask_truncated and is_trunc) else raw_rew
                by_group[str(r['group_id'])].append({
                    'prompt_id': pid,
                    'group_id': str(r['group_id']),
                    'tokens': toks,
                    'mask': [],
                    'raw_reward': eff_rew,
                    'reward': eff_rew,
                    'gen_len': len(gt),
                    'sampler_logprobs': None,
                    'is_truncated': True,
                })
            continue
        if mask_truncated and is_trunc:
            # Include truncated rollout with reward=0.0 in group baseline, mask out from training loss
            stats['truncated_dropped'] += 1
            by_group[str(r['group_id'])].append({
                'prompt_id': pid,
                'group_id': str(r['group_id']),
                'tokens': toks,
                'mask': [],
                'raw_reward': 0.0,
                'reward': 0.0,
                'gen_len': len(gt),
                'sampler_logprobs': None,
                'is_truncated': True,
            })
            continue

        # Build token mask aligned to predicted targets `toks[1:]` (length len(toks) - 1)
        if r.get('turn_mask') is not None:
            tm = list(r['turn_mask'])
            assert len(tm) == len(toks), (len(tm), len(toks))
            mask = [int(x) for x in tm[1:]]
        else:
            mask = [0] * (len(pt) - 1) + [1] * len(gt)

        slp = r.get('gen_logprobs')
        if slp is not None and len(slp) != sum(mask):
            slp = None

        # Zero out server-forced reasoning-budget closure tokens (keeps Tmax sampler_logprobs aligned)
        fb_gt_indices = _find_subseq_indices(gt, FORCED_BUDGET_TOKENS)
        if fb_gt_indices:
            offset = len(pt) - 1
            forced_m_indices = {offset + j for j in fb_gt_indices}
            if slp is not None:
                one_positions = [idx for idx, m in enumerate(mask) if m]
                slp = [lp for idx, lp in zip(one_positions, slp) if idx not in forced_m_indices]
            n_masked = 0
            for idx in forced_m_indices:
                if 0 <= idx < len(mask) and mask[idx]:
                    mask[idx] = 0
                    n_masked += 1
            if n_masked > 0:
                stats['forced_budget_seqs'] += 1
                stats['forced_budget_tokens_masked'] += n_masked

        if sum(mask) == 0:
            stats['empty_dropped'] += 1
            continue

        # Length and forced-close shaping apply ONLY to passing rollouts so all-fail tasks never learn "fail faster"
        rew = raw_rew
        if raw_rew > 0.5:
            if len_penalty > 0.0 and soft_len_budget > 0 and len(gt) > soft_len_budget:
                over = min(1.0, (len(gt) - soft_len_budget) / max(1, max_gen_len - soft_len_budget))
                rew = rew - len_penalty * over
            if forced_close_penalty > 0.0 and fb_gt_indices:
                rew = rew - forced_close_penalty
                stats['forced_penalized_seqs'] += 1

        by_group[str(r['group_id'])].append({
            'prompt_id': pid,
            'group_id': str(r['group_id']),
            'tokens': toks,
            'mask': mask,
            'raw_reward': raw_rew,
            'reward': rew,
            'gen_len': len(gt),
            'sampler_logprobs': slp,
            'is_truncated': False,
        })

    stats['mean_reward_all'] = float(np.mean(rewards_all)) if rewards_all else 0.0
    stats['groups_total'] = len(by_group)
    kept_groups = []
    for gid, items in by_group.items():
        if len(items) < 2:
            stats['groups_zero_var'] += 1
            continue
        raw_rs = np.array([x['raw_reward'] for x in items], dtype=np.float64)
        if float(raw_rs.std()) < 1e-6:
            stats['groups_zero_var'] += 1
            continue
        trainable = [x for x in items if not x.get('is_truncated', False)]
        if not trainable:
            stats['groups_zero_var'] += 1
            continue
        rs = np.array([x['reward'] for x in items], dtype=np.float64)
        mean_r = float(rs.mean())
        for x in trainable:
            x['adv'] = float(x['reward'] - mean_r)
        selected = _select_balanced_trainable(trainable, max_trainable_per_group)
        if selected:
            kept_groups.append((gid, selected))

    total_before = sum(len(sel) for _, sel in kept_groups)
    stats['samples_before_cap'] = total_before
    kept = []
    if max_total_samples > 0 and total_before > max_total_samples:
        for _, sel in kept_groups:
            if len(kept) + len(sel) <= max_total_samples:
                kept.extend(sel)
                stats['groups_kept'] += 1
    else:
        for _, sel in kept_groups:
            kept.extend(sel)
            stats['groups_kept'] += 1

    stats['samples_kept'] = len(kept)
    stats['mean_reward_kept'] = float(np.mean([x['reward'] for x in kept])) if kept else 0.0
    stats['mean_abs_adv'] = round(float(np.mean([abs(x['adv']) for x in kept])), 5) if kept else 0.0
    return kept, stats


def compute_dapo_token_terms(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    adv: torch.Tensor,
    valid_mask: torch.Tensor,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    beta_kl: float = 0.02,
) -> tuple[torch.Tensor, dict]:
    """Per-token DAPO clipped surrogate + k3 KL penalty (returns SUM over valid tokens for exact macro-batch normalization)."""
    m = valid_mask.float()
    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr1 = ratio * adv
    surr2 = clipped * adv
    pg_loss = -torch.minimum(surr1, surr2)

    if beta_kl > 0.0:
        kl_diff = (ref_logp - new_logp).clamp(-4.0, 4.0)
        kl_k3 = torch.exp(kl_diff) - kl_diff - 1.0
    else:
        kl_k3 = torch.zeros_like(new_logp)

    tok_loss = (pg_loss + beta_kl * kl_k3) * m
    n_tok = m.sum().clamp_min(1.0)
    with torch.no_grad():
        clip_frac = (((ratio < 1.0 - eps_low) & (adv < 0)) | ((ratio > 1.0 + eps_high) & (adv > 0))).float()
        metrics = {
            'n_tok': float(m.sum().item()),
            'pg_sum': float((pg_loss * m).sum().item()),
            'kl_sum': float((kl_k3 * m).sum().item()),
            'clip_sum': float((clip_frac * m).sum().item()),
            'ratio_mean': float(((ratio * m).sum() / n_tok).item()),
        }
    return tok_loss.sum(), metrics


def compute_gspo_seq_terms(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    adv_scalar: float,
    valid_mask: torch.Tensor,
    eps_low: float = 1e-2,
    eps_high: float = 1e-2,
    beta_kl: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Sequence-level GSPO surrogate loss + token-level k3 KL sum (arXiv:2612.12500 / Qwen GSPO)."""
    m = valid_mask.float()
    n_tok = m.sum().clamp_min(1.0)
    log_ratio_seq = (((new_logp - old_logp) * m).sum() / n_tok).clamp(-10.0, 10.0)
    s_i = torch.exp(log_ratio_seq)
    s_clip = torch.clamp(s_i, 1.0 - eps_low, 1.0 + eps_high)
    adv_t = torch.tensor(float(adv_scalar), dtype=new_logp.dtype, device=new_logp.device)
    pg_seq = -torch.minimum(s_i * adv_t, s_clip * adv_t)

    if beta_kl > 0.0:
        kl_diff = (ref_logp - new_logp).clamp(-4.0, 4.0)
        kl_k3 = (torch.exp(kl_diff) - kl_diff - 1.0) * m
    else:
        kl_k3 = torch.zeros_like(new_logp)

    with torch.no_grad():
        s_val = float(s_i.item())
        clip_pos = float((adv_scalar > 0.0) and (s_val > 1.0 + eps_high))
        clip_neg = float((adv_scalar < 0.0) and (s_val < 1.0 - eps_low))
        seq_clipped = float(clip_pos > 0.0 or clip_neg > 0.0)
        metrics = {
            'n_tok': float(m.sum().item()),
            'pg_seq': float(pg_seq.item()),
            'kl_sum': float(kl_k3.sum().item()),
            'seq_clipped': seq_clipped,
            'clip_pos': clip_pos,
            'clip_neg': clip_neg,
            'is_pos': float(adv_scalar > 0.0),
            'is_neg': float(adv_scalar < 0.0),
            'seq_ratio': s_val,
        }
    return pg_seq, kl_k3.sum(), metrics


def token_logprobs(model: M.Inkling, hidden: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Memory-efficient exact log_softmax gather over masked positions only (supports grad checkpointing).

    hidden:  [T, D]
    targets: [T] long
    mask:    [T] bool (only masked positions contribute to output; others get 0.0)
    returns: [T] float32 logp on masked positions
    """
    W = model.p['unembed'][:M.VOCAB].to(model.dt)
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return hidden.sum() * 0.0 + torch.zeros(targets.shape[0], device=hidden.device, dtype=torch.float32)

    h_sel = hidden.index_select(0, idx)
    t_sel = targets.index_select(0, idx)

    def part(a, t):
        logits = model.logits(a, W)
        return F.log_softmax(logits, dim=-1).gather(1, t[:, None])[:, 0]

    parts = []
    for o in range(0, h_sel.shape[0], chunk):
        a, t = h_sel[o:o + chunk], t_sel[o:o + chunk]
        lp = checkpoint(part, a, t, use_reentrant=False) if a.requires_grad else part(a, t)
        parts.append(lp)
    sel_lp = torch.cat(parts, 0)
    return torch.zeros(targets.shape[0], device=hidden.device, dtype=torch.float32).index_copy(0, idx, sel_lp) if sel_lp.numel() else torch.zeros(targets.shape[0], device=hidden.device, dtype=torch.float32)


def chunked_dwc_kway_kl(
    W_unembed: torch.Tensor,
    hidden_gen: torch.Tensor,
    cand_ids: torch.Tensor,
    teacher_logq: torch.Tensor,
    valid_mask_gen: torch.Tensor,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, int]:
    """Memory-efficient K-way restricted forward KL for Inkling-2-Mini (exact SOFTCAP=30.0 tanh)."""
    idx = torch.nonzero(valid_mask_gen, as_tuple=False).squeeze(-1)
    n_valid = int(idx.numel())
    if n_valid == 0:
        return hidden_gen.sum() * 0.0, 0

    def _kl_chunk(h_c, c_c, tq_c):
        w_sub = W_unembed[c_c].float()
        raw_dots = torch.einsum('cd,ckd->ck', h_c.float(), w_sub)
        logits_c = M.SOFTCAP * torch.tanh(raw_dots / M.SOFTCAP)
        log_p_c = F.log_softmax(logits_c, dim=-1)
        q_c = torch.exp(tq_c.float())
        return (q_c * (tq_c.float() - log_p_c)).sum()

    kl_total = hidden_gen.sum() * 0.0
    for s in range(0, n_valid, chunk_size):
        sel = idx[s:s + chunk_size]
        h_c = hidden_gen.index_select(0, sel)
        c_c = cand_ids.index_select(0, sel)
        tq_c = teacher_logq.index_select(0, sel)
        if h_c.requires_grad:
            kl_total = kl_total + checkpoint(_kl_chunk, h_c, c_c, tq_c, use_reentrant=False)
        else:
            kl_total = kl_total + _kl_chunk(h_c, c_c, tq_c)
    return kl_total, n_valid


def chunked_jsd_kplus1(
    W_vocab: torch.Tensor,
    hidden_gen: torch.Tensor,
    cand_ids: torch.Tensor,
    teacher_logq: torch.Tensor,
    valid_mask_gen: torch.Tensor,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, int]:
    """Memory-efficient K+1 bucket JSD over full vocabulary with residual mass bucket (bounded by ln 2)."""
    idx = torch.nonzero(valid_mask_gen, as_tuple=False).squeeze(-1)
    n_valid = int(idx.numel())
    if n_valid == 0:
        return hidden_gen.sum() * 0.0, 0

    cand_packed = (cand_ids.shape[0] == n_valid)

    def _jsd_chunk(h_c, c_c, tq_c):
        logits_full = (M.SOFTCAP * torch.tanh(F.linear(h_c.to(W_vocab.dtype), W_vocab) / M.SOFTCAP)).float()
        log_p_full = F.log_softmax(logits_full, dim=-1)
        p_k = torch.exp(log_p_full.gather(1, c_c))
        q_k = torch.exp(tq_c.float())
        p_r = (1.0 - p_k.sum(dim=-1, keepdim=True)).clamp(min=1e-7)
        q_r = (1.0 - q_k.sum(dim=-1, keepdim=True)).clamp(min=1e-7)
        P = torch.cat([p_k.clamp(min=1e-7), p_r], dim=-1)
        Q = torch.cat([q_k.clamp(min=1e-7), q_r], dim=-1)
        M_mix = (0.5 * (P + Q)).clamp(min=1e-7)
        jsd = 0.5 * (P * (P.log() - M_mix.log()) + Q * (Q.log() - M_mix.log())).sum(dim=-1)
        return jsd.sum()

    jsd_total = hidden_gen.sum() * 0.0
    for s in range(0, n_valid, chunk_size):
        sel = idx[s:s + chunk_size]
        h_c = hidden_gen.index_select(0, sel)
        if cand_packed:
            c_c = cand_ids[s:s + chunk_size].long()
            tq_c = teacher_logq[s:s + chunk_size]
        else:
            c_c = cand_ids.index_select(0, sel).long()
            tq_c = teacher_logq.index_select(0, sel)
        if h_c.requires_grad:
            jsd_total = jsd_total + checkpoint(_jsd_chunk, h_c, c_c, tq_c, use_reentrant=False)
        else:
            jsd_total = jsd_total + _jsd_chunk(h_c, c_c, tq_c)
    return jsd_total, n_valid


def prepare_sdpo_samples(
    rows: list[dict],
    max_seq_len: int = 4096,
    opd_clip: float = 2.0,
    mask_truncated: bool = False,
) -> tuple[list[dict], dict]:
    """Prepare scored privileged-teacher SDPO rollouts (DWC K-way or scalar fallback) with FORCED_BUDGET masking."""
    stats = {
        'total_rows': len(rows),
        'truncated_dropped': 0,
        'too_long_dropped': 0,
        'empty_dropped': 0,
        'forced_budget_seqs': 0,
        'forced_budget_tokens_masked': 0,
        'dwc_samples': 0,
        'samples_kept': 0,
        'mean_sdpo_adv': 0.0,
    }
    kept = []
    adv_vals = []
    mmap_cache: dict[str, np.memmap] = {}

    for r in rows:
        if mask_truncated and r.get('truncated', False):
            stats['truncated_dropped'] += 1
            continue
        pt = r.get('prompt_tokens') or []
        gt = r.get('gen_tokens') or []
        tlp = r.get('teacher_logprobs')
        if not pt or not gt or not tlp or len(tlp) != len(gt):
            stats['empty_dropped'] += 1
            continue
        toks = pt + gt
        if len(toks) > max_seq_len:
            stats['too_long_dropped'] += 1
            continue

        # Build generation mask aligned to `toks[1:]` (only gt tokens active)
        mask = [0] * (len(pt) - 1) + [1] * len(gt)
        slp = r.get('gen_logprobs')
        if slp is not None and len(slp) != len(gt):
            slp = None

        fb_gt_indices = _find_subseq_indices(gt, FORCED_BUDGET_TOKENS)
        fb_set = set(fb_gt_indices)
        if fb_set:
            offset = len(pt) - 1
            n_masked = 0
            for j in fb_set:
                if 0 <= offset + j < len(mask) and mask[offset + j]:
                    mask[offset + j] = 0
                    n_masked += 1
            if n_masked > 0:
                stats['forced_budget_seqs'] += 1
                stats['forced_budget_tokens_masked'] += n_masked

        if sum(mask) == 0:
            stats['empty_dropped'] += 1
            continue

        # Load DWC candidate tensor slice if available
        dwc_cand = None
        dwc_logq = None
        if r.get('dwc_cand_bin') and r.get('dwc_logq_bin') and int(r.get('dwc_len', 0)) == len(gt):
            cb, lb_p = r['dwc_cand_bin'], r['dwc_logq_bin']
            k = int(r['dwc_k'])
            off, ln = int(r['dwc_offset']), int(r['dwc_len'])
            if cb not in mmap_cache:
                mmap_cache[cb] = np.memmap(cb, dtype=np.int32, mode='r').reshape(-1, k)
            if lb_p not in mmap_cache:
                mmap_cache[lb_p] = np.memmap(lb_p, dtype=np.float32, mode='r').reshape(-1, k)
            dwc_cand = np.array(mmap_cache[cb][off:off + ln], dtype=np.int64)
            dwc_logq = np.array(mmap_cache[lb_p][off:off + ln], dtype=np.float32)
            stats['dwc_samples'] += 1

        # Compute clipped per-token reverse-KL scalar signal for fallback / monitoring
        adv_gt = [0.0] * len(gt)
        for j in range(len(gt)):
            if j in fb_set:
                continue
            s_v = float(slp[j]) if slp is not None else float(tlp[j])
            d = max(-opd_clip, min(opd_clip, float(tlp[j]) - s_v))
            adv_gt[j] = d
            adv_vals.append(d)

        kept.append({
            'group_id': str(r.get('group_id', '')),
            'group_kind': str(r.get('group_kind', '')),
            'tokens': toks,
            'pt_len': len(pt),
            'mask': mask,
            'teacher_lp_gt': tlp,
            'sampler_lp_gt': slp,
            'adv_gt': adv_gt,
            'dwc_cand': dwc_cand,
            'dwc_logq': dwc_logq,
        })

    stats['samples_kept'] = len(kept)
    stats['mean_sdpo_adv'] = round(float(np.mean(adv_vals)), 4) if adv_vals else 0.0
    return kept, stats


def _configure_fp32_determinism(compute_dtype: str) -> dict[str, bool]:
    """Ensure local 4090 cache passes and Modal cloud fp32 runs match strictly (no implicit cuDNN TF32)."""
    if compute_dtype == 'fp32':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return {
        'allow_tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32),
        'allow_tf32_cudnn': bool(torch.backends.cudnn.allow_tf32),
    }


def _parse_layers(spec: str) -> list[int] | None:
    """Parse layer index specification like '6-23' or '6,7,18-23' into a list of ints."""
    if not spec or not spec.strip():
        return None
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ------------------------------------------------------------------ training loops

def build_optimizer(lora: L.InklingLoRA, lr_attn: float, lr_moe: float, weight_decay: float):
    groups = []
    ap = lora.attn_params()
    mp = lora.moe_params()
    if ap and lr_attn > 0:
        groups.append({'params': ap, 'lr': lr_attn, 'weight_decay': weight_decay, 'name': 'attn'})
    if mp and lr_moe > 0:
        groups.append({'params': mp, 'lr': lr_moe, 'weight_decay': weight_decay, 'name': 'moe'})
    assert groups, 'no trainable LoRA parameters'
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return 1.0
    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _seq_sha(toks: list[int]) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(toks, dtype=np.int32).tobytes())
    return h.hexdigest()[:16]


def _file_fast_sha(path_str: str) -> str:
    if not path_str:
        return ''
    p = Path(path_str)
    if not p.is_file():
        return ''
    st = p.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode('ascii'))
    with p.open('rb') as f:
        h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()[:16]


def _samples_fingerprint(samples: list[dict]) -> str:
    h = hashlib.sha256()
    for s in sorted(samples, key=lambda x: x['prompt_id']):
        h.update(s['prompt_id'].encode('utf-8'))
        h.update(b':')
        h.update(_seq_sha(s['tokens']).encode('ascii'))
        h.update(b'\n')
    return h.hexdigest()


def save_grpo_ckpt(path: Path, lora: L.InklingLoRA, opt, opt_step: int, done_batches: int, history: list[dict], cum_gpu_s: float, step_times: list[float], epoch_batches: list[list[list[int]]], run_fp: str = '') -> None:
    _atomic_torch_save({
        'lora_state': {k: v.detach().cpu() for k, v in lora.state_dict().items()},
        'opt_state': opt.state_dict(),
        'opt_step': int(opt_step),
        'done_batches': int(done_batches),
        'history': history,
        'cum_gpu_s': float(cum_gpu_s),
        'step_times': list(step_times),
        'epoch_batches': epoch_batches,
        'run_fp': run_fp,
    }, path)


def run_grpo(args):
    dev = 'cuda'
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(line) for line in open(args.rollouts, encoding='utf-8') if line.strip()]
    samples, prep_stats = prepare_grpo_samples(
        raw_rows,
        max_seq_len=args.max_seq_len,
        mask_truncated=not args.keep_truncated,
        soft_len_budget=args.soft_len_budget,
        max_gen_len=args.max_gen_len,
        len_penalty=args.len_penalty,
        baseline_include_truncated=bool(getattr(args, 'baseline_include_truncated', False)),
        forced_close_penalty=float(getattr(args, 'forced_close_penalty', 0.0)),
        baseline_include_too_long=bool(getattr(args, 'baseline_include_too_long', False)),
        max_trainable_per_group=int(getattr(args, 'max_trainable_per_group', 0) or 0),
        max_total_samples=int(getattr(args, 'max_total_samples', 0) or 0),
    )
    print(json.dumps({'stage': 'prepare', **prep_stats}), flush=True)
    if not samples:
        print('No valid non-zero-variance groups to train on. Exiting cleanly.', flush=True)
        return

    t_load = time.time()
    tf32_flags = _configure_fp32_determinism(args.compute_dtype)
    comp_dt = torch.float32 if args.compute_dtype == 'fp32' else torch.bfloat16
    model, cd = L.load_base_for_training(args.model, args.vq_pt or None, device=dev, dtype=comp_dt)
    model.h16 = bool(args.h16)
    model.attn_chunk = args.attn_chunk
    dense_tgts = tuple(x.strip() for x in args.dense_targets.split(',') if x.strip())
    dense_ls = _parse_layers(args.dense_layers)
    moe_ls = _parse_layers(args.moe_layers)
    moe_dt = torch.float32 if getattr(args, 'moe_dtype', 'bf16') == 'fp32' else torch.bfloat16
    ref_lora_path = getattr(args, 'ref_lora', '') or ''
    if args.init_lora:
        lora = L.load_lora(args.init_lora, device=dev, dtype=torch.float32, moe_dtype=moe_dt)
    else:
        lora = L.InklingLoRA(
            r_attn=args.r_attn, alpha_attn=args.alpha_attn, dense_targets=dense_tgts,
            r_moe=args.r_moe, alpha_moe=args.alpha_moe,
            layers=dense_ls if dense_ls is not None else range(M.NL),
            moe_layers=moe_ls,
            device=dev, dtype=torch.float32, moe_dtype=moe_dt, seed=args.seed,
        )
    counts = lora.param_counts()
    print(json.dumps({'stage': 'load', 'sec': round(time.time() - t_load, 1), 'compute_dtype': args.compute_dtype, **tf32_flags, 'params_M': {k: round(v / 1e6, 2) for k, v in counts.items()}}), flush=True)

    # Phase 1: Cache ref_logp & old_logp (from offline cache + 4-example parity check, OR compute live)
    t_cache = time.time()
    save_ref_cache_p = getattr(args, 'save_ref_cache', '') or ''
    load_ref_cache_p = getattr(args, 'load_ref_cache', '') or ''
    strict_ref_cache = bool(getattr(args, 'strict_ref_cache', False))
    samples_fp = _samples_fingerprint(samples)
    mismatch_abs = []
    masked_mismatch_toks = 0
    total_gen_toks = 0
    mm_summary = {}
    used_ref_cache = False

    if load_ref_cache_p and Path(load_ref_cache_p).is_file():
        cache_obj = torch.load(load_ref_cache_p, map_location='cpu', weights_only=False)
        entries = cache_obj.get('entries') or {}
        cache_match = all(
            (s['prompt_id'] in entries and entries[s['prompt_id']].get('tok_sha') == _seq_sha(s['tokens']))
            for s in samples
        )
        if cache_match and not args.init_lora:
            L.attach_lora(model, cd, lora)
            # Verify 4 diverse examples (including longest sequence) live against cached ref_lp
            idx_by_len = sorted(range(len(samples)), key=lambda idx_s: len(samples[idx_s]['tokens']))
            probe_idxs = sorted({idx_by_len[0], idx_by_len[len(idx_by_len) // 3], idx_by_len[(2 * len(idx_by_len)) // 3], idx_by_len[-1]})
            parity_rows = []
            with torch.no_grad():
                lora.enabled = False
                for p_idx in probe_idxs:
                    sp = samples[p_idx]
                    ent = entries[sp['prompt_id']]
                    toks = torch.tensor([sp['tokens']], dtype=torch.long, device=dev)
                    vm_c = ent['valid_mask']
                    vm_d = vm_c.to(dev)
                    h_live = model.hidden(toks, ckpt=False)[0, :-1]
                    live_lp = token_logprobs(model, h_live, toks[0, 1:], vm_d).cpu()
                    diff_v = (live_lp - ent['ref_lp'])[vm_c]
                    abs_d = diff_v.abs()
                    parity_rows.append({
                        'prompt_id': sp['prompt_id'],
                        'seq_len': len(sp['tokens']),
                        'abs_mean_seq': round(float(diff_v.mean().abs().item()), 6),
                        'mean_abs_tok': round(float(abs_d.mean().item()), 6),
                        'frac_gt_0_2': round(float((abs_d > 0.2).float().mean().item()), 6),
                        'max_abs': round(float(abs_d.max().item()), 6),
                    })
                    del toks, vm_d, h_live
                lora.enabled = True
            parity_ok = all(
                r['abs_mean_seq'] <= 1e-3 and r['mean_abs_tok'] <= 1e-2 and r['frac_gt_0_2'] <= 0.005
                for r in parity_rows
            )
            print(json.dumps({'stage': 'ref_cache_parity', 'ok': parity_ok, 'probes': parity_rows}), flush=True)
            if parity_ok:
                for s in samples:
                    ent = entries[s['prompt_id']]
                    s['ref_lp'] = ent['ref_lp']
                    s['old_lp'] = ent['old_lp']
                    s['valid_mask'] = ent['valid_mask']
                    total_gen_toks += int(ent['valid_mask'].sum().item())
                mm_summary = cache_obj.get('mm_summary') or {}
                used_ref_cache = True
            elif strict_ref_cache:
                raise RuntimeError(f'[STOP_CRITERION] ref_cache parity check failed: {parity_rows}')
            else:
                print('[WARN] ref_cache parity check failed; falling back to live Phase 1 recompute.', flush=True)
        else:
            print(f'[WARN] ref_cache mismatch or init_lora set (cache_match={cache_match}); computing Phase 1 live.', flush=True)

    if not used_ref_cache:
        # Sort longest-to-shortest during no_grad caching to establish peak VRAM envelope safely
        cache_order = sorted(range(len(samples)), key=lambda idx_s: -len(samples[idx_s]['tokens']))
        with torch.no_grad():
            if ref_lora_path:
                ref_lora = L.load_lora(ref_lora_path, device=dev, dtype=torch.float32, moe_dtype=moe_dt)
                ref_lora.enabled = True
                L.attach_lora(model, cd, ref_lora)
                for idx_s in cache_order:
                    s = samples[idx_s]
                    toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
                    mask = torch.tensor(s['mask'], dtype=torch.bool, device=dev)
                    h_ref = model.hidden(toks, ckpt=False)[0, :-1]
                    s['ref_lp'] = token_logprobs(model, h_ref, toks[0, 1:], mask).cpu()
                del ref_lora
                torch.cuda.empty_cache()

            L.attach_lora(model, cd, lora)
            for idx_s in cache_order:
                s = samples[idx_s]
                toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
                mask = torch.tensor(s['mask'], dtype=torch.bool, device=dev)
                tgt = toks[0, 1:]

                if not ref_lora_path:
                    lora.enabled = False
                    h_ref = model.hidden(toks, ckpt=False)[0, :-1]
                    s['ref_lp'] = token_logprobs(model, h_ref, tgt, mask).cpu()

                lora.enabled = True
                if ref_lora_path and args.init_lora and os.path.abspath(args.init_lora) == os.path.abspath(ref_lora_path):
                    old_lp = s['ref_lp'].clone()
                elif args.init_lora:
                    h_old = model.hidden(toks, ckpt=False)[0, :-1]
                    old_lp = token_logprobs(model, h_old, tgt, mask).cpu()
                else:
                    # At step 0 with B=0 and no ref-lora, old policy == ref policy exactly (saves 50% cache time!)
                    old_lp = s['ref_lp'].clone()

                valid = mask.cpu().clone()
                total_gen_toks += int(valid.sum().item())
                if s['sampler_logprobs'] is not None and args.tmax_thresh > 0:
                    slp = torch.tensor(s['sampler_logprobs'], dtype=torch.float32)
                    idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    diff = (old_lp.index_select(0, idx) - slp).abs()
                    mismatch_abs.append(diff.numpy())
                    bad = diff > args.tmax_thresh
                    if bool(bad.any()):
                        valid[idx[bad]] = False
                        masked_mismatch_toks += int(bad.sum().item())

                s['old_lp'] = old_lp
                s['valid_mask'] = valid

        if mismatch_abs:
            arr = np.concatenate(mismatch_abs)
            mm_summary = {
                'mismatch_mean': round(float(arr.mean()), 4),
                'mismatch_p95': round(float(np.percentile(arr, 95)), 4),
                'mismatch_gt_0.1_pct': round(100.0 * float((arr > 0.1).mean()), 2),
                'tmax_masked_pct': round(100.0 * masked_mismatch_toks / max(1, total_gen_toks), 2),
            }

    print(json.dumps({'stage': 'cache_logprobs', 'from_cache': used_ref_cache, 'sec': round(time.time() - t_cache, 1), 'gen_tokens': total_gen_toks, **mm_summary}), flush=True)
    max_mm = float(getattr(args, 'max_mismatch_mean', 0.0) or 0.0)
    max_tm = float(getattr(args, 'max_tmax_pct', 0.0) or 0.0)
    if max_mm > 0.0 and mm_summary.get('mismatch_mean', 0.0) > max_mm:
        raise RuntimeError(f'[STOP_CRITERION] mismatch_mean={mm_summary.get("mismatch_mean")} > {max_mm}; aborting before training')
    if max_tm > 0.0 and mm_summary.get('tmax_masked_pct', 0.0) > max_tm:
        raise RuntimeError(f'[STOP_CRITERION] tmax_masked_pct={mm_summary.get("tmax_masked_pct")} > {max_tm}; aborting before training')

    if save_ref_cache_p:
        payload = {
            'meta': {
                'model_fast_sha': _file_fast_sha(args.model),
                'vq_fast_sha': _file_fast_sha(args.vq_pt),
                'torch_version': torch.__version__,
                'tf32_flags': tf32_flags,
                'samples_fp': samples_fp,
                'max_seq_len': args.max_seq_len,
                'n_samples': len(samples),
            },
            'mm_summary': mm_summary,
            'entries': {
                s['prompt_id']: {
                    'tok_sha': _seq_sha(s['tokens']),
                    'ref_lp': s['ref_lp'],
                    'old_lp': s['old_lp'],
                    'valid_mask': s['valid_mask'],
                }
                for s in samples
            },
        }
        _atomic_torch_save(payload, Path(save_ref_cache_p))
        print(json.dumps({'stage': 'save_ref_cache', 'path': save_ref_cache_p, 'n_entries': len(samples), 'sec_total': round(time.time() - t_start, 1)}), flush=True)
        return

    # Phase 2: Multi-step DAPO / GSPO optimization with whole-group batching, checkpointing, and budget guard
    run_fp = hashlib.sha256(json.dumps({
        'samples_fp': samples_fp,
        'cfg': {
            k: getattr(args, k, None)
            for k in (
                'r_attn', 'alpha_attn', 'dense_targets', 'r_moe', 'alpha_moe', 'moe_dtype',
                'lr_attn', 'lr_moe', 'beta_kl', 'weight_decay', 'grad_clip', 'epochs',
                'accum_seqs', 'group_batch', 'warmup_steps', 'loss_mode',
                'gspo_eps_low', 'gspo_eps_high', 'max_seq_len', 'compute_dtype', 'h16', 'seed',
            )
        },
    }, sort_keys=True, default=str).encode()).hexdigest()[:16]

    opt = build_optimizer(lora, args.lr_attn, args.lr_moe, args.weight_decay)
    base_lrs = [g['lr'] for g in opt.param_groups]
    ckpt_path = out_dir / 'ckpt_latest.pt'
    ckpt_every = int(getattr(args, 'ckpt_every', 0) or 0)
    do_resume = bool(getattr(args, 'resume', False))
    max_budget_usd = float(getattr(args, 'max_budget_usd', 0.0) or 0.0)
    gpu_usd_per_hr = float(getattr(args, 'gpu_usd_per_hr', 0.0) or 0.0)

    if do_resume and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if ckpt.get('run_fp') and ckpt.get('run_fp') != run_fp:
            raise RuntimeError(f'[STOP_CRITERION] stale ckpt_latest.pt: run_fp {ckpt.get("run_fp")} != {run_fp}')
        lora.load_state_dict({k: v.to(dev) for k, v in ckpt['lora_state'].items()})
        opt.load_state_dict(ckpt['opt_state'])
        opt_step = int(ckpt['opt_step'])
        done_batches = int(ckpt['done_batches'])
        history = list(ckpt['history'])
        cum_gpu_s_prior = float(ckpt.get('cum_gpu_s', 0.0)) + float(time.time() - t_start)
        hb = out_dir / 'cost_heartbeat.json'
        if hb.is_file():
            try:
                cum_gpu_s_prior = max(cum_gpu_s_prior, float(json.loads(hb.read_text())['cum_gpu_s']) + float(time.time() - t_start))
            except Exception:
                pass
        step_times = list(ckpt.get('step_times', []))
        epoch_batches = list(ckpt['epoch_batches'])
        print(json.dumps({'stage': 'resume_ckpt', 'opt_step': opt_step, 'done_batches': done_batches, 'cum_gpu_s_prior': round(cum_gpu_s_prior, 1), 'run_fp': run_fp}), flush=True)
    else:
        rng = np.random.default_rng(args.seed)
        accum = max(1, args.accum_seqs)
        use_group_batch = bool(getattr(args, 'group_batch', False))
        epoch_batches = []
        for ep in range(args.epochs):
            if use_group_batch:
                by_gid: dict[str, list[int]] = collections.defaultdict(list)
                for idx_s, s in enumerate(samples):
                    if bool(s['valid_mask'].any()):
                        by_gid[s['group_id']].append(idx_s)
                gids = list(by_gid.keys())
                gperm = rng.permutation(len(gids))
                ep_b: list[list[int]] = []
                cur: list[int] = []
                for gi in gperm:
                    g_idxs = by_gid[gids[int(gi)]]
                    if cur and len(cur) + len(g_idxs) > accum:
                        ep_b.append(cur)
                        cur = list(g_idxs)
                    else:
                        cur.extend(g_idxs)
                if cur:
                    if ep_b and len(cur) < max(2, accum // 2):
                        ep_b[-1].extend(cur)
                    else:
                        ep_b.append(cur)
            else:
                perm = rng.permutation(len(samples))
                ep_b = []
                for b0 in range(0, len(samples), accum):
                    cids = [int(i) for i in perm[b0:b0 + accum] if bool(samples[int(i)]['valid_mask'].any())]
                    if cids:
                        ep_b.append(cids)
            epoch_batches.append(ep_b)
        opt_step = 0
        done_batches = 0
        history = []
        cum_gpu_s_prior = float(time.time() - t_start)
        step_times = []

    flat_batches = [(ep, b_idx, active_ids) for ep, batches in enumerate(epoch_batches) for b_idx, active_ids in enumerate(batches)]
    total_opt_steps = max(1, len(flat_batches))
    warmup_steps = min(args.warmup_steps, max(1, total_opt_steps // 5))

    t_train = time.time()
    prev_ep = flat_batches[done_batches - 1][0] if done_batches > 0 else -1
    one_sided = 0
    kl_high_streak = 0
    max_kl_limit = float(getattr(args, 'max_kl', 0.0) or 0.0)
    stopped_reason = ''
    for global_b_idx in range(done_batches, len(flat_batches)):
        ep, _, active_ids = flat_batches[global_b_idx]
        if getattr(args, 'save_every_epoch', False) and prev_ep != -1 and ep != prev_ep:
            ep_dir = out_dir / f'epoch_{prev_ep + 1}'
            ep_dir.mkdir(parents=True, exist_ok=True)
            L.save_lora(lora, ep_dir / 'adapter.pt', extra={'epoch': prev_ep + 1, 'history': history})
            L.export_gguf_lora(lora, ep_dir / 'adapter.lora.gguf', dtype='f16')
            print(json.dumps({'stage': 'epoch_ckpt', 'epoch': prev_ep + 1, 'gguf_lora': str(ep_dir / 'adapter.lora.gguf')}), flush=True)
        prev_ep = ep

        t_step0 = time.time()
        macro_toks = sum(int(samples[i]['valid_mask'].sum().item()) for i in active_ids)
        if macro_toks == 0 or not active_ids:
            done_batches = global_b_idx + 1
            continue

        mult = lr_mult(opt_step, total_opt_steps, warmup_steps)
        for g, blr in zip(opt.param_groups, base_lrs):
            g['lr'] = blr * mult
        opt.zero_grad(set_to_none=True)

        loss_mode = getattr(args, 'loss_mode', 'dapo')
        n_active = float(len(active_ids))
        agg = {
            'n_tok': 0.0, 'pg_sum': 0.0, 'kl_sum': 0.0, 'clip_sum': 0.0, 'ratio_w': 0.0,
            'n_seq': 0.0, 'seq_pg_sum': 0.0, 'seq_clip_sum': 0.0, 'seq_ratio_sum': 0.0,
            'seq_clip_pos': 0.0, 'seq_clip_neg': 0.0, 'n_pos': 0.0, 'n_neg': 0.0,
        }
        for i in active_ids:
            s = samples[i]
            vm = s['valid_mask'].to(dev)
            toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
            tgt = toks[0, 1:]
            hs = model.hidden(toks, ckpt=True)[0, :-1]
            new_lp = token_logprobs(model, hs, tgt, vm)
            old_lp = s['old_lp'].to(dev)
            ref_lp = s['ref_lp'].to(dev)

            if loss_mode == 'gspo':
                pg_seq, kl_sum_t, met = compute_gspo_seq_terms(
                    new_lp, old_lp, ref_lp, s['adv'], vm,
                    eps_low=args.gspo_eps_low, eps_high=args.gspo_eps_high, beta_kl=args.beta_kl,
                )
                loss_i = pg_seq / n_active + (args.beta_kl * kl_sum_t) / float(macro_toks)
                loss_i.backward()
                agg['n_tok'] += met['n_tok']
                agg['n_seq'] += 1.0
                agg['seq_pg_sum'] += met['pg_seq']
                agg['kl_sum'] += met['kl_sum']
                agg['seq_clip_sum'] += met['seq_clipped']
                agg['seq_clip_pos'] += met['clip_pos']
                agg['seq_clip_neg'] += met['clip_neg']
                agg['n_pos'] += met['is_pos']
                agg['n_neg'] += met['is_neg']
                agg['seq_ratio_sum'] += met['seq_ratio']
                del loss_i, pg_seq, kl_sum_t
            else:
                adv_t = torch.full_like(new_lp, s['adv'])
                loss_sum, met = compute_dapo_token_terms(
                    new_lp, old_lp, ref_lp, adv_t, vm,
                    eps_low=args.eps_low, eps_high=args.eps_high, beta_kl=args.beta_kl,
                )
                # Divide by macro_toks BEFORE backward -> exact token-mean over macro-batch!
                (loss_sum / float(macro_toks)).backward()
                agg['n_tok'] += met['n_tok']
                agg['pg_sum'] += met['pg_sum']
                agg['kl_sum'] += met['kl_sum']
                agg['clip_sum'] += met['clip_sum']
                agg['ratio_w'] += met['ratio_mean'] * met['n_tok']
                del loss_sum
            del hs, new_lp

        all_p = [p for g in opt.param_groups for p in g['params'] if p.grad is not None]
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_p, args.grad_clip).item()) if all_p else 0.0
        opt.step()
        opt_step += 1
        done_batches = global_b_idx + 1
        dt_step = time.time() - t_step0
        step_times.append(round(dt_step, 3))
        cum_gpu_s = cum_gpu_s_prior + (time.time() - t_train)

        nt = max(1.0, agg['n_tok'])
        ns = max(1.0, agg['n_seq'])
        row = {
            'step': opt_step, 'epoch': ep + 1, 'loss_mode': loss_mode,
            'pg_loss': round((agg['seq_pg_sum'] / ns) if loss_mode == 'gspo' else (agg['pg_sum'] / nt), 5),
            'kl_k3': round(agg['kl_sum'] / nt, 5),
            'clip_frac': round((agg['seq_clip_sum'] / ns) if loss_mode == 'gspo' else (agg['clip_sum'] / nt), 4),
            'ratio': round((agg['seq_ratio_sum'] / ns) if loss_mode == 'gspo' else (agg['ratio_w'] / nt), 6 if loss_mode == 'gspo' else 4),
            'grad_norm': round(gnorm, 4),
            'lr_attn': round(opt.param_groups[0]['lr'], 7),
            'tokens': int(agg['n_tok']),
            'step_s': round(dt_step, 2),
            'cum_gpu_s': round(cum_gpu_s, 1),
            'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        if loss_mode == 'gspo':
            row['clip_frac_pos'] = round(agg['seq_clip_pos'] / max(1.0, agg['n_pos']), 4)
            row['clip_frac_neg'] = round(agg['seq_clip_neg'] / max(1.0, agg['n_neg']), 4)
            row['seqs'] = int(agg['n_seq'])
        history.append(row)
        print(json.dumps(row), flush=True)
        (out_dir / 'cost_heartbeat.json').write_text(json.dumps({'cum_gpu_s': round(cum_gpu_s, 1), 'opt_step': opt_step}))
        torch.cuda.empty_cache()

        if loss_mode == 'gspo' and agg['n_neg'] >= 4:
            one_sided = one_sided + 1 if (row['clip_frac_neg'] > 0.5 and row['clip_frac_pos'] < 0.1) else 0
            if one_sided >= 3:
                stopped_reason = f'gspo_one_sided_clip(step={opt_step})'
                print(json.dumps({'stage': 'gspo_one_sided_clip', 'opt_step': opt_step}), flush=True)
                save_grpo_ckpt(ckpt_path, lora, opt, opt_step, done_batches, history, cum_gpu_s, step_times, epoch_batches, run_fp)
                break

        if max_kl_limit > 0.0:
            kl_high_streak = (kl_high_streak + 1) if (row['kl_k3'] > max_kl_limit) else 0
            if kl_high_streak >= 2:
                stopped_reason = f'max_kl_stop(step={opt_step},kl={row["kl_k3"]:.5f})'
                print(json.dumps({'stage': 'max_kl_stop', 'opt_step': opt_step, 'kl_k3': row['kl_k3'], 'limit': max_kl_limit}), flush=True)
                save_grpo_ckpt(ckpt_path, lora, opt, opt_step, done_batches, history, cum_gpu_s, step_times, epoch_batches, run_fp)
                break

        if ckpt_every > 0 and (opt_step % ckpt_every == 0):
            save_grpo_ckpt(ckpt_path, lora, opt, opt_step, done_batches, history, cum_gpu_s, step_times, epoch_batches, run_fp)

        # Cumulative cost guard across preemption restarts
        if max_budget_usd > 0.0 and gpu_usd_per_hr > 0.0:
            spent_usd = (cum_gpu_s / 3600.0) * gpu_usd_per_hr * 1.12
            rem_steps = len(flat_batches) - done_batches
            mean_step_s = float(np.mean(step_times)) if step_times else dt_step
            proj_total_usd = spent_usd + (rem_steps * mean_step_s / 3600.0) * gpu_usd_per_hr * 1.12
            if spent_usd >= 0.92 * max_budget_usd or (opt_step >= 3 and rem_steps > 0 and proj_total_usd > max_budget_usd * 1.05):
                stopped_reason = f'budget_stop(spent=${spent_usd:.2f},proj=${proj_total_usd:.2f},limit=${max_budget_usd:.2f})'
                print(json.dumps({'stage': 'budget_stop', 'opt_step': opt_step, 'spent_usd': round(spent_usd, 3), 'proj_total_usd': round(proj_total_usd, 3), 'limit_usd': max_budget_usd}), flush=True)
                save_grpo_ckpt(ckpt_path, lora, opt, opt_step, done_batches, history, cum_gpu_s, step_times, epoch_batches, run_fp)
                break

    if getattr(args, 'save_every_epoch', False) and prev_ep != -1 and not stopped_reason:
        ep_dir = out_dir / f'epoch_{prev_ep + 1}'
        ep_dir.mkdir(parents=True, exist_ok=True)
        L.save_lora(lora, ep_dir / 'adapter.pt', extra={'epoch': prev_ep + 1, 'history': history})
        L.export_gguf_lora(lora, ep_dir / 'adapter.lora.gguf', dtype='f16')
        print(json.dumps({'stage': 'epoch_ckpt', 'epoch': prev_ep + 1, 'gguf_lora': str(ep_dir / 'adapter.lora.gguf')}), flush=True)

    # Phase 3: Save PyTorch LoRA state + 2-second native GGUF LoRA export
    t_exp = time.time()
    pt_path = out_dir / 'adapter.pt'
    gguf_path = out_dir / 'adapter.lora.gguf'
    L.save_lora(lora, pt_path, extra={'prep': prep_stats, 'mismatch': mm_summary, 'history': history, 'stopped_reason': stopped_reason})
    L.export_gguf_lora(lora, gguf_path, dtype='f16')
    summary = {
        'stage': 'done',
        'pt_path': str(pt_path),
        'gguf_lora': str(gguf_path),
        'gguf_mb': round(gguf_path.stat().st_size / 1e6, 1),
        'opt_steps': opt_step,
        'stopped_reason': stopped_reason,
        'sec_train': round(time.time() - t_train, 1),
        'sec_export': round(time.time() - t_exp, 2),
        'sec_total': round(time.time() - t_start, 1),
        'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out_dir / 'train_summary.json').write_text(json.dumps({**summary, 'prep': prep_stats, 'mismatch': mm_summary, 'history': history}, indent=2))
    print(json.dumps(summary), flush=True)


def _load_sft_samples(path: str | Path, max_seq_len: int) -> list[dict]:
    raw_rows = [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]
    samples = []
    for r in raw_rows:
        pt = r.get('prompt_tokens') or []
        gt = r.get('gen_tokens') or []
        toks = pt + gt
        if not pt or not gt or len(toks) > max_seq_len:
            continue
        if r.get('turn_mask') is not None:
            mask = [int(x) for x in r['turn_mask'][1:]]
        else:
            mask = [0] * (len(pt) - 1) + [1] * len(gt)
        if sum(mask) > 0:
            samples.append({'tokens': toks, 'mask': mask})
    return samples


@torch.no_grad()
def _eval_sft_ce(model, val_samples: list[dict], dev: str) -> tuple[float, int]:
    nll_sum = 0.0
    tok_sum = 0
    for s in val_samples:
        toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
        vm = torch.tensor(s['mask'], dtype=torch.bool, device=dev)
        hs = model.hidden(toks, ckpt=False)[0, :-1]
        lp = token_logprobs(model, hs, toks[0, 1:], vm)
        nll_sum += float((-(lp * vm.float())).sum().item())
        tok_sum += int(vm.sum().item())
        del hs, lp
    return (nll_sum / max(1, tok_sum)), tok_sum


def run_sft(args):
    """Token-mean Cold-SFT on verified trajectories with prompt/tool masking and native GGUF LoRA export."""
    dev = 'cuda'
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = _load_sft_samples(args.data, args.max_seq_len)
    raw_n = sum(1 for l in open(args.data, encoding='utf-8') if l.strip())
    print(json.dumps({'stage': 'prepare_sft', 'total': raw_n, 'kept': len(samples)}), flush=True)
    if not samples:
        return
    val_samples = _load_sft_samples(args.val_data, args.max_seq_len) if getattr(args, 'val_data', '') else []
    if getattr(args, 'val_data', ''):
        print(json.dumps({'stage': 'prepare_sft_val', 'kept': len(val_samples)}), flush=True)

    tf32_flags = _configure_fp32_determinism(args.compute_dtype)
    comp_dt = torch.float32 if args.compute_dtype == 'fp32' else torch.bfloat16
    model, cd = L.load_base_for_training(args.model, args.vq_pt or None, device=dev, dtype=comp_dt)
    model.h16 = bool(args.h16)
    model.attn_chunk = args.attn_chunk
    dense_tgts = tuple(x.strip() for x in args.dense_targets.split(',') if x.strip())
    dense_ls = _parse_layers(args.dense_layers)
    moe_ls = _parse_layers(args.moe_layers)
    moe_dt = torch.float32 if getattr(args, 'moe_dtype', 'bf16') == 'fp32' else torch.bfloat16
    lora = L.load_lora(args.init_lora, device=dev, dtype=torch.float32, moe_dtype=moe_dt) if args.init_lora else L.InklingLoRA(
        r_attn=args.r_attn, alpha_attn=args.alpha_attn, dense_targets=dense_tgts,
        r_moe=args.r_moe, alpha_moe=args.alpha_moe,
        layers=dense_ls if dense_ls is not None else range(M.NL),
        moe_layers=moe_ls,
        device=dev, dtype=torch.float32, moe_dtype=moe_dt, seed=args.seed,
    )
    L.attach_lora(model, cd, lora)
    print(json.dumps({'stage': 'load_sft', 'compute_dtype': args.compute_dtype, **tf32_flags}), flush=True)
    opt = build_optimizer(lora, args.lr_attn, args.lr_moe, args.weight_decay)
    base_lrs = [g['lr'] for g in opt.param_groups]
    rng = np.random.default_rng(args.seed)

    accum = max(1, args.accum_seqs)
    total_opt_steps = max(1, args.epochs * math.ceil(len(samples) / accum))
    warmup_steps = min(args.warmup_steps, max(1, total_opt_steps // 5))
    val_every = int(getattr(args, 'val_every_steps', 0) or 0)
    opt_step = 0
    history = []
    val_history = []
    best_val_ce = float('inf')
    best_epoch = 0
    base_val_ce = None
    stopped_reason = ''

    def _run_val(ep_idx: int) -> float | None:
        nonlocal best_val_ce, best_epoch
        if not val_samples:
            return None
        torch.cuda.empty_cache()
        v_ce, v_toks = _eval_sft_ce(model, val_samples, dev)
        rec = {'stage': 'val_sft', 'epoch': ep_idx, 'step': opt_step, 'val_ce': round(v_ce, 5), 'val_toks': v_toks}
        val_history.append(rec)
        print(json.dumps(rec), flush=True)
        if v_ce < best_val_ce:
            best_val_ce = v_ce
            best_epoch = ep_idx
            b_dir = out_dir / 'best'
            b_dir.mkdir(parents=True, exist_ok=True)
            L.save_lora(lora, b_dir / 'adapter.pt', extra={'epoch': ep_idx, 'step': opt_step, 'val_ce': v_ce, 'history': history, 'val_history': val_history})
            L.export_gguf_lora(lora, b_dir / 'adapter.lora.gguf', dtype='f16')
        return v_ce

    if val_samples:
        base_val_ce = _run_val(0)

    for ep in range(args.epochs):
        prev_best_val = best_val_ce
        perm = rng.permutation(len(samples))
        for b0 in range(0, len(samples), accum):
            chunk_ids = perm[b0:b0 + accum]
            macro_toks = sum(sum(samples[i]['mask']) for i in chunk_ids)
            if macro_toks == 0:
                continue
            mult = lr_mult(opt_step, total_opt_steps, warmup_steps)
            for g, blr in zip(opt.param_groups, base_lrs):
                g['lr'] = blr * mult
            opt.zero_grad(set_to_none=True)
            nll_sum = 0.0
            for i in chunk_ids:
                s = samples[i]
                toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
                vm = torch.tensor(s['mask'], dtype=torch.bool, device=dev)
                hs = model.hidden(toks, ckpt=True)[0, :-1]
                lp = token_logprobs(model, hs, toks[0, 1:], vm)
                loss = -(lp * vm.float()).sum()
                (loss / float(macro_toks)).backward()
                nll_sum += float(loss.item())
                del hs, lp, loss
            all_p = [p for g in opt.param_groups for p in g['params'] if p.grad is not None]
            gnorm = float(torch.nn.utils.clip_grad_norm_(all_p, args.grad_clip).item()) if all_p else 0.0
            opt.step()
            opt_step += 1
            row = {'step': opt_step, 'epoch': ep + 1, 'ce_loss': round(nll_sum / macro_toks, 4), 'grad_norm': round(gnorm, 4), 'tokens': macro_toks}
            history.append(row)
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()
            if val_every > 0 and opt_step % val_every == 0:
                _run_val(ep + 1)
        if getattr(args, 'save_every_epoch', False):
            ep_dir = out_dir / f'epoch_{ep + 1}'
            ep_dir.mkdir(parents=True, exist_ok=True)
            L.save_lora(lora, ep_dir / 'adapter.pt', extra={'epoch': ep + 1, 'history': history})
            L.export_gguf_lora(lora, ep_dir / 'adapter.lora.gguf', dtype='f16')
            print(json.dumps({'stage': 'epoch_ckpt', 'epoch': ep + 1, 'gguf_lora': str(ep_dir / 'adapter.lora.gguf')}), flush=True)
        if val_samples:
            ep_val = _run_val(ep + 1)
            if ep_val is not None and ep_val >= prev_best_val:
                stopped_reason = 'early_stop_val_ce'
                break

    pt_path = out_dir / 'adapter.pt'
    gguf_path = out_dir / 'adapter.lora.gguf'
    L.save_lora(lora, pt_path, extra={'history': history, 'val_history': val_history})
    L.export_gguf_lora(lora, gguf_path, dtype='f16')
    summary = {
        'stage': 'done_sft',
        'pt_path': str(pt_path),
        'gguf_lora': str(gguf_path),
        'best_gguf_lora': str(out_dir / 'best' / 'adapter.lora.gguf') if val_samples else str(gguf_path),
        'opt_steps': opt_step,
        'stopped_reason': stopped_reason,
        'base_val_ce': round(base_val_ce, 5) if base_val_ce is not None else None,
        'best_val_ce': round(best_val_ce, 5) if val_samples else None,
        'best_epoch': best_epoch if val_samples else None,
        'sec_total': round(time.time() - t_start, 1),
        'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        'val_history': val_history,
        'history': history,
    }
    (out_dir / 'train_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('history', 'val_history')}, flush=True))


def _find_answer_start_in_gen(gt: list[int]) -> int | None:
    """Return first token index in `gt` belonging to the final answer (strictly after `<|content_text|>` 200004)."""
    n = len(gt)
    for i in range(n - 2):
        if gt[i] == 200010 and gt[i + 1] == 200001 and gt[i + 2] == 200004:
            return i + 3
    if n >= 2 and gt[0] == 200001 and gt[1] == 200004:
        return 2
    return None


def prepare_pytorch_sdpo_samples(
    rows: list[dict],
    max_seq_len: int = 4096,
    sdpo_scope: str = 'answer_only',
    mask_truncated: bool = True,
) -> tuple[list[dict], dict]:
    """Prepare pure-PyTorch SDPO samples (privileged failures + blind anchors) without engine mismatch."""
    stats = {
        'total_rows': len(rows),
        'truncated_dropped': 0,
        'too_long_dropped': 0,
        'teacher_too_long_dropped': 0,
        'no_answer_tokens_dropped': 0,
        'empty_dropped': 0,
        'forced_budget_seqs': 0,
        'forced_budget_tokens_masked': 0,
        'priv_samples': 0,
        'anchor_samples': 0,
        'null_samples': 0,
        'samples_kept': 0,
    }
    kept = []
    for r in rows:
        if mask_truncated and r.get('truncated', False):
            stats['truncated_dropped'] += 1
            continue
        pt = r.get('prompt_tokens') or []
        gt = r.get('gen_tokens') or []
        t_pt = r.get('teacher_prompt_tokens') or pt
        if not pt or not gt or not t_pt:
            stats['empty_dropped'] += 1
            continue
        toks = pt + gt
        if len(toks) > max_seq_len:
            stats['too_long_dropped'] += 1
            continue
        t_toks = t_pt + gt
        if len(t_toks) > max_seq_len:
            stats['teacher_too_long_dropped'] += 1
            continue

        if sdpo_scope == 'answer_only':
            ans_start = _find_answer_start_in_gen(gt)
            if ans_start is None or ans_start >= len(gt):
                stats['no_answer_tokens_dropped'] += 1
                continue
            vm_gen = [j >= ans_start for j in range(len(gt))]
        else:
            vm_gen = [True] * len(gt)

        fb_gt_indices = _find_subseq_indices(gt, FORCED_BUDGET_TOKENS)
        if fb_gt_indices:
            n_masked = 0
            for j in fb_gt_indices:
                if 0 <= j < len(vm_gen) and vm_gen[j]:
                    vm_gen[j] = False
                    n_masked += 1
            if n_masked > 0:
                stats['forced_budget_seqs'] += 1
                stats['forced_budget_tokens_masked'] += n_masked

        if not any(vm_gen):
            stats['empty_dropped'] += 1
            continue

        is_anchor = bool(r.get('is_anchor', False))
        is_null = (t_pt == pt)
        w = float(r.get('weight', 0.25 if is_anchor else 1.0))
        if is_anchor:
            stats['anchor_samples'] += 1
        else:
            stats['priv_samples'] += 1
        if is_null:
            stats['null_samples'] += 1

        kept.append({
            'group_id': str(r.get('group_id', '')),
            'group_kind': str(r.get('group_kind', '')),
            'tokens': toks,
            't_tokens': t_toks,
            'pt_len': len(pt),
            't_pt_len': len(t_pt),
            'gt': gt,
            'vm_gen': vm_gen,
            'mask': [0] * (len(pt) - 1) + [1 if x else 0 for x in vm_gen],
            'is_anchor': is_anchor,
            'is_null': is_null,
            'weight': w,
        })

    stats['samples_kept'] = len(kept)
    return kept, stats


def run_sdpo(args):
    """Privileged-teacher SDPO (pure-PyTorch K+1 JSD default or precomputed DWC) with ref k3 KL anchor."""
    dev = 'cuda'
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_backend = getattr(args, 'teacher_backend', 'pytorch')
    raw_rows = [json.loads(line) for line in open(args.rollouts, encoding='utf-8') if line.strip()]
    if teacher_backend == 'pytorch':
        samples, prep_stats = prepare_pytorch_sdpo_samples(
            raw_rows,
            max_seq_len=args.max_seq_len,
            sdpo_scope=getattr(args, 'sdpo_scope', 'answer_only'),
            mask_truncated=not args.keep_truncated,
        )
    else:
        samples, prep_stats = prepare_sdpo_samples(
            raw_rows, max_seq_len=args.max_seq_len, opd_clip=args.opd_clip, mask_truncated=not args.keep_truncated,
        )
    print(json.dumps({'stage': 'prepare_sdpo', 'teacher_backend': teacher_backend, **prep_stats}), flush=True)
    if not samples:
        print('No valid SDPO samples. Exiting cleanly.', flush=True)
        return

    t_load = time.time()
    tf32_flags = _configure_fp32_determinism(args.compute_dtype)
    comp_dt = torch.float32 if args.compute_dtype == 'fp32' else torch.bfloat16
    model, cd = L.load_base_for_training(args.model, args.vq_pt or None, device=dev, dtype=comp_dt)
    model.h16 = bool(args.h16)
    model.attn_chunk = args.attn_chunk
    dense_tgts = tuple(x.strip() for x in args.dense_targets.split(',') if x.strip())
    dense_ls = _parse_layers(args.dense_layers)
    moe_ls = _parse_layers(args.moe_layers)
    ref_lora_path = getattr(args, 'ref_lora', '') or ''
    moe_dt = torch.float32 if getattr(args, 'moe_dtype', 'bf16') == 'fp32' else torch.bfloat16
    lora = L.load_lora(args.init_lora, device=dev, dtype=torch.float32, moe_dtype=moe_dt) if args.init_lora else L.InklingLoRA(
        r_attn=args.r_attn, alpha_attn=args.alpha_attn, dense_targets=dense_tgts,
        r_moe=args.r_moe, alpha_moe=args.alpha_moe,
        layers=dense_ls if dense_ls is not None else range(M.NL), moe_layers=moe_ls,
        device=dev, dtype=torch.float32, moe_dtype=moe_dt, seed=args.seed,
    )
    W_vocab = model.p['unembed'][:M.VOCAB].to(model.dt)
    counts = lora.param_counts()
    print(json.dumps({'stage': 'load_sdpo', 'sec': round(time.time() - t_load, 1), 'compute_dtype': args.compute_dtype, **tf32_flags, 'params_M': {k: round(v / 1e6, 2) for k, v in counts.items()}}), flush=True)

    # Cache ref_lp (base or --ref-lora), old_lp (student snapshot), and pure-PyTorch teacher K+1 JSD targets
    t_cache = time.time()
    trimmed_cnt = 0
    total_toks = 0
    null_jsd_sum = 0.0
    null_jsd_toks = 0
    topk = max(1, int(getattr(args, 'jsd_topk', 32)))
    with torch.no_grad():
        if ref_lora_path:
            ref_lora = L.load_lora(ref_lora_path, device=dev, dtype=torch.float32, moe_dtype=moe_dt)
            ref_lora.enabled = True
            L.attach_lora(model, cd, ref_lora)
            for s in samples:
                toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
                mask = torch.tensor(s['mask'], dtype=torch.bool, device=dev)
                h_ref = model.hidden(toks, ckpt=False)[0, :-1]
                s['ref_lp'] = token_logprobs(model, h_ref, toks[0, 1:], mask).cpu()
            del ref_lora
            torch.cuda.empty_cache()

        L.attach_lora(model, cd, lora)
        for s in samples:
            toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
            mask = torch.tensor(s['mask'], dtype=torch.bool, device=dev)
            tgt = toks[0, 1:]

            if not ref_lora_path:
                lora.enabled = False
                h_ref = model.hidden(toks, ckpt=False)[0, :-1]
                s['ref_lp'] = token_logprobs(model, h_ref, tgt, mask).cpu()

            lora.enabled = True
            h_old_cached = None
            if teacher_backend == 'pytorch':
                # Always get hidden states for student snapshot when needed by preflight null check or init_lora
                if args.init_lora or s['is_null']:
                    h_old_cached = model.hidden(toks, ckpt=False)[0, :-1]
                    old_lp = token_logprobs(model, h_old_cached, tgt, mask).cpu()
                else:
                    old_lp = s['ref_lp'].clone()
            elif ref_lora_path and args.init_lora and os.path.abspath(args.init_lora) == os.path.abspath(ref_lora_path):
                old_lp = s['ref_lp'].clone()
            elif args.init_lora:
                h_old = model.hidden(toks, ckpt=False)[0, :-1]
                old_lp = token_logprobs(model, h_old, tgt, mask).cpu()
            else:
                old_lp = s['ref_lp'].clone()

            valid = mask.cpu().clone()
            off = s['pt_len'] - 1

            if teacher_backend == 'pytorch':
                vm_gen_cpu = torch.tensor(s['vm_gen'], dtype=torch.bool)
                idx_gen_val = torch.nonzero(vm_gen_cpu, as_tuple=False).squeeze(-1)
                n_val = int(idx_gen_val.numel())

                if s['is_null']:
                    assert h_old_cached is not None
                    h_t_val = h_old_cached[off:].index_select(0, idx_gen_val.to(dev))
                else:
                    t_toks = torch.tensor([s['t_tokens']], dtype=torch.long, device=dev)
                    t_off = s['t_pt_len'] - 1
                    h_t_gen = model.hidden(t_toks, ckpt=False)[0, t_off:-1]
                    h_t_val = h_t_gen.index_select(0, idx_gen_val.to(dev))
                    del t_toks, h_t_gen

                gt_val = torch.tensor(s['gt'], dtype=torch.long, device=dev).index_select(0, idx_gen_val.to(dev))
                cand_parts, tq_parts, lp_gt_parts = [], [], []
                for o in range(0, n_val, 128):
                    h_ch = h_t_val[o:o + 128]
                    logits_t = (M.SOFTCAP * torch.tanh(F.linear(h_ch.to(W_vocab.dtype), W_vocab) / M.SOFTCAP)).float()
                    logq_t = F.log_softmax(logits_t, dim=-1)
                    tv, ti = torch.topk(logq_t, k=topk, dim=-1)
                    lp_g = logq_t.gather(1, gt_val[o:o + 128, None])[:, 0]
                    cand_parts.append(ti.to(dtype=torch.int32, device='cpu'))
                    tq_parts.append(tv.to(dtype=torch.float16, device='cpu'))
                    lp_gt_parts.append(lp_g.to(dtype=torch.float32, device='cpu'))
                    del logits_t, logq_t
                cand_cpu = torch.cat(cand_parts, dim=0)
                tq_cpu = torch.cat(tq_parts, dim=0)
                tlp_cpu = torch.cat(lp_gt_parts, dim=0)
                del h_t_val, gt_val

                # Optional earliest high-KL cutoff strictly over valid positions, slicing from j+win
                if args.earliest_kl_thresh > 0.0 and n_val >= 32:
                    olp_val = old_lp[off:].index_select(0, idx_gen_val)
                    win = 16
                    for j in range(16, n_val - win + 1, win):
                        seg = (tlp_cpu[j:j + win] - olp_val[j:j + win]).abs()
                        if seg.numel() > 0 and float(seg.mean().item()) > args.earliest_kl_thresh:
                            cut_gen = int(idx_gen_val[j + win].item())
                            valid[off + cut_gen:] = False
                            cand_cpu = cand_cpu[:j + win]
                            tq_cpu = tq_cpu[:j + win]
                            tlp_cpu = tlp_cpu[:j + win]
                            trimmed_cnt += 1
                            break

                # Preflight parity check on identical prompt (null/anchor): JSD must be < 1e-4
                if s['is_null']:
                    assert h_old_cached is not None
                    vm_now = valid[off:].to(dev)
                    jsd0, nv0 = chunked_jsd_kplus1(
                        W_vocab, h_old_cached[off:], cand_cpu.to(dev), tq_cpu.to(dev), vm_now,
                    )
                    null_jsd_sum += float(jsd0.item())
                    null_jsd_toks += int(nv0)

                s['cand_ids'] = cand_cpu
                s['teacher_logq'] = tq_cpu
                s['teacher_lp_gt'] = tlp_cpu
            else:
                n_gt = len(s['teacher_lp_gt'])
                if args.earliest_kl_thresh > 0.0:
                    val_gt_idx = torch.nonzero(valid[off:off + n_gt], as_tuple=False).squeeze(-1)
                    if val_gt_idx.numel() >= 32:
                        tlp = torch.tensor(s['teacher_lp_gt'], dtype=torch.float32).index_select(0, val_gt_idx)
                        olp = old_lp[off:off + n_gt].index_select(0, val_gt_idx)
                        win = 16
                        for j in range(16, int(val_gt_idx.numel()) - win + 1, win):
                            seg = (tlp[j:j + win] - olp[j:j + win]).abs()
                            if seg.numel() > 0 and float(seg.mean().item()) > args.earliest_kl_thresh:
                                cut_gen = int(val_gt_idx[j + win].item())
                                valid[off + cut_gen:] = False
                                trimmed_cnt += 1
                                break

                adv_full = torch.zeros(len(tgt), dtype=torch.float32)
                for j in range(n_gt):
                    if valid[off + j]:
                        s_lp = float(old_lp[off + j].item())
                        adv_full[off + j] = max(-args.opd_clip, min(args.opd_clip, float(s['teacher_lp_gt'][j]) - s_lp))
                s['adv_full'] = adv_full

            s['old_lp'] = old_lp
            s['valid_mask'] = valid
            total_toks += int(valid.sum().item())
            del h_old_cached

    null_jsd_mean = (null_jsd_sum / null_jsd_toks) if null_jsd_toks > 0 else None
    cache_log = {
        'stage': 'cache_sdpo',
        'sec': round(time.time() - t_cache, 1),
        'valid_tokens': total_toks,
        'earliest_kl_trimmed': trimmed_cnt,
        'null_teacher_jsd_mean': round(float(null_jsd_mean), 7) if null_jsd_mean is not None else None,
        'null_jsd_toks': null_jsd_toks,
    }
    print(json.dumps(cache_log), flush=True)
    if null_jsd_mean is not None:
        assert null_jsd_mean < 1e-4, f'Preflight null-teacher JSD failed parity check: {null_jsd_mean:.6f} >= 1e-4'

    opt = build_optimizer(lora, args.lr_attn, args.lr_moe, args.weight_decay)
    base_lrs = [g['lr'] for g in opt.param_groups]
    rng = np.random.default_rng(args.seed)
    accum = max(1, args.accum_seqs)
    total_opt_steps = max(1, args.epochs * math.ceil(len(samples) / accum))
    warmup_steps = min(args.warmup_steps, max(1, total_opt_steps // 5))
    t_train = time.time()
    opt_step = 0
    history = []

    for ep in range(args.epochs):
        perm = rng.permutation(len(samples))
        for b0 in range(0, len(samples), accum):
            chunk_ids = perm[b0:b0 + accum]
            active_ids = [i for i in chunk_ids if bool(samples[i]['valid_mask'].any())]
            macro_toks = sum(int(samples[i]['valid_mask'].sum().item()) for i in active_ids)
            if macro_toks == 0:
                continue

            mult = lr_mult(opt_step, total_opt_steps, warmup_steps)
            for g, blr in zip(opt.param_groups, base_lrs):
                g['lr'] = blr * mult
            opt.zero_grad(set_to_none=True)

            agg = {
                'n_tok': 0.0, 'jsd_sum': 0.0, 'jsd_priv': 0.0, 'n_priv': 0.0,
                'jsd_anchor': 0.0, 'n_anchor': 0.0, 'dwc_kl': 0.0, 'ref_kl': 0.0, 'pg_sum': 0.0,
            }
            for i in active_ids:
                s = samples[i]
                vm = s['valid_mask'].to(dev)
                toks = torch.tensor([s['tokens']], dtype=torch.long, device=dev)
                tgt = toks[0, 1:]
                hs = model.hidden(toks, ckpt=True)[0, :-1]
                new_lp = token_logprobs(model, hs, tgt, vm)
                ref_lp = s['ref_lp'].to(dev)
                m = vm.float()
                n_val_s = int(m.sum().item())

                kl_diff = (ref_lp - new_lp).clamp(-4.0, 4.0)
                k3_ref = ((torch.exp(kl_diff) - kl_diff - 1.0) * m).sum()

                if teacher_backend == 'pytorch':
                    off = s['pt_len'] - 1
                    hs_gt = hs[off:]
                    vm_gt = vm[off:]
                    cand_t = s['cand_ids'].to(dev)
                    tq_t = s['teacher_logq'].to(dev)
                    jsd_sum_t, _ = chunked_jsd_kplus1(W_vocab, hs_gt, cand_t, tq_t, vm_gt)
                    w_seq = min(2.0, max(0.4, 1024.0 / max(n_val_s, 64))) * float(s['weight'])
                    loss_i = (w_seq * jsd_sum_t + args.beta_kl * k3_ref) / float(macro_toks)
                    loss_i.backward()
                    jv = float(jsd_sum_t.item())
                    agg['jsd_sum'] += jv
                    if s['is_anchor']:
                        agg['jsd_anchor'] += jv
                        agg['n_anchor'] += float(n_val_s)
                    else:
                        agg['jsd_priv'] += jv
                        agg['n_priv'] += float(n_val_s)
                    del jsd_sum_t, loss_i, cand_t, tq_t
                elif s['dwc_cand'] is not None and s['dwc_logq'] is not None:
                    off = s['pt_len'] - 1
                    hs_gt = hs[off:]
                    vm_gt = vm[off:]
                    cand_t = torch.from_numpy(s['dwc_cand']).to(dev)
                    tq_t = torch.from_numpy(s['dwc_logq']).to(dev)
                    dwc_kl_sum, _ = chunked_dwc_kway_kl(W_vocab, hs_gt, cand_t, tq_t, vm_gt)
                    loss_i = (dwc_kl_sum + args.beta_kl * k3_ref) / float(macro_toks)
                    loss_i.backward()
                    agg['dwc_kl'] += float(dwc_kl_sum.item())
                    del dwc_kl_sum, loss_i, cand_t, tq_t
                else:
                    old_lp = s['old_lp'].to(dev)
                    adv_t = s['adv_full'].to(dev)
                    loss_sum, met = compute_dapo_token_terms(
                        new_lp, old_lp, ref_lp, adv_t, vm, eps_low=0.20, eps_high=0.28, beta_kl=args.beta_kl,
                    )
                    (loss_sum / float(macro_toks)).backward()
                    agg['pg_sum'] += met['pg_sum']
                    del loss_sum

                agg['n_tok'] += float(n_val_s)
                agg['ref_kl'] += float(k3_ref.item())
                del hs, new_lp, k3_ref

            all_p = [p for g in opt.param_groups for p in g['params'] if p.grad is not None]
            gnorm = float(torch.nn.utils.clip_grad_norm_(all_p, args.grad_clip).item()) if all_p else 0.0
            opt.step()
            opt_step += 1

            nt = max(1.0, agg['n_tok'])
            row = {
                'step': opt_step, 'epoch': ep + 1, 'teacher_backend': teacher_backend,
                'jsd_loss': round(agg['jsd_sum'] / nt, 5),
                'jsd_priv': round(agg['jsd_priv'] / max(1.0, agg['n_priv']), 5) if agg['n_priv'] > 0 else 0.0,
                'jsd_anchor': round(agg['jsd_anchor'] / max(1.0, agg['n_anchor']), 5) if agg['n_anchor'] > 0 else 0.0,
                'dwc_kl': round(agg['dwc_kl'] / nt, 4),
                'ref_kl_k3': round(agg['ref_kl'] / nt, 5),
                'pg_loss': round(agg['pg_sum'] / nt, 5),
                'grad_norm': round(gnorm, 4),
                'lr_attn': round(opt.param_groups[0]['lr'], 7),
                'tokens': int(agg['n_tok']),
                'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()
        if getattr(args, 'save_every_epoch', False):
            ep_dir = out_dir / f'epoch_{ep + 1}'
            ep_dir.mkdir(parents=True, exist_ok=True)
            L.save_lora(lora, ep_dir / 'adapter.pt', extra={'epoch': ep + 1, 'history': history})
            L.export_gguf_lora(lora, ep_dir / 'adapter.lora.gguf', dtype='f16')
            print(json.dumps({'stage': 'epoch_ckpt', 'epoch': ep + 1, 'gguf_lora': str(ep_dir / 'adapter.lora.gguf')}), flush=True)

            # Tripwire on true FP32/BF16 policy drift KL (independent of quantized sampler offset)
            if args.max_ref_kl > 0 and row['ref_kl_k3'] > args.max_ref_kl:
                print(f'[SDPO] ref_kl_k3 tripwire hit ({row["ref_kl_k3"]:.4f} > {args.max_ref_kl}), stopping early.', flush=True)
                break
        else:
            continue
        break

    t_exp = time.time()
    pt_path = out_dir / 'adapter.pt'
    gguf_path = out_dir / 'adapter.lora.gguf'
    L.save_lora(lora, pt_path, extra={'prep': prep_stats, 'history': history})
    L.export_gguf_lora(lora, gguf_path, dtype='f16')
    summary = {
        'stage': 'done_sdpo', 'pt_path': str(pt_path), 'gguf_lora': str(gguf_path),
        'opt_steps': opt_step, 'sec_train': round(time.time() - t_train, 1),
        'sec_export': round(time.time() - t_exp, 2), 'sec_total': round(time.time() - t_start, 1),
        'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out_dir / 'train_summary.json').write_text(json.dumps({**summary, 'prep': prep_stats, 'history': history}, indent=2))
    print(json.dumps(summary), flush=True)


# ------------------------------------------------------------------ CPU unit test

def _cmd_test_loss(_args):
    """CPU unit tests for DAPO filtering, overlong masking, asymmetric clip-higher, k3 KL, and convergence."""
    # 1. Test group filtering & overlong truncation masking
    rows = [
        # Group A: mixed rewards + 1 truncated (must be masked, not -1.0!)
        {'group_id': 'A', 'prompt_tokens': [1, 2], 'gen_tokens': [3, 4, 5], 'reward': 1.0, 'truncated': False},
        {'group_id': 'A', 'prompt_tokens': [1, 2], 'gen_tokens': [3, 6], 'reward': 0.0, 'truncated': False},
        {'group_id': 'A', 'prompt_tokens': [1, 2], 'gen_tokens': [7, 8, 9, 10], 'reward': 0.0, 'truncated': True},
        # Group B: all pass (zero variance -> dropped)
        {'group_id': 'B', 'prompt_tokens': [1, 2], 'gen_tokens': [3], 'reward': 1.0, 'truncated': False},
        {'group_id': 'B', 'prompt_tokens': [1, 2], 'gen_tokens': [4], 'reward': 1.0, 'truncated': False},
        # Group C: all fail (zero variance -> dropped)
        {'group_id': 'C', 'prompt_tokens': [1, 2], 'gen_tokens': [5], 'reward': 0.0, 'truncated': False},
        {'group_id': 'C', 'prompt_tokens': [1, 2], 'gen_tokens': [6], 'reward': 0.0, 'truncated': False},
    ]
    kept, st = prepare_grpo_samples(rows, max_seq_len=100, mask_truncated=True)
    assert st['truncated_dropped'] == 1, st
    assert st['groups_zero_var'] == 2 and st['groups_kept'] == 1, st
    assert len(kept) == 2 and abs(kept[0]['adv'] - 0.5) < 1e-6 and abs(kept[1]['adv'] + 0.5) < 1e-6, kept

    # 2. Test k3 KL non-negativity, clip-higher asymmetry, and zero grad on masked tokens
    old_lp = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    ref_lp = old_lp.clone()
    # Token 0: pos adv, ratio=1.25 (inside 1+0.28 -> NOT clipped)
    # Token 1: pos adv, ratio=1.35 (above 1+0.28 -> CLIPPED)
    # Token 2: neg adv, ratio=0.75 (below 1-0.20 -> CLIPPED)
    # Token 3: masked out -> ZERO grad!
    new_lp = torch.tensor([
        -1.0 + math.log(1.25),
        -1.0 + math.log(1.35),
        -1.0 + math.log(0.75),
        -1.0 + math.log(2.00),
    ], requires_grad=True)
    adv = torch.tensor([1.0, 1.0, -1.0, 10.0])
    vm = torch.tensor([True, True, True, False])
    loss_sum, met = compute_dapo_token_terms(new_lp, old_lp, ref_lp, adv, vm, eps_low=0.20, eps_high=0.28, beta_kl=0.02)
    loss_sum.backward()
    assert met['n_tok'] == 3.0 and met['clip_sum'] == 2.0, met
    assert met['kl_sum'] >= 0.0, met
    assert abs(new_lp.grad[3].item()) == 0.0, new_lp.grad
    assert new_lp.grad[0].item() < 0.0, f'unclipped pos adv should increase logp: {new_lp.grad}'

    # 3. Synthetic policy convergence check (moves probability mass toward positive-advantage action)
    logits = torch.zeros(2, requires_grad=True)
    opt = torch.optim.AdamW([logits], lr=0.1)
    ref = F.log_softmax(logits.detach(), -1)
    for _ in range(30):
        opt.zero_grad()
        lps = F.log_softmax(logits, -1)
        old = lps.detach()
        loss, _ = compute_dapo_token_terms(lps, old, ref, torch.tensor([+1.0, -1.0]), torch.tensor([True, True]), beta_kl=0.05)
        (loss / 2.0).backward()
        opt.step()
    probs = F.softmax(logits.detach(), -1)
    assert probs[0].item() > 0.9, probs

    # 4. Test A: all-fail group with varying lengths must STILL be dropped as zero-variance
    fail_rows = [
        {'group_id': 'F', 'prompt_tokens': [1, 2], 'gen_tokens': [3] * 1000, 'reward': 0.0, 'truncated': False},
        {'group_id': 'F', 'prompt_tokens': [1, 2], 'gen_tokens': [4] * 1800, 'reward': 0.0, 'truncated': False},
        {'group_id': 'F', 'prompt_tokens': [1, 2], 'gen_tokens': [5] * 2800, 'reward': 0.0, 'truncated': False},
    ]
    kept_f, st_f = prepare_grpo_samples(fail_rows, max_seq_len=4096, soft_len_budget=1400, max_gen_len=3072, len_penalty=0.25)
    assert st_f['groups_zero_var'] == 1 and st_f['samples_kept'] == 0 and len(kept_f) == 0, st_f

    # 5. Test B: mixed pass/fail with length shaping -> short pass > long pass > fail==0.0
    mix_rows = [
        {'group_id': 'M', 'prompt_tokens': [1, 2], 'gen_tokens': [3] * 1000, 'reward': 1.0, 'truncated': False},
        {'group_id': 'M', 'prompt_tokens': [1, 2], 'gen_tokens': [4] * 2500, 'reward': 1.0, 'truncated': False},
        {'group_id': 'M', 'prompt_tokens': [1, 2], 'gen_tokens': [5] * 2500, 'reward': 0.0, 'truncated': False},
    ]
    kept_m, st_m = prepare_grpo_samples(mix_rows, max_seq_len=4096, soft_len_budget=1400, max_gen_len=3072, len_penalty=0.25)
    assert st_m['groups_kept'] == 1 and len(kept_m) == 3, st_m
    assert kept_m[0]['reward'] == 1.0 and 0.7 < kept_m[1]['reward'] < 1.0 and kept_m[2]['reward'] == 0.0, kept_m
    assert kept_m[0]['adv'] > kept_m[1]['adv'] > kept_m[2]['adv'], [x['adv'] for x in kept_m]

    # 6. Test C: FORCED_BUDGET_TOKENS masking + gen_logprobs alignment
    fb_gt = [10, 11] + list(FORCED_BUDGET_TOKENS) + [12, 13]
    fb_lps = [-float(i + 1) for i in range(len(fb_gt))]
    fb_rows = [
        {'group_id': 'B', 'prompt_tokens': [1, 2], 'gen_tokens': fb_gt, 'gen_logprobs': fb_lps, 'reward': 1.0, 'truncated': False},
        {'group_id': 'B', 'prompt_tokens': [1, 2], 'gen_tokens': [20, 21], 'gen_logprobs': [-0.5, -0.6], 'reward': 0.0, 'truncated': False},
    ]
    kept_b, st_b = prepare_grpo_samples(fb_rows, max_seq_len=100)
    assert st_b['forced_budget_seqs'] == 1 and st_b['forced_budget_tokens_masked'] == 14, st_b
    assert sum(kept_b[0]['mask']) == 4 and len(kept_b[0]['sampler_logprobs']) == 4, kept_b[0]
    assert kept_b[0]['sampler_logprobs'] == [-1.0, -2.0, -17.0, -18.0], kept_b[0]['sampler_logprobs']

    # 7. Test D: GSPO sequence-level ratio, length invariance, forced-token zero-grad, clip_pos/clip_neg, and convergence
    g_short_new = torch.full((10,), -1.0 + math.log(1.0002), requires_grad=True)
    g_long_new = torch.full((500,), -1.0 + math.log(1.0002), requires_grad=True)
    pg_s, _, met_s = compute_gspo_seq_terms(g_short_new, torch.full((10,), -1.0), torch.full((10,), -1.0), +1.0, torch.ones(10, dtype=torch.bool), eps_low=1e-2, eps_high=1e-2)
    pg_l, _, met_l = compute_gspo_seq_terms(g_long_new, torch.full((500,), -1.0), torch.full((500,), -1.0), +1.0, torch.ones(500, dtype=torch.bool), eps_low=1e-2, eps_high=1e-2)
    assert abs(met_s['seq_ratio'] - met_l['seq_ratio']) < 1e-6 and abs(pg_s.item() - pg_l.item()) < 1e-6, (met_s, met_l)
    pg_s.backward(); pg_l.backward()
    assert abs(g_short_new.grad.sum().item() - g_long_new.grad.sum().item()) < 1e-5, (g_short_new.grad.sum(), g_long_new.grad.sum())
    # Verify eps=1e-2 does NOT clip small s=0.997 negative sequence, while s=0.985 DOES clip neg
    g_noclip = torch.tensor([-1.0 + math.log(0.997), -1.0 + math.log(0.997)], requires_grad=True)
    _, _, met_nc = compute_gspo_seq_terms(g_noclip, torch.full((2,), -1.0), torch.full((2,), -1.0), -1.0, torch.ones(2, dtype=torch.bool), eps_low=1e-2, eps_high=1e-2)
    assert met_nc['clip_neg'] == 0.0 and met_nc['is_neg'] == 1.0, met_nc
    # Clipped positive sequence & masked token
    g_clip = torch.tensor([-1.0 + math.log(1.020), -1.0 + math.log(1.020), -1.0 + math.log(5.0)], requires_grad=True)
    pg_c, _, met_c = compute_gspo_seq_terms(g_clip, torch.full((3,), -1.0), torch.full((3,), -1.0), +1.0, torch.tensor([True, True, False]), eps_low=1e-2, eps_high=1e-2)
    pg_c.backward()
    assert met_c['seq_clipped'] == 1.0 and met_c['clip_pos'] == 1.0 and met_c['clip_neg'] == 0.0 and abs(g_clip.grad[2].item()) == 0.0 and abs(g_clip.grad[0].item()) == 0.0, (met_c, g_clip.grad)
    # Test baseline_include_truncated + forced_close_penalty
    trunc_rows = [
        {'group_id': 'T', 'prompt_tokens': [1, 2], 'gen_tokens': [3, 4], 'reward': 1.0, 'truncated': False},
        {'group_id': 'T', 'prompt_tokens': [1, 2], 'gen_tokens': [5, 6], 'reward': 0.0, 'truncated': True},
    ]
    kept_tr, st_tr = prepare_grpo_samples(trunc_rows, max_seq_len=100, baseline_include_truncated=True)
    assert st_tr['groups_kept'] == 1 and len(kept_tr) == 1 and abs(kept_tr[0]['adv'] - 0.5) < 1e-6, (kept_tr, st_tr)
    fc_rows = [
        {'group_id': 'FC', 'prompt_tokens': [1, 2], 'gen_tokens': fb_gt, 'reward': 1.0, 'truncated': False},
        {'group_id': 'FC', 'prompt_tokens': [1, 2], 'gen_tokens': [20, 21], 'reward': 0.0, 'truncated': False},
    ]
    kept_fc, st_fc = prepare_grpo_samples(fc_rows, max_seq_len=100, forced_close_penalty=0.10)
    assert st_fc['forced_penalized_seqs'] == 1 and abs(kept_fc[0]['reward'] - 0.90) < 1e-6, (kept_fc, st_fc)
    # GSPO convergence check
    g_logits = torch.zeros(2, requires_grad=True)
    g_opt = torch.optim.AdamW([g_logits], lr=0.1)
    g_ref = F.log_softmax(g_logits.detach(), -1)
    for _ in range(30):
        g_opt.zero_grad()
        lps = F.log_softmax(g_logits, -1)
        old = lps.detach()
        pg0, k0, _ = compute_gspo_seq_terms(lps[0:1], old[0:1], g_ref[0:1], +1.0, torch.tensor([True]), beta_kl=0.05)
        pg1, k1, _ = compute_gspo_seq_terms(lps[1:2], old[1:2], g_ref[1:2], -1.0, torch.tensor([True]), beta_kl=0.05)
        (0.5 * (pg0 + pg1) + 0.05 * 0.5 * (k0 + k1)).backward()
        g_opt.step()
    g_probs = F.softmax(g_logits.detach(), -1)
    assert g_probs[0].item() > 0.9, g_probs

    # 8. Test E: chunked_dwc_kway_kl + chunked_jsd_kplus1 (P==Q zero, tail mass bounded <= ln 2, Adam convergence) + answer_only scope
    torch.manual_seed(7)
    D_t, K_t, T_t = 32, 4, 6
    W_toy = torch.randn(K_t, D_t) * 0.5
    h_toy = torch.randn(T_t, D_t, requires_grad=True)
    cands_toy = torch.arange(K_t).unsqueeze(0).expand(T_t, K_t).contiguous()
    logits_ref = M.SOFTCAP * torch.tanh(F.linear(h_toy, W_toy) / M.SOFTCAP)
    target_q = F.log_softmax(torch.tensor([[2.0, -1.0, -2.0, -3.0]] * T_t), dim=-1)
    vm_toy = torch.tensor([True, True, True, True, False, False])
    kl_chunked, nv_toy = chunked_dwc_kway_kl(W_toy, h_toy, cands_toy, target_q, vm_toy, chunk_size=2)
    assert nv_toy == 4
    kl_ref_manual = (torch.exp(target_q[:4]) * (target_q[:4] - F.log_softmax(logits_ref[:4], dim=-1))).sum()
    assert abs(float(kl_chunked.item()) - float(kl_ref_manual.item())) < 1e-5, (kl_chunked.item(), kl_ref_manual.item())
    kl_chunked.backward()
    assert abs(h_toy.grad[4:].abs().sum().item()) == 0.0 and h_toy.grad[:4].abs().sum().item() > 0.0
    # Zero KL when p == q
    kl_zero, _ = chunked_dwc_kway_kl(W_toy, h_toy.detach(), cands_toy, F.log_softmax(logits_ref.detach(), dim=-1), vm_toy)
    assert abs(float(kl_zero.item())) < 1e-6, kl_zero.item()

    # K+1 JSD tests
    V_jsd, K_jsd = 8, 4
    W_jsd = torch.randn(V_jsd, D_t) * 0.4
    h_jsd = torch.randn(T_t, D_t)
    log_p_ref = F.log_softmax(M.SOFTCAP * torch.tanh(F.linear(h_jsd, W_jsd) / M.SOFTCAP), dim=-1)
    cands_jsd = torch.arange(K_jsd).unsqueeze(0).expand(T_t, K_jsd).contiguous()
    jsd_zero, nv_j0 = chunked_jsd_kplus1(W_jsd, h_jsd, cands_jsd, log_p_ref[:, :K_jsd], vm_toy, chunk_size=2)
    assert nv_j0 == 4 and abs(float(jsd_zero.item())) < 1e-6, (nv_j0, jsd_zero.item())
    # Tail mass outside top-K: 90% mass on token 7 outside top-K -> strictly bounded by ln(2)
    tail_logq = torch.full((T_t, K_jsd), math.log(0.025))
    jsd_tail, _ = chunked_jsd_kplus1(W_jsd, h_jsd, cands_jsd, tail_logq, vm_toy, chunk_size=2)
    assert 0.0 <= float(jsd_tail.item()) / 4.0 <= math.log(2.0) + 1e-5, jsd_tail.item()
    # JSD Adam optimization convergence
    h_opt = torch.zeros(4, D_t, requires_grad=True)
    opt_j = torch.optim.Adam([h_opt], lr=0.1)
    q_target_full = F.log_softmax(torch.tensor([[3.0, 0.5, -1.0, -2.0, -3.0, -3.0, -3.0, -3.0]] * 4), dim=-1)[:, :K_jsd]
    vm4 = torch.ones(4, dtype=torch.bool)
    jsd_before = float(chunked_jsd_kplus1(W_jsd, h_opt.detach(), cands_jsd[:4], q_target_full, vm4)[0].item()) / 4.0
    for _ in range(120):
        opt_j.zero_grad()
        loss_j, _ = chunked_jsd_kplus1(W_jsd, h_opt, cands_jsd[:4], q_target_full, vm4, chunk_size=2)
        (loss_j / 4.0).backward()
        opt_j.step()
    jsd_after = float(chunked_jsd_kplus1(W_jsd, h_opt.detach(), cands_jsd[:4], q_target_full, vm4)[0].item()) / 4.0
    assert jsd_before > 0.1 and jsd_after < 1e-3, f'JSD did not converge: {jsd_before} -> {jsd_after}'

    # prepare_sdpo_samples & prepare_pytorch_sdpo_samples answer_only scope tests
    sd_rows = [{'group_id': 'G', 'prompt_tokens': [1, 2], 'gen_tokens': fb_gt, 'gen_logprobs': fb_lps, 'teacher_logprobs': [-0.5] * len(fb_gt), 'reward': 0.0, 'truncated': False}]
    sd_kept, sd_st = prepare_sdpo_samples(sd_rows, max_seq_len=100)
    assert sd_st['forced_budget_tokens_masked'] == 14 and sum(sd_kept[0]['mask']) == 4, sd_st
    ans_gt = [200001, 200008, 10, 11, 200010, 200001, 200004, 30, 31, 200010, 200006]
    pt_sd_rows = [{'group_id': 'A', 'prompt_tokens': [1, 2], 'teacher_prompt_tokens': [1, 2, 3], 'gen_tokens': ans_gt, 'is_anchor': False, 'weight': 1.0}]
    pt_kept, pt_st = prepare_pytorch_sdpo_samples(pt_sd_rows, max_seq_len=100, sdpo_scope='answer_only')
    assert pt_st['samples_kept'] == 1 and pt_kept[0]['vm_gen'] == [False] * 7 + [True] * 4, (pt_st, pt_kept)

    print(f'PASS test-loss (converged p_good={probs[0].item():.3f}, gspo_p={g_probs[0].item():.3f}, dwc_kl_zero={float(kl_zero.item()):.1e}, jsd_zero={float(jsd_zero.item()):.1e}, jsd_conv={jsd_after:.4f}, clip_frac={met["clip_sum"]/met["n_tok"]:.2f}, forced_mask=14)')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('test-loss')

    def add_common(p):
        p.add_argument('--model', required=True)
        p.add_argument('--vq-pt', default='')
        p.add_argument('--init-lora', default='')
        p.add_argument('--out-dir', required=True)
        p.add_argument('--r-attn', type=int, default=16)
        p.add_argument('--alpha-attn', type=float, default=32.0)
        p.add_argument('--dense-targets', default='wq,wk,wv,wo,og', help='comma-separated dense LoRA targets')
        p.add_argument('--dense-layers', default='', help='optional dense layer subset e.g. 6-23 (empty = all 24)')
        p.add_argument('--r-moe', type=int, default=4)
        p.add_argument('--alpha-moe', type=float, default=8.0)
        p.add_argument('--moe-layers', default='', help='optional layer subset e.g. 18-23 (empty = all 24)')
        p.add_argument('--compute-dtype', default='fp32', choices=['fp32', 'bf16'])
        p.add_argument('--moe-dtype', default='bf16', choices=['bf16', 'fp32'])
        p.add_argument('--h16', action='store_true', help='use fp16 checkpoint boundaries (saves VRAM, adds slight noise)')
        p.add_argument('--lr-attn', type=float, default=5e-5)
        p.add_argument('--lr-moe', type=float, default=2e-5)
        p.add_argument('--weight-decay', type=float, default=0.01)
        p.add_argument('--grad-clip', type=float, default=1.0)
        p.add_argument('--epochs', type=int, default=2)
        p.add_argument('--accum-seqs', type=int, default=8)
        p.add_argument('--warmup-steps', type=int, default=4)
        p.add_argument('--max-seq-len', type=int, default=4096)
        p.add_argument('--attn-chunk', type=int, default=512)
        p.add_argument('--seed', type=int, default=42)

    p_grpo = sub.add_parser('grpo')
    add_common(p_grpo)
    p_grpo.add_argument('--rollouts', required=True)
    p_grpo.add_argument('--ref-lora', default='', help='optional reference .pt adapter for KL anchor instead of unadapted base')
    p_grpo.add_argument('--eps-low', type=float, default=0.20)
    p_grpo.add_argument('--eps-high', type=float, default=0.28)
    p_grpo.add_argument('--beta-kl', type=float, default=0.02)
    p_grpo.add_argument('--max-kl', type=float, default=0.0, help='stop early if kl_k3 exceeds this for 2 consecutive steps')
    p_grpo.add_argument('--tmax-thresh', type=float, default=0.20)
    p_grpo.add_argument('--max-mismatch-mean', type=float, default=0.0, help='abort before training if mismatch_mean exceeds this')
    p_grpo.add_argument('--max-tmax-pct', type=float, default=0.0, help='abort before training if tmax_masked_pct exceeds this')
    p_grpo.add_argument('--keep-truncated', action='store_true')
    p_grpo.add_argument('--baseline-include-truncated', action='store_true')
    p_grpo.add_argument('--baseline-include-too-long', action='store_true')
    p_grpo.add_argument('--max-trainable-per-group', type=int, default=0)
    p_grpo.add_argument('--max-total-samples', type=int, default=0)
    p_grpo.add_argument('--forced-close-penalty', type=float, default=0.0)
    p_grpo.add_argument('--group-batch', action='store_true')
    p_grpo.add_argument('--soft-len-budget', type=int, default=0)
    p_grpo.add_argument('--max-gen-len', type=int, default=4096)
    p_grpo.add_argument('--len-penalty', type=float, default=0.0)
    p_grpo.add_argument('--loss-mode', default='dapo', choices=['dapo', 'gspo'])
    p_grpo.add_argument('--gspo-eps-low', type=float, default=1e-2)
    p_grpo.add_argument('--gspo-eps-high', type=float, default=1e-2)
    p_grpo.add_argument('--save-every-epoch', action='store_true')
    p_grpo.add_argument('--save-ref-cache', default='')
    p_grpo.add_argument('--load-ref-cache', default='')
    p_grpo.add_argument('--strict-ref-cache', action='store_true')
    p_grpo.add_argument('--ckpt-every', type=int, default=0)
    p_grpo.add_argument('--resume', action='store_true')
    p_grpo.add_argument('--max-budget-usd', type=float, default=0.0)
    p_grpo.add_argument('--gpu-usd-per-hr', type=float, default=0.0)

    p_sft = sub.add_parser('sft')
    add_common(p_sft)
    p_sft.add_argument('--data', required=True)
    p_sft.add_argument('--val-data', default='')
    p_sft.add_argument('--val-every-steps', type=int, default=0)
    p_sft.add_argument('--save-every-epoch', action='store_true')

    p_sdpo = sub.add_parser('sdpo')
    add_common(p_sdpo)
    p_sdpo.add_argument('--sdpo-data', '--rollouts', dest='rollouts', required=True)
    p_sdpo.add_argument('--ref-lora', default='', help='optional reference .pt adapter for KL anchor')
    p_sdpo.add_argument('--teacher-backend', default='pytorch', choices=['pytorch', 'precomputed'])
    p_sdpo.add_argument('--sdpo-scope', default='answer_only', choices=['answer_only', 'all'])
    p_sdpo.add_argument('--jsd-topk', type=int, default=32)
    p_sdpo.add_argument('--beta-kl', type=float, default=0.05)
    p_sdpo.add_argument('--opd-clip', type=float, default=2.0)
    p_sdpo.add_argument('--earliest-kl-thresh', type=float, default=0.0)
    p_sdpo.add_argument('--max-ref-kl', type=float, default=0.15)
    p_sdpo.add_argument('--keep-truncated', action='store_true')

    args = ap.parse_args()
    if args.cmd == 'test-loss':
        _cmd_test_loss(args)
    elif args.cmd == 'grpo':
        run_grpo(args)
    elif args.cmd == 'sft':
        run_sft(args)
    elif args.cmd == 'sdpo':
        run_sdpo(args)


if __name__ == '__main__':
    main()
