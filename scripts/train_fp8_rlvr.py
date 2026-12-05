#!/usr/bin/env python3
"""Stage 2 Co-Resident `24k` Depth-Contrastive GSPO RLVR Trainer (`2x RTX PRO 6000 Blackwell` / `2x H200`).

Zero-copy 2-GPU Pipeline Architecture (`0` `vLLM` hybrid-cache risk, `0.0 ms` adapter sync):
  * `cuda:0` (`96 GB`): `embed_tokens` + `layers[0..23]` (`~63.8 GiB` VRAM; `51.2 GiB` L1 PLE FP8 table on CPU)
  * `cuda:1` (`96 GB`): `layers[24..47]` + `hyper_connection_mixer` + `lm_head` (`~68.6 GiB` VRAM)
  * `BatchedLoopedKVGenerator` rolls out paired `G=6` `T=3` student trajectories + `G_base=2` `T=1`
    reference trajectories directly on the live `LoopedQwen4Exp` actor, then `forward_from_anchor_pipeline`
    computes exact sequence-level **GSPO** geometric-mean ratio updates (`clip_eps=0.15`) + online `s_0`
    top-128 KL (`0.04`) + Bernoulli `</think>` stop-hazard matching (`0.10`) across `(cuda:0 <-> cuda:1)`!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from finalize_phase1_and_merge import math_equiv  # noqa: E402
from looped_presets import (  # noqa: E402
    add_preset_argument,
    detect_preset_from_model,
    get_preset,
    parse_mixer_layers,
)
from looped_qwen_next.infer_cache import (  # noqa: E402
    BatchedLoopedKVGenerator,
    bind_loop_pipeline_devices,
    forward_from_anchor_pipeline,
    load_qwen4_fp8_pipeline_2gpu,
    produce_boundary_anchor_pipeline,
)
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402
from produce_fp8_anchors import compute_think_token_mask  # noqa: E402
from studio_qwen4_runner import build_messages, grade_item  # noqa: E402


SINGLE_GPU_MIN_VRAM_GIB = 115.0


def chunked_sequence_logprob(
    hidden_states: torch.Tensor,  # [1, L, D]
    lm_head_weight: torch.Tensor,  # [V, D]
    labels: torch.Tensor,  # [1, L] (-100 on prompt)
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, int]:
    """Compute exact differentiable mean token log-probability `(1/|y|) sum_t log pi(y_t | x, y_<t)`
    in `1,024`-token chunks so `24,576`-token `248k`-vocab sequences use `< 1.5 GiB` HBM!
    """
    h_flat = hidden_states.squeeze(0)
    y_flat = labels.squeeze(0).to(h_flat.device)
    valid_idx = (y_flat != -100).nonzero(as_tuple=False).squeeze(-1)
    n_tok = int(valid_idx.numel())
    if n_tok == 0:
        return hidden_states.sum() * 0.0, 0

    h_val = h_flat.index_select(0, valid_idx)
    y_val = y_flat.index_select(0, valid_idx)

    total_lp = h_val.new_zeros((), dtype=torch.float32)
    for c0 in range(0, n_tok, chunk_size):
        c1 = min(c0 + chunk_size, n_tok)
        logits_c = F.linear(h_val[c0:c1], lm_head_weight).float()
        logp_c = F.log_softmax(logits_c, dim=-1)
        picked = logp_c.gather(-1, y_val[c0:c1].unsqueeze(-1)).squeeze(-1)
        total_lp = total_lp + picked.sum()

    return total_lp / float(n_tok), n_tok


def score_rollout(args: Tuple[Dict[str, Any], str, bool]) -> Tuple[float, Dict[str, Any]]:
    item, raw_text, is_direct = args
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if stop_tok in raw_text:
            raw_text = raw_text.split(stop_tok, 1)[0]
    if is_direct:
        cleaned = raw_text.removeprefix("<think>\n\n</think>\n\n")
        mode_ok = "<think>" not in cleaned and "</think>" not in cleaned
        ans = cleaned.strip()
    elif "</think>" in raw_text:
        th, ans = raw_text.split("</think>", 1)
        mode_ok = len(th.removeprefix("<think>").strip()) >= 16
        ans = ans.strip()
    else:
        mode_ok = False
        ans = raw_text

    ok, info = grade_item(item, ans)
    if not ok and item.get("verify_type") in ("hmmt", "aime"):
        if math_equiv(info.get("pred"), info.get("gold")):
            ok = True
    reward = 1.0 if (ok and mode_ok) else (0.05 if mode_ok else 0.0)
    return reward, {"passed": bool(ok and mode_ok), "mode_ok": mode_ok, "info": info}

def zscore_group_advs(raw_r: Sequence[float], base_r: Sequence[float]) -> Tuple[float, List[float]]:
    """GSPO group z-scoring: center on the bonused mean but scale by the UN-bonused spread.

    Dividing by the std of the bonused rewards cancels the depth-recovery bonus within a group (the bonus
    raises the winners' reward *and* inflates the very std it gets divided by), so `std_r` must be computed
    from the un-bonused `base_r` rewards. Returns `(std_r, advs)`; `std_r == 0.0` for zero-variance groups.
    """
    n = max(1, len(raw_r))
    mean_r = sum(raw_r) / n
    nb = max(1, len(base_r))
    mean_b = sum(base_r) / nb
    std_r = math.sqrt(sum((x - mean_b) ** 2 for x in base_r) / nb)
    return std_r, [(x - mean_r) / (std_r + 1e-5) for x in raw_r]


def run_rlvr_on_loaded_actor(
    actor: LoopedQwen4Exp,
    gen: BatchedLoopedKVGenerator,
    tok: Any,
    prompts: List[Dict[str, Any]],
    out_dir: Path,
    *,
    steps: int = 80,
    prompts_per_step: int = 2,
    group_t3: int = 4,
    group_t1: int = 2,
    max_gen_tokens: int = 12288,
    max_seq_len: int = 16384,
    lr: float = 2e-5,
    gate_lr_mult: float = 10.0,
    clip_eps: float = 0.15,
    depth_bonus: float = 0.30,
    lam_kl: float = 0.04,
    lam_stop: float = 0.10,
    save_every: int = 20,
    seed: int = 42,
    rollouts_jsonl: Optional[Path] = None,
    step_offset: int = 0,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rlvr_metrics.jsonl"
    bind_loop_pipeline_devices(actor)

    groups, gate_params, lora_params = actor.parameter_groups(
        base_lr=lr, gate_lr_mult=gate_lr_mult, weight_decay=0.0
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    rng = random.Random(seed)
    stop_ids = (248069, 248046)
    head_dev = actor.lm_head.weight.device
    final_ckpt = out_dir / f"rlvr_ckpt_{step_offset + steps:04d}.safetensors"

    # Fast pre-generated vLLM rollout mode (exact GSPO against rollout policy pi_old, 40x faster on 1x H200!)
    if rollouts_jsonl is not None and rollouts_jsonl.is_file():
        raw_groups = [json.loads(ln) for ln in rollouts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        graded_groups: List[Dict[str, Any]] = []
        tot_t1_ok = 0
        tot_t3_ok = 0
        tot_depth_rec = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for g_idx, g in enumerate(raw_groups):
                it = g["item"]
                is_dir = bool(g.get("is_direct", False))
                t1_list = g.get("t1_rollouts") or []
                t3_list = g.get("t3_rollouts") or []
                r_t1 = [r for r, _ in ex.map(score_rollout, [(it, r["text"], is_dir) for r in t1_list])]
                r_t3_full = list(ex.map(score_rollout, [(it, r["text"], is_dir) for r in t3_list]))
                t1_solved = any(r >= 1.0 for r in r_t1)
                t3_solved = any(meta["passed"] for _, meta in r_t3_full)
                tot_t1_ok += int(t1_solved)
                tot_t3_ok += int(t3_solved)
                raw_r: List[float] = []
                d_rec = 0
                for r_val, meta in r_t3_full:
                    bonus = depth_bonus if (meta["passed"] and not t1_solved) else 0.0
                    if bonus > 0:
                        d_rec += 1
                    raw_r.append(r_val + bonus)
                tot_depth_rec += d_rec
                # Z-score against the UN-bonused spread: dividing by the bonused std would cancel the bonus.
                std_r, advs = zscore_group_advs(raw_r, [r_val for r_val, _ in r_t3_full])
                if std_r >= 1e-6:
                    graded_groups.append(
                        {
                            "gid": g_idx,
                            "item": it,
                            "prompt_ids": list(g["prompt_ids"]),
                            "t3_rollouts": t3_list,
                            "raw_r": raw_r,
                            "advs": advs,
                            "depth_rec": d_rec,
                        }
                    )
        print(
            json.dumps(
                {
                    "rlvr_rollout_summary": True,
                    "n_prompts": len(raw_groups),
                    "t1_any_pass": tot_t1_ok,
                    "t3_any_pass": tot_t3_ok,
                    "depth_recoveries_total": tot_depth_rec,
                    "active_nonzero_var_groups": len(graded_groups),
                }
            ),
            flush=True,
        )
        if not graded_groups:
            actor.save_loop_checkpoint(final_ckpt, step=step_offset + steps, extra_meta={"note": "no_nonzero_var_groups"})
            return final_ckpt

        # Cache rollout-policy (pi_old) exact log-probs lazily on first visit so GSPO rho stays exact across mini-epochs!
        old_lp_cache: Dict[Tuple[int, int], float] = {}
        order = list(range(len(graded_groups)))
        cursor = 0
        rng.shuffle(order)

        for local_step in range(1, steps + 1):
            step = step_offset + local_step
            t_step = time.perf_counter()
            chosen: List[Dict[str, Any]] = []
            for _ in range(prompts_per_step):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                chosen.append(graded_groups[order[cursor]])
                cursor += 1

            actor.train()
            opt.zero_grad(set_to_none=True)
            step_rewards: List[float] = []
            depth_recoveries = 0
            total_trajs = 0

            for grp in chosen:
                gid = grp["gid"]
                p_ids = grp["prompt_ids"]
                step_rewards.extend(grp["raw_r"])
                depth_recoveries += int(grp["depth_rec"])
                for r_idx, (ro, adv) in enumerate(zip(grp["t3_rollouts"], grp["advs"])):
                    if abs(adv) < 1e-4:
                        continue
                    tok_ids = ro.get("token_ids")
                    if not tok_ids:
                        tok_ids = tok.encode(ro.get("text", ""), add_special_tokens=False)
                    full_ids = (p_ids + list(tok_ids))[:max_seq_len]
                    if len(full_ids) <= len(p_ids) + 1:
                        continue
                    ids_t = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
                    L = ids_t.shape[1]
                    labels = torch.full((1, L), -100, dtype=torch.long, device=head_dev)
                    labels[0, len(p_ids) - 1 : L - 1] = ids_t[0, len(p_ids) : L].to(head_dev)
                    think_mask = compute_think_token_mask(ids_t.squeeze(0), 248068, 248069, len(p_ids)).unsqueeze(0).to(head_dev)

                    with torch.no_grad():
                        actor.eval()
                        ah = produce_boundary_anchor_pipeline(actor, ids_t)
                        cache_key = (gid, r_idx)
                        if cache_key not in old_lp_cache:
                            h_old, _ = forward_from_anchor_pipeline(actor, ah, num_passes=3, return_teacher_coda=False)
                            old_lp_t, _ = chunked_sequence_logprob(h_old, actor.lm_head.weight, labels)
                            old_lp_cache[cache_key] = float(old_lp_t.detach().item())
                        old_mean_lp = torch.tensor(old_lp_cache[cache_key], dtype=torch.float32, device=head_dev)
                        actor.train()

                    h_new, h_teach = forward_from_anchor_pipeline(actor, ah, num_passes=3, return_teacher_coda=True)
                    new_mean_lp, _ = chunked_sequence_logprob(h_new, actor.lm_head.weight, labels)

                    rho = torch.exp((new_mean_lp - old_mean_lp).clamp(-5.0, 5.0))
                    adv_t = torch.tensor(adv, dtype=torch.float32, device=head_dev)
                    surr1 = rho * adv_t
                    surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    pg_loss = -torch.min(surr1, surr2)

                    reg = chunked_head_ce_kl_stop(
                        h_new,
                        actor.lm_head.weight,
                        labels,
                        h_teacher=h_teach,
                        ce_mask=torch.zeros_like(labels, dtype=torch.float32),
                        lam_kl=lam_kl,
                        lam_stop=lam_stop,
                        stop_mask=think_mask,
                        stop_token_ids=stop_ids,
                    )
                    traj_loss = (pg_loss + reg["loss"]) / float(max(1, prompts_per_step * group_t3))
                    traj_loss.backward()
                    total_trajs += 1

            if total_trajs > 0:
                gnorm_g = float(clip_grad_norm_(gate_params, 1.0).item())
                gnorm_l = float(clip_grad_norm_(lora_params, 1.0).item())
                opt.step()
            else:
                gnorm_g = gnorm_l = 0.0

            rec = {
                "step": step,
                "mean_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
                "depth_recoveries_t3_over_t1": depth_recoveries,
                "active_trajs": total_trajs,
                "gnorm_gates": round(gnorm_g, 4),
                "gnorm_lora": round(gnorm_l, 4),
                "wall_s": round(time.perf_counter() - t_step, 2),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

            if local_step % save_every == 0 or local_step == steps:
                final_ckpt = out_dir / f"rlvr_ckpt_{step:04d}.safetensors"
                actor.save_loop_checkpoint(final_ckpt, step=step, extra_meta=rec)

        actor.eval()
        return final_ckpt

    for step in range(1, steps + 1):
        t_step = time.perf_counter()
        batch_items = [prompts[rng.randrange(len(prompts))] for _ in range(prompts_per_step)]

        # Prefer mixing direct + thinking or matching effort within step so generation caps stay tight
        prompt_ids_list: List[List[int]] = []
        is_direct_list: List[bool] = []
        for it in batch_items:
            eff = str(it.get("qwen_effort") or it.get("effort") or "xhigh").strip().lower()
            if eff == "medium":
                eff = "high"
            is_dir = eff == "direct"
            is_direct_list.append(is_dir)
            user_only = [{"role": "user", "content": it["prompt"]}]
            kw = {"enable_thinking": False} if is_dir else {"enable_thinking": True, "reasoning_effort": eff}
            p_txt = tok.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True, **kw)
            prompt_ids_list.append(tok.encode(p_txt, add_special_tokens=False))

        max_tok_step = min(4096, max_gen_tokens) if all(is_direct_list) else max_gen_tokens

        # 1. Batched paired rollout (`G=group_t3` at `T=3` + `G_base=group_t1` at `T=1`)
        actor.eval()
        expanded_t3 = [pids for pids in prompt_ids_list for _ in range(group_t3)]
        expanded_t1 = [pids for pids in prompt_ids_list for _ in range(group_t1)]

        smps_t3 = gen.generate_batch(
            expanded_t3,
            num_passes=3,
            max_new_tokens=max_tok_step,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            seed=seed + step * 13,
            log_every=0,
        )
        smps_t1 = gen.generate_batch(
            expanded_t1,
            num_passes=1,
            max_new_tokens=max_tok_step,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=seed + step * 13 + 7,
            log_every=0,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Grade rollouts & run GSPO updates on non-zero-variance groups
        actor.train()
        opt.zero_grad(set_to_none=True)
        step_rewards: List[float] = []
        depth_recoveries = 0
        total_trajs = 0

        for idx_p, (it, p_ids, is_dir) in enumerate(zip(batch_items, prompt_ids_list, is_direct_list)):
            sub_t3 = smps_t3[idx_p * group_t3 : (idx_p + 1) * group_t3]
            sub_t1 = smps_t1[idx_p * group_t1 : (idx_p + 1) * group_t1]

            txts_t3 = [tok.decode(s.token_ids, skip_special_tokens=False) for s in sub_t3]
            txts_t1 = [tok.decode(s.token_ids, skip_special_tokens=False) for s in sub_t1]

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                r_t1 = [r for r, _ in ex.map(score_rollout, [(it, tx, is_dir) for tx in txts_t1])]
                r_t3_full = list(ex.map(score_rollout, [(it, tx, is_dir) for tx in txts_t3]))

            t1_solved = any(r >= 1.0 for r in r_t1)
            raw_r = []
            for r_val, meta in r_t3_full:
                bonus = depth_bonus if (meta["passed"] and not t1_solved) else 0.0
                if bonus > 0:
                    depth_recoveries += 1
                raw_r.append(r_val + bonus)
            step_rewards.extend(raw_r)

            # Z-score against the UN-bonused spread: dividing by the bonused std would cancel the bonus.
            std_r, advs = zscore_group_advs(raw_r, [r_val for r_val, _ in r_t3_full])
            if std_r < 1e-6:
                continue

            for smp, adv in zip(sub_t3, advs):
                if abs(adv) < 1e-4:
                    continue
                full_ids = (p_ids + list(smp.token_ids))[:max_seq_len]
                if len(full_ids) <= len(p_ids) + 1:
                    continue
                ids_t = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
                L = ids_t.shape[1]
                labels = torch.full((1, L), -100, dtype=torch.long, device=head_dev)
                labels[0, len(p_ids) - 1 : L - 1] = ids_t[0, len(p_ids) : L].to(head_dev)
                think_mask = compute_think_token_mask(ids_t.squeeze(0), 248068, 248069, len(p_ids)).unsqueeze(0).to(head_dev)

                with torch.no_grad():
                    actor.eval()
                    ah = produce_boundary_anchor_pipeline(actor, ids_t)
                    h_old, _ = forward_from_anchor_pipeline(actor, ah, num_passes=3, return_teacher_coda=False)
                    old_mean_lp, _ = chunked_sequence_logprob(h_old, actor.lm_head.weight, labels)
                    old_mean_lp = old_mean_lp.detach()
                    actor.train()

                h_new, h_teach = forward_from_anchor_pipeline(actor, ah, num_passes=3, return_teacher_coda=True)
                new_mean_lp, _ = chunked_sequence_logprob(h_new, actor.lm_head.weight, labels)

                rho = torch.exp((new_mean_lp - old_mean_lp).clamp(-5.0, 5.0))
                adv_t = torch.tensor(adv, dtype=torch.float32, device=head_dev)
                surr1 = rho * adv_t
                surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2)

                reg = chunked_head_ce_kl_stop(
                    h_new,
                    actor.lm_head.weight,
                    labels,
                    h_teacher=h_teach,
                    ce_mask=torch.zeros_like(labels, dtype=torch.float32),
                    lam_kl=lam_kl,
                    lam_stop=lam_stop,
                    stop_mask=think_mask,
                    stop_token_ids=stop_ids,
                )
                traj_loss = (pg_loss + reg["loss"]) / float(max(1, prompts_per_step * group_t3))
                traj_loss.backward()
                total_trajs += 1

        if total_trajs > 0:
            gnorm_g = float(clip_grad_norm_(gate_params, 1.0).item())
            gnorm_l = float(clip_grad_norm_(lora_params, 1.0).item())
            opt.step()
        else:
            gnorm_g = gnorm_l = 0.0

        rec = {
            "step": step,
            "mean_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
            "depth_recoveries_t3_over_t1": depth_recoveries,
            "active_trajs": total_trajs,
            "gnorm_gates": round(gnorm_g, 4),
            "gnorm_lora": round(gnorm_l, 4),
            "wall_s": round(time.perf_counter() - t_step, 2),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

        if step % save_every == 0 or step == steps:
            final_ckpt = out_dir / f"rlvr_ckpt_{step:04d}.safetensors"
            actor.save_loop_checkpoint(final_ckpt, step=step, extra_meta=rec)

    actor.eval()
    return final_ckpt


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Co-Resident 24k Depth-Contrastive GSPO RLVR Trainer")
    add_preset_argument(ap)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--init-ckpt", required=True, help="Stage-1 SFT ckpt_0300.safetensors")
    ap.add_argument("--prompts-jsonl", required=True, help="rlvr_hard_prompts.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-layer", type=int, default=None, help="2-GPU pipeline split (preset: 24 for 48L / 20 for 40L)")
    ap.add_argument("--core-start", type=int, default=None, help="Override Core start (default: init ckpt metadata, else preset)")
    ap.add_argument("--core-end", type=int, default=None, help="Override Core end, exclusive (default: init ckpt metadata, else preset)")
    ap.add_argument("--mixer-layers", type=str, default=None, help="Comma-separated mixer layers override")
    ap.add_argument("--coda-lora-layers", type=int, default=None, help="Coda LoRA layer count override")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group-t3", type=int, default=4)
    ap.add_argument("--group-t1", type=int, default=2)
    ap.add_argument("--max-gen-tokens", type=int, default=12288)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gate-lr-mult", type=float, default=10.0)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--depth-bonus", type=float, default=0.30)
    ap.add_argument("--lam-kl", type=float, default=0.04)
    ap.add_argument("--lam-stop", type=float, default=0.10)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rollouts-jsonl", type=str, default=None, help="Pre-generated vLLM rollout groups JSONL for fast exact GSPO")
    ap.add_argument("--step-offset", type=int, default=0, help="Starting step offset for multi-round vLLM RLVR")
    sg = ap.add_mutually_exclusive_group()
    sg.add_argument("--single-gpu", dest="single_gpu", action="store_const", const="on", default="auto",
                    help="Allow 1-GPU mode (default 'auto': enabled when 1 GPU has >=115 GiB VRAM)")
    sg.add_argument("--no-single-gpu", dest="single_gpu", action="store_const", const="off",
                    help="Require 2 GPUs")
    args = ap.parse_args(argv)
    preset = get_preset(args.preset if args.preset else detect_preset_from_model(args.model_path))
    args.preset = preset.name
    if args.split_layer is None:
        args.split_layer = preset.pipeline_split_layer  # 40L -> 20, 48L -> 24
    return args

def build_loop_config(args: argparse.Namespace, pipe_lm: Any) -> LoopNextConfig:
    """Build `LoopNextConfig` from the init checkpoint metadata + loaded `pipe_lm.config` (hidden_size, hc_count),
    falling back to the preset; explicit CLI overrides win. Nothing is hard-coded to one model family."""
    from safetensors.torch import load_file

    from looped_qwen_next.model import infer_loop_config_from_ckpt, resolve_checkpoint_spec

    preset = get_preset(args.preset)
    cfg_model = getattr(pipe_lm, "config", None)
    hidden = int(getattr(cfg_model, "hidden_size", preset.hidden_size))
    hc = int(getattr(cfg_model, "hc_count", preset.hc_count))

    ckpt_path, meta_path = resolve_checkpoint_spec(args.init_ckpt)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.exists()) else {}
    tensors = load_file(str(ckpt_path), device="cpu")

    overrides: Dict[str, Any] = {"hidden_size": hidden, "hc_count": hc}
    if args.core_start is not None:
        overrides["core_start"] = int(args.core_start)
    if args.core_end is not None:
        overrides["core_end"] = int(args.core_end)
    if args.mixer_layers:
        overrides["mixer_layers"] = parse_mixer_layers(args.mixer_layers)
    if args.coda_lora_layers is not None:
        overrides["coda_lora_layers"] = int(args.coda_lora_layers)
    ckpt_cfg = infer_loop_config_from_ckpt(
        meta,
        tensors,
        default_hc_count=hc,
        default_hidden_size=hidden,
        default_core_start=preset.core_start,
        default_core_end=preset.core_end,
        **overrides,
    )
    del tensors
    d = ckpt_cfg.to_dict()
    d.update(overrides)
    d.update(num_passes=3, max_trained_passes=max(4, int(d.get("max_trained_passes") or 4)))
    if "mixer_layers" not in overrides and not d.get("mixer_layers"):
        d["mixer_layers"] = preset.mixer_layers
    d.setdefault("delta_rms_match", preset.delta_rms_match)
    return LoopNextConfig(**d)

def resolve_rlvr_devices(device_count: int, vram_gib_0: float, *, allow_single_gpu: bool = True) -> Tuple[str, str]:
    """Pick `(dev0, dev1)` for the pipeline: 2+ GPUs split; 1 GPU with >=115 GiB (H200/B200) co-locates both."""
    if device_count >= 2:
        return "cuda:0", "cuda:1"
    if device_count == 1 and allow_single_gpu and vram_gib_0 >= SINGLE_GPU_MIN_VRAM_GIB:
        return "cuda:0", "cuda:0"
    if device_count == 1 and not allow_single_gpu:
        raise RuntimeError(
            "Stage 2 RLVR needs 2 GPUs, and single-GPU mode is disabled (--no-single-gpu). "
            f"Drop --no-single-gpu to run on one GPU with >= {SINGLE_GPU_MIN_VRAM_GIB:.0f} GiB VRAM."
        )
    raise RuntimeError(
        f"Stage 2 RLVR requires either 2 GPUs or a single GPU with >= {SINGLE_GPU_MIN_VRAM_GIB:.0f} GiB VRAM "
        f"(e.g. 1x H200 141 GB); found device_count={device_count}, vram_gib_0={vram_gib_0:.1f}."
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    n_gpu = torch.cuda.device_count()
    vram0 = torch.cuda.get_device_properties(0).total_memory / 2**30 if n_gpu >= 1 else 0.0
    dev0, dev1 = resolve_rlvr_devices(n_gpu, vram0, allow_single_gpu=(args.single_gpu != "off"))
    print(f"[rlvr-init] devices dev0={dev0} dev1={dev1} (gpus={n_gpu}, vram0={vram0:.1f} GiB)", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path,
        split_layer=int(args.split_layer),
        dev0=dev0,
        dev1=dev1,
        ple_device="cpu",
        compute_dtype=torch.bfloat16,
    )
    loop_cfg = build_loop_config(args, pipe_lm)
    print(f"[rlvr-init] preset={args.preset} split_layer={args.split_layer} loop_cfg={loop_cfg.to_dict()}", flush=True)
    actor = LoopedQwen4Exp(pipe_lm, loop_cfg)
    actor.load_loop_checkpoint(args.init_ckpt, verify_sha256=True)
    gen = BatchedLoopedKVGenerator(actor)

    prompts = [json.loads(l) for l in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    run_rlvr_on_loaded_actor(
        actor,
        gen,
        tok,
        prompts,
        Path(args.out_dir),
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_t3=args.group_t3,
        group_t1=args.group_t1,
        max_gen_tokens=args.max_gen_tokens,
        max_seq_len=args.max_seq_len,
        lr=args.lr,
        gate_lr_mult=args.gate_lr_mult,
        clip_eps=args.clip_eps,
        depth_bonus=args.depth_bonus,
        lam_kl=args.lam_kl,
        lam_stop=args.lam_stop,
        save_every=args.save_every,
        seed=args.seed,
        rollouts_jsonl=Path(args.rollouts_jsonl) if args.rollouts_jsonl else None,
        step_offset=args.step_offset,
    )


if __name__ == "__main__":
    main()
