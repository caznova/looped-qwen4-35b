#!/usr/bin/env python3
"""Apple Silicon (`MLX`) terminal runner & interactive chat for Looped `Qwen3.8-Flash-Next`.

Automatically reuses any local `Qwen3.8-Flash-Next` MLX pack in `~/.mlx-serve/models` or
`~/.cache/huggingface/hub` (or downloads the RAM-matched `iQ-MLX` pack with SSD-mmapped
`ngram_table.bin` so the 51.2B PLE table uses 0 GB of RAM), downloads our 268 MB Merged
Adapter (`sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors`), and runs
`T=2` recurrent inference with optional lossless MTP speculative decoding.

Examples:
  # One-shot test prompt (<think> mode, T=2 Merged Adapter):
  python3 scripts/run_mlx.py

  # Interactive multi-turn terminal chat:
  python3 scripts/run_mlx.py --chat

  # Direct (non-thinking) mode:
  python3 scripts/run_mlx.py --direct --prompt "Write a fast Python topological sort."
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from looped_presets import (  # noqa: E402
    PRESET_QWEN4_EXP,
    PRESET_NAMES,
    add_preset_argument,
    resolve_mlx_serving_args,
)

from mlx_flash.pack_resolver import (
    ADAPTER_VARIANTS,
    DEFAULT_HF_ADAPTER_REPO,
    default_hf_repo_for_ram,
    detect_mac_ram_gb,
    find_local_qwen_next_base,
    resolve_adapter_checkpoint,
)


def _configure_metal_limits(ram_gb: int) -> None:
    import mlx.core as mx

    # Keep Metal cache bounded so 64 GB Macs running 54 GB packs never swap
    cache_bytes = 1_000_000_000 if ram_gb < 80 else 2_000_000_000
    try:
        mx.set_cache_limit(cache_bytes)
    except Exception:
        pass


def _generate_turn(
    model,
    tokenizer,
    messages: Sequence[dict],
    *,
    passes: int,
    thinking: bool,
    use_mtp: bool,
    max_tokens: int,
    temp: float,
) -> str:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    model.cfg.loop_cd_thinking = bool(thinking)
    try:
        prompt_text = tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(thinking),
            reasoning_effort="xhigh" if thinking else "low",
        )
    except TypeError:
        try:
            prompt_text = tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(thinking),
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True
            )
    prompt_ids = tokenizer.encode(prompt_text)

    eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    sampler = make_sampler(temp=float(temp)) if temp > 0.0 else None

    t0 = time.perf_counter()
    emitted: List[int] = []
    if thinking and not prompt_text.rstrip().endswith("<think>"):
        pass

    if use_mtp and model.mtp is not None and passes >= 1:
        from mlx_flash.speculative_flash import SpecDecodeStats, mtp_speculative_stream

        stats = SpecDecodeStats()
        for step in mtp_speculative_stream(
            model,
            prompt_ids,
            max_tokens=max_tokens,
            num_passes=passes,
            eos_token_ids=tuple(eos_ids),
            sampler=sampler,
            stats_out=stats,
        ):
            if step.token in eos_ids:
                break
            emitted.append(step.token)
            sys.stdout.write(tokenizer.decode([step.token]))
            sys.stdout.flush()
        dt = max(1e-6, time.perf_counter() - t0)
        print(
            f"\n{'-' * 72}\n"
            f"[{len(emitted)} tok in {dt:.2f}s | {len(emitted)/dt:.1f} tok/s | "
            f"T={passes} | MTP accept={stats.acceptance_rate*100:.1f}% ({stats.tokens_per_target_forward:.2f} tok/verify)]"
        )
    else:
        cache = model.make_loop_cache(passes)
        cur = mx.array([prompt_ids], dtype=mx.int32)
        prefill_step = 512
        if cur.shape[1] > prefill_step:
            pos = 0
            while cur.shape[1] - pos > prefill_step:
                _ = model.forward(
                    cur[:, pos : pos + prefill_step],
                    cache=cache,
                    num_passes=passes,
                    deep_supervision=False,
                    skip_lm_head=True,
                )
                mx.eval([c.kv.keys for c in cache if hasattr(c, "kv") and c.kv.keys is not None])
                pos += prefill_step
            cur = cur[:, pos:]

        for idx_tok in range(max_tokens):
            logits = model.forward(
                cur,
                cache=cache,
                num_passes=passes,
                deep_supervision=False,
                logit_slice=slice(-1, None) if idx_tok == 0 and cur.shape[1] > 1 else None,
            )
            nxt = (
                int(sampler(logits[0, -1:]).item())
                if sampler is not None
                else int(mx.argmax(logits[0, -1]).item())
            )
            if nxt in eos_ids:
                break
            emitted.append(nxt)
            sys.stdout.write(tokenizer.decode([nxt]))
            sys.stdout.flush()
            cur = mx.array([[nxt]], dtype=mx.int32)
        dt = max(1e-6, time.perf_counter() - t0)
        print(f"\n{'-' * 72}\n[{len(emitted)} tok in {dt:.2f}s | {len(emitted)/dt:.1f} tok/s | T={passes}]")

    raw_reply = tokenizer.decode(emitted)
    if "</think>" in raw_reply:
        _, _, clean_reply = raw_reply.rpartition("</think>")
        return clean_reply.strip()
    return raw_reply.strip()



def _resolve_preset_args(ap, args):
    """Resolve ``--preset`` / ``--model`` / ``--checkpoint``. Returns ``(preset, stock_t1)``.

    ``qwen4-exp`` keeps the legacy Flash-Next behaviour exactly (checkpoint omitted -> published adapter download);
    ``qwen4-35b-a3b`` without ``--checkpoint`` (or ``--checkpoint none``) serves the stock model at ``T=1``.
    """
    orig_ckpt = args.checkpoint
    preset, stock_t1 = resolve_mlx_serving_args(ap, args, default_model_for_legacy="auto")
    if preset.name == PRESET_QWEN4_EXP and orig_ckpt is None:
        args.checkpoint = None
        stock_t1 = False
    return preset, stock_t1

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_preset_argument(ap, default="qwen4-exp")
    ap.add_argument(
        "--model",
        default="auto",
        help="HF repo ID, local MLX directory, or 'auto' to reuse ~/.mlx-serve/models or HF cache (default: auto)",
    )
    ap.add_argument("--bits", default=None, help="Preferred quantization tier when --model=auto (3, 4, 6, 8)")
    ap.add_argument("--checkpoint", "--adapter", dest="checkpoint", default=None, help="Loop adapter .safetensors, or 'none' for stock T=1")
    ap.add_argument("--variant", choices=sorted(ADAPTER_VARIANTS.keys()), default="merged")
    ap.add_argument("--adapter-repo", default=None)
    ap.add_argument("--passes", type=int, default=None, help="Recurrent core passes T (default: from adapter metadata, 2 for merged)")
    ap.add_argument("--omega", type=float, default=None, help="LoopCD-Hidden weight (default: from metadata)")
    ap.add_argument("--mtp", dest="mtp_mode", action="store_const", const="on", default="auto", help="Force-enable MTP speculative decoding")
    ap.add_argument("--no-mtp", dest="mtp_mode", action="store_const", const="off", help="Disable MTP speculative decoding")
    ap.add_argument("--direct", "--no-thinking", dest="direct", action="store_true", help="Disable <think> mode")
    ap.add_argument("--chat", action="store_true", help="Start interactive multi-turn terminal chat")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument(
        "--prompt",
        default="Find all positive integers n such that n^2 + 19n + 89 is a perfect square.",
        help="One-shot prompt (ignored when --chat is set)",
    )
    return ap

def parse_cli(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    preset, stock_t1 = _resolve_preset_args(ap, args)
    return ap, args, preset, stock_t1

def main(argv=None) -> None:
    ap, args, preset, stock_t1 = parse_cli(argv)
    is_moe = preset.model_family == "qwen4_moe"

    from mlx_flash.looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
    from mlx_flash.qwen4_exp_mlx import load_qwen4_exp_model
    from mlx_flash.speculative_flash import attach_mtp, resolve_mtp_files

    ram_gb = detect_mac_ram_gb()
    _configure_metal_limits(ram_gb)

    if stock_t1:
        ckpt_path, meta_path = Path("none"), None
    else:
        ckpt_path, meta_path = resolve_adapter_checkpoint(
            args.checkpoint, variant=args.variant, repo_id=args.adapter_repo
        )
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.is_file()) else {}
    lc_meta = raw_meta.get("loop_config", raw_meta) if isinstance(raw_meta, dict) else {}

    if stock_t1:
        eff_passes = 1  # stock model, no loop adapter
    else:
        eff_passes = int(args.passes) if args.passes is not None else int(lc_meta.get("num_passes", 2))
    if not (1 <= eff_passes <= 8):
        ap.error(f"--passes must be in 1..8, got {eff_passes}")

    overrides = {"num_passes": eff_passes, "loop_cd_thinking": not bool(args.direct)}
    if args.omega is not None:
        overrides["loop_cd_omega"] = float(args.omega)
    if raw_meta and not stock_t1:
        cfg = FlashLoopConfig.from_metadata(raw_meta, **overrides)
    elif is_moe:
        cfg = FlashLoopConfig.for_qwen4_35b_a3b(**overrides)
    else:
        cfg = FlashLoopConfig(**overrides)

    model_spec = args.model
    if model_spec == "auto" and not is_moe:
        local_base = find_local_qwen_next_base(ram_gb=ram_gb, explicit_bits=args.bits)
        model_spec = str(local_base) if local_base is not None else default_hf_repo_for_ram(ram_gb, args.bits)

    print(f"==> Loading Qwen3.8-Flash-Next base pack: {model_spec}")
    base_model, tokenizer = load_qwen4_exp_model(model_spec)
    model = LoopedQwen38Flash(base_model, cfg)
    if stock_t1:
        print("==> No loop adapter (--checkpoint none): stock T=1")
    else:
        print(f"==> Attaching Looped adapter ({ckpt_path.name}, T={eff_passes}, preset={preset.name})...")
        model.load_adapters(ckpt_path)
    model.eval()

    src_dir = getattr(base_model, "_source_model_dir", None)
    mtp_files = resolve_mtp_files(src_dir)
    if args.mtp_mode == "on":
        enable_mtp = bool(mtp_files)
    elif args.mtp_mode == "off":
        enable_mtp = False
    else:
        # Auto-enable MTP when pack includes MTP weights and Mac has >= 80 GB unified memory
        enable_mtp = bool(mtp_files and ram_gb >= 80)

    if enable_mtp:
        attach_mtp(model, model_dir=src_dir, freeze_pretrained=True)
        model.eval()
        print(f"==> Native MTP speculative drafter enabled ({mtp_files[0].name})")

    thinking = not bool(args.direct)
    if not args.chat:
        print(
            f"\nPrompt ({'direct' if args.direct else '<think>'}, T={eff_passes}, MTP={'on' if enable_mtp else 'off'}):\n"
            f"  {args.prompt}\n" + "-" * 72
        )
        _generate_turn(
            model,
            tokenizer,
            [{"role": "user", "content": args.prompt}],
            passes=eff_passes,
            thinking=thinking,
            use_mtp=enable_mtp,
            max_tokens=args.max_tokens,
            temp=args.temp,
        )
        return

    print("\n" + "=" * 72)
    print(f" Looped Qwen3.8-Flash-Next Interactive Chat (T={eff_passes}, mode={'<think>' if thinking else 'direct'})")
    print(" Commands: /think, /direct, /passes <1..8>, /clear, /quit")
    print("=" * 72)
    history: List[dict] = []
    while True:
        try:
            user_in = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in:
            continue
        if user_in in ("/quit", "/exit"):
            break
        if user_in == "/clear":
            history.clear()
            print("[chat history cleared]")
            continue
        if user_in == "/direct":
            thinking = False
            print("[switched to Direct mode (enable_thinking=False)]")
            continue
        if user_in == "/think":
            thinking = True
            print("[switched to <think> mode (enable_thinking=True)]")
            continue
        if user_in.startswith("/passes"):
            parts = user_in.split()
            if len(parts) == 2 and parts[1].isdigit() and 1 <= int(parts[1]) <= 8:
                eff_passes = int(parts[1])
                model.cfg.num_passes = eff_passes
                print(f"[switched recurrent passes to T={eff_passes}]")
            else:
                print("Usage: /passes <1..8>")
            continue

        history.append({"role": "user", "content": user_in})
        print(f"\nAssistant (T={eff_passes})> ", end="", flush=True)
        reply = _generate_turn(
            model,
            tokenizer,
            history,
            passes=eff_passes,
            thinking=thinking,
            use_mtp=enable_mtp,
            max_tokens=args.max_tokens,
            temp=args.temp,
        )
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
