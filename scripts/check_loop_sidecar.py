#!/usr/bin/env python3
"""check_loop_sidecar.py BUNDLE_DIR: check a loop-adapter sidecar against the Hibana Day-0 contract.

Contributed by @tedinoue in https://github.com/jasontitus/loopedqwen-next/issues/3.
"""
import json
import struct
import sys
from pathlib import Path

d = Path(sys.argv[1])
meta = json.loads((d / "loop_adapter_mlx.json").read_text(encoding="utf-8"))
with open(d / "loop_adapter_mlx.safetensors", "rb") as f:
    header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
header.pop("__metadata__", None)
shape = {k: tuple(v["shape"]) for k, v in header.items()}
err = []

required = ("num_passes core_start core_end hc_count hidden_size mixer_layers mixer_source s_hat_mode "
            "delta_rms_match loop_cd_omega loop_cd_ref loop_cd_rms_mode").split()
missing = [k for k in required if k not in meta]
if missing:
    sys.exit(f"JSON keys missing: {missing}")

T, cs, ce = int(meta["num_passes"]), int(meta["core_start"]), int(meta["core_end"])
hc, H = int(meta["hc_count"]), int(meta["hidden_size"])
S = hc * H
mixers = [int(x) for x in meta["mixer_layers"]]


def check(ok, msg):
    if not ok:
        err.append(msg)


def tensor(key, numel=None, dims=None):
    if key not in shape:
        err.append(f"tensor missing: {key}")
        return
    n = 1
    for s in shape[key]:
        n *= s
    check(numel is None or n == numel, f"{key}: shape {shape[key]}, expected {numel} elements")
    check(dims is None or shape[key] == dims, f"{key}: shape {shape[key]}, expected {dims}")


check(T >= 2, "num_passes must be >= 2")
check(cs % 4 == 0 and ce % 4 == 0 and 4 <= cs < ce, f"core [{cs}, {ce}) must sit on 4-layer block boundaries, past the PLE")
check(meta["mixer_source"] == "core_exit", "mixer_source must be 'core_exit'")
check(meta["s_hat_mode"] in ("rms_match", "mul_ref_rms"), "s_hat_mode must be rms_match or mul_ref_rms")
check(isinstance(meta["delta_rms_match"], bool), "delta_rms_match must be a JSON boolean")
check(meta["loop_cd_ref"] == "first", "loop_cd_ref must be 'first'")
check(float(meta["loop_cd_omega"]) == 0.0, "loop_cd_omega must be 0.0")
check(meta["loop_cd_rms_mode"] in ("per_stream", "global"), "loop_cd_rms_mode must be per_stream or global")
check(bool(mixers) and all(cs <= m < ce for m in mixers), "mixer_layers must be non-empty and inside the core")

tensor("workspace_entry.norm_s.weight", numel=S)
tensor("workspace_entry.norm_a.weight", numel=S)
r_entry = shape.get("workspace_entry.entry_b_t", (0,))[0]
tensor("workspace_entry.entry_a_t", dims=(2 * S, r_entry))
tensor("workspace_entry.entry_b_t", dims=(r_entry, S))
for p in range(1, T):
    tensor(f"pass.{p}.workspace_entry.gs_tanh", dims=(hc, H))
    tensor(f"pass.{p}.workspace_entry.gm", dims=(hc, H))
for m in mixers:
    r_mix = shape.get(f"mixer.{m}.mix_b_t", (0,))[0]
    tensor(f"mixer.{m}.norm.weight", numel=S)
    tensor(f"mixer.{m}.mix_a_t", dims=(S, r_mix))
    tensor(f"mixer.{m}.mix_b_t", dims=(r_mix, S))
    for p in range(1, T):
        tensor(f"pass.{p}.mixer.{m}.gamma", dims=(hc, H))
        tensor(f"pass.{p}.mixer.{m}.one_plus_dkappa", dims=(hc, H))

lora = sorted(k[:-4] for k in shape if k.endswith(".a_t") and ".layers." in k)
for base in lora:
    a, b = shape[base + ".a_t"], shape.get(base + ".b_eff_t")
    check(b is not None and len(a) == 2 and len(b) == 2 and a[1] == b[0], f"{base}: bad (a_t, b_eff_t) pair {a} / {b}")
    part = base.split(".")
    if part[0] == "pass":
        check(1 <= int(part[1]) < T and cs <= int(part[3]) < ce, f"{base}: pass or layer outside the folded loop")
    else:
        check(part[0] == "coda" and int(part[2]) >= ce, f"{base}: coda LoRA must sit at or above core_end")
for group in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
              ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj")):
    seen = {}
    for base in lora:
        for sub in group:
            if base.endswith("." + sub):
                seen.setdefault(base[: -len(sub) - 1], set()).add(sub)
    for layer, have in seen.items():
        check(len(have) == len(group), f"{layer}: only {sorted(have)} of the fused group {group} is adapted")

print("\n".join(err) if err else f"OK: T={T}, core=[{cs}, {ce}), stream={S}, {len(mixers)} mixers, {len(lora)} LoRA pairs")
sys.exit(1 if err else 0)
