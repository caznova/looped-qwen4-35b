"""Standalone Apple Silicon (`MLX`) pre-folded sidecar loader & runtime math for Looped `Qwen3.8-Flash-Next`.

Zero PyTorch required at runtime: works directly with `mlx.core` on Apple Silicon (and falls back cleanly
to `numpy` for CPU unit-testing when `mlx` is not installed).

Usage inside any `MLX` `qwen4_exp` port:
    from looped_qwen_next.mlx_sidecar import MlxLoopedQwen4Adapter

    loop = MlxLoopedQwen4Adapter.from_pretrained()  # auto-downloads 132 MB `mlx/default_t2` from HF!
    # 1. Run Prelude `L0..15` once -> `anchor` ([B, S, 10240])
    # 2. Run Core Pass 0 `L16..31` once (cache slot 0) -> `s_0` (`s_prev = s_0`)
    # 3. Extra passes `p = 1 .. loop.num_passes - 1` (cache slot p):
    #      h = loop.apply_workspace_entry(p, anchor, s_prev)
    #      for lid in range(loop.core_start, loop.core_end):
    #          h = loop.apply_mixer(p, lid, h, s_prev if loop.mixer_source == "core_exit" else taps[lid])
    #          h = run_layer_with_lora(lid, h, cache_slot=p, lora_fn=lambda subk, x: loop.apply_core_lora(p, lid, subk, x))
    #      s_prev = h
    # 4. `h = loop.apply_loop_cd(s_prev, s_0 if loop.loop_cd_ref == "first" else s_penultimate)`
    # 5. Run Coda `L32..47` once (adding `loop.apply_coda_lora(lid, subk, x)` on adapted Coda layers) -> `lm_head`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_MLX_HF_REPO = "sliderforthewin/Looped-Qwen3.8-Flash-Next"


class MlxLoopedQwen4Adapter:
    """Zero-PyTorch runtime wrapper around `loop_adapter_mlx.safetensors` + `loop_adapter_mlx.json`."""

    def __init__(self, weights: Dict[str, Any], meta: Dict[str, Any], backend: str = "auto") -> None:
        if backend == "auto":
            try:
                import mlx.core as mx  # type: ignore

                self._xp = mx
                self.backend = "mlx"
            except ImportError:
                import numpy as np

                self._xp = np
                self.backend = "numpy"
        elif backend == "mlx":
            import mlx.core as mx  # type: ignore

            self._xp = mx
            self.backend = "mlx"
        else:
            import numpy as np

            self._xp = np
            self.backend = "numpy"

        self.weights = weights
        self.meta = meta
        self.num_passes = int(meta["num_passes"])
        self.core_start = int(meta.get("core_start", 16))
        self.core_end = int(meta.get("core_end", 32))
        self.hc_count = int(meta.get("hc_count", 4))
        self.hidden_size = int(meta.get("hidden_size", 2560))
        self.mixer_layers = set(int(x) for x in meta.get("mixer_layers", ()))
        self.mixer_source = str(meta.get("mixer_source", "core_exit"))
        self.s_hat_mode = str(meta.get("s_hat_mode", "mul_ref_rms"))
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "prev"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "global"))
        self.delta_rms_match = bool(meta.get("delta_rms_match", False))
        self.sushi_compat = bool(meta.get("sushi_compat", False))
        self.gates_prefolded_tanh = bool(meta.get("gates_prefolded_tanh", False))
        self.eps = 1e-6

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path = DEFAULT_MLX_HF_REPO,
        *,
        variant: str = "default_t2",
        backend: str = "auto",
    ) -> "MlxLoopedQwen4Adapter":
        """Load from a local sidecar directory OR auto-download `mlx/{variant}` from Hugging Face Hub."""
        cand = Path(path_or_repo).expanduser()
        if cand.is_dir() and (cand / "loop_adapter_mlx.safetensors").is_file():
            bundle_dir = cand
        elif cand.is_dir() and (cand / "mlx" / variant / "loop_adapter_mlx.safetensors").is_file():
            bundle_dir = cand / "mlx" / variant
        else:
            from huggingface_hub import hf_hub_download

            repo_id = str(path_or_repo)
            sub = f"mlx/{variant}"
            st_p = Path(hf_hub_download(repo_id=repo_id, filename=f"{sub}/loop_adapter_mlx.safetensors"))
            js_p = Path(hf_hub_download(repo_id=repo_id, filename=f"{sub}/loop_adapter_mlx.json"))
            return cls._load_files(st_p, js_p, backend=backend)

        return cls._load_files(
            bundle_dir / "loop_adapter_mlx.safetensors",
            bundle_dir / "loop_adapter_mlx.json",
            backend=backend,
        )

    @classmethod
    def _load_files(cls, st_path: Path, json_path: Path, *, backend: str = "auto") -> "MlxLoopedQwen4Adapter":
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if backend in ("auto", "mlx"):
            try:
                import mlx.core as mx  # type: ignore

                weights = mx.load(str(st_path))
                return cls(weights, meta, backend="mlx")
            except ImportError:
                if backend == "mlx":
                    raise
        # Numpy fallback via safetensors (converts BF16 -> FP32 cleanly even without MLX)
        try:
            from safetensors.numpy import load_file as load_np

            weights_np = load_np(str(st_path))
        except Exception:
            import torch
            import safetensors.torch as st_torch

            raw_t = st_torch.load_file(str(st_path), device="cpu")
            weights_np = {k: v.float().numpy() for k, v in raw_t.items()}
        return cls(weights_np, meta, backend="numpy")

    def _to_f32(self, x: Any) -> Any:
        xp = self._xp
        return x.astype(xp.float32)

    def _cast_like(self, x: Any, ref: Any) -> Any:
        return x.astype(ref.dtype)

    def _rms_norm_one_plus(self, x4_f32: Any, w_zero_centered: Any) -> Any:
        xp = self._xp
        ms = xp.mean(x4_f32 * x4_f32, axis=-1, keepdims=True)
        inv_rms = 1.0 / xp.sqrt(ms + self.eps)
        return x4_f32 * inv_rms * (1.0 + self._to_f32(w_zero_centered))

    def _rms_match(self, src: Any, ref: Any) -> Any:
        xp = self._xp
        s_rms = xp.sqrt(xp.mean(src * src, axis=-1, keepdims=True) + self.eps)
        r_rms = xp.sqrt(xp.mean(ref * ref, axis=-1, keepdims=True) + self.eps)
        return src * (r_rms / s_rms)

    def apply_workspace_entry(self, pass_idx: int, anchor: Any, s_prev: Any) -> Any:
        """Apply pre-folded `FourStreamWorkspaceEntry` for extra pass `pass_idx` (`1 .. T - 1`)."""
        xp = self._xp
        w = self.weights
        prefix = anchor.shape[:-1]
        af = self._to_f32(anchor).reshape(*prefix, self.hc_count, self.hidden_size)
        sf = self._to_f32(s_prev).reshape(*prefix, self.hc_count, self.hidden_size)

        ns = self._rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
        na = self._rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * xp.sqrt(xp.mean(af * af, axis=-1, keepdims=True) + self.eps)
        else:
            s_hat = self._rms_match(ns, af)

        ns_flat = ns.reshape(*prefix, self.hc_count * self.hidden_size)
        na_flat = na.reshape(*prefix, self.hc_count * self.hidden_size)
        cat_in = xp.concatenate([ns_flat, na_flat], axis=-1).astype(w["workspace_entry.entry_a_t"].dtype)
        delta_flat = (cat_in @ w["workspace_entry.entry_a_t"]) @ w["workspace_entry.entry_b_t"]
        delta4 = self._to_f32(delta_flat).reshape(*prefix, self.hc_count, self.hidden_size)
        if self.delta_rms_match:
            delta4 = self._rms_match(delta4, af)

        gs_tanh = self._to_f32(w[f"pass.{pass_idx}.workspace_entry.gs_tanh"])
        gm_tanh_key = f"pass.{pass_idx}.workspace_entry.gm_tanh"
        if gm_tanh_key in w:
            gm = self._to_f32(w[gm_tanh_key])
        else:
            gm = self._to_f32(w[f"pass.{pass_idx}.workspace_entry.gm"])
            if self.delta_rms_match and not (self.sushi_compat or self.gates_prefolded_tanh):
                gm = xp.tanh(gm)
        out4 = af + gs_tanh * (s_hat - af) + gm * delta4
        return self._cast_like(out4.reshape(*prefix, self.hc_count * self.hidden_size), anchor)

    def apply_mixer(self, pass_idx: int, layer_idx: int, h_cur: Any, m_source: Any) -> Any:
        """Apply pre-folded `GroupedCrossPassMixer` before `layers[layer_idx]` on extra pass `pass_idx`."""
        if layer_idx not in self.mixer_layers:
            return h_cur
        w = self.weights
        prefix = h_cur.shape[:-1]
        m4 = self._to_f32(m_source).reshape(*prefix, self.hc_count, self.hidden_size)
        u_flat = self._rms_norm_one_plus(m4, w[f"mixer.{layer_idx}.norm.weight"]).reshape(
            *prefix, self.hc_count * self.hidden_size
        )
        a_t = w[f"mixer.{layer_idx}.mix_a_t"]
        b_t = w[f"mixer.{layer_idx}.mix_b_t"]
        delta4 = self._to_f32((u_flat.astype(a_t.dtype) @ a_t) @ b_t).reshape(*prefix, self.hc_count, self.hidden_size)

        x4 = self._to_f32(h_cur).reshape(*prefix, self.hc_count, self.hidden_size)
        if self.delta_rms_match:
            delta4 = self._rms_match(delta4, x4)
        dk_tanh_key = f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa_tanh"
        if dk_tanh_key in w:
            one_plus_dk = self._to_f32(w[dk_tanh_key])
        else:
            one_plus_dk = self._to_f32(w[f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa"])
            if self.delta_rms_match and not (self.sushi_compat or self.gates_prefolded_tanh):
                one_plus_dk = 1.0 + xp.tanh(one_plus_dk - 1.0)
        gamma_tanh_key = f"pass.{pass_idx}.mixer.{layer_idx}.gamma_tanh"
        if gamma_tanh_key in w:
            gamma = self._to_f32(w[gamma_tanh_key])
        else:
            gamma = self._to_f32(w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma"])
            if self.delta_rms_match and not (self.sushi_compat or self.gates_prefolded_tanh):
                gamma = xp.tanh(gamma)
        out4 = one_plus_dk * x4 + gamma * delta4
        return self._cast_like(out4.reshape(*prefix, self.hc_count * self.hidden_size), h_cur)

    def lora_delta(self, key_prefix: str, x: Any) -> Optional[Any]:
        """Return `(x @ a_t) @ b_eff_t` if `key_prefix` has a LoRA in this sidecar, else `None`."""
        ka = f"{key_prefix}.a_t"
        kb = f"{key_prefix}.b_eff_t"
        if ka not in self.weights or kb not in self.weights:
            return None
        a_t = self.weights[ka]
        b_t = self.weights[kb]
        delta = (x.astype(a_t.dtype) @ a_t) @ b_t
        return self._cast_like(delta, x)

    def apply_core_lora(self, pass_idx: int, layer_idx: int, proj_subkey: str, x: Any, base_out: Any) -> Any:
        """Add pre-folded extra-pass Core LoRA (`pass.{p}.layers.{lid}.{proj_subkey}`) onto `base_out`."""
        d = self.lora_delta(f"pass.{pass_idx}.layers.{layer_idx}.{proj_subkey}", x)
        return (base_out + d) if d is not None else base_out

    def apply_coda_lora(self, layer_idx: int, proj_subkey: str, x: Any, base_out: Any) -> Any:
        """Add pre-folded Coda LoRA (`coda.layers.{lid}.{proj_subkey}`) onto `base_out`."""
        d = self.lora_delta(f"coda.layers.{layer_idx}.{proj_subkey}", x)
        return (base_out + d) if d is not None else base_out

    def apply_loop_cd(self, s_final: Any, s_ref: Any, *, omega: Optional[float] = None) -> Any:
        """Apply optional inference-time `LoopCD-Hidden` right before Coda `L32`."""
        eff_omega = self.loop_cd_omega if omega is None else float(omega)
        if eff_omega == 0.0 or self.num_passes < 2:
            return s_final
        prefix = s_final.shape[:-1]
        if self.loop_cd_rms_mode == "global":
            mf = self._to_f32(s_final)
            rf = self._to_f32(s_ref)
            ext = self._rms_match(mf + eff_omega * (mf - rf), mf)
            return self._cast_like(ext, s_final)
        mf4 = self._to_f32(s_final).reshape(*prefix, self.hc_count, self.hidden_size)
        rf4 = self._to_f32(s_ref).reshape(*prefix, self.hc_count, self.hidden_size)
        ext4 = self._rms_match(mf4 + eff_omega * (mf4 - rf4), mf4)
        return self._cast_like(ext4.reshape(*prefix, self.hc_count * self.hidden_size), s_final)
