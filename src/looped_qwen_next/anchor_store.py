"""SHA-256 verified Boundary-16 anchor disk store & selective `Qwen3.8-Flash-Next-FP8` / `Qwen4-35B-A3B`
shard loader (dual-arch: `qwen4_exp` FP8 & `qwen4_moe` BF16).

Anchor disk budget:
  Each token's Boundary-16 anchor is `[4, 2560]` BF16 = `20,480` bytes (`20 KB/token`).
  `3.5M` tokens = `~71.7 GB` on local NVMe / SSD with zero sidecars or KV caches.
  (`Qwen4-35B-A3B`: `[4, 2048]` BF16 = `16 KB/token`.)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import safetensors.torch as st_torch
import torch

from .arch import Qwen4Arch, arch_from_raw_config


def _text_config_dict(raw_cfg: dict) -> dict:
    """Text sub-config of a `config.json` (multimodal `qwen4_moe` nests it under `text_config`)."""
    return dict(raw_cfg.get("text_config", raw_cfg))


def _detect_fp8_experts(raw_cfg: dict, weight_map: Optional[Dict[str, str]] = None) -> bool:
    """FP8 expert checkpoints declare `quantization_config.quant_method == "fp8"` and/or carry `*scale_inv` tensors.
    BF16 checkpoints (`OpenUncensored/Qwen4-35B-A3B-Uncensored`) have neither."""
    qc = raw_cfg.get("quantization_config") or _text_config_dict(raw_cfg).get("quantization_config")
    if isinstance(qc, dict) and str(qc.get("quant_method", "")).lower() == "fp8":
        return True
    if weight_map and any(k.endswith("_scale_inv") for k in weight_map):
        return True
    return False


def _normalize_text_config_dict(tcfg_dict: dict) -> dict:
    """Accept legacy `"full_attention"` spellings (auto-converted to `indexed_attention` by `transformers>=5.26`)."""
    tcfg_dict = dict(tcfg_dict)
    if tcfg_dict.get("layer_types") is not None:
        tcfg_dict["layer_types"] = [
            "indexed_attention" if lt == "full_attention" else lt for lt in tcfg_dict["layer_types"]
        ]
    return tcfg_dict


# Checkpoint key of a sharded PLE ngram table row-block: `model[.language_model].layers.{L}.ple.ple_embedding.
# ngram_embedding.shard_{i}.weight` (512 shards for Flash-Next FP8, 128 for Qwen4-35B-A3B BF16).
PLE_SHARD_KEY_RE = re.compile(
    r"^model\.(?:language_model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


@dataclass
class AnchorEntryMeta:
    row_id: str
    seq_len: int
    prompt_len: int
    effort: str  # "xhigh" | "medium" | "low" | "direct"
    bucket: str  # "sup" | "ret" | "val"
    sha256: str
    rel_path: str


class BoundaryAnchorStore:
    """Manages SHA-256 verified `[L, 4 * D]` BF16 anchor files and packed training batches."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.anchors_dir = self.root / "entries"
        self.manifest_path = self.root / "manifest.jsonl"
        self.anchors_dir.mkdir(parents=True, exist_ok=True)
        self._index: Dict[str, AnchorEntryMeta] = {}
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text().splitlines():
                if line.strip():
                    m = AnchorEntryMeta(**json.loads(line))
                    self._index[m.row_id] = m

    def __len__(self) -> int:
        return len(self._index)

    def entries(self, bucket: Optional[str] = None) -> List[AnchorEntryMeta]:
        vals = list(self._index.values())
        return [v for v in vals if v.bucket == bucket] if bucket is not None else vals

    def write_entry(
        self,
        *,
        row_id: str,
        anchor_h: torch.Tensor,  # [L, 4 * D] bf16
        input_ids: torch.Tensor,  # [L] int64 (for next-token targets `input_ids[1:]`)
        prompt_len: int,
        think_mask: Optional[torch.Tensor] = None,  # [L] bool: True on assistant `<think>...</think>` positions
        effort: str = "xhigh",
        bucket: str = "sup",
    ) -> AnchorEntryMeta:
        if anchor_h.ndim == 3 and anchor_h.shape[0] == 1:
            anchor_h = anchor_h.squeeze(0)
        if input_ids.ndim == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids.squeeze(0)
        seq_len = int(anchor_h.shape[0])
        if int(input_ids.shape[0]) != seq_len:
            raise ValueError(f"anchor_h len {seq_len} != input_ids len {input_ids.shape[0]}")

        rel = f"entries/{row_id}.safetensors"
        out_path = self.root / rel
        tensors = {
            "anchor_h": anchor_h.detach().to(torch.bfloat16).cpu().contiguous(),
            "input_ids": input_ids.detach().to(torch.int64).cpu().contiguous(),
        }
        if think_mask is not None:
            tm = think_mask.squeeze(0) if think_mask.ndim == 2 else think_mask
            tensors["think_mask"] = tm.detach().to(torch.bool).cpu().contiguous()

        st_torch.save_file(tensors, str(out_path))
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        meta = AnchorEntryMeta(
            row_id=str(row_id),
            seq_len=seq_len,
            prompt_len=int(prompt_len),
            effort=str(effort),
            bucket=str(bucket),
            sha256=sha,
            rel_path=rel,
        )
        self._index[meta.row_id] = meta
        with self.manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(meta)) + "\n")
        return meta

    def load_entry(
        self, row_id: str, *, verify_sha256: bool = True, device: torch.device | str = "cpu"
    ) -> Tuple[AnchorEntryMeta, Dict[str, torch.Tensor]]:
        meta = self._index[row_id]
        fpath = self.root / meta.rel_path
        if verify_sha256:
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if actual != meta.sha256:
                raise ValueError(f"Corrupted anchor file {fpath}: expected {meta.sha256}, got {actual}")
        tensors = st_torch.load_file(str(fpath), device=str(device))
        return meta, tensors


def select_fp8_shard_filenames(
    weight_map: Dict[str, str],
    *,
    mode: str = "suffix",  # "prelude" | "suffix" | "full_text"
    core_start: int = 16,
) -> List[str]:
    """Filter `model.safetensors.index.json`'s `weight_map` so Stage 1 downloads ONLY required shards."""
    needed_files = set()
    layer_re = re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.")

    for key, shard_file in weight_map.items():
        if key.startswith("model.visual.") or key.startswith("mtp."):
            continue
        m = layer_re.match(key)
        if mode == "prelude":
            if key.startswith(("model.language_model.embed_tokens.", "model.embed_tokens.")) or (
                m and int(m.group(1)) < core_start
            ):
                needed_files.add(shard_file)
        elif mode == "suffix":
            if (
                key.startswith("lm_head.")
                or key.startswith(
                    ("model.language_model.hyper_connection_mixer.", "model.hyper_connection_mixer.")
                )
                or (m and int(m.group(1)) >= core_start)
            ):
                needed_files.add(shard_file)
        elif mode == "full_text":
            needed_files.add(shard_file)
        else:
            raise ValueError(f"Unknown shard mode {mode!r}")

    return sorted(needed_files)


def download_fp8_shards_selective(
    repo_id: str = "Qwen/Qwen3.8-Flash-Next-FP8",
    local_dir: str | Path = "/workspace/models/Qwen3.8-Flash-Next-FP8",
    *,
    mode: str = "suffix",
    core_start: int = 16,
    max_workers: int = 6,
) -> Path:
    """Fast 6-worker parallel selective shard download + `.cache` cleanup (from `CUDA_MXFP4_TRAINING_ACCELERATION.md`)."""
    import concurrent.futures
    import shutil

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import HfApi, hf_hub_download

    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", local_dir=str(dst))
    index_data = json.loads(Path(idx_path).read_text())
    shards = select_fp8_shard_filenames(index_data["weight_map"], mode=mode, core_start=core_start)

    # Also grab lightweight config/tokenizer metadata files
    meta_exts = (".json", ".jinja", ".txt", ".model")
    try:
        info = HfApi().model_info(repo_id)
        meta_files = [
            s.rfilename
            for s in info.siblings
            if s.rfilename.endswith(meta_exts) and s.rfilename != "model.safetensors.index.json"
        ]
    except Exception:
        meta_files = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]

    all_files = meta_files + shards
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, _ in enumerate(ex.map(lambda fn: hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(dst)), all_files), 1):
            if i % 10 == 0 or i == len(all_files):
                print(f"[hf-dl] {i}/{len(all_files)} files ready in {dst}", flush=True)

    shutil.rmtree(dst / ".cache", ignore_errors=True)
    return dst


_ST_DTYPE_MAP = {
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),
}


class SequentialSafetensorShard:
    """Sequential `64 MB` `os.pread` safetensors reader + `POSIX_FADV_DONTNEED` page-cache eviction.

    Ported from `mlx-stq-trainer/src/exl3_mlx/qmm_moe.py`: avoids thousands of random FUSE/overlay `mmap`
    page faults per layer (`64-78s/layer` -> `1-3s/layer`) AND immediately evicts the shard from Linux
    page cache so container `/sys/fs/cgroup/memory.max` (`175-263 GB`) never hits silent `SIGKILL` OOM!
    """

    def __init__(self, path: str | Path, *, load_data: bool = True) -> None:
        import struct

        self.path = Path(path)
        self._buf: Optional[bytearray] = None
        fd = os.open(str(self.path), os.O_RDONLY)
        try:
            st_size = os.fstat(fd).st_size
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr_bytes = os.pread(fd, hlen, 8)
            self.header: Dict[str, dict] = json.loads(hdr_bytes)
            self.header.pop("__metadata__", None)
            self.data_base = 8 + hlen
            if load_data:
                data_len = st_size - self.data_base
                buf = bytearray(data_len)
                mv = memoryview(buf)
                pos = 0
                while pos < data_len:
                    chunk = os.pread(fd, min(64 << 20, data_len - pos), self.data_base + pos)
                    if not chunk:
                        break
                    n = len(chunk)
                    mv[pos : pos + n] = chunk
                    pos += n
                mv.release()
                self._buf = buf
                try:
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        finally:
            os.close(fd)

    def keys(self) -> Iterable[str]:
        return self.header.keys()

    def shape_of(self, key: str) -> List[int]:
        return list(self.header[key]["shape"])

    def get_tensor(self, key: str) -> torch.Tensor:
        if self._buf is None:
            raise RuntimeError("Shard opened with load_data=False")
        meta = self.header[key]
        dt, elem_bytes = _ST_DTYPE_MAP[meta["dtype"]]
        off0, off1 = meta["data_offsets"]
        shape = meta["shape"]
        if off1 == off0:
            return torch.empty(shape, dtype=dt)
        mv = memoryview(self._buf)[off0:off1]
        # Zero-copy view into the reusable shard buffer; callers immediately `.copy_()` or `.to(dev)`
        u8 = torch.frombuffer(mv, dtype=torch.uint8)
        return u8.view(dt).reshape(shape)

    def close(self) -> None:
        self._buf = None


class ShardedFP8Embedding( torch.nn.Module ):
    """Zero-copy FP8 `ngram_embedding` table (`~51.2 GiB` in `float8_e4m3fn`) rescaled on gathered rows only."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.out_dtype = out_dtype
        self.register_buffer(
            "weight",
            torch.empty((self.num_embeddings, self.embedding_dim), dtype=torch.float8_e4m3fn, device=device),
            persistent=True,
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((1,), dtype=torch.float32, device=device),
            persistent=True,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_dev = input_ids.device
        idx = input_ids if orig_dev == self.weight.device else input_ids.to(self.weight.device)
        flat_idx = idx.reshape(-1)
        # Gather raw uint8 bytes (`index_cpu` is not implemented for `float8_e4m3fn` on Linux PyTorch 2.8 CPU!)
        rows_u8 = self.weight.view(torch.uint8).index_select(0, flat_idx).view(*idx.shape, self.embedding_dim)
        deq_dev = (
            torch.device("cuda", torch.cuda.current_device())
            if (rows_u8.device.type == "cpu" and torch.cuda.is_available())
            else rows_u8.device
        )
        rows_fp8 = rows_u8.to(deq_dev, non_blocking=True).view(torch.float8_e4m3fn)
        scale = self.weight_scale.to(device=deq_dev, dtype=torch.float32)
        out = (rows_fp8.float() * scale).to(self.out_dtype)
        return out if out.device == orig_dev else out.to(orig_dev)


class SelectiveQwen4ExpCausalLM(torch.nn.Module):
    """Lightweight text-only causal LM wrapper compatible with `LoopedQwen4Exp` (`model` + `lm_head` + `config`).

    Works for both `qwen4_exp` and `qwen4_moe` text models (`model.config.model_type` tells them apart).
    `arch` / `has_fp8_experts` are attached by the loaders (`load_qwen4_causal_lm_selective`, `load_qwen4_pipeline_2gpu`)."""

    arch: Optional[Qwen4Arch] = None
    has_fp8_experts: Optional[bool] = None  # set by the loaders

    def __init__(self, text_model: torch.nn.Module, lm_head: Optional[torch.nn.Module], config) -> None:
        super().__init__()
        self.model = text_model
        self.lm_head = lm_head
        self.config = config

    def forward(self, input_ids: torch.Tensor, **kwargs):
        """Stock `T=1` forward: `CausalLMOutputWithPast` (`logits` + `past_key_values`) when `lm_head` is present
        (`suffix` / `full_text` modes); `suffix`-only wrappers without `lm_head` return the text-model output."""
        out = self.model(input_ids, **kwargs)
        if self.lm_head is None:
            return out
        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(
            logits=self.lm_head(out.last_hidden_state),
            past_key_values=getattr(out, "past_key_values", None),
            hidden_states=getattr(out, "hidden_states", None),
            attentions=getattr(out, "attentions", None),
        )


def parse_pin_layers_spec(spec: Optional[str], default_all: Iterable[int]) -> set[int]:
    """Parse `PIN_LAYERS` spec (`'all'`, `'none'`, or `'16-31,32'`) like `EXL3_QMM_PIN_LAYERS`."""
    if spec is None or not str(spec).strip() or str(spec).strip().lower() == "all":
        return set(default_all)
    s = str(spec).strip().lower()
    if s == "none":
        return set()
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def load_qwen4_fp8_causal_lm_selective(
    model_dir: str | Path,
    *,
    mode: str = "suffix",  # "prelude" | "suffix" | "full_text"
    core_start: int = 16,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    ple_device: Optional[torch.device | str] = None,
    pin_layers: Optional[str] = "all",
) -> SelectiveQwen4ExpCausalLM:
    """Stream ONLY the required shards of a Qwen4 checkpoint via sequential `64 MB` `os.pread`
    + `POSIX_FADV_DONTNEED` (`0` Linux page-cache bloat inside container cgroups, `1-3s/layer` load).

    Dual-arch (`transformers` classes resolved through `arch._resolve_qwen4_transformers_classes`):
      * `Qwen/Qwen3.8-Flash-Next-FP8` (`model_type="qwen4_exp"`): FP8 `[128, 128]` block-scaled experts with
        `weight_scale_inv` tensors + FP8 sharded PLE (`ShardedFP8Embedding`, ~51.2 GiB on `ple_device`).
      * `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`model_type="qwen4_moe"`, 40L, BF16): no
        `quantization_config` -> `has_fp8_experts=False`; per-expert BF16 `mlp.experts.{e}.{gate,up,down}_proj.weight`
        are fused in-memory into 3D `gate_up_proj`/`down_proj`; the 128 BF16 PLE shards
        `layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` are concatenated on `ple_device`; the
        `ngram_heads_offsets` / `ngram_heads_vocab_sizes` / `layer_multipliers` int64 buffers are streamed like any
        other tensor; `model.visual.*` and `mtp.*` keys are skipped.

    Supports per-layer VRAM vs host-RAM expert pinning (`pin_layers="all"` on `141 GB` H200, or
    `pin_layers="16-31"` on `96 GB` `RTX PRO 6000 Blackwell` / `94 GB` `H100 NVL`).
    """
    from .h200_kernels import FP8RoutedExperts

    model_path = Path(model_dir)
    dev = torch.device(device)
    ple_dev = torch.device(ple_device) if ple_device is not None else dev

    raw_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    arch = arch_from_raw_config(raw_cfg)
    tcfg_dict = _normalize_text_config_dict(_text_config_dict(raw_cfg))
    if mode == "prelude":
        tcfg_dict["num_hidden_layers"] = int(core_start)
        if "layer_types" in tcfg_dict:
            tcfg_dict["layer_types"] = list(tcfg_dict["layer_types"][: int(core_start)])
        if "ple_layer_ids" in tcfg_dict:
            tcfg_dict["ple_layer_ids"] = [lid for lid in tcfg_dict["ple_layer_ids"] if lid <= int(core_start)]
    text_cfg = arch.TextConfig.from_dict(tcfg_dict)

    # 1. Construct skeleton on `meta` (`0` bytes allocated)
    with torch.device("meta"):
        text_model = arch.TextModel(text_cfg)
        lm_head = (
            None
            if mode == "prelude"
            else torch.nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, dtype=compute_dtype)
        )

    if mode == "prelude":
        text_model.hyper_connection_mixer = None
    elif mode == "suffix":
        text_model.embed_tokens = None
        for lid in range(int(core_start)):
            text_model.layers[lid] = None

    # 2. Re-materialize rotary embedding buffers on `dev` (per-arch `Qwen4*TextRotaryEmbedding(config=text_cfg)`
    #    derives head_dim / partial-rotary / mrope settings from the config -> nothing is hard-coded)
    text_model.rotary_emb = arch.TextRotaryEmbedding(config=text_cfg).to(dev)

    # 3. Pre-allocate `FP8RoutedExperts` (`pin_layers` in VRAM, non-pinned in host RAM) and `ShardedFP8Embedding`
    num_layers = int(text_cfg.num_hidden_layers)
    live_layers = range(0, num_layers) if mode != "suffix" else range(int(core_start), num_layers)
    pinned_set = parse_pin_layers_spec(pin_layers, live_layers)
    E = int(text_cfg.num_experts)
    I = int(text_cfg.moe_intermediate_size)
    H = int(text_cfg.hidden_size)

    # Shard index (or single `model.safetensors`); also consulted for FP8 detection (`*scale_inv` tensors)
    idx_file = model_path / "model.safetensors.index.json"
    if idx_file.exists():
        weight_map: Dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = "model.safetensors"
        hdr_only = SequentialSafetensorShard(model_path / single, load_data=False)
        weight_map = {k: single for k in hdr_only.keys()}

    has_fp8_experts = _detect_fp8_experts(raw_cfg, weight_map)
    exp_dtype = torch.float8_e4m3fn if has_fp8_experts else compute_dtype

    for lid in live_layers:
        layer = text_model.layers[lid]
        exp_dev = dev if (lid in pinned_set) else torch.device("cpu")
        pin_mem = exp_dev.type == "cpu" and dev.type == "cuda"
        gu_w = torch.empty((E, 2 * I, H), dtype=exp_dtype, device=exp_dev, pin_memory=pin_mem)
        dn_w = torch.empty((E, H, I), dtype=exp_dtype, device=exp_dev, pin_memory=pin_mem)
        if has_fp8_experts:
            gu_s = torch.ones((E, (2 * I + 127) // 128, (H + 127) // 128), dtype=torch.float32, device=exp_dev, pin_memory=pin_mem)
            dn_s = torch.ones((E, (H + 127) // 128, (I + 127) // 128), dtype=torch.float32, device=exp_dev, pin_memory=pin_mem)
        else:
            gu_s, dn_s = None, None
        layer.mlp.experts = FP8RoutedExperts(gu_w, dn_w, gu_s, dn_s, act_name=text_cfg.hidden_act)

        if layer.ple is not None:
            ng = layer.ple.ple_embedding
            old_emb = ng.ngram_embedding
            ng.layer_multipliers = torch.nn.Buffer(
                arch.build_layer_multipliers(ng.unigram_vocab_size, ng.ngram_size, ng.ple_layer_index, ng.seed).to(dev)
            )
            ng.ngram_heads_vocab_sizes = torch.nn.Buffer(torch.tensor(ng.head_vocab_sizes, dtype=torch.long, device=dev))
            ng.ngram_heads_offsets = torch.nn.Buffer(torch.tensor(ng.head_offsets, dtype=torch.long, device=dev))
            if has_fp8_experts:
                ng.ngram_embedding = ShardedFP8Embedding(
                    old_emb.num_embeddings, old_emb.embedding_dim, out_dtype=compute_dtype, device=ple_dev
                )
            else:
                ng.ngram_embedding = torch.nn.Embedding(
                    old_emb.num_embeddings, old_emb.embedding_dim, dtype=compute_dtype, device=ple_dev
                )
                ng.ngram_embedding.weight.requires_grad_(False)

    # 4. Compute PLE shard row offsets via header-only reads
    needed_shards = select_fp8_shard_filenames(weight_map, mode=mode, core_start=core_start)

    ple_shard_re = PLE_SHARD_KEY_RE
    ple_shard_rows: Dict[Tuple[int, int], Tuple[str, str, int]] = {}
    shards_with_ple: Dict[str, List[Tuple[int, int, str]]] = {}
    for k, sfile in weight_map.items():
        if sfile not in needed_shards:
            continue
        m = ple_shard_re.match(k)
        if m:
            lid, sidx = int(m.group(1)), int(m.group(2))
            if lid in live_layers:
                shards_with_ple.setdefault(sfile, []).append((lid, sidx, k))

    for sfile, items in shards_with_ple.items():
        hdr_sf = SequentialSafetensorShard(model_path / sfile, load_data=False)
        for lid, sidx, k in items:
            rows = int(hdr_sf.shape_of(k)[0])
            ple_shard_rows[(lid, sidx)] = (sfile, k, rows)

    ple_offsets: Dict[Tuple[int, int], int] = {}
    by_ple_layer: Dict[int, List[Tuple[int, int]]] = {}
    for (lid, sidx), (_, _, rows) in ple_shard_rows.items():
        by_ple_layer.setdefault(lid, []).append((sidx, rows))
    for lid, lst in by_ple_layer.items():
        lst.sort(key=lambda x: x[0])
        cur = 0
        for sidx, rows in lst:
            ple_offsets[(lid, sidx)] = cur
            cur += rows

    # 5. Stream tensors sequentially (`64 MB` `pread` + `POSIX_FADV_DONTNEED`) directly into target modules
    exp_re = re.compile(
        r"^layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
    )
    fused_exp_re = re.compile(
        r"^layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:_(scale_inv))?$"
    )
    ple_sub_re = re.compile(
        r"^layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.weight|(weight_scale)|weight)$"
    )
    layer_num_re = re.compile(r"^layers\.(\d+)\.")

    def _assign_module_attr(root_mod: torch.nn.Module, dotted: str, tensor: torch.Tensor) -> None:
        parts = dotted.split(".")
        mod = root_mod
        for p in parts[:-1]:
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        leaf = parts[-1]
        keep_fp32 = leaf in ("A_log", "dt_bias")
        keep_int = not tensor.is_floating_point()
        if keep_int:
            t_dev = tensor.to(device=dev)
        elif keep_fp32:
            t_dev = tensor.to(device=dev, dtype=torch.float32)
        else:
            t_dev = tensor.to(device=dev, dtype=compute_dtype)
        existing = getattr(mod, leaf, None)
        if isinstance(existing, torch.nn.Parameter):
            setattr(mod, leaf, torch.nn.Parameter(t_dev, requires_grad=False))
        else:
            mod.register_buffer(leaf, t_dev, persistent=True)

    shards_to_keys: Dict[str, List[str]] = {}
    for k, sfile in weight_map.items():
        if sfile in needed_shards and not k.startswith(("model.visual.", "mtp.")):
            shards_to_keys.setdefault(sfile, []).append(k)

    for sfile in needed_shards:
        keys = shards_to_keys.get(sfile, [])
        if not keys:
            continue
        sf = SequentialSafetensorShard(model_path / sfile, load_data=True)
        try:
            for k in keys:
                if k == "lm_head.weight":
                    if lm_head is not None:
                        lm_head.weight = torch.nn.Parameter(
                            sf.get_tensor(k).to(device=dev, dtype=compute_dtype), requires_grad=False
                        )
                    continue

                sub = k.removeprefix("model.language_model.").removeprefix("model.")
                m_lay = layer_num_re.match(sub)
                if m_lay and int(m_lay.group(1)) not in live_layers:
                    continue
                if sub == "embed_tokens.weight" and text_model.embed_tokens is None:
                    continue
                if sub.startswith("hyper_connection_mixer.") and text_model.hyper_connection_mixer is None:
                    continue

                # Case A: Per-expert FP8/BF16 `{gate_proj, up_proj, down_proj}.{weight, weight_scale_inv}`
                m_exp = exp_re.match(sub)
                if m_exp:
                    lid, eid, proj_name, kind = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3), m_exp.group(4)
                    experts_mod: FP8RoutedExperts = text_model.layers[lid].mlp.experts
                    t = sf.get_tensor(k)
                    if kind == "weight":
                        if proj_name == "gate_proj":
                            experts_mod.gate_up_proj[eid, :I].copy_(t)
                        elif proj_name == "up_proj":
                            experts_mod.gate_up_proj[eid, I:].copy_(t)
                        else:
                            experts_mod.down_proj[eid].copy_(t)
                    else:
                        s_i = I // 128
                        if proj_name == "gate_proj":
                            experts_mod.gate_up_scale_inv[eid, :s_i].copy_(t.float())
                        elif proj_name == "up_proj":
                            experts_mod.gate_up_scale_inv[eid, s_i:].copy_(t.float())
                        else:
                            experts_mod.down_scale_inv[eid].copy_(t.float())
                    continue

                # Case B: Already-fused 3D expert tensors (e.g. unit tests)
                m_fexp = fused_exp_re.match(sub)
                if m_fexp:
                    lid, pname, is_scale = int(m_fexp.group(1)), m_fexp.group(2), m_fexp.group(3)
                    experts_mod = text_model.layers[lid].mlp.experts
                    t = sf.get_tensor(k)
                    if is_scale:
                        target_buf = experts_mod.gate_up_scale_inv if pname == "gate_up_proj" else experts_mod.down_scale_inv
                        target_buf.copy_(t.float())
                    else:
                        target_buf = experts_mod.gate_up_proj if pname == "gate_up_proj" else experts_mod.down_proj
                        target_buf.copy_(t)
                    continue

                # Case C: Sharded FP8 PLE `ngram_embedding`
                m_ple = ple_sub_re.match(sub)
                if m_ple:
                    lid = int(m_ple.group(1))
                    sidx_str, wscale_str = m_ple.group(2), m_ple.group(3)
                    emb_mod = text_model.layers[lid].ple.ple_embedding.ngram_embedding
                    t = sf.get_tensor(k)
                    if sidx_str is not None:
                        sidx = int(sidx_str)
                        off = ple_offsets[(lid, sidx)]
                        emb_mod.weight[off : off + t.shape[0]].copy_(t)
                    elif wscale_str is not None:
                        emb_mod.weight_scale.copy_(t.float().reshape(-1)[:1])
                    else:
                        emb_mod.weight.copy_(t)
                    continue

                # Case D: Standard BF16/FP32/Int64 stem parameter or buffer
                _assign_module_attr(text_model, sub, sf.get_tensor(k))
        finally:
            sf.close()

    # Tied-embedding checkpoints store no `lm_head.weight` -> share `embed_tokens`
    if (
        lm_head is not None
        and getattr(text_cfg, "tie_word_embeddings", False)
        and lm_head.weight.device.type == "meta"
        and text_model.embed_tokens is not None
        and text_model.embed_tokens.weight.device.type != "meta"
    ):
        lm_head.weight = torch.nn.Parameter(
            text_model.embed_tokens.weight.to(device=dev, dtype=compute_dtype), requires_grad=False
        )

    wrapper = SelectiveQwen4ExpCausalLM(text_model=text_model, lm_head=lm_head, config=text_cfg)

    # 6. Strict zero-meta verification so no uninitialized weight can ever slip through
    meta_names = [
        name
        for name, t in list(wrapper.named_parameters()) + list(wrapper.named_buffers())
        if t is not None and t.device.type == "meta"
    ]
    if meta_names:
        raise RuntimeError(f"Selective loader left {len(meta_names)} meta tensors: {meta_names[:10]}")

    wrapper.arch = arch  # type: ignore[attr-defined]
    wrapper.has_fp8_experts = bool(has_fp8_experts)  # type: ignore[attr-defined]
    return wrapper


#: Architecture-agnostic alias of `load_qwen4_fp8_causal_lm_selective` (FP8 `qwen4_exp` OR BF16 `qwen4_moe`).
load_qwen4_causal_lm_selective = load_qwen4_fp8_causal_lm_selective
