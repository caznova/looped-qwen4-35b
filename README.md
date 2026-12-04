# Looped Qwen4-35B-A3B-Uncensored

`looped-qwen4-35b` ports recurrent-depth adapters from [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next) to **Qwen4-35B-A3B-Uncensored (`qwen4_moe`)**. Train on the [OpenUncensored BF16 base](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) and serve the adapter on the [Chungulus MLX 6-bit base](https://huggingface.co/Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit). The original `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp`) workflow remains separate and compatible; the two architectures do not share adapters or anchor caches.

## What Loops?

The frozen Prelude and its per-layer embedding (PLE) lookup run once. The Core reuses the same base weights on each pass, then the Coda and `lm_head` run once. Layer indices are zero-based and the ranges below are inclusive.

| | Qwen4-35B-A3B (`qwen4_moe`) | Qwen3.8-Flash-Next (`qwen4_exp`) |
|---|---|---|
| Decoder layers / hidden width | 40 / 2048 | 48 / 2560 |
| Routed experts / selected per token | 256 / 8 | 512 / 10 |
| PLE at `L1` | 20.48B parameters | 51.2B parameters |
| Frozen Prelude | `L0..11` | `L0..15` |
| Recurrent Core | `L12..27` | `L16..31` |
| Early Coda eligible for LoRA (`v4`) | `L28..31` | `L32..39` |
| Frozen readout | `L32..39` + `lm_head` | `L40..47` + `lm_head` |

## Cloud GPU: `v4` Wide-Open-Channel SFT

From the repository root, in a CUDA environment with Python 3.10+:

```bash
python -m pip install -e '.[h200]'
bash scripts/run_qwen4_35b_v4_pipeline.sh
```

Use the integrated port checkout: the pipeline script and `qwen4-35b-a3b` preset are not in the upstream Flash-Next checkout. Prepare same-base on-policy training rows before the anchor/SFT stages. The recipe caches Boundary-12 activations so SFT can unload Prelude and PLE, then opens the inter-pass channel with a scaffold-only warmup before enabling Core and early-Coda LoRA. See the [engineering runbook](docs/QWEN4_35B_UNCENSORED_PORT.md) for the manual stages, required artifacts, optional RLVR, and paired evaluation. Start with an H200 if you have not yet profiled the run on an 80 GB card.

## Apple Silicon: MLX 6-bit Inference

Run from the integrated port checkout on a Mac with Apple Silicon. Supply **your own `qwen4_moe` adapter checkpoint** and its matching JSON metadata; the Chungulus download is a base pack, not a loop adapter.

```bash
python -m pip install -e '.[mlx]'
python scripts/serve_mlx.py --preset qwen4-35b-a3b \
  --model Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit \
  --checkpoint runs/qwen4_35b_v4/ckpt_0350.safetensors \
  --passes 2 --no-mtp --host 127.0.0.1 --port 11235
```

Open `http://127.0.0.1:11235` for browser chat; OpenAI-compatible clients use `http://127.0.0.1:11235/v1`. To reduce unified-memory pressure, optionally use `scripts/extract_mlx_ple_sidecar.py` to extract the quantized PLE into a local SSD-mapped sidecar before serving. This is separate from exporting a loop adapter. See [MLX export and serving](docs/QWEN4_35B_UNCENSORED_PORT.md#5-export-the-mlx-loop-sidecar).

## Hardware, Memory, and Cost

These are planning estimates, not measured performance guarantees. Check peak memory with your pack length, context, and concurrency before committing to a full run. Weight sizes use decimal GB.

| Stage | Hardware | Weight and memory budget | Illustrative compute cost |
|---|---|---|---|
| Boundary-12 cached SFT | 1x H100 80 GB | 113.65 GB BF16 on disk; ~50 GB resident suffix weights; ~65–72 GB peak VRAM | At $3/hr, a measured 5-hour run costs $15 |
| Boundary-12 cached SFT | 1x H200 141 GB | Same suffix weight budget, with more headroom for activations and scratch buffers | At $3.80/hr, a measured 5-hour run costs $19 |
| MLX 6-bit, PLE in memory | Mac Studio, 64 GB unified memory or more | 46.01 GB model pack; ~50 GB runtime RAM | Local; no GPU rental |
| MLX 6-bit, PLE on SSD | Mac Studio, 48 GB unified memory or more recommended | ~33 GB runtime RAM; keep disk space for the pack and extracted sidecar | Local; no GPU rental |

The cloud examples are rate calculations, not runtime forecasts. Budget dataset generation, anchor production, optional RLVR, evaluation, and storage separately.

## Flash-Next Compatibility

For `qwen4_exp`, use the original [v4 training guide](docs/OPEN_CHANNEL_V4_GUIDE.md), the existing `install_mac.sh` and `install_cuda.sh` workflows, or the [released Flash-Next adapter and sidecars](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next). Flash-Next benchmark results are tracked separately in [the paired scorecards](results/final_paired_scorecards_2026-12-01.json); they are not results for the 35B port.

The distribution name is `looped-qwen4-35b`; Python import names remain `looped_qwen_next`, `mlx_flash`, and `vllm_looped_qwen4_exp`. For development, use `python -m pip install -e '.[dev]'` and `python -m pytest`.

## Credits and License

- [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next): upstream loop model, training pipeline, and runtime integrations.
- Alexey (`@superalesha`), [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata), and the [Flash-Next adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next): recurrent-depth implementation and checkpoint format.
- [OpenUncensored](https://huggingface.co/OpenUncensored): Qwen4-35B-A3B-Uncensored BF16 training base.
- [Chungulus](https://huggingface.co/Chungulus): Qwen4-35B-A3B-Uncensored MLX 6-bit conversion.
- The Qwen team: the underlying Qwen model families. Thanks also to `sushi`, `mlx-serve`, and the Apple LoopCD authors for upstream runtime and recurrent-decoding work.

Repository code is MIT-licensed; see [LICENSE](LICENSE). Check each model repository for its weight terms.
