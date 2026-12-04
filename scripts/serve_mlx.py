#!/usr/bin/env python3
"""Local OpenAI-compatible HTTP server + Browser Chat UI for Looped `Qwen3.8-Flash-Next` (`MLX`).

Exposes:
  * `GET  /`                      — Built-in Browser Chat UI (live `<think>` trace + `tok/s`)
  * `GET  /health`                — Readiness probe
  * `GET  /v1/models`             — Advertises `Looped-Qwen3.8-Flash-Next` (`xhigh`, `medium`, `low`, `direct`)
  * `POST /v1/chat/completions`   — Streaming & non-streaming OpenAI Chat Completions API
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    default_hf_repo_for_ram,
    detect_mac_ram_gb,
    find_local_qwen_next_base,
    resolve_adapter_checkpoint,
)

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Looped Qwen3.8-Flash-Next (MLX)</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --border: #233047;
    --text: #e6edf7;
    --muted: #8ea0bc;
    --accent: #38bdf8;
    --accent2: #34d399;
    --user: #1e293b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: 15px; }
  .badge {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: rgba(52, 211, 153, 0.14); color: var(--accent2); border: 1px solid rgba(52, 211, 153, 0.35);
  }
  .controls { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
  select, button {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 13px; cursor: pointer;
  }
  button.primary { background: var(--accent); color: #06121d; border-color: var(--accent); font-weight: 600; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  #chat {
    flex: 1; overflow-y: auto; padding: 20px; max-width: 920px; width: 100%; margin: 0 auto;
    display: flex; flex-direction: column; gap: 16px;
  }
  .msg { padding: 14px 16px; border-radius: 12px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
  .msg.user { background: var(--user); align-self: flex-end; max-width: 82%; }
  .msg.assistant { background: var(--panel); border: 1px solid var(--border); align-self: stretch; }
  details.think {
    margin-bottom: 10px; background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; color: var(--muted); font-size: 13px;
  }
  details.think summary { cursor: pointer; font-weight: 500; color: var(--accent); user-select: none; }
  .meta { margin-top: 8px; font-size: 12px; color: var(--muted); }
  footer {
    padding: 14px 20px; background: var(--panel); border-top: 1px solid var(--border);
  }
  .composer {
    max-width: 920px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
  }
  textarea {
    flex: 1; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 14px; font-family: inherit;
    resize: vertical; min-height: 46px; max-height: 180px;
  }
  .api-hint {
    max-width: 920px; margin: 8px auto 0; font-size: 12px; color: var(--muted);
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  }
  code { background: rgba(255,255,255,0.06); padding: 2px 6px; border-radius: 4px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Looped Qwen3.8-Flash-Next</span>
    <span class="badge">__BADGE_TEXT__</span>
  </div>
  <div class="controls">
    <label for="mode">Mode:</label>
    <select id="mode">
      <option value="Looped-Qwen3.8-Flash-Next-xhigh">Thinking (xhigh)</option>
      <option value="Looped-Qwen3.8-Flash-Next-medium">Thinking (medium)</option>
      <option value="Looped-Qwen3.8-Flash-Next-direct">Direct (no &lt;think&gt;)</option>
    </select>
    <button id="clearBtn" type="button">Clear</button>
  </div>
</header>
<div id="chat">
  <div class="msg assistant">Ready! Try an AIME math puzzle, GPQA science question, or competitive programming problem.</div>
</div>
<footer>
  <form class="composer" id="form">
    <textarea id="prompt" placeholder="Ask anything... (Shift+Enter for newline, Enter to send)" rows="2"></textarea>
    <button class="primary" id="sendBtn" type="submit">Send</button>
  </form>
  <div class="api-hint">
    <span>OpenAI Endpoint: <code id="apiUrl"></code></span>
    <span>Model ID: <code>Looped-Qwen3.8-Flash-Next</code></span>
  </div>
</footer>
<script>
const chat = document.getElementById('chat');
const form = document.getElementById('form');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('sendBtn');
const clearBtn = document.getElementById('clearBtn');
const modeEl = document.getElementById('mode');
document.getElementById('apiUrl').textContent = window.location.origin + '/v1';

let messages = [];
clearBtn.onclick = () => {
  messages = [];
  chat.innerHTML = '<div class="msg assistant">Conversation cleared.</div>';
};
promptEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

form.onsubmit = async (e) => {
  e.preventDefault();
  const text = promptEl.value.trim();
  if (!text) return;
  promptEl.value = '';
  sendBtn.disabled = true;

  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = text;
  chat.appendChild(uDiv);
  messages.push({ role: 'user', content: text });

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const thinkBox = document.createElement('details');
  thinkBox.className = 'think';
  thinkBox.open = true;
  thinkBox.style.display = 'none';
  const thinkSum = document.createElement('summary');
  thinkSum.textContent = 'Thinking...';
  const thinkBody = document.createElement('div');
  thinkBox.appendChild(thinkSum);
  thinkBox.appendChild(thinkBody);
  const ansBody = document.createElement('div');
  const metaDiv = document.createElement('div');
  metaDiv.className = 'meta';
  aDiv.appendChild(thinkBox);
  aDiv.appendChild(ansBody);
  aDiv.appendChild(metaDiv);
  chat.appendChild(aDiv);
  chat.scrollTop = chat.scrollHeight;

  const t0 = performance.now();
  let raw = '';
  let reasoning = '';
  let content = '';
  let tokCount = 0;

  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: modeEl.value,
        messages,
        stream: true,
        temperature: 0.0,
        max_tokens: 8192
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        const parsed = JSON.parse(payload);
        const delta = (parsed.choices && parsed.choices[0] && parsed.choices[0].delta) || {};
        const rChunk = delta.reasoning_content || delta.reasoning || '';
        const cChunk = delta.content || '';
        if (rChunk) {
          reasoning += rChunk;
          tokCount++;
        }
        if (cChunk) {
          raw += cChunk;
          tokCount++;
        }
        let dispReason = reasoning;
        let dispAns = raw;
        if (!reasoning && raw.includes('<think>')) {
          const closeIdx = raw.indexOf('</think>');
          if (closeIdx === -1) {
            dispReason = raw.replace('<think>', '');
            dispAns = '';
          } else {
            dispReason = raw.slice(0, closeIdx).replace('<think>', '');
            dispAns = raw.slice(closeIdx + 8).replace(/^\\n+/, '');
            thinkBox.open = false;
            thinkSum.textContent = 'Reasoning trace';
          }
        } else if (reasoning && cChunk) {
          thinkBox.open = false;
          thinkSum.textContent = 'Reasoning trace';
        }
        if (dispReason) {
          thinkBox.style.display = 'block';
          thinkBody.textContent = dispReason;
        }
        ansBody.textContent = dispAns;
        const dt = Math.max(0.01, (performance.now() - t0) / 1000);
        metaDiv.textContent = `${tokCount} chunks · ${(tokCount / dt).toFixed(1)} tok/s`;
        chat.scrollTop = chat.scrollHeight;
      }
    }
    content = ansBody.textContent || raw;
    messages.push({ role: 'assistant', content });
  } catch (err) {
    ansBody.textContent = 'Error: ' + err.message;
  } finally {
    sendBtn.disabled = false;
    promptEl.focus();
  }
};
</script>
</body>
</html>
"""


def _build_modes(passes: int) -> Dict[str, Tuple[bool, str]]:
    tag = f"qwen38-next-t{passes}" if passes > 0 else "qwen38-next-base"
    return {
        "Looped-Qwen3.8-Flash-Next": (True, "xhigh"),
        "Looped-Qwen3.8-Flash-Next-xhigh": (True, "xhigh"),
        "Looped-Qwen3.8-Flash-Next-medium": (True, "medium"),
        "Looped-Qwen3.8-Flash-Next-low": (True, "low"),
        "Looped-Qwen3.8-Flash-Next-direct": (False, "low"),
        f"{tag}-xhigh": (True, "xhigh"),
        f"{tag}-medium": (True, "medium"),
        f"{tag}-low": (True, "low"),
        f"{tag}-off": (False, "low"),
    }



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
    ap = argparse.ArgumentParser(description=__doc__)
    add_preset_argument(ap, default="qwen4-exp")
    ap.add_argument("--model", default="auto", help="HF repo ID, local MLX directory, or 'auto' (35b preset: Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit)")
    ap.add_argument("--bits", default=None, help="Preferred quantization tier when --model=auto (3, 4, 6, 8)")
    ap.add_argument("--checkpoint", "--adapter", dest="checkpoint", default=None, help="Loop adapter .safetensors, or 'none' for stock T=1")
    ap.add_argument("--variant", choices=sorted(ADAPTER_VARIANTS.keys()), default="merged")
    ap.add_argument("--adapter-repo", default=None)
    ap.add_argument("--passes", type=int, default=None, help="Recurrent core passes T (default: 2 for merged)")
    ap.add_argument("--omega", type=float, default=None, help="LoopCD-Hidden weight (default: from metadata)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11235)
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--mtp", dest="mtp_mode", action="store_const", const="on", default="auto")
    ap.add_argument("--no-mtp", dest="mtp_mode", action="store_const", const="off")
    ap.add_argument("--num-draft-tokens", type=int, default=1)
    ap.add_argument("--think-cap", type=int, default=16000)
    ap.add_argument("--prompt-cache-size", type=int, default=4)
    ap.add_argument("--open-browser", action="store_true", help="Open the Browser Chat UI once ready")
    return ap

def parse_cli(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    preset, stock_t1 = _resolve_preset_args(ap, args)
    return ap, args, preset, stock_t1

def main(argv=None) -> None:
    ap, args, preset, stock_t1 = parse_cli(argv)
    is_moe = preset.model_family == "qwen4_moe"

    import mlx.core as mx
    from mlx_lm.models.cache import LRUPromptCache
    from mlx_lm.server import APIHandler, ResponseGenerator, _run_http_server

    from mlx_flash.looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
    from mlx_flash.qwen4_exp_mlx import load_qwen4_exp_model
    from mlx_flash.speculative_flash import (
        SpecDecodeStats,
        attach_mtp,
        mtp_speculative_stream,
        resolve_mtp_files,
    )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ram_gb = detect_mac_ram_gb()
    try:
        mx.set_cache_limit(1_000_000_000 if ram_gb < 80 else 2_000_000_000)
    except Exception:
        pass

    if stock_t1:
        ckpt_path, meta_path = Path("none"), None
    else:
        ckpt_path, meta_path = resolve_adapter_checkpoint(
            args.checkpoint, variant=args.variant, repo_id=args.adapter_repo
        )
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.is_file()) else {}
    lc_meta = raw_meta.get("loop_config", raw_meta) if isinstance(raw_meta, dict) else {}

    if stock_t1:
        eff_passes = 0  # stock model, no loop adapter (T=1)
    else:
        eff_passes = int(args.passes) if args.passes is not None else int(lc_meta.get("num_passes", 2))
    if not (0 <= eff_passes <= 8):
        ap.error(f"--passes must be in 0..8, got {eff_passes}")

    default_ctx = 16384 if ram_gb < 80 else 32768
    eff_ctx = int(args.context) if args.context is not None else default_ctx

    model_spec = args.model
    if model_spec == "auto" and not is_moe:
        local_base = find_local_qwen_next_base(ram_gb=ram_gb, explicit_bits=args.bits)
        model_spec = str(local_base) if local_base is not None else default_hf_repo_for_ram(ram_gb, args.bits)

    class ServedFlashLoop(LoopedQwen38Flash):
        def make_cache(self):
            return self.make_loop_cache()

    class FlashModelProvider:
        is_batchable = False
        draft_model = None

        def __init__(self):
            self.cli_args = args
            self.modes = _build_modes(eff_passes)
            self.default_id = "Looped-Qwen3.8-Flash-Next"
            logging.info("Loading Qwen3.8-Flash-Next base pack: %s", model_spec)
            base_model, self.tokenizer = load_qwen4_exp_model(model_spec)
            src_dir = getattr(base_model, "_source_model_dir", None)
            max_pos = getattr(base_model.language_model.args, "max_position_embeddings", 262144)
            self.context = min(eff_ctx, int(max_pos))

            if eff_passes > 0:
                overrides = {"num_passes": eff_passes}
                if args.omega is not None:
                    overrides["loop_cd_omega"] = float(args.omega)
                if raw_meta:
                    cfg = FlashLoopConfig.from_metadata(raw_meta, **overrides)
                elif is_moe:
                    cfg = FlashLoopConfig.for_qwen4_35b_a3b(**overrides)
                else:
                    cfg = FlashLoopConfig(**overrides)
                model = ServedFlashLoop(base_model, cfg)
                model.load_adapters(ckpt_path)
                logging.info(
                    "Attached Looped Qwen3.8-Flash-Next adapter (%s, T=%d, omega=%s)",
                    ckpt_path.name,
                    eff_passes,
                    cfg.loop_cd_omega,
                )
            else:
                model = ServedFlashLoop(
                    base_model,
                    FlashLoopConfig.for_qwen4_35b_a3b(num_passes=1) if is_moe else FlashLoopConfig(num_passes=1),
                )

            mtp_files = resolve_mtp_files(src_dir)
            if args.mtp_mode == "on":
                use_mtp = bool(mtp_files)
            elif args.mtp_mode == "off":
                use_mtp = False
            else:
                use_mtp = bool(mtp_files and ram_gb >= 80)

            self.mtp_active = False
            if use_mtp:
                attach_mtp(model, model_dir=src_dir, freeze_pretrained=True)
                self.mtp_active = True
                logging.info("Enabled native MTP speculative drafter (%s)", mtp_files[0].name)

            model.eval()
            self.model = model
            self.model_key = (str(model_spec), str(ckpt_path), eff_passes)

        def load_default(self):
            return self.load(self.default_id)

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if model_path not in self.modes and model_path != "default_model":
                raise ValueError(
                    f"unknown model {model_path!r}; available: {', '.join(self.modes)}"
                )
            return self.model, self.tokenizer

    class FlashResponseGenerator(ResponseGenerator):
        def _tokenize(self, tokenizer, request, gen_args):
            req_name = getattr(gen_args.model, "model", None) or self.model_provider.default_id
            on, effort = self.model_provider.modes.get(req_name, (True, "xhigh"))
            caller_kw = dict(getattr(gen_args, "chat_template_kwargs", None) or {})
            eff_on = bool(caller_kw.get("enable_thinking", on))
            self.model_provider.model.cfg.loop_cd_thinking = eff_on
            gen_args.chat_template_kwargs = {
                "enable_thinking": eff_on,
                "reasoning_effort": caller_kw.get("reasoning_effort", effort),
            }
            result = super()._tokenize(tokenizer, request, gen_args)
            remaining = self.model_provider.context - len(result[0])
            if remaining <= 0:
                raise ValueError(
                    f"prompt exceeds served context ({self.model_provider.context} tokens)"
                )
            gen_args.max_tokens = min(gen_args.max_tokens, remaining)
            return result

    badge_str = f"Merged Adapter · T={eff_passes if eff_passes > 0 else 1} · MLX"
    rendered_html = WEB_UI_HTML.replace("__BADGE_TEXT__", badge_str).encode("utf-8")

    class FlashAPIHandler(APIHandler):
        def send_json(self, data, status=200):
            body = json.dumps(data).encode("utf-8")
            self._set_completion_headers(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html", "/chat"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.end_headers()
                self.wfile.write(rendered_html)
                return
            if self.path == "/health":
                self.send_json({"status": "ok", "passes": eff_passes})
                return
            return super().do_GET()

        def handle_models_request(self):
            provider = self.response_generator.model_provider
            self.send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": name,
                            "object": "model",
                            "owned_by": "local-mlx",
                            "max_model_len": provider.context,
                            "passes": eff_passes,
                            "mtp_enabled": provider.mtp_active,
                        }
                        for name in provider.modes
                    ],
                }
            )

        def handle_completion(self, request, stop_words):
            provider = self.response_generator.model_provider
            if self.requested_model == "default_model":
                self.requested_model = provider.default_id
            if self.requested_model not in provider.modes:
                self.send_json({"error": f"unknown model {self.requested_model!r}"}, 404)
                return
            if provider.mtp_active and not self.stream and getattr(request, "tools", None) is None:
                return self._handle_mtp_nonstream(provider)
            return super().handle_completion(request, stop_words)

        def _handle_mtp_nonstream(self, provider: FlashModelProvider):
            tok = provider.tokenizer
            on, effort = provider.modes[self.requested_model]
            caller_kw = dict(self.body.get("chat_template_kwargs") or {})
            eff_on = bool(caller_kw.get("enable_thinking", on))
            eff_effort = caller_kw.get("reasoning_effort", effort)
            provider.model.cfg.loop_cd_thinking = eff_on
            try:
                prompt_text = tok.apply_chat_template(
                    self.body.get("messages", []),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=eff_on,
                    reasoning_effort=eff_effort,
                )
            except TypeError:
                prompt_text = tok.apply_chat_template(
                    self.body.get("messages", []),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompt_ids = tok.encode(prompt_text)
            remaining = provider.context - len(prompt_ids)
            if remaining <= 0:
                self.send_json({"error": "prompt exceeds served context"}, 400)
                return
            cap = min(self.max_tokens, remaining)
            eos_ids = list(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
            think_end = (
                tok.encode("</think>\n\n", add_special_tokens=False)
                if eff_on and args.think_cap
                else None
            )
            t0 = time.perf_counter()
            stats = SpecDecodeStats()
            out_ids = [
                s.token
                for s in mtp_speculative_stream(
                    provider.model,
                    prompt_ids,
                    max_tokens=cap,
                    num_passes=max(1, eff_passes),
                    num_draft=args.num_draft_tokens,
                    eos_token_ids=eos_ids,
                    think_end_tokens=think_end,
                    think_cap=args.think_cap if eff_on else None,
                    prefill_step_size=512,
                    stats_out=stats,
                )
            ]
            elapsed = max(1e-6, time.perf_counter() - t0)
            raw_text = tok.decode(out_ids)
            reasoning_content: Optional[str] = None
            content = raw_text
            if eff_on and "</think>" in raw_text:
                rc, _, rest = raw_text.rpartition("</think>")
                reasoning_content = rc.replace("<think>", "").strip()
                content = rest.lstrip("\n")
            elif eff_on and "<think>" in raw_text:
                reasoning_content = raw_text.replace("<think>", "").strip()
                content = ""
            msg = {"role": "assistant", "content": content}
            if reasoning_content is not None:
                msg["reasoning_content"] = reasoning_content
            self.send_json(
                {
                    "id": f"chatcmpl-mlx-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.requested_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": stats.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(out_ids),
                        "total_tokens": len(prompt_ids) + len(out_ids),
                    },
                    "speculative": {
                        "method": "mtp",
                        "acceptance_rate": round(stats.acceptance_rate, 4),
                        "tokens_per_forward": round(stats.tokens_per_target_forward, 3),
                        "tok_per_s": round(len(out_ids) / elapsed, 2),
                    },
                }
            )

        def generate_response(self, *g_args, **g_kwargs):
            response = super().generate_response(*g_args, **g_kwargs)
            choice = response["choices"][0]
            message = choice.get("message", choice.get("delta"))
            if message is not None and "reasoning" in message:
                message["reasoning_content"] = message.pop("reasoning")
            return response

    args.chat_template_args = {}
    args.allowed_origins = ("*",)
    args.temp = 0.0
    args.top_p = 1.0
    args.top_k = 0
    args.min_p = 0.0
    args.prefill_step_size = 512
    args.prompt_cache_bytes = 2_000_000_000 if ram_gb < 80 else 6_000_000_000

    provider = FlashModelProvider()
    generator = FlashResponseGenerator(
        provider,
        LRUPromptCache(max_size=args.prompt_cache_size, max_bytes=args.prompt_cache_bytes),
    )

    disp_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{disp_host}:{args.port}"
    print("\n" + "=" * 72)
    print(f" Looped Qwen3.8-Flash-Next MLX Server Ready! (T={eff_passes}, MTP={'on' if provider.mtp_active else 'off'})")
    print(f"   • Browser Chat UI : {url}")
    print(f"   • OpenAI Endpoint : {url}/v1  (model: Looped-Qwen3.8-Flash-Next)")
    print(f"   • Quick Smoke CLI : python3 scripts/quickstart_try.py --base-url {url}/v1")
    print("=" * 72 + "\n")

    if args.open_browser:
        def _launch_browser():
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_launch_browser, daemon=True).start()

    _run_http_server(args.host, args.port, generator, handler_class=FlashAPIHandler)


if __name__ == "__main__":
    main()
