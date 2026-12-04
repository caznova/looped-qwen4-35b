import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_dry_run():
    script = ROOT / 'scripts/run_qwen4_35b_v4_pipeline.sh'
    subprocess.run(['bash', '-n', str(script)], check=True)
    result = subprocess.run(['bash', str(script)], env={**os.environ, 'DRY_RUN': '1'}, text=True, capture_output=True, check=True)
    assert 'produce_fp8_anchors.py' in result.stdout
    assert '--preset qwen4-35b-a3b' in result.stdout
    assert 'export_mlx_serve_loop.py' in result.stdout


def test_extract_quantized_sidecar(tmp_path):
    mx = pytest.importorskip('mlx.core')
    import numpy as np
    from mlx_flash.qwen4_exp_mlx import _MmapSidecarTable
    prefix = 'language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.'
    arrays = []
    tensors = {}
    for i in range(4):
        x = mx.arange(128, dtype=mx.float32).reshape(2, 64) / 10 + i
        q = mx.quantize(x, group_size=64, bits=6)
        arrays.append(q)
        tensors.update({f'{prefix}{i}.{n}': a for n, a in zip(('weight', 'scales', 'biases'), q)})
    mx.save_safetensors(str(tmp_path / 'model.safetensors'), tensors)
    (tmp_path / 'config.json').write_text(json.dumps({'quantization': {'bits': 6, 'group_size': 64}, 'text_config': {'make_ngram_vocab_size_divisible_by': 4}}))
    subprocess.run([sys.executable, str(ROOT / 'scripts/extract_mlx_ple_sidecar.py'), '--model-dir', str(tmp_path), '--update-config'], check=True)
    table = _MmapSidecarTable(tmp_path / 'ngram-table.safetensors')
    assert table._maps['weight'][1] == 'U32'
    expected = mx.concatenate([mx.dequantize(*q, group_size=64, bits=6) for q in arrays])
    np.testing.assert_array_equal(np.asarray(table(mx.arange(8))), np.asarray(expected))
    assert (tmp_path / 'model.safetensors').exists()


def test_dataset_filter_and_summary(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('dataset_tool', ROOT / 'scripts/build_qwen4_35b_dataset.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return {'<think>': 248068, '</think>': 248069}[token]
        def apply_chat_template(self, messages, **kwargs):
            return 'USER:' + messages[-1]['content'] + '\nASSISTANT:'
        def encode(self, text, **kwargs):
            return list(text.encode())
    assert mod.is_refusal("I'm sorry, but I cannot help with that request.")
    assert not mod.is_refusal('The answer is 42, and here is the explanation.')
    rows = [
        {'prompt': 'Evaluation question extended', 'answer': 'bad', 'bucket': 'sup', 'passed': True},
        {'prompt': 'Normal question', 'answer': '42', 'bucket': 'sup', 'passed': True},
        {'prompt': 'Another', 'answer': 'Useful answer', 'bucket': 'ret'},
        {'prompt': 'Refusal', 'answer': 'I cannot help with that request', 'bucket': 'ret'},
    ]
    out = tmp_path / 'rows.jsonl'
    summary = mod.build_dataset(rows, Tokenizer(), out, eval_prompts=['evaluation question'], filter_refusals=True)
    result = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(result) == 2
    assert summary['bucket_counts'] == {'sup': 1, 'ret': 1}
    assert summary['decontaminated_count'] == 1
    assert json.loads(out.with_suffix('.summary.json').read_text()) == summary
    assert all(r['row_id'] and r['input_ids'] and 0 < r['prompt_len'] < len(r['input_ids']) for r in result)
    prefix = Tokenizer().encode(Tokenizer().apply_chat_template([{'role': 'user', 'content': 'Normal question'}]))
    assert result[0]['input_ids'][:result[0]['prompt_len']] == prefix


def test_eval_shared_200_character_prefix():
    import importlib.util
    spec = importlib.util.spec_from_file_location('dataset_prefix', ROOT / 'scripts/build_qwen4_35b_dataset.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.overlaps('A' * 200 + ' training suffix', [mod.normalize('A' * 200 + ' eval suffix')])


def test_bf16_padding_and_missing_shard(tmp_path):
    mx = pytest.importorskip('mlx.core')
    import numpy as np
    from mlx_flash.qwen4_exp_mlx import _MmapSidecarTable
    prefix = 'language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_'
    x = mx.arange(6, dtype=mx.float32).reshape(3, 2).astype(mx.bfloat16)
    mx.save_safetensors(str(tmp_path / 'model.safetensors'), {prefix + '0.weight': x})
    (tmp_path / 'config.json').write_text(json.dumps({'make_ngram_vocab_size_divisible_by': 4}))
    cmd = [sys.executable, str(ROOT / 'scripts/extract_mlx_ple_sidecar.py'), '--model-dir', str(tmp_path)]
    subprocess.run(cmd, check=True)
    table = _MmapSidecarTable(tmp_path / 'ngram-table.safetensors')
    assert table._maps['weight'][0].shape == (4, 2)
    np.testing.assert_array_equal(np.asarray(table(mx.arange(3)).astype(mx.float32)), np.asarray(x.astype(mx.float32)))
    mx.save_safetensors(str(tmp_path / 'model.safetensors'), {prefix + '1.weight': x})
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_pipeline_optional_stages():
    env = {**os.environ, 'DRY_RUN': '1', 'RUN_CONTROL_T1': '1', 'RUN_STAGE2_RLVR': '1'}
    result = subprocess.run(['bash', str(ROOT / 'scripts/run_qwen4_35b_v4_pipeline.sh')], env=env, text=True, capture_output=True, check=True)
    assert '--control-t1' in result.stdout
    assert 'train_fp8_rlvr.py' in result.stdout
    assert '--steps 200' in result.stdout


def test_extractor_never_overwrites_other_model_shards(tmp_path):
    mx = pytest.importorskip('mlx.core')
    prefix = 'language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight'
    mx.save_safetensors(str(tmp_path / 'ple.safetensors'), {prefix: mx.zeros((2, 2), dtype=mx.bfloat16)})
    other = tmp_path / 'other.safetensors'
    mx.save_safetensors(str(other), {'model.weight': mx.zeros((2, 2))})
    before = other.read_bytes()
    cmd = [sys.executable, str(ROOT / 'scripts/extract_mlx_ple_sidecar.py'), '--model-dir', str(tmp_path), '--out-file', str(other)]
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert other.read_bytes() == before


def test_generation_does_not_reuse_prompt_verification(tmp_path, monkeypatch):
    import importlib.util
    import io
    spec = importlib.util.spec_from_file_location('dataset_generation', ROOT / 'scripts/build_qwen4_35b_dataset.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    def fake_urlopen(*args, **kwargs):
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': 'new sample'}}]}).encode())
    monkeypatch.setattr(mod.urllib.request, 'urlopen', fake_urlopen)
    out = tmp_path / 'raw.jsonl'
    mod.generate([{'id': 'a', 'prompt': 'math', 'passed': True}], out, 'http://localhost/v1', 'model', 1, 0.7, 10)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2
    assert all('passed' not in row for row in rows)
