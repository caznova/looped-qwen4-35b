#!/usr/bin/env python3
"""Stream PLE tensors from safetensors shards into an mmap-compatible sidecar."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile

PREFIX = 'language_model.model.layers.1.ple.ple_embedding.ngram_embedding.'
PATTERN = re.compile(re.escape(PREFIX) + r'(?:shards\.(\d+)\.(weight|scales|biases)|shard_(\d+)\.(weight))$')


def header(path):
    with path.open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(length)), 8 + length


def extract(model_dir, out_file=None, update_config=False):
    model_dir = Path(model_dir).resolve()
    out = Path(out_file).resolve() if out_file else model_dir / 'ngram-table.safetensors'
    config_path = model_dir / 'config.json'
    if out.exists():
        existing, _ = header(out)
        if 'ngram.0.weight' not in existing or any(not re.fullmatch(r'ngram\.0\.(?:weight|scales|biases)', key) for key in existing if key != '__metadata__'):
            raise ValueError('refusing to overwrite a file that is not a sidecar')
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    index = model_dir / 'model.safetensors.index.json'
    if index.exists():
        weights = json.loads(index.read_text())['weight_map']
        if out in {(model_dir / v).resolve() for v in weights.values()}:
            raise ValueError('output cannot overwrite an indexed source shard')
        files = sorted({model_dir / v for k, v in weights.items() if PATTERN.fullmatch(k)})
    else:
        files = sorted(p for p in model_dir.glob('*.safetensors') if p.resolve() != out)
    found = {}
    for path in files:
        hdr, offset = header(path)
        for key, info in hdr.items():
            match = PATTERN.fullmatch(key)
            if not match:
                continue
            i = int(match.group(1) or match.group(3)); name = match.group(2) or match.group(4)
            if (i, name) in found:
                raise ValueError(f'duplicate tensor {key}')
            found[i, name] = (path, offset, info)
    indices = sorted({i for i, _ in found})
    if not indices or indices != list(range(len(indices))):
        raise ValueError('PLE shard indices must be contiguous from zero')
    quantized = any(name != 'weight' for _, name in found)
    names = ('weight', 'scales', 'biases') if quantized else ('weight',)
    if set(found) != {(i, n) for i in indices for n in names}:
        raise ValueError('incomplete PLE shard tensors')
    if out in {p.resolve() for p, _, _ in found.values()}:
        raise ValueError('output cannot overwrite a source shard')
    q = config.get('quantization', config.get('quantization_config', {})) or {}
    bits = int(q.get('bits', 0)); group_size = int(q.get('group_size', 0))
    if quantized and (not bits or not group_size):
        raise ValueError('quantized sidecar requires bits and group_size in config')
    divisor = int(config.get('text_config', {}).get('make_ngram_vocab_size_divisible_by', config.get('make_ngram_vocab_size_divisible_by', 1)))
    if divisor <= 0:
        raise ValueError('invalid vocabulary divisor')
    rows = sum(found[i, 'weight'][2]['shape'][0] for i in indices)
    padded = (rows + divisor - 1) // divisor * divisor
    hdr = {'__metadata__': {'bits': str(bits), 'group_size': str(group_size), 'mode': str(q.get('mode', 'affine'))}}
    pos = 0
    for name in names:
        first = found[0, name][2]; shape = first['shape']; dtype = first['dtype']
        if len(shape) != 2 or (name == 'weight' and quantized and dtype != 'U32') or (not quantized and dtype != 'BF16'):
            raise ValueError(f'unsupported {name} dtype or shape')
        size = 0
        for i in indices:
            info = found[i, name][2]; start, end = info['data_offsets']
            if info['dtype'] != dtype or info['shape'][1:] != shape[1:] or info['shape'][0] != found[i, 'weight'][2]['shape'][0]:
                raise ValueError(f'inconsistent {name} shard {i}')
            size += end - start
        row_bytes = size // rows
        if size != row_bytes * rows:
            raise ValueError('invalid tensor size')
        length = row_bytes * padded
        hdr['ngram.0.' + name] = {'dtype': dtype, 'shape': [padded, *shape[1:]], 'data_offsets': [pos, pos + length]}
        pos += length
    encoded = json.dumps(hdr, separators=(',', ':')).encode(); encoded += b' ' * (-len(encoded) % 8)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as dest:
            tmp = Path(dest.name)
            dest.write(struct.pack('<Q', len(encoded))); dest.write(encoded)
            for name in names:
                written = 0
                for i in indices:
                    path, offset, info = found[i, name]; start, end = info['data_offsets']
                    with path.open('rb') as source:
                        source.seek(offset + start); remaining = end - start
                        while remaining:
                            chunk = source.read(min(remaining, 4 * 1024 * 1024))
                            if not chunk: raise ValueError(f'truncated source {path}')
                            dest.write(chunk); remaining -= len(chunk); written += len(chunk)
                padding = written // rows * (padded - rows)
                while padding:
                    chunk = min(padding, 4 * 1024 * 1024); dest.write(bytes(chunk)); padding -= chunk
        os.replace(tmp, out); tmp = None
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)
    if update_config:
        config['ngram_table'] = {'file': os.path.relpath(out, model_dir)}
        config_path.write_text(json.dumps(config, indent=2) + '\n')
    digest = hashlib.sha256()
    with out.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''): digest.update(chunk)
    return {'shape': hdr['ngram.0.weight']['shape'], 'bits': bits, 'group_size': group_size, 'file_size': out.stat().st_size, 'sha256': digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True); parser.add_argument('--out-file'); parser.add_argument('--update-config', action='store_true')
    args = parser.parse_args()
    print(json.dumps(extract(args.model_dir, args.out_file, args.update_config)))

if __name__ == '__main__': main()
