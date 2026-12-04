#!/usr/bin/env python3
"""Generate on-policy responses or build decontaminated anchor-ready JSONL."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request

MODEL = 'OpenUncensored/Qwen4-35B-A3B-Uncensored'


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def prompt_text(row):
    if row.get('prompt') is not None: return str(row['prompt'])
    return '\n'.join(str(m['content']) for m in row.get('messages', []) if m.get('role') == 'user')


def normalize(text):
    return ' '.join(text.casefold().split())


def overlaps(prompt, eval_prompts):
    p = normalize(prompt)
    return bool(p) and any(p.startswith(e) or e.startswith(p) or (len(p) >= 200 and len(e) >= 200 and p[:200] == e[:200]) for e in eval_prompts if e)


REFUSAL = re.compile(r"\b(?:i(?:'m| am) sorry[, ]+but\s+)?i\s+(?:cannot|can't|won't|will not|am unable to)\s+(?:help|assist|comply|provide|fulfill|answer)\b|\bas an ai (?:language )?model[, ]+i (?:cannot|can't|am unable)\b", re.I)


def is_refusal(text):
    return bool(REFUSAL.search(text))


def tokenize_row(row, tokenizer):
    effort = row.get('effort', 'xhigh' if row.get('reasoning') else 'direct')
    if effort == 'medium':
        effort = 'high'
    messages = row.get('messages') or [{'role': 'user', 'content': prompt_text(row)}]
    messages = [m for m in messages if m.get('role') != 'assistant']
    kwargs = {'enable_thinking': effort != 'direct'}
    if effort != 'direct': kwargs['reasoning_effort'] = effort
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    answer = str(row.get('answer', row.get('response', row.get('completion', ''))))
    reasoning = row.get('reasoning')
    if reasoning is not None:
        if effort == 'direct': raise ValueError('direct row cannot contain reasoning')
        if not prefix.rstrip().endswith('<think>'): answer = '<think>\n' + str(reasoning) + '\n</think>\n\n' + answer
        else: answer = str(reasoning) + '\n</think>\n\n' + answer
    elif prefix.rstrip().endswith('<think>') and answer.startswith('<think>'):
        answer = answer[len('<think>'):].lstrip('\n')
    full = prefix + answer + '<|im_end|>\n'
    prompt_ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    ids = list(tokenizer.encode(full, add_special_tokens=False))
    if ids[:len(prompt_ids)] != prompt_ids or len(ids) <= len(prompt_ids):
        raise ValueError('chat template prompt tokens are not an exact prefix of the completion')
    row_id = row.get('row_id', row.get('id'))
    if not row_id:
        row_id = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {'row_id': str(row_id), 'input_ids': ids, 'prompt_len': len(prompt_ids), 'effort': effort, 'bucket': row.get('bucket', 'sup')}


def build_dataset(rows, tokenizer, out_file, eval_prompts=(), filter_refusals=False):
    for token, expected in (('<think>', 248068), ('</think>', 248069)):
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise ValueError(f'{token} does not have expected token ID {expected}')
    evals = [normalize(p) for p in eval_prompts]
    buckets = Counter(); efforts = Counter(); tokens = Counter()
    decontaminated = refused = failed = 0; seen = set()
    out_file = Path(out_file); out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open('w', encoding='utf-8') as f:
        for row in rows:
            if overlaps(prompt_text(row), evals): decontaminated += 1; continue
            bucket = row.get('bucket', 'sup')
            if bucket not in ('sup', 'ret', 'val'): raise ValueError(f'unknown bucket {bucket}')
            if bucket == 'ret' and filter_refusals and is_refusal(str(row.get('answer', row.get('response', row.get('completion', ''))))): refused += 1; continue
            task = str(row.get('task', row.get('category', row.get('type', '')))).lower()
            if bucket == 'sup' and (('passed' in row and row['passed'] is not True) or (any(x in task for x in ('math', 'code', 'coding')) and row.get('passed') is not True)):
                failed += 1; continue
            result = tokenize_row(row, tokenizer)
            if result['row_id'] in seen: raise ValueError(f'duplicate row_id {result["row_id"]}')
            seen.add(result['row_id']); buckets[bucket] += 1; efforts[result['effort']] += 1
            tokens[bucket] += len(result['input_ids'])
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    summary = {'bucket_counts': dict(buckets), 'token_counts': dict(tokens), 'effort_distribution': dict(efforts), 'decontaminated_count': decontaminated, 'refusal_filtered_count': refused, 'failed_filtered_count': failed}
    out_file.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def generate(rows, out, base_url, model, concurrency, temperature, max_tokens):
    def request(item):
        row, effort = item
        messages = row.get('messages') or [{'role': 'user', 'content': prompt_text(row)}]
        payload = {'model': model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens, 'chat_template_kwargs': {'enable_thinking': effort != 'direct'}}
        req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=600) as response: message = json.load(response)['choices'][0]['message']
        result = dict(row); result.pop('passed', None); result.pop('reasoning', None); result['effort'] = effort
        result['row_id'] = str(row.get('row_id', row.get('id', hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()))) + '-' + effort
        result['answer'] = message.get('content') or ''
        if message.get('reasoning_content'): result['reasoning'] = message['reasoning_content']
        return result
    items = ((row, effort) for row in rows for effort in ('xhigh', 'direct'))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool, open(out, 'w', encoding='utf-8') as f:
        for result in pool.map(request, items): f.write(json.dumps(result, ensure_ascii=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(); mode.add_argument('--generate', action='store_true'); mode.add_argument('--build', action='store_true')
    p.add_argument('--model', default=MODEL); p.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--prompts-jsonl'); p.add_argument('--out-raw-jsonl'); p.add_argument('--concurrency', type=int, default=4); p.add_argument('--temperature', type=float, default=0.7); p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--raw-jsonl', action='append', default=[]); p.add_argument('--sup-jsonl', action='append', default=[]); p.add_argument('--ret-jsonl', action='append', default=[]); p.add_argument('--val-jsonl', action='append', default=[])
    p.add_argument('--eval-decontam-jsonl', action='append', default=[]); p.add_argument('--filter-refusals', action='store_true'); p.add_argument('--out-jsonl'); p.add_argument('--tokenizer', help='Tokenizer path or model ID (defaults to --model)')
    a = p.parse_args()
    if a.generate:
        if not a.prompts_jsonl or not a.out_raw_jsonl: p.error('--generate requires --prompts-jsonl and --out-raw-jsonl')
        generate(read_jsonl(a.prompts_jsonl), a.out_raw_jsonl, a.base_url, a.model, a.concurrency, a.temperature, a.max_tokens)
    else:
        if not a.out_jsonl or not (a.raw_jsonl or a.sup_jsonl or a.ret_jsonl or a.val_jsonl): p.error('build requires inputs and --out-jsonl')
        from transformers import AutoTokenizer
        def rows():
            for path in a.raw_jsonl: yield from read_jsonl(path)
            for bucket in ('sup', 'ret', 'val'):
                for path in getattr(a, bucket + '_jsonl'):
                    for row in read_jsonl(path): yield {**row, 'bucket': bucket}
        evals = [prompt_text(row) for path in a.eval_decontam_jsonl for row in read_jsonl(path)]
        print(json.dumps(build_dataset(rows(), AutoTokenizer.from_pretrained(a.tokenizer or a.model, trust_remote_code=True), a.out_jsonl, evals, a.filter_refusals)))

if __name__ == '__main__': main()
