#!/usr/bin/env python3
"""How fast a server writes: one request at a time, then two at once, at Ergo's own sampling. Standard library only.

Usage: measure.py <base url> <model> [--think] [--tokens 900]
"""
import argparse
import json
import threading
import time
import urllib.request

PAIRS = [('Write a Python module that parses cron lines, with type hints and tests.', 'Write a Go program that tails a log file and counts status codes, with tests.'),
         ('Write a complete HTML page with a sortable table of 20 countries and their populations.', 'Write a TypeScript class for an LRU cache with tests in vitest.'),
         ('Explain how a B-tree splits a full node, with a worked example.', 'Explain how TCP congestion control works, with a worked example.')]


def ask(a, prompt, out, key):
    body = {'model': a.model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': a.tokens, 'temperature': 1.0, 'top_p': 0.99,
            'enable_thinking': a.think, 'stream': True, 'stream_options': {'include_usage': True}}
    req = urllib.request.Request(a.url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b'data: ') or b'[DONE]' in line:
                continue
            d = json.loads(line[6:])
            usage = d.get('usage') or usage
            if any(c.get('delta', {}).get('content') or c.get('delta', {}).get('reasoning_content') for c in d.get('choices', [])):
                last = time.time()
                first = first or last
    out[key] = usage['completion_tokens'], first, last


def run(a, prompts):
    out = {}
    threads = [threading.Thread(target=ask, args=(a, p, out, i)) for i, p in enumerate(prompts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = out.values()
    return sum(r[0] for r in rows) / (max(r[2] for r in rows) - min(r[1] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('url')
    p.add_argument('model')
    p.add_argument('--think', action='store_true')
    p.add_argument('--tokens', type=int, default=900)
    a = p.parse_args()
    for name, sets in (('one request', [(x,) for x, _ in PAIRS]), ('two at once, together', PAIRS)):
        speeds = [run(a, s) for s in sets]
        print(f"{name}: {sum(speeds) / len(speeds):.1f} tok/s ({', '.join(f'{s:.1f}' for s in speeds)})", flush=True)


if __name__ == '__main__':
    main()
