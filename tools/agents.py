"""agents.py <url> <model> <tag> [seconds]: 1, 2 and 4 agents writing code all the time, thinking off and then on: tokens a second each and together, while all of them are busy."""
import json, sys, threading, time, urllib.request
U, M, tag = sys.argv[1:4]; T = float(sys.argv[4]) if len(sys.argv) > 4 else 90
ASK = ['Write a Python module for an LRU cache with expiry, with type hints and thorough tests.', 'Write a complete HTML page with a sortable, searchable table of 30 countries. No libraries.', 'Write a Go program that tails a log file and counts status codes, with tests.', 'Write a TypeScript parser and evaluator for arithmetic expressions, with tests.',
       'Write a C program that reads a CSV file robustly, with comments.', 'Write a single HTML file with a pomodoro timer with settings and statistics. No libraries.', 'Write a Python module that parses cron lines, with type hints and tests.', 'Write a Rust command-line tool that finds duplicate files, with tests.']
def one(p, think, log):
    b = {'model': M, 'max_tokens': 800, 'temperature': 1.0, 'top_p': 0.99, 'enable_thinking': think, 'stream': True, 'stream_options': {'include_usage': True}, 'messages': [{'role': 'user', 'content': p}]}
    r = urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=900); at = []; chars = n = 0
    for line in r:
        if not line.startswith(b'data: ') or b'[DONE]' in line: continue
        d = json.loads(line[6:]); n = (d.get('usage') or {}).get('completion_tokens') or n
        for c in d.get('choices') or []:
            s = (c['delta'].get('content') or '') + (c['delta'].get('reasoning_content') or '')
            if s: chars += len(s); at.append((time.time(), chars))
    log.append((at, n))
def wrote(log, t): # tokens written by time t, going by how much of each reply's text had come
    return sum(n * max([c for x, c in at if x <= t], default=0) / at[-1][1] for at, n in log if at)
for think in (False, True):
    for n in (1, 2, 4):
        logs = [[] for _ in range(n)]; end = time.time() + T
        def agent(i):
            k = i * 2
            while time.time() < end: one(ASK[k % 8], think, logs[i]); k += 1
        ts = [threading.Thread(target=agent, args=(i,)) for i in range(n)]
        for t in ts: t.start()
        for t in ts: t.join()
        a = max(l[0][0][0][0] for l in logs) + 1; b = end; each = [(wrote(l, b) - wrote(l, a)) / (b - a) for l in logs]
        print(f'{time.strftime("%H:%M:%S")} {tag} {"thinking" if think else "answers"}, {n} at once: {sum(each) / n:.1f} each ({", ".join(f"{e:.1f}" for e in each)}), {sum(each):.1f} together, over {b - a:.0f} s', flush=True)
print(f'AGENTS-{tag}-DONE', flush=True)
