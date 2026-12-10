"""draft_vocab.py --ergo <Ergo-TFQ-3.00> --out draft-vocab.json: the tokens the draft model may guess.

Drafting gets faster with fewer to choose from. This keeps English, code, symbols, emoji and Ergo's special tokens: 151,680 of 262,144. Ergo still writes any token; the rest are just never
guessed. If you write in another language, leave ERGO_DSPARK_VOCAB unset instead."""
import argparse
import json
from pathlib import Path


def kept(text):
    code = [ord(c) for c in text]
    return all(c in (9, 10, 13) or 32 <= c < 0xC0 or c == 0x2581 or 0x2000 <= c < 0x2C00 or 0x1F300 <= c < 0x1FB00 or c == 0xFE0F for c in code) or len(text) == 1 and code[0] < 0x400


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ergo', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    tok = json.loads((args.ergo / 'tokenizer.json').read_text())
    text = {i: t for t, i in tok['model']['vocab'].items()}
    ids = {t['id'] for t in tok['added_tokens']} | {i for i, t in text.items() if kept(t)}
    spare = (i for i in sorted(text) if i not in ids)
    while len(ids) % 64:
        ids.add(next(spare))
    args.out.write_text(json.dumps(sorted(ids)))
    print(len(ids), 'tokens')


if __name__ == '__main__':
    main()
