"""python3 -m unittest test_draft (from this folder)."""

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import draft_vocab
import dspark_pack
from prune_hf import read_header, to_f32

VOCAB, HIDDEN = 320, 128
DRAFT = {
    "hidden_size": HIDDEN, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "intermediate_size": 192,
    "num_hidden_layers": 2, "draft_vocab_size": VOCAB, "markov_rank": 64, "block_size": 8, "sliding_window": 32768,
    "dflash_config": {"target_layer_ids": [0, 2], "mask_token_id": 5, "projector_type": "dspark"},
    "markov_head_type": "vanilla", "confidence_head_with_markov": True, "enable_confidence_head": True,
    "hidden_act": "silu", "layer_types": ["sliding_attention"] * 2,
}  # fmt: skip
ERGO = {"model_type": "ergo", "hidden_size": HIDDEN, "vocab_size": VOCAB, "num_hidden_layers": 3}


def checkpoint(folder, config, tensors):
    folder.mkdir()
    header, body = {}, b""
    for name, x in tensors.items():
        data = (x.view("<u4") >> 16).astype("<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(x.shape), "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    text = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
    (folder / "config.json").write_text(json.dumps(config))


class PackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir, rng = Path(tmp.name), np.random.default_rng(3)
        self.geometry = list(dspark_pack.dspark_geometry(DRAFT))
        self.draft = {name: rng.standard_normal(shape).astype("<f4") for name, shape, _ in self.geometry}
        self.head = rng.standard_normal((VOCAB, HIDDEN)).astype("<f4")
        checkpoint(self.dir / "draft", DRAFT, self.draft)
        checkpoint(self.dir / "ergo", ERGO, {"output.weight": self.head})

    def pack(self, out="out", **bits):
        with contextlib.redirect_stdout(io.StringIO()):
            dspark_pack.pack(self.dir / "draft", self.dir / "ergo", self.dir / out, **bits)
        path = self.dir / out / "model.safetensors"
        _, entries, start = read_header(path)
        raw = path.read_bytes()[start:]
        kind = {"U32": "<u4", "BF16": "<u2"}
        return {n: np.frombuffer(raw[slice(*e["data_offsets"])], kind[e["dtype"]]).reshape(e["shape"]) for n, e in entries.items()}

    def test_round_trip(self):
        """Quantized matrices come back to within a step, and the rest to the bit."""
        for bits in (4, 8):
            got = self.pack(f"out{bits}", bits=bits, head_bits=bits)
            for name, _, quantized in [*self.geometry, ("lm_head.weight", None, True)]:
                source = self.head if name == "lm_head.weight" else self.draft[name]
                want = to_f32((source.view("<u4") >> 16).astype("<u2"), "BF16")
                if not quantized:
                    np.testing.assert_array_equal(to_f32(got[name], "BF16"), want)
                    continue
                base = name[: -len(".weight")]
                scales = got[base + ".scales"]
                back = dspark_pack.unpack(got[name], scales, got[base + ".biases"], bits)
                step = np.repeat(to_f32(scales, "BF16"), dspark_pack.GROUP, -1)
                self.assertTrue((np.abs(back - want) <= step).all(), name)

    def test_config(self):
        self.pack()
        config = json.loads((self.dir / "out" / "config.json").read_text())
        self.assertEqual(config["dflash_config"]["target_layer_ids"], [1, 3])
        self.assertTrue(config["is_causal"])
        self.assertEqual(config["sliding_window"], 4096)

    def test_rejects_another_model(self):
        (self.dir / "ergo" / "config.json").write_text(json.dumps({**ERGO, "hidden_size": 256}))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.pack()
        self.assertFalse((self.dir / "out").exists())


class VocabTest(unittest.TestCase):
    def test_keeps_english_code_and_special_tokens(self):
        words = ["hello", "\u2581the", "{}", "\n", "\U0001f600", "caf\u00e9", "\u65e5\u672c", "\u043f\u0440\u0438"]
        vocab = {t: i for i, t in enumerate(words + ["\u4e00" * n for n in range(2, 122)])}
        with tempfile.TemporaryDirectory() as tmp:
            tok = {"model": {"vocab": vocab}, "added_tokens": [{"id": 127, "content": "<eos>"}]}
            (Path(tmp) / "tokenizer.json").write_text(json.dumps(tok))
            out = Path(tmp) / "vocab.json"
            argv = ["draft_vocab.py", "--ergo", tmp, "--out", str(out)]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                draft_vocab.main()
            ids = json.loads(out.read_text())
        self.assertEqual([draft_vocab.kept(w) for w in words], [True] * 5 + [False] * 3)
        self.assertLessEqual({0, 1, 2, 3, 4, 127}, set(ids))
        self.assertEqual((len(ids), ids), (64, sorted(set(ids))))


if __name__ == "__main__":
    unittest.main()
