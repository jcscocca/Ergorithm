"""python3 -m unittest test_split_tfq (from this folder)."""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import prune_hf
import shared_balance
import split_tfq
import tfp6

HIDDEN, INTER, E, HEADS, KV, HD = 256, 512, 6, 8, 2, 16
CONFIG = {
    "model_type": "ergo",
    "hidden_size": HIDDEN,
    "moe_intermediate_size": INTER,
    "num_experts": E,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 3,
    "num_dense_blocks": 1,
    "shared_intermediate_size": 128,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV,
    "head_dim": HD,
    "quantization_config": {"quant_method": "mxfp4"},
}


def trunk_tensors():
    yield "tok_embeddings.weight", "F32", [64, HIDDEN]
    yield "output.weight", "BF16", [64, HIDDEN]
    yield "norm.weight", "F32", [HIDDEN]
    for i in range(3):
        p = f"layers.{i}."
        yield p + "attention.wqkv.weight", "BF16", [(HEADS + 2 * KV) * HD, HIDDEN]
        yield p + "attention.wo.weight", "BF16", [HIDDEN, HEADS * HD]
        if i:
            yield p + "feed_forward.gate_kernel", "BF16", [HIDDEN, E]
            yield p + "feed_forward.shared_up_proj", "BF16", [HIDDEN, 128]
            yield p + "feed_forward.shared_down_proj", "BF16", [128, HIDDEN]
            yield p + "feed_forward.expert_output_norm.scale", "F32", [E, HIDDEN]


class SplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = self.dir / "src"
        self.src.mkdir()
        rng = np.random.default_rng(5)
        header, body = {}, b""
        for name, dtype, shape in trunk_tensors():
            x = rng.standard_normal(shape).astype("<f4")
            data = x.tobytes() if dtype == "F32" else (x.view("<u4") >> 16).astype("<u2").tobytes()
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(body), len(body) + len(data)]}
            body += data
        text = json.dumps(header).encode()
        (self.src / "nonmoe-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
        (self.src / "._nonmoe-00001-of-00001.safetensors").write_bytes(b"AppleDouble")
        (self.src / "config.json").write_text(json.dumps(CONFIG))
        (self.src / "tokenizer.json").write_text("{}")
        for layer in (1, 2):
            tfp6.write_shard(self.src / f"moe_L{layer:02d}.tffp6", E, HIDDEN, INTER, rng)

    def split(self, *flags):
        out = self.dir / f"out{len(list(self.dir.iterdir()))}"
        with contextlib.redirect_stdout(io.StringIO()):
            split_tfq.main(["--input", str(self.src), "--out", str(out), *flags])
        tensors = {}
        for path in out.glob("*.safetensors"):
            _, entries, start = prune_hf.read_header(path)
            raw = path.read_bytes()[start:]
            for name, e in entries.items():
                kind = {"F32": "<f4", "BF16": "<u2", "F16": "<f2", "U32": "<u4", "I32": "<i4"}[e["dtype"]]
                tensors[name] = np.frombuffer(raw[slice(*e["data_offsets"])], kind).reshape(e["shape"])
        return out, tensors

    @staticmethod
    def matrix(t, layer, kind, e):
        base = f"layers.{layer}.feed_forward.{kind}_proj.tfq_"
        scales, (at, rate) = t[base + "scales"][e], t[base + "desc"][e]
        words = t[base + "words"][at : at + scales.size * 256 * rate]
        return tfp6.dense(words, int(rate), scales, t[base + "su"][e], t[base + "sv"][e])

    def test_whole(self):
        _, t = self.split("--trunk", "stored")
        for layer in (1, 2):
            shard = tfp6.read_shard(self.src / f"moe_L{layer:02d}.tffp6")
            for name, parts in shard.items():
                np.testing.assert_array_equal(self.matrix(t, layer, name[5:], int(name[1:4])), tfp6.dense(*parts))

    def test_halves(self):
        half = [self.split("--rank", f"{r}/2")[1] for r in (0, 1)]
        x = np.random.default_rng(1).standard_normal(HIDDEN)
        for layer in (1, 2):
            shard = tfp6.read_shard(self.src / f"moe_L{layer:02d}.tffp6")
            for e in range(E):
                up, down = (tfp6.dense(*shard[f"e{e:03d}.{kind}"]) for kind in ("up", "down"))
                ups = [self.matrix(t, layer, "up", e) for t in half]
                downs = [self.matrix(t, layer, "down", e) for t in half]
                np.testing.assert_array_equal(np.concatenate(ups), up)
                np.testing.assert_array_equal(np.concatenate(downs, 1), down)
                want = down @ np.maximum(up @ x, 0) ** 2
                got = sum(d @ np.maximum(u @ x, 0) ** 2 for u, d in zip(ups, downs))
                np.testing.assert_allclose(got, want, rtol=1e-9)

    def test_pairing(self):
        """Both folders have the same config and file sizes, and say whose part they hold."""
        (a, ta), (b, tb) = (self.split("--rank", f"{r}/2") for r in (0, 1))
        sizes = [{p.name: p.stat().st_size for p in d.iterdir()} for d in (a, b)]
        self.assertEqual(*sizes)
        self.assertNotIn("._nonmoe-00001-of-00001.safetensors", sizes[0])
        self.assertIn("tokenizer.json", sizes[0])
        self.assertEqual((a / "config.json").read_text(), (b / "config.json").read_text())
        config = json.loads((a / "config.json").read_text())
        self.assertEqual(config["tp_size"], 2)
        self.assertNotIn("quantization_config", config)
        self.assertEqual([int(t["tp_rank"][0]) for t in (ta, tb)], [0, 1])
        self.assertIn("output.scales", ta)

    def whole(self, rank, *flags):
        return self.split("--rank", f"{rank}/2", "--experts", "whole", *flags)

    def placement(self, owners):
        path = self.dir / "placement.json"
        path.write_text(json.dumps({str(layer): owners for layer in (1, 2)}))
        return "--placement", str(path)

    def test_whole_experts(self):
        """Every expert is whole, on one rank and no other, with and without a placement."""
        for owners in (None, [1, 1, 0, 1, 0, 0]):
            flags = self.placement(owners) if owners else ()
            ranks = [self.whole(r, *flags) for r in (0, 1)]
            sizes = [{p.name: p.stat().st_size for p in out.iterdir()} for out, _ in ranks]
            self.assertEqual(*sizes)
            self.assertEqual(*((out / "config.json").read_text() for out, _ in ranks))
            for layer in (1, 2):
                shard = tfp6.read_shard(self.src / f"moe_L{layer:02d}.tffp6")
                places = [t[f"layers.{layer}.feed_forward.tfq_place"].tolist() for _, t in ranks]
                for e in range(E):
                    owner = owners[e] if owners else e % 2
                    self.assertEqual(places[1 - owner][e], E // 2)
                    for kind in ("up", "down"):
                        got = self.matrix(ranks[owner][1], layer, kind, places[owner][e])
                        np.testing.assert_array_equal(got, tfp6.dense(*shard[f"e{e:03d}.{kind}"]))
                for place in places:
                    self.assertEqual(sorted(p for p in place if p < E // 2), list(range(E // 2)))

    def test_one_mac(self):
        """--experts whole alone: every expert here, in its own place, no rank mark or tp_size; --no-down drops the second products."""
        out, t = self.split("--experts", "whole")
        config = json.loads((out / "config.json").read_text())
        self.assertNotIn("tp_size", config)
        self.assertIn("tfq_placement", config)
        self.assertNotIn("tp_rank", t)
        for layer in (1, 2):
            self.assertEqual(t[f"layers.{layer}.feed_forward.tfq_place"].tolist(), list(range(E)))
            shard = tfp6.read_shard(self.src / f"moe_L{layer:02d}.tffp6")
            for e in range(E):
                for kind in ("up", "down"):
                    np.testing.assert_array_equal(self.matrix(t, layer, kind, e), tfp6.dense(*shard[f"e{e:03d}.{kind}"]))
        self.check(out, "--experts", "whole")
        lean, u = self.split("--experts", "whole", "--no-down")
        self.assertFalse([n for n in u if ".down_proj." in n])
        self.assertEqual({n: v.tolist() for n, v in u.items()}, {n: v.tolist() for n, v in t.items() if ".down_proj." not in n})
        self.check(lean, "--experts", "whole", "--no-down")
        with self.assertRaises(SystemExit):
            self.check(lean, "--experts", "whole")
        for flags in (("--no-down",), ("--experts", "whole", *self.placement([0] * E))):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.split(*flags)

    def check(self, out, *flags):
        with contextlib.redirect_stdout(io.StringIO()):
            split_tfq.main(["--input", str(self.src), "--check", str(out), *flags])

    def test_check(self):
        half, _ = self.split("--rank", "0/2")
        self.check(half, "--rank", "0/2")
        zero, _ = self.whole(0)
        flags = "--rank", "0/2", "--experts", "whole"
        self.check(zero, *flags)
        other = self.placement([1, 1, 0, 1, 0, 0])
        for out, wrong in ((half, ("--rank", "1/2")), (zero, ("--rank", "1/2", *flags[2:])), (half, flags), (zero, (*flags, *other))):
            with self.assertRaises(SystemExit):
                self.check(out, *wrong)
        path = sorted(zero.glob("*.safetensors"))[-1]
        data = bytearray(path.read_bytes())
        _, entries, start = prune_hf.read_header(path)
        data[start + entries["layers.2.feed_forward.down_proj.tfq_words"]["data_offsets"][0] + 8] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(SystemExit, "not the download's"):
            self.check(zero, *flags)

    def test_bad_placements(self):
        for owners in ([0] * E, [0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 2], [0, 0, 0, 0, 1, 1]):
            with self.assertRaisesRegex(SystemExit, "must give each"):
                self.whole(0, *self.placement(owners))

    def test_shared_balance(self):
        """Each folder gets the other rank's half of the shared experts, and refuses halves that are not a pair."""
        folders, tensors = zip(*(self.whole(r) for r in (0, 1)))
        with contextlib.redirect_stdout(io.StringIO()):
            shared_balance.make(*folders)
            shared_balance.make(*folders, check=True)
        digests = []
        for folder, own, peer in zip(folders, tensors, tensors[::-1]):
            path = folder / shared_balance.NAME
            _, entries, start = prune_hf.read_header(path)
            raw = path.read_bytes()[start:]
            digests.append(raw[slice(*entries.pop(shared_balance.MANIFEST)["data_offsets"])])
            self.assertEqual(set(entries), {k for layer in (1, 2) for k in shared_balance.keys(layer)[1:]})
            for name, e in entries.items():
                self.assertEqual(raw[slice(*e["data_offsets"])], peer[name].tobytes())
                self.assertNotEqual(own[name].tobytes(), peer[name].tobytes())
        self.assertNotEqual(*digests)
        with self.assertRaisesRegex(ValueError, "expected rank 0"):
            shared_balance.make(*folders[::-1])
        path = folders[0] / shared_balance.NAME
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "payload differs"):
            shared_balance.make(*folders, check=True)

    def edit(self, layer, at, data):
        with open(self.src / f"moe_L{layer:02d}.tffp6", "r+b") as f:
            f.seek(at)
            f.write(data)

    def test_rejects_bad_input(self):
        meta = 64 + 128 * 3  # e001.down
        for what, at, data in (
            ("mixes rates", meta + 76, struct.pack("<I", 15)),
            ("words at rate", meta + 72, struct.pack("<I", 13)),
            ("expected", meta + 56, struct.pack("<I", 128)),
            ("no e001.down", meta, b"e009"),
            ("not a TFP6 file", 4, struct.pack("<I", 5)),
        ):
            path = self.src / "moe_L02.tffp6"
            kept = path.read_bytes()
            self.edit(2, at, data)
            with self.assertRaisesRegex(SystemExit, what):
                self.split("--rank", "0/2")
            path.write_bytes(kept)
        path.write_bytes(kept[:-16384])
        with self.assertRaisesRegex(SystemExit, "cut short"):
            self.split("--rank", "0/2")


if __name__ == "__main__":
    unittest.main()
