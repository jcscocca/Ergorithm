"""python3 -m unittest test_downloads (from this folder). A server on this computer stands in for Hugging Face."""

import contextlib
import http.server
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import neuron_order
import sparse_down

EXPERTS, NEURONS, SLABS = 4, 64, 2


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        s = self.server
        name, data = self.path[1:], s.files[self.path[1:]]
        span = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if span:
            data = data[int(span[1]) : int(span[2]) + 1]
        with s.lock:
            s.asked.append((name, len(data)))
            cut = s.cuts.get(name, 0)
            s.cuts[name] = cut - 1
        self.send_response(206 if span else 200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data[: len(data) // 2] if cut > 0 else data)

    def log_message(self, *args):
        pass


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.files, self.server.asked, self.server.cuts, self.server.lock = {}, [], {}, threading.Lock()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        sleep = mock.patch("time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_a_dropped_connection_is_tried_again(self):
        self.server.files["f"] = bytes(range(200))
        for get in (lambda: sparse_down.Files(self.url).get("f", 10, 100), lambda: neuron_order.get(f"{self.url}/f", 10, 100)):
            self.server.asked.clear()
            self.server.cuts["f"] = 2
            self.assertEqual(get(), bytes(range(10, 110)))
            self.assertEqual(len(self.server.asked), 3)

    def test_gives_up_in_the_end(self):
        self.server.files["f"] = bytes(200)
        for get in (lambda: sparse_down.Files(self.url).get("f", 0, 100), lambda: neuron_order.get(f"{self.url}/f", 0, 100)):
            self.server.cuts["f"] = 100
            with self.assertRaisesRegex(SystemExit, "run this again"):
                get()

    def layer(self, number, rng):
        rate = rng.integers(4, 9, (EXPERTS, SLABS))
        at = np.concatenate([[0], np.cumsum(rate * 65536)])
        slabs = np.stack([at[:-1], np.zeros(EXPERTS * SLABS, int), rate.ravel()], -1).astype("<u4")
        parts = {
            "cvq_v2_slabs": ("U32", slabs.reshape(EXPERTS, SLABS, 3)),
            "cvq_sc": ("F32", rng.standard_normal((EXPERTS, NEURONS)).astype("<f4")),
            "cvq_v2_codes": ("U8", rng.integers(0, 256, int(at[-1]), np.uint8)),
        }
        header, body = {}, b""
        for leaf, (dtype, x) in parts.items():
            span = [len(body), len(body) + x.nbytes]
            header[f"layers.{number}.feed_forward.down_proj.{leaf}"] = {"dtype": dtype, "shape": list(x.shape), "data_offsets": span}
            body += x.tobytes()
        text = json.dumps(header).encode()
        self.server.files[f"model-{number + 2:05d}-of-00065.safetensors"] = struct.pack("<Q", len(text)) + text + body
        codes = parts["cvq_v2_codes"][1]
        return [codes[at[e * SLABS] : at[(e + 1) * SLABS]] for e in range(EXPERTS)], parts["cvq_sc"][1]

    def sparse(self, rank, out):
        argv = ["sparse_down.py", "--rank", f"{rank}/2", "--order", str(self.dir / "order"), "--out", str(self.dir / out)]
        with mock.patch.object(sys, "argv", [*argv, "--layers", "1-2", "--base", self.url]):
            sparse_down.main()
        return (self.dir / out).read_bytes()

    @unittest.skipUnless(hasattr(os, "pwrite"), "sparse_down.py needs os.pwrite")
    @mock.patch.multiple(sparse_down, EXPERTS=EXPERTS, NEURONS=NEURONS, SLABS=SLABS)
    def test_sparse_down(self):
        """Each rank gets its own experts, and a run that was stopped carries on to the same file."""
        rng = np.random.default_rng(7)
        order = np.stack([rng.permutation(NEURONS) for _ in range(63 * EXPERTS)]).astype("<u2").reshape(63, EXPERTS, NEURONS)
        order.tofile(self.dir / "order")
        self.server.files[sparse_down.PLAN] = json.dumps({"lut_i8": list(range(-128, 128))}).encode()
        layers = {n: self.layer(n, rng) for n in (1, 2)}
        for rank in (0, 1):
            raw = self.sparse(rank, f"whole{rank}")
            start = 8 + struct.unpack("<Q", raw[:8])[0]
            entries = json.loads(raw[8:start])
            for n, (codes, scale) in layers.items():
                def stored(leaf, kind):
                    a, b = entries[f"layers.{n}.feed_forward.{leaf}"]["data_offsets"]
                    return np.frombuffer(raw[start + a : start + b], kind)

                np.testing.assert_array_equal(stored("sparse_order", "<u2").reshape(-1, NEURONS), order[n - 1, rank::2])
                np.testing.assert_array_equal(stored("sparse_scale", "<f4").reshape(-1, NEURONS), scale[rank::2])
                slabs, got = stored("sparse_slabs", "<u4").reshape(-1, SLABS, 2), stored("sparse_codes", "<u2")
                for (first, *_), want in zip(slabs, codes[rank::2]):
                    np.testing.assert_array_equal(got[first[0] :][: len(want) // 2], want.view("<u2"))

        second = "model-00004-of-00065.safetensors"
        codes = min(len(c) for c in layers[2][0])
        real, broken = Handler.do_GET, threading.Event()
        broken.set()

        def fail_on_codes(handler):
            span = re.fullmatch(r"bytes=(\d+)-(\d+)", handler.headers.get("Range", ""))
            if broken.is_set() and handler.path[1:] == second and span and int(span[2]) - int(span[1]) + 1 >= codes:
                return handler.send_error(503)
            return real(handler)

        with mock.patch.object(Handler, "do_GET", fail_on_codes):
            with self.assertRaisesRegex(SystemExit, "run this again"):
                self.sparse(0, "resumed")
            self.assertFalse((self.dir / "resumed").exists())
            broken.clear()
            self.server.asked.clear()
            self.assertEqual(self.sparse(0, "resumed"), (self.dir / "whole0").read_bytes())
        smallest = min(len(c) for c in layers[1][0])
        self.assertFalse([a for a in self.server.asked if a[0] == "model-00003-of-00065.safetensors" and a[1] >= smallest])


if __name__ == "__main__":
    unittest.main()
