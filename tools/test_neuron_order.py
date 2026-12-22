"""python3 -m unittest test_neuron_order (from this folder). One made-up expert in both layouts, in a known order. Needs scipy."""

import http.server
import json
import struct
import threading
import unittest
from unittest import mock

import numpy as np

import neuron_order
from test_downloads import Handler

try:
    import scipy
except ImportError:
    scipy = None

EXPERT, LAYER, SMALL = 1, 3, 40
NEURONS, N, SLABS = neuron_order.NEURONS, neuron_order.N, neuron_order.SLABS


def safetensors(tensors):
    header, at = {}, 0
    for name, (dtype, a) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"".join(a.tobytes() for _, a in tensors.values())


def written(raw, rate, lut):
    """What a neuron's bits write: each step reads the 15 bits that end with its own, and gives two outputs."""
    bits = np.concatenate([np.zeros((len(raw), 15), np.uint8), np.unpackbits(raw, axis=1, bitorder="little")], 1)
    out = np.empty((len(raw), N), np.float32)
    for t in range(N // 2):
        state = bits[:, (t + 1) * rate : (t + 1) * rate + 15] @ (1 << np.arange(15))
        mixed = state * 0x9E3779B1 % 2**32
        out[:, 2 * t], out[:, 2 * t + 1] = lut[mixed >> 24], lut[(mixed >> 16) & 255]
    return out


def to_mxfp4(x):
    """Codes and scales of the nearest values, with one scale for every 32."""
    blocks = x.reshape(len(x), -1, 32)
    power = np.ceil(np.log2(np.maximum(np.abs(blocks).max(2), 1e-30) / 6)).clip(-120, 120)
    unit = np.abs(blocks) / np.exp2(power)[:, :, None]
    size = np.searchsorted(np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]), unit)
    code = (size + 8 * (blocks < 0)).reshape(len(x), -1).astype(np.uint8)
    return code[:, ::2] | code[:, 1::2] << 4, (power + 127).astype(np.uint8)


@unittest.skipUnless(scipy, "needs scipy")
class MatchTest(unittest.TestCase):
    def test_match(self):
        """Every neuron is found again: most by what they write, and those too small for that by what they read."""
        rng = np.random.default_rng(0)
        order = rng.permutation(NEURONS)
        small = rng.choice(NEURONS, SMALL, replace=False)
        lut = rng.integers(-127, 128, 256).astype(np.float32)
        scale = rng.uniform(0.5, 2, NEURONS).astype(np.float32)
        scale[small] *= 1e-4

        rates = np.arange(SLABS) % 3 + 2
        codes = [rng.integers(0, 256, (128, 512 * r), dtype=np.uint8) for r in rates]
        writes = np.concatenate([written(c, r, lut) for c, r in zip(codes, rates)]) * scale[:, None]
        # The other expert's codes come first in the file.
        offsets = 4096 + np.concatenate([[0], np.cumsum(65536 * rates)[:-1]])
        slabs = np.zeros((2, SLABS, 3), "<u4")
        slabs[EXPERT] = np.stack([offsets, np.zeros(SLABS, int), rates], 1)

        # The rotation is its own inverse.
        down = np.empty((N, NEURONS), np.float32)
        down[:, order] = neuron_order.hadamard(writes).T
        reads = rng.normal(size=(NEURONS, 64)).astype(np.float32) * np.exp(rng.uniform(-1, 1, (NEURONS, 1))).astype(np.float32)
        up_codes, up_scales = to_mxfp4(reads)
        up_size = np.linalg.norm(neuron_order.mxfp4(up_codes, up_scales), axis=1)

        def of_two(a, rows):
            both = np.zeros((2, rows, a.shape[1]), a.dtype)
            both[EXPERT, : len(a)] = a
            return both.reshape(-1, a.shape[1])

        def two(a):
            return np.stack([np.ones_like(a), a]).astype("<f4")

        p = f"layers.{LAYER}.feed_forward."
        name = f"model-{LAYER + 2:05d}-of-00065.safetensors"
        down_codes, down_scales = to_mxfp4(down)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.asked, server.cuts, server.lock = [], {}, threading.Lock()
        server.files = {
            f"ciru/{name}": safetensors({
                p + "down_proj.cvq_v2_slabs": ("U32", slabs),
                p + "down_proj.cvq_sc": ("F32", two(scale)),
                p + "up_proj.cvq_sc": ("F32", two(up_size[order] * 0.7)),
                p + "down_proj.cvq_v2_codes": ("U8", np.concatenate([np.zeros(4096, np.uint8), *(c.reshape(-1) for c in codes)])),
            }),
            f"amazon/{name}": safetensors({
                p + "down_proj": ("U8", of_two(down_codes, 8192)),
                p + "down_proj_scale": ("U8", of_two(down_scales, 8192)),
                p + "up_proj": ("U8", of_two(up_codes, NEURONS)),
                p + "up_proj_scale": ("U8", of_two(up_scales, NEURONS)),
            }),
        }
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with mock.patch.multiple(neuron_order, CIRU=f"{url}/ciru", AMAZON=f"{url}/amazon", SHARDS={}):
            e, got, close, by_size = neuron_order.match((LAYER, EXPERT, lut))
        self.assertEqual((e, by_size), (EXPERT, SMALL))
        self.assertGreater(close, 0.9)
        np.testing.assert_array_equal(got, order)


if __name__ == "__main__":
    unittest.main()
