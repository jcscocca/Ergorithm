"""TFP6 in numpy, for the checks: the decoder, and a writer of random shards in Ergo's layout. From FORMAT_TFP6.md of
github.com/ashhart/TFQ (Apache-2.0), with no code of split_tfq.py's or of the kernels'."""

import struct

import numpy as np

SEED = 0x9E375A5A
M0 = np.array([0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B], np.uint32)
M1 = np.array([0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19], np.uint32)
# Twice the bits a weight: coarse bits a step, fine bits a weight, their multipliers, coarse words a tile, the unit.
RATES = {
    3: (6, 0, 1, 0, 12, 0.1025), 4: (8, 0, 1, 0, 16, 0.1120), 5: (6, 1, 1, 6, 12, 0.0975), 6: (8, 1, 1, 5, 16, 0.1060),
    7: (6, 2, 1, 3, 12, 0.1000), 8: (8, 2, 2, 5, 16, 0.0520), 9: (6, 3, 3, 5, 12, 0.0310), 10: (8, 3, 3, 5, 16, 0.0310),
    11: (6, 4, 3, 2, 12, 0.0360), 12: (8, 4, 3, 2, 16, 0.0368),
}  # fmt: skip
HADAMARD = np.array([[(-1) ** bin(i & j).count("1") for j in range(128)] for i in range(128)]) / np.sqrt(128)


def decode_tiles(w, rate):
    """uint32 [n, 4 rate] to int8 [n, 16, 16]."""
    u = np.uint32
    ks, fine, a, b, coarse, _ = RATES[rate]
    bits = np.unpackbits(w[:, :coarse].astype(">u4").view(np.uint8).reshape(len(w), -1), axis=1)
    seed = np.array([(SEED >> (17 - i)) & 1 for i in range(18)], np.uint8)
    bits = np.concatenate([np.repeat(seed[None], len(w), 0), bits], 1)
    place = (1 << np.arange(17, -1, -1)).astype(u)
    out = np.zeros((len(w), 64, 4), np.int8)
    for t in range(64):
        x = (bits[:, (t + 1) * ks : (t + 1) * ks + 18] * place).sum(1).astype(u)
        p, q = x * M0[t & 3], (((x >> u(7)) | (x << u(11))) & u(0x3FFFF)) * M1[t & 3]
        m = u(0x0F0F0F0F)
        sums = (p & m) + ((p >> u(4)) & m) + (q & m) + ((q >> u(4)) & m)
        for v in range(4):
            f = np.zeros(len(w), u)
            if fine == 1:
                f = (w[:, coarse + (t >> 3)] >> u(8 * v + (t & 7))) & u(1)
            elif fine == 2:
                f = (w[:, coarse + (t >> 2)] >> u(8 * v + 2 * (t & 3))) & u(3)
            elif fine == 3:
                planes = [(w[:, coarse + (t >> 3) + 8 * k] >> u(8 * v + (t & 7))) & u(1) for k in range(3)]
                f = planes[0] | planes[1] << u(1) | planes[2] << u(2)
            elif fine == 4:
                f = (w[:, coarse + (t >> 1)] >> u(8 * v + 4 * (t & 1))) & u(15)
            s = ((sums >> u(8 * v)) & u(255)).astype(int)
            out[:, t, v] = a * (s - 30) + b * (2 * f.astype(int) - (1 << fine) + 1)
    return out.reshape(-1, 16, 16)


def dense(words, rate, scales, su, sv):
    """One matrix [out, in] from its words, its scales [out blocks, in blocks] and its two vectors."""
    rows, cols = scales.shape
    tiles = decode_tiles(words.reshape(-1, 4 * rate), rate).reshape(rows, cols, 8, 8, 16, 16)  # .., tile column, tile row
    q = tiles.transpose(0, 1, 3, 4, 2, 5).reshape(rows, cols, 128, 128).astype(float)
    q *= (scales.astype(float) * float(np.float32(RATES[rate][5])))[:, :, None, None]
    w = (HADAMARD @ q @ HADAMARD.T).transpose(0, 2, 1, 3).reshape(rows * 128, cols * 128)
    return w * sv.astype(float)[:, None] * su.astype(float)


def read_shard(path):
    """{name: (words, rate, scales, su, sv)}."""
    raw = np.fromfile(path, np.uint8)
    _, _, count, _, meta, scales, vectors, words, n_scales, n_words = struct.unpack("<4I6Q", raw[:64].tobytes())
    halves, vec = raw[scales : scales + 2 * n_scales].view("<f2"), raw[vectors:words].view("<f2")
    stream = raw[words : words + 4 * n_words].view("<u4")
    out = {}
    for i in range(count):
        entry = raw[meta + 128 * i : meta + 128 * (i + 1)].tobytes()
        R, C, _, _, rate, _, sc, su, sv = struct.unpack("<9I", entry[56:92])
        at, n = struct.unpack("<2Q", entry[96:112])
        shape = R // 128, C // 128
        s = halves[sc : sc + shape[0] * shape[1]].reshape(shape)
        out[entry[:56].split(b"\0")[0].decode()] = stream[at : at + n], rate, s, vec[su : su + C], vec[sv : sv + R]
    return out


def write_shard(path, experts, hidden, inter, rng):
    """Random words at 2 to 5 bits a weight, a matrix's rate its own, under scales that make weights of about 0.1."""
    metas, scales, vectors, words = [], [], [], []
    n_scales = n_vectors = n_words = 0
    for e in range(experts):
        for kind, R, C in (("up", inter, hidden), ("down", hidden, inter)):
            rate, blocks = int(rng.integers(4, 11)), R * C // 16384
            words.append(rng.integers(0, 2**32, blocks * 256 * rate, dtype=np.uint32))
            scales.append(rng.uniform(0.07, 0.13, blocks).astype("<f2"))
            vectors.append(rng.uniform(0.7, 1.4, R + C).astype("<f2"))
            place = (R, C, 0, 0, rate, 3 | 8, n_scales, n_vectors, n_vectors + C, 20.0, n_words, len(words[-1]), 0, 0)
            metas.append(struct.pack("<56s9If4Q", f"e{e:03d}.{kind}".encode(), *place))
            n_scales, n_vectors, n_words = n_scales + blocks, n_vectors + R + C, n_words + len(words[-1])

    def up(n):
        return (n + 16383) // 16384 * 16384

    at_scales = up(64 + 128 * len(metas))
    at_vectors = up(at_scales + 2 * n_scales)
    at_words = up(at_vectors + 2 * n_vectors)
    with open(path, "wb") as f:
        f.write(struct.pack("<4I6Q", 0x36504654, 6, len(metas), 8, 64, at_scales, at_vectors, at_words, n_scales, n_words))
        f.write(b"".join(metas))
        for at, parts in ((at_scales, scales), (at_vectors, vectors), (at_words, words)):
            f.seek(at)
            f.write(np.concatenate(parts).tobytes())
        f.truncate(up(at_words + 4 * n_words))
