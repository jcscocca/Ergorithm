"""Makes neuron-order.bin, which sparse_down.py needs: for every expert of Ergo's layers 1 to 63, which of Ergo's inner neurons
each of Ciru's stored neurons is. Ciru's Ergo stores them in another order, and doesn't say which.

  python3 neuron_order.py --work order-work --out neuron-order.bin

How it matches: for each of Ciru's neurons, it decodes what that neuron writes to the first 2,048 outputs, and finds the neuron in
Amazon's own release that writes the most alike (by correlation, after the same rotation Ciru's weights are stored in). The surest
matches are placed first. The few neurons too small to tell apart that way are placed by the size of what they read.

It downloads only the byte ranges it needs, from two Hugging Face repositories at pinned revisions, and needs no other download:
  ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T: the experts' second products and their scales, about 218 GB
    (the same bytes sparse_down.py fetches for both Macs)
  Amazon-FMR/Ergo: the first 2,048 rows of each expert's second product, about 72 GB, and the first
    product of experts with neurons left to place by size (17 MB each)
Both are under the Amazon Ergo Open-Weights License. Read it before you run this.

Needs numpy and scipy. Each finished layer is saved in --work, so it picks up where it left off if it's stopped. It takes hours;
--procs sets how many experts are matched at once. --compare FILE says how many neurons agree with another copy of the file.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import struct
import time
import urllib.request

import numpy as np

CIRU = 'https://huggingface.co/ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T/resolve/5e2ca07a76cc1e78ebc29b829d233c1c25cebb1f'
AMAZON = 'https://huggingface.co/Amazon-FMR/Ergo/resolve/6c3135eb42c8ef2ae46eb693e1a503f57432ff26'
PLAN = 'cvq_v23_plan_h1024_312.json'
LAYERS, EXPERTS, NEURONS, SLABS = 63, 256, 4096, 32
N = 2048  # outputs compared
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def get(url, start=None, size=None):
    for attempt in range(12):
        try:
            span = {} if start is None else {'Range': f'bytes={start}-{start + size - 1}'}
            with urllib.request.urlopen(urllib.request.Request(url, headers=span), timeout=120) as r:
                data = r.read()
                if start is not None and (r.status != 206 or len(data) != size):
                    raise OSError(f'status {r.status}, {len(data):,} of {size:,} bytes')
                return data
        except (OSError, http.client.HTTPException) as error:
            print(f'{time.strftime("%T")} trying again: {str(error)[:100]}', flush=True)
            time.sleep(min(60, 2 ** attempt))
    raise SystemExit(f'gave up on {url}; run this again to carry on')


class Shard:
    """One safetensors file, read by byte range."""

    def __init__(self, url):
        self.url = url
        n = struct.unpack('<Q', get(url, 0, 8))[0]
        self.header, self.data = json.loads(get(url, 8, n)), 8 + n

    def rows(self, key, first, count=1):
        """count rows of a tensor, starting at row `first` of its flattened leading dimensions."""
        t = self.header[key]
        row = int(np.prod(t['shape'][-1:])) * {'U8': 1, 'U32': 4, 'F32': 4}[t['dtype']]
        raw = get(self.url, self.data + t['data_offsets'][0] + first * row, count * row)
        return np.frombuffer(raw, {'U8': np.uint8, 'U32': '<u4', 'F32': '<f4'}[t['dtype']]).reshape(count, -1)

    def whole(self, key):
        t = self.header[key]
        return self.rows(key, 0, int(np.prod(t['shape'][:-1]))).reshape(t['shape'])


def mxfp4(codes, scales):
    codes = np.asarray(codes)
    return FP4[np.stack([codes & 15, codes >> 4], -1).reshape(len(codes), -1)] * np.repeat(np.exp2(np.asarray(scales).astype(np.float32) - 127), 32, 1)


def hadamard(v):
    """Along the last axis, in groups of 1,024, as Ciru's weights are stored."""
    s = v.shape
    v, h = v.reshape(-1, 1024), 1
    while h < 1024:
        a = v.reshape(len(v), -1, 2, h)
        v = np.stack([a[:, :, 0] + a[:, :, 1], a[:, :, 0] - a[:, :, 1]], 2).reshape(len(v), 1024)
        h *= 2
    return (v / 32).reshape(s)


SHARDS = {}


def shards(layer):
    """Ciru's and Amazon's files for a layer, and Ciru's small tensors: read once a process."""
    if layer not in SHARDS:
        name = f'model-{layer + 2:05d}-of-00065.safetensors'
        ciru, amazon = Shard(f'{CIRU}/{name}'), Shard(f'{AMAZON}/{name}')
        p = f'layers.{layer}.feed_forward.'
        small = {k: ciru.whole(p + k) for k in ('down_proj.cvq_v2_slabs', 'down_proj.cvq_sc', 'up_proj.cvq_sc')}
        SHARDS.clear()
        SHARDS[layer] = ciru, amazon, small
    return SHARDS[layer]


def match(job):
    """One expert: Ergo's neuron for each of Ciru's, and how many had to be placed by size."""
    from scipy.optimize import linear_sum_assignment
    layer, e, lut = job
    ciru, amazon, small = shards(layer)
    p = f'layers.{layer}.feed_forward.'
    ours = hadamard(mxfp4(amazon.rows(p + 'down_proj', e * 8192, N), amazon.rows(p + 'down_proj_scale', e * 8192, N)).T.copy())
    slabs = small['down_proj.cvq_v2_slabs'][e].astype(np.uint64)
    offset, rate = slabs[:, 0] | slabs[:, 1] << np.uint64(32), slabs[:, 2].astype(int)
    codes = ciru.header[p + 'down_proj.cvq_v2_codes']['data_offsets'][0]
    blob = get(ciru.url, ciru.data + codes + int(offset[0]), int(offset[-1] - offset[0]) + 65536 * int(rate[-1]))
    theirs, steps = np.empty((NEURONS, N), np.float32), np.arange(N // 2)
    for s in range(SLABS):
        R, at = int(rate[s]), int(offset[s] - offset[0])
        raw = np.frombuffer(blob, np.uint8, 65536 * R, at).reshape(128, 512 * R)[:, :N // 2 * R // 8 + 8]
        raw = np.concatenate([np.zeros((128, 2), np.uint8), raw], 1).astype(np.uint32)
        bit = (steps + 1) * R + 1
        i = bit >> 3
        z = ((raw[:, i] | raw[:, i + 1] << 8 | raw[:, i + 2] << 16) >> (bit & 7).astype(np.uint32)) & 0x7FFF
        z = z * np.uint32(0x9E3779B1)
        theirs[s * 128:s * 128 + 128] = lut[np.stack([z >> 24, (z >> 16) & 255], -1).reshape(128, N).astype(int)]
    theirs *= small['down_proj.cvq_sc'][e][:, None]
    tn, on = np.linalg.norm(theirs, axis=1), np.linalg.norm(ours, axis=1)
    c = (theirs / np.maximum(tn, 1e-30)[:, None]) @ (ours / np.maximum(on, 1e-30)[:, None]).T
    order, taken = np.full(NEURONS, -1), np.zeros(NEURONS, bool)
    best = c.argmax(1)
    top = c[np.arange(NEURONS), best]
    for j in np.argsort(-top):  # the surest first
        n = best[j]
        if top[j] < 0.2:
            continue
        if taken[n]:
            n = np.where(taken, -1, c[j]).argmax()
            if c[j, n] < 0.2:
                continue
        order[j], taken[n] = n, True
    left, free = np.flatnonzero(order < 0), np.flatnonzero(~taken)
    if len(left):  # too small to tell by what they write: by the size of what they read
        known, scale = np.flatnonzero(order >= 0)[:96], small['up_proj.cvq_sc'][e]
        up, up_scale = amazon.rows(p + 'up_proj', e * NEURONS, NEURONS), amazon.rows(p + 'up_proj_scale', e * NEURONS, NEURONS)

        def size(neurons):
            return np.linalg.norm(mxfp4(up[neurons], up_scale[neurons]), axis=1)
        k = np.median(scale[known] / size(order[known]))
        cost = np.abs(np.log(scale[left] / k)[:, None] - np.log(size(free))[None]) - 0.002 * np.maximum(c[np.ix_(left, free)], 0) / 0.02
        i, j = linear_sum_assignment(cost)
        order[left[i]] = free[j]
    if len(set(order.tolist())) != NEURONS:
        raise SystemExit(f'layer {layer}, expert {e}: the match is not one to one')
    return e, order.astype('<u2'), float(np.median(c[np.arange(NEURONS), order])), len(left)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', required=True, help='folder for finished layers')
    p.add_argument('--out', help='neuron-order.bin, written once every layer is done')
    p.add_argument('--layers', default='1-63')
    p.add_argument('--experts', default='0-255', help='a range of experts, for a quick test with --compare')
    p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--compare', help='another neuron-order.bin: say how many neurons agree')
    a = p.parse_args()
    first, last = map(int, a.layers.split('-'))
    lo, hi = map(int, a.experts.split('-'))
    experts = range(lo, hi + 1)
    whole = len(experts) == EXPERTS
    lut = np.array(json.loads(get(f'{CIRU}/{PLAN}'))['lut_i8'], np.float32)
    other = np.memmap(a.compare, '<u2', 'r').reshape(LAYERS, EXPERTS, NEURONS) if a.compare else None
    os.makedirs(a.work, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(a.procs) as pool:
        for layer in range(first, last + 1):
            path = os.path.join(a.work, f'L{layer:02d}.npy')
            if whole and os.path.exists(path):
                continue
            began, order, close, by_size = time.time(), np.zeros((EXPERTS, NEURONS), '<u2'), [], 0
            for e, o, c, n in pool.map(match, [(layer, e, lut) for e in experts]):
                order[e], by_size = o, by_size + n
                close.append(c)
            line = f'layer {layer}: {time.time() - began:.0f} s, median match {np.median(close):.3f}, {by_size / len(experts):.1f} neurons an expert placed by size'
            if other is not None:
                line += f', {np.mean(order[lo:hi + 1] == other[layer - 1, lo:hi + 1]):.4%} the same as {a.compare}'
            print(line, flush=True)
            if whole:
                np.save(path + '.part.npy', order)
                os.replace(path + '.part.npy', path)
    if a.out and whole:
        missing = [n for n in range(1, LAYERS + 1) if not os.path.exists(os.path.join(a.work, f'L{n:02d}.npy'))]
        if missing:
            raise SystemExit(f'not written: layers {missing[0]} to {missing[-1]} are not all done')
        with open(a.out + '.part', 'wb') as f:
            for n in range(1, LAYERS + 1):
                f.write(np.load(os.path.join(a.work, f'L{n:02d}.npy')).astype('<u2').tobytes())
        os.replace(a.out + '.part', a.out)
        print(f'{a.out}: sha256 {hashlib.sha256(open(a.out, "rb").read()).hexdigest()}')


if __name__ == '__main__':
    main()
