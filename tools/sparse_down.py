"""Makes ergo-sparse-down.ergo for one Mac: half of the experts' second products, one inner neuron after another, so that the GPU
can skip the neurons that are zero. Downloads about 109 GB of Ciru's Ergo, only the part that this Mac's experts need. Resumes.

  python3 sparse_down.py --rank 0/2 --order neuron-order.bin --out half-0/ergo-sparse-down.ergo

neuron-order.bin says which of Ergo's neurons each of Ciru's is, since theirs are in another order. It comes with this project's release,
or neuron_order.py makes it.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import struct
import threading
import time
import urllib.request

import numpy as np

REPO = 'ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T'
REVISION = '5e2ca07a76cc1e78ebc29b829d233c1c25cebb1f'
PLAN = 'cvq_v23_plan_h1024_312.json'
EXPERTS, NEURONS, SLABS = 256, 4096, 32
PART = 64 << 20


class Files:
    """Byte ranges of the repository's files, asking Hugging Face where each one is only once."""

    def __init__(self, base):
        self.base, self.at, self.lock = base, {}, threading.Lock()

    def get(self, name, start=None, size=None):
        for attempt in range(12):
            url = self.at.get(name, f'{self.base}/{name}')
            try:
                span = {} if start is None else {'Range': f'bytes={start}-{start + size - 1}'}
                with urllib.request.urlopen(urllib.request.Request(url, headers=span), timeout=120) as r:
                    data = r.read()
                    if start is not None and (r.status != 206 or len(data) != size):
                        raise OSError(f'status {r.status}, {len(data):,} of {size:,} bytes')
                    with self.lock:
                        self.at[name] = r.geturl()
                    return data
            except (OSError, http.client.HTTPException) as error:
                with self.lock:
                    self.at.pop(name, None)
                print(f'{time.strftime("%T")} trying again: {str(error)[:100]}', flush=True)
                time.sleep(min(60, 2 ** attempt))
        raise SystemExit(f'gave up on {name}; run this again to carry on')


class Layer:
    def __init__(self, files, number):
        self.name = f'model-{number + 2:05d}-of-00065.safetensors'
        n = struct.unpack('<Q', files.get(self.name, 0, 8))[0]
        header, prefix = json.loads(files.get(self.name, 8, n)), f'layers.{number}.feed_forward.down_proj.'

        def where(key):
            a, b = header[prefix + key]['data_offsets']
            return 8 + n + a, b - a
        slabs = np.frombuffer(files.get(self.name, *where('cvq_v2_slabs')), '<u4').reshape(EXPERTS, SLABS, -1).astype(np.uint64)
        self.scale = np.frombuffer(files.get(self.name, *where('cvq_sc')), '<f4').reshape(EXPERTS, NEURONS)
        self.start, size = where('cvq_v2_codes')
        self.offset, self.rate = slabs[..., 0] | slabs[..., 1] << np.uint64(32), slabs[..., 2]
        end = self.offset + self.rate * np.uint64(65536)
        if not (self.offset[:, 1:] == end[:, :-1]).all() or self.rate.min() < 4 or self.rate.max() > 8 or end.max() > size:
            raise SystemExit(f'{self.name} is not laid out as expected')
        self.size = (end[:, -1] - self.offset[:, 0]).astype(int)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rank', required=True, help='0/2 for the first Mac, 1/2 for the second')
    p.add_argument('--order', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--layers', default='1-63', help=argparse.SUPPRESS)
    p.add_argument('--base', default=f'https://huggingface.co/{REPO}/resolve/{REVISION}', help=argparse.SUPPRESS)
    p.add_argument('--lanes', type=int, default=8, help='downloads at once')
    a = p.parse_args()
    rank, ranks = map(int, a.rank.split('/'))
    first, last = map(int, a.layers.split('-'))
    numbers, own = range(first, last + 1), list(range(rank, EXPERTS, ranks))  # as split_tfq.py places whole experts
    order = np.memmap(a.order, '<u2', 'r').reshape(63, EXPERTS, NEURONS)
    files = Files(a.base)
    table = np.array(json.loads(files.get(PLAN))['lut_i8'], np.int8)
    print('reading where everything is', flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.lanes) as pool:
        layers = dict(zip(numbers, pool.map(lambda n: Layer(files, n), numbers)))

    header, at, small, big = {}, 0, [], []

    def add(name, dtype, shape):
        nonlocal at
        size = {'I8': 1, 'U16': 2, 'U32': 4, 'F32': 4}[dtype] * int(np.prod(shape))
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [at, at + size]}
        at += size
        return at - size

    small.append((add('ergo_sparse_mark', 'U32', [4]), np.array([rank, ranks, len(layers), len(own)], '<u4').tobytes()))
    small.append((add('ergo_sparse_lut', 'I8', [256]), table.tobytes()))
    for n, layer in layers.items():
        prefix, sizes = f'layers.{n}.feed_forward.', layer.size[own]
        starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint64)
        slabs = np.stack([(layer.offset[own] - layer.offset[own, :1] + starts[:-1, None]) // np.uint64(2), layer.rate[own]], -1)
        small.append((add(prefix + 'sparse_slabs', 'U32', [len(own), SLABS, 2]), slabs.astype('<u4').tobytes()))
        small.append((add(prefix + 'sparse_scale', 'F32', [len(own), NEURONS]), layer.scale[own].astype('<f4').tobytes()))
        small.append((add(prefix + 'sparse_order', 'U16', [len(own), NEURONS]), order[n - 1][own].tobytes()))
        codes = add(prefix + 'sparse_codes', 'U16', [int(starts[-1]) // 2 + 16])
        big.append((n, [(codes + int(s), layer.start + int(layer.offset[e, 0]), int(layer.size[e])) for e, s in zip(own, starts)]))
    head = json.dumps(header).encode()
    head += b' ' * (-(8 + len(head)) % 16384)
    data, whole = 8 + len(head), 8 + len(head) + at

    part, log = a.out + '.part', a.out + '.part.layers'
    done = {int(x) for x in open(log).read().split()} if os.path.exists(log) and os.path.exists(part) else set()
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, whole)
    os.pwrite(fd, struct.pack('<Q', len(head)) + head, 0)
    for offset, payload in small:
        os.pwrite(fd, payload, data + offset)
    began, got = time.time(), 0
    for n, pieces in big:
        if n in done:
            continue

        def fetch(piece):
            to, source, size = piece
            os.pwrite(fd, files.get(layers[n].name, source, size), data + to)
            return size
        with concurrent.futures.ThreadPoolExecutor(a.lanes) as pool:
            got += sum(pool.map(fetch, pieces))
        os.fsync(fd)
        with open(log, 'a') as f:
            f.write(f'{n}\n')
        print(f'{time.strftime("%T")} layer {n} of {last}, {got / 1e6 / (time.time() - began):.0f} MB/s', flush=True)
    os.close(fd)
    os.rename(part, a.out)
    os.remove(log) if os.path.exists(log) else None
    digest = hashlib.sha256()
    with open(a.out, 'rb') as f:
        while block := f.read(PART):
            digest.update(block)
    print(f'{a.out}: {whole:,} bytes, sha256 {digest.hexdigest()}')


if __name__ == '__main__':
    main()
