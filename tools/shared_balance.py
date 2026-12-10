"""Write each Ergo TP rank's missing affine-8 shared expert into ergo-shared-balance.ergo."""
import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import prune_hf

NAME = "ergo-shared-balance.ergo"
MANIFEST = "ergo_balance_sha256"
CHUNK = 4 << 20


def keys(layer):
    ff = f"layers.{layer}.feed_forward."
    return [ff + "tfq_place", *(ff + f"shared_{way}_proj.{leaf}"
            for way in ("up", "down") for leaf in ("weight", "scales", "biases"))]


@dataclass(frozen=True)
class Tensor:
    path: Path
    dtype: str
    shape: list
    offset: int
    size: int

    def chunks(self):
        with self.path.open("rb") as f:
            f.seek(self.offset)
            for at in range(0, self.size, CHUNK):
                n = min(CHUNK, self.size - at)
                data = f.read(n)
                if len(data) != n:
                    raise ValueError(f"{self.path}: tensor ended early")
                yield data

    def small(self, dtype):
        if self.size > 4 * 4096:
            raise ValueError(f"{self.path}: invalid rank or placement")
        return np.frombuffer(b"".join(self.chunks()), dtype)


def read_pack(path, rank, cfg, layers):
    found = {}
    wanted = {"tp_rank", *(n for layer in layers for n in keys(layer))}
    for shard in sorted(path.glob("*.safetensors")):
        _, header, start = prune_hf.read_header(shard)
        for name in wanted.intersection(header):
            if name in found:
                raise ValueError(f"{path}: duplicate {name}")
            t = header[name]
            lo, hi = t["data_offsets"]
            found[name] = Tensor(shard, t["dtype"], t["shape"], start + lo, hi - lo)
    if missing := wanted.difference(found):
        raise ValueError(f"{path}: missing {min(missing)}")
    marker = found["tp_rank"]
    if marker.dtype != "I32" or marker.shape != [1] or marker.small("<i4")[0] != rank:
        raise ValueError(f"{path}: expected rank {rank}")
    h, half, experts = cfg["hidden_size"], cfg["shared_intermediate_size"] // 2, cfg["num_experts"]
    local = hashlib.sha256((path / "config.json").read_bytes() + bytes([rank]))
    payload, tensors, owners = hashlib.sha256(), {}, []
    for layer in layers:
        place, *leaves = keys(layer)
        p = found[place]
        if p.dtype != "U32" or p.shape != [experts]:
            raise ValueError(f"{p.path}: bad {place} shape or dtype")
        placement = p.small("<u4")
        here = experts // 2
        if np.any(placement > here) or sorted(placement[placement < here]) != list(range(here)):
            raise ValueError(f"{p.path}: bad {place} ownership")
        local.update(placement.tobytes())
        owners.append(placement < here)
        for i, name in enumerate(leaves):
            n, k = (half, h) if i < 3 else (h, half)
            t = found[name]
            dtypes = ("U32",) if i % 3 == 0 else ("BF16", "F32")
            if t.dtype not in dtypes or t.shape != [n, k // (4 if i % 3 == 0 else 64)]:
                raise ValueError(f"{t.path}: expected group-64 affine-8 at {name}")
            for data in t.chunks():
                local.update(data)
                payload.update(data)
            tensors[name] = t
    return local.digest(), payload.digest(), tensors, owners


def write(path, manifest, tensors, check):
    final = path / NAME
    partial = final.with_suffix(".partial")
    class Header:
        outputs = [(MANIFEST, "U8", [64])] + [(name, t.dtype, t.shape) for name, t in tensors.items()]

    header = prune_hf.header_bytes(None, [Header])
    size = len(header) + len(manifest) + sum(t.size for t in tensors.values())
    existing = final.exists()
    if check and not existing:
        raise ValueError(f"{final}: missing")
    target = final if existing else partial
    mode = "rb" if existing else "r+b" if target.exists() else "x+b"

    with target.open(mode) as out:
        have = os.fstat(out.fileno()).st_size
        if have > size or (existing and have != size):
            raise ValueError(f"{target}: expected {size} bytes, got {have}")
        at = 0
        def copy(data, label):
            nonlocal at
            prefix = min(len(data), max(0, have - at))
            if out.read(prefix) != data[:prefix]:
                raise ValueError(f"{target}: {label}")
            if prefix < len(data):
                out.seek(at + prefix)
                out.write(data[prefix:])
                out.seek(at + prefix)
                if out.read(len(data) - prefix) != data[prefix:]:
                    raise ValueError(f"{target}: write verification failed at byte {at + prefix}")
            at += len(data)

        copy(header, "another pack or format (header mismatch)")
        copy(manifest, "another pack or peer (digest mismatch)")
        for tensor in tensors.values():
            for data in tensor.chunks():
                copy(data, f"payload differs from {tensor.path} at byte {at}")
        if not existing:
            out.flush()
            os.fsync(out.fileno())
    if not existing:
        os.link(partial, final)
        partial.unlink()
    print(f"{final}: {size:,} bytes ({size / (1 << 30):.3f} GiB), verified")



def inventory(pack):
    return {p.relative_to(pack): p.stat().st_size
            for p in pack.rglob("*") if p.suffix in (".safetensors", ".bin") and p.is_file()}

def make(rank0, rank1, check=False):
    raw = (rank0 / "config.json").read_bytes()
    if raw != (rank1 / "config.json").read_bytes():
        raise ValueError("the ranks have different config.json bytes")
    if inventory(rank0) != inventory(rank1):
        raise ValueError("the ranks have different weight filenames or file sizes")
    cfg = json.loads(raw)
    if (cfg.get("model_type") != "ergo" or cfg.get("tp_size") != 2
            or cfg["shared_intermediate_size"] % 128 or cfg["hidden_size"] % 64 or cfg["num_experts"] % 2):
        raise ValueError("expected a two-rank Ergo pack with group-64 shared weights")
    layers = range(cfg["num_dense_blocks"], cfg["num_hidden_layers"])
    if not layers:
        raise ValueError("the pack has no shared experts")
    a, b = (read_pack(path, rank, cfg, layers) for rank, path in enumerate((rank0, rank1)))
    for layer, left, right in zip(layers, a[3], b[3]):
        if not np.all(left != right):
            raise ValueError(f"layer {layer}: the ranks do not have complementary experts")
    if any((a[2][n].dtype, a[2][n].shape) != (b[2][n].dtype, b[2][n].shape) for n in a[2]):
        raise ValueError("the two shared halves have different tensor formats")
    for path, local, peer in ((rank0, a, b), (rank1, b, a)):
        write(path, local[0] + peer[1], peer[2], check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank0", type=Path)
    p.add_argument("rank1", type=Path)
    p.add_argument("--check", action="store_true", help="verify both files against their packs")
    args = p.parse_args()
    try:
        make(args.rank0, args.rank1, args.check)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"shared_balance: {exc}\n")


if __name__ == "__main__":
    main()
