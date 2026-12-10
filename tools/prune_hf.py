"""Prune routed experts of the original Ergo checkpoint (Hugging Face safetensors, MXFP4) with a
HOPE prune set. The safetensors twin of `prune_gguf.py` (in `../qwen4-35b-a3b-expert-pruning/tools/`): same sets, same mapping (set key i is the
i-th MoE layer, decoder layer i + num_dense_blocks), same checks.

Every tensor with an expert dimension keeps the bytes of the kept experts, in their original
order; every other tensor is copied byte for byte. config.json changes only `num_experts` (and
`num_hidden_layers` with --layers).

--trunk 8bit stores the attention, shared experts, dense layer, embedding and output head as MLX
affine 8-bit, group 64. --rank R/N writes rank R's part for N Macs: its attention heads, its part of
every feed-forward width and its vocabulary rows of the head, the rest whole; the folders of all
ranks have the same config and file sizes, which is how mlx-serve pairs them.

Python 3.9+; --trunk and --rank also need numpy. Data streams in pieces well under a GiB.
"""

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

CHUNK = 64 << 20
INDEX = "model.safetensors.index.json"
DTYPE_BYTES = {"U8": 1, "I8": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "U32": 4, "I64": 8, "F64": 8}

# Tensors of a MoE layer's `feed_forward.`: the axis experts are on, or None (no expert axis).
MOE_TENSORS = {
    "gate_kernel": 1,
    "router_bias": 0,
    "up_proj": 0,
    "up_proj_scale": 0,
    "down_proj": 0,
    "down_proj_scale": 0,
    "expert_output_norm.scale": 0,
    "shared_up_proj": None,
    "shared_down_proj": None,
    "shared_expert_output_norm.scale": None,
}
LAYER = re.compile(r"layers\.(\d+)\.(.+)")
GROUP = 64  # weights per scale and bias of an 8-bit tensor
# Trunk matrices --trunk 8bit quantizes, by name without its layer: is it stored [in, out]?
TRUNK = {
    "attention.wqkv.weight": False,
    "attention.wo.weight": False,
    "feed_forward.up.weight": False,
    "feed_forward.down.weight": False,
    "feed_forward.shared_up_proj": True,
    "feed_forward.shared_down_proj": True,
    "tok_embeddings.weight": False,
    "output.weight": False,
}
# The axis --rank cuts, by name without its layer; wqkv's is cut inside each of its [Q | K | V] rows.
RANK_AXIS = {
    "attention.wqkv.weight": 0,
    "attention.wo.weight": 1,
    "feed_forward.up.weight": 0,
    "feed_forward.down.weight": 1,
    "feed_forward.up_proj": 1,
    "feed_forward.up_proj_scale": 1,
    "feed_forward.down_proj": 2,
    "feed_forward.down_proj_scale": 2,
    "feed_forward.shared_up_proj": 1,
    "feed_forward.shared_down_proj": 0,
    "output.weight": 0,
}


def die(message):
    raise SystemExit(f"prune_hf: {message}")


def gib(n):
    return f"{n / 2**30:.2f} GiB"


def numpy():
    try:
        import numpy as np
    except ImportError:
        die("--trunk and --rank need numpy")
    return np


def to_f32(x, dtype):
    if dtype == "F32":
        return x
    return (x.astype("<u4") << 16).view("<f4")


def to_bf16(x):
    """float32 to the nearest bf16, ties to even, as uint16."""
    bits = x.astype("<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def quantize8(w):
    """MLX's affine 8-bit of float32 [out, in]: uint8 codes, bf16 scales and biases per group. A
    group's bias is its end of larger magnitude; its scale rounds up, so the codes reach the other."""
    np = numpy()
    g = w.reshape(w.shape[0], -1, GROUP)
    lo, hi = g.min(-1), g.max(-1)
    low = np.abs(lo) > np.abs(hi)
    bias = to_bf16(np.where(low, lo, hi))
    start = to_f32(bias, "BF16")
    step = (np.where(low, hi, lo) - start) / 255
    bits = np.where(np.abs(step) < 1e-7, 1e-7, step).astype("<f4").view("<u4")
    scale = ((bits >> 16) + ((bits & 0xFFFF) != 0)).astype("<u2")
    codes = np.rint((g - start[..., None]) / to_f32(scale, "BF16")[..., None])
    return np.clip(codes, 0, 255).astype(np.uint8).reshape(w.shape), scale, bias


def product(values):
    n = 1
    for v in values:
        n *= v
    return n


def read_header(path):
    """(metadata, {name: entry}, data start) of one shard; refuses a malformed or truncated file."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8 or struct.unpack("<Q", head)[0] > size - 8:
            die(f"{path.name}: not a safetensors file")
        length = struct.unpack("<Q", head)[0]
        entries = json.loads(f.read(length))
    metadata = entries.pop("__metadata__", None)
    entries = dict(sorted(entries.items(), key=lambda kv: kv[1]["data_offsets"]))
    at = 0
    for name, t in entries.items():
        begin, end = t["data_offsets"]
        if t["dtype"] not in DTYPE_BYTES:
            die(f"{name}: unknown dtype {t['dtype']}")
        if begin != at or end - begin != product(t["shape"]) * DTYPE_BYTES[t["dtype"]]:
            die(f"{path.name}: {name} has offsets {t['data_offsets']}, expected to start at {at}")
        at = end
    if 8 + length + at != size:
        die(f"{path.name}: {size} bytes on disk, the header describes {8 + length + at}")
    return metadata, entries, 8 + length


class Checkpoint:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.config = json.loads((self.dir / "config.json").read_text())
        self.index = json.loads((self.dir / INDEX).read_text())
        self.shards = {}  # file name -> (metadata, entries, data start)
        for name in sorted(set(self.index["weight_map"].values())):
            self.shards[name] = read_header(self.dir / name)
        pairs = [(t, name) for name, (_, entries, _) in self.shards.items() for t in entries]
        if sorted(pairs) != sorted(self.index["weight_map"].items()):
            die(f"{INDEX} does not match the shard headers")
        if self.config.get("model_type") != "ergo":
            die(f"model_type is {self.config.get('model_type')!r}, expected 'ergo'")
        self.experts = self.config["num_experts"]
        self.top_k = self.config["num_experts_per_tok"]
        self.dense = self.config["num_dense_blocks"]
        self.layers = self.config["num_hidden_layers"]
        self.check_moe_tensors()

    def check_moe_tensors(self):
        seen = {}
        shapes = {t: e["shape"] for _, entries, _ in self.shards.values() for t, e in entries.items()}
        for name, shape in shapes.items():
            m = LAYER.fullmatch(name)
            if not m:
                continue
            layer, rest = int(m[1]), m[2]
            if layer >= self.layers:
                die(f"{name}: the config has {self.layers} layers")
            if layer < self.dense or not rest.startswith("feed_forward."):
                continue
            leaf = rest[len("feed_forward.") :]
            if leaf not in MOE_TENSORS:
                die(f"{name}: unknown MoE tensor, cannot tell whether it is per expert")
            axis = MOE_TENSORS[leaf]
            if axis is not None and (len(shape) <= axis or shape[axis] != self.experts):
                die(f"{name}: shape {shape} has no {self.experts}-expert axis {axis}")
            seen.setdefault(layer, set()).add(leaf)
        for layer in range(self.dense, self.layers):
            missing = set(MOE_TENSORS) - seen.get(layer, set())
            if missing:
                die(f"layer {layer} lacks {sorted(missing)}")


def unique_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            die(f"prune set names layer {k} twice")
        out[k] = v
    return out


def load_keep(path, ckpt):
    """{decoder layer: kept expert ids, ascending}; refuses a set that does not fit the checkpoint."""
    raw = json.loads(Path(path).read_text(), object_pairs_hook=unique_keys)
    moe = list(range(ckpt.dense, ckpt.layers))
    if sorted(raw) != sorted(str(i) for i in range(len(moe))):
        die(f"prune set has MoE layers {sorted(raw)}, the checkpoint has 0..{len(moe) - 1}")
    keep = {}
    for i, layer in enumerate(moe):
        dropped = raw[str(i)]
        if not all(type(e) is int and 0 <= e < ckpt.experts for e in dropped):
            die(f"prune set layer {i}: expert ids outside 0..{ckpt.experts - 1}")
        if len(set(dropped)) != len(dropped):
            die(f"prune set layer {i}: duplicate expert ids")
        gone = set(dropped)
        keep[layer] = [e for e in range(ckpt.experts) if e not in gone]
    counts = {len(v) for v in keep.values()}
    if len(counts) != 1:
        die(f"layers keep different expert counts {sorted(counts)}; config.json holds one")
    return keep


class Tensor:
    """One source tensor and what it becomes: `outputs` [(name, dtype, shape)], written in order."""

    def __init__(self, name, source, entry, data_start, keep, opts):
        self.name, self.source = name, source
        self.dtype, shape = entry["dtype"], list(entry["shape"])
        self.old_shape = entry["shape"]
        self.start = data_start + entry["data_offsets"][0]
        self.size = entry["data_offsets"][1] - entry["data_offsets"][0]
        self.keep = None
        m = LAYER.fullmatch(name)
        self.leaf = m[2] if m else name
        if m and int(m[1]) in keep and self.leaf.startswith("feed_forward."):
            axis = MOE_TENSORS[self.leaf[len("feed_forward.") :]]
            if axis is not None:
                self.keep = keep[int(m[1])]
                self.outer = product(shape[:axis])
                self.inner = product(shape[axis + 1 :]) * DTYPE_BYTES[self.dtype]
                self.stride = shape[axis] * self.inner
                shape[axis] = len(self.keep)
        self.cut = opts.spans(self.leaf, self.old_shape)  # (axis, [(start, stop)]) or None
        if self.cut:
            shape[self.cut[0]] = sum(b - a for a, b in self.cut[1])
        self.outputs = [(name, self.dtype, shape)]
        self.quantized = opts.trunk8 and self.leaf in TRUNK
        if self.quantized:
            self.flip = TRUNK[self.leaf]
            rows, cols = shape[::-1] if self.flip else shape
            if cols % GROUP:
                die(f"{name}: {cols} inputs do not divide into groups of {GROUP}")
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            self.outputs = [
                (base + ".weight", "U32", [rows, cols // 4]),
                (base + ".scales", "BF16", [rows, cols // GROUP]),
                (base + ".biases", "BF16", [rows, cols // GROUP]),
            ]
        self.out_size = sum(nbytes(o) for o in self.outputs)

    def action(self):
        tags = [("prune", self.keep is not None), ("cut", self.cut), ("8bit", self.quantized)]
        return "+".join(t for t, on in tags if on) or "copy"

    def ranges(self):
        """(offset in the source tensor, length) runs, consecutive kept experts joined."""
        if self.keep is None:
            return [(0, self.size)]
        runs = []
        for e in self.keep:
            if runs and runs[-1][0] + runs[-1][1] == e * self.inner:
                runs[-1][1] += self.inner
            else:
                runs.append([e * self.inner, self.inner])
        return [(o * self.stride + begin, n) for o in range(self.outer) for begin, n in runs]

    def copy(self, src, dst):
        if self.quantized:
            return self.copy_8bit(src, dst)
        if self.cut and self.keep is not None:
            return self.copy_experts(src, dst)
        if self.cut:
            for block in self.blocks(src):
                dst.write(block.tobytes())
            return
        if self.size <= CHUNK:  # many short runs (the router kernel) come from one read
            src.seek(self.start)
            data = read_exactly(src, self.size)
            if self.keep is not None:
                data = b"".join(data[begin : begin + n] for begin, n in self.ranges())
            dst.write(data)
            return
        for begin, n in self.ranges():
            src.seek(self.start + begin)
            while n:
                block = read_exactly(src, min(n, CHUNK))
                dst.write(block)
                n -= len(block)

    def copy_experts(self, src, dst):
        """The kept experts' bytes, each cut to this rank's rows or columns."""
        np = numpy()
        axis, [(a, b)] = self.cut
        for e in self.keep:
            src.seek(self.start + e * self.inner)
            x = np.frombuffer(read_exactly(src, self.inner), "u1").reshape(self.old_shape[1:])
            dst.write((x[a:b] if axis == 1 else x[:, a:b]).tobytes())

    def blocks(self, src):
        """This rank's part of a matrix as stored, a few rows at a time."""
        np = numpy()
        rows, cols = self.old_shape
        spans, columns = [(0, rows)], slice(None)
        if self.cut and self.cut[0] == 0:
            spans = self.cut[1]
        elif self.cut:
            columns = slice(*self.cut[1][0])
        width = cols * DTYPE_BYTES[self.dtype]
        step = max(1, CHUNK // width)
        for a, b in spans:
            for row in range(a, b, step):
                n = min(step, b - row)
                src.seek(self.start + row * width)
                x = np.frombuffer(read_exactly(src, n * width), {"BF16": "<u2", "F32": "<f4"}[self.dtype])
                yield x.reshape(n, cols)[:, columns]

    def copy_8bit(self, src, dst):
        blocks = self.blocks(src)
        if self.flip:
            blocks = [numpy().concatenate(list(blocks)).T]
        tails = [], []
        for block in blocks:
            codes, *sides = quantize8(to_f32(block, self.dtype))
            dst.write(codes.tobytes())
            for tail, side in zip(tails, sides):
                tail.append(side.tobytes())
        for tail in tails:
            dst.write(b"".join(tail))


class RankMark:
    """The tensor that says whose part a split folder holds."""

    size, keep, source, outputs, out_size = 0, None, None, [("tp_rank", "I32", [1])], 4
    name, old_shape = "tp_rank", [1]

    def __init__(self, rank):
        self.rank = rank

    def action(self):
        return "mark"

    def copy(self, src, dst):
        dst.write(struct.pack("<i", self.rank))


class Options:
    def __init__(self, config, trunk8=False, rank=None):
        self.config, self.trunk8 = config, trunk8
        self.rank, self.ranks = rank or (0, 1)

    def spans(self, leaf, shape):
        """(axis, [(start, stop)]) of this rank's part of a tensor, or None when every rank holds it."""
        axis = RANK_AXIS.get(leaf)
        if self.ranks == 1 or axis is None or axis >= len(shape):
            return None
        if leaf != "attention.wqkv.weight":
            return axis, [self.part(leaf, 0, shape[axis], 1)]
        hd, heads = self.config["head_dim"], self.config["num_attention_heads"]
        kv = self.config["num_key_value_heads"] * hd
        at, spans = 0, []
        for width in (heads * hd, kv, kv):
            spans.append(self.part(leaf, at, width, hd))
            at += width
        if at != shape[0]:
            die(f"{leaf}: {shape[0]} rows, the heads make {at}")
        return axis, spans

    def part(self, leaf, at, width, unit):
        if width % (self.ranks * unit):
            die(f"{leaf}: {width // unit} does not divide by {self.ranks}")
        n = width // self.ranks
        return at + self.rank * n, at + (self.rank + 1) * n

    def new_config(self, kept, layers):
        config = {**self.config, "num_experts": kept, "num_hidden_layers": layers}
        if self.trunk8:
            config["quantization"] = {"bits": 8, "group_size": GROUP, "mode": "affine"}
        if self.ranks > 1:
            config["tp_size"] = self.ranks
        return config


def nbytes(output):
    _, dtype, shape = output
    return product(shape) * DTYPE_BYTES[dtype]


def read_exactly(f, n):
    data = f.read(n)
    if len(data) != n:
        die(f"{f.name}: short read")
    return data


def make_plan(ckpt, keep, layers, opts):
    """[(metadata, [Tensor])], one per output shard, in source shard and tensor order."""
    shards = []
    for name, (metadata, entries, data_start) in ckpt.shards.items():
        tensors = []
        for t, entry in entries.items():
            m = LAYER.fullmatch(t)
            if m and int(m[1]) >= layers:
                continue
            tensors.append(Tensor(t, name, entry, data_start, keep, opts))
        if tensors:
            shards.append((metadata, tensors))
    if opts.ranks > 1:
        shards[0][1].append(RankMark(opts.rank))
    return shards


def header_bytes(metadata, tensors):
    header = {"__metadata__": metadata} if metadata is not None else {}
    at = 0
    for output in (o for t in tensors for o in t.outputs):
        name, dtype, shape = output
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + nbytes(output)]}
        at += nbytes(output)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text


def print_plan(ckpt, shards, kept, layers, opts):
    for _, tensors in shards:
        for t in tensors:
            _, dtype, shape = t.outputs[0]
            became = "" if t.action() == "copy" else f" -> {dtype} {shape}"
            print(f"  {t.action():6} {t.name} {t.old_shape}{became} {t.out_size}")
    tensors = [t for _, ts in shards for t in ts]
    old, new = sum(t.size for t in tensors), sum(t.out_size for t in tensors)
    per_expert = sum(t.out_size for t in tensors if t.keep is not None)
    print(f"experts per MoE layer: {ckpt.experts} -> {kept} ({ckpt.top_k} used per token)")
    print(f"layers: {ckpt.layers} -> {layers} ({ckpt.dense} dense)")
    print(f"shards: {len(ckpt.shards)} -> {len(shards)}, tensors: {len(tensors)}")
    print(f"per-expert tensors: {per_expert} bytes ({gib(per_expert)})")
    if opts.ranks > 1:
        print(f"rank {opts.rank} of {opts.ranks}")
    trunk = "trunk at 8 bits:   " if opts.trunk8 else "trunk as stored:   "
    print(f"{trunk} {new - per_expert} bytes ({gib(new - per_expert)})")
    print(f"total:              {new} bytes ({gib(new)}), from {old} ({gib(old)}) unpruned")


def write(ckpt, shards, out, config):
    names = [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))]
    weight_map = {}
    for name, (metadata, tensors) in zip(names, shards):
        with open(out / name, "xb") as dst, open(ckpt.dir / tensors[0].source, "rb") as src:
            dst.write(header_bytes(metadata, tensors))
            for t in tensors:
                t.copy(src, dst)
                weight_map.update((output[0], name) for output in t.outputs)
        read_header(out / name)
        print(f"  wrote {name}", flush=True)
    for p in sorted(ckpt.dir.iterdir()):  # tokenizer, chat template, generation config, license
        skip = p.name in ("config.json", INDEX) or p.name.startswith(".")
        if p.is_file() and not skip and p.suffix != ".safetensors":
            shutil.copyfile(p, out / p.name)
    total = sum(t.out_size for _, ts in shards for t in ts)
    index = {"metadata": {**ckpt.index.get("metadata", {}), "total_size": total}}
    index["weight_map"] = dict(sorted(weight_map.items()))
    (out / INDEX).write_text(json.dumps(index, indent=2) + "\n")
    # Last, so a run cut short leaves no config.json and the folder does not load.
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="folder of the original Ergo checkpoint")
    parser.add_argument("--out", help="new folder for the pruned checkpoint")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pruneset", help="JSON {MoE layer: [dropped expert ids]}")
    group.add_argument("--keep-all", action="store_true", help="drop no expert (with --layers)")
    parser.add_argument("--layers", type=int, help="keep only the first N decoder layers")
    parser.add_argument("--trunk", choices=["stored", "8bit"], default="stored")
    parser.add_argument("--rank", metavar="R/N", help="write only rank R's part for N Macs")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and write nothing")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.out:
        parser.error("--out is required unless --dry-run")

    rank = None
    if args.rank:
        m = re.fullmatch(r"(\d+)/(\d+)", args.rank)
        rank = (int(m[1]), int(m[2])) if m else (0, 0)
        if not 0 <= rank[0] < rank[1] or rank[1] < 2:
            parser.error("--rank takes R/N with R below N, such as 0/2")

    ckpt = Checkpoint(args.input)
    opts = Options(ckpt.config, args.trunk == "8bit", rank)
    if args.keep_all:
        keep = {b: list(range(ckpt.experts)) for b in range(ckpt.dense, ckpt.layers)}
    else:
        keep = load_keep(args.pruneset, ckpt)
    kept = len(next(iter(keep.values())))
    if kept < ckpt.top_k:
        die(f"keeping {kept} experts is fewer than num_experts_per_tok {ckpt.top_k}")
    layers = ckpt.layers if args.layers is None else args.layers
    if not ckpt.dense < layers <= ckpt.layers:
        die(f"--layers must be {ckpt.dense + 1}..{ckpt.layers} (at least one MoE layer)")

    shards = make_plan(ckpt, keep, layers, opts)
    print_plan(ckpt, shards, kept, layers, opts)
    if args.dry_run:
        return
    out = Path(args.out)
    if out.resolve() == ckpt.dir.resolve() or (out.exists() and any(out.iterdir())):
        die(f"{out}: the output folder must be new or empty")
    need = sum(t.out_size for _, ts in shards for t in ts) + (2 << 30)
    parent = next(p for p in (out.resolve(), *out.resolve().parents) if p.exists())
    if shutil.disk_usage(parent).free < need:
        die(f"{parent}: needs {gib(need)} free, has {gib(shutil.disk_usage(parent).free)}")
    out.mkdir(parents=True, exist_ok=True)
    write(ckpt, shards, out, opts.new_config(kept, layers))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
