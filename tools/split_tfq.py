"""Write TensorFold's Ergo-TFQ (one TFP6 file of experts a layer, the rest in safetensors) as mlx-serve reads it, whole
or one rank's part of it.

Every block of an expert's matrices keeps its words. With --rank R/N there are two ways to divide them:

  --experts halves  Every rank has a part of every expert, cut by its intermediate width at 128-wide blocks: rank R has
                    its rows of blocks of `up` and its columns of `down`.
  --experts whole   Every expert is whole on one rank: rank e % N, or as --placement says, a JSON file of
                    {"layer": [each expert's rank]} for every MoE layer, as many experts to each rank.

--experts whole without --rank writes one Mac's pack in the same form: every expert here, each in its own place, which
serves the pair's whole-expert code on one rank (zero-skipping, the fused route). --no-down leaves out the second products'
TFP6 words, which ERGO_SPARSE_DOWN reads from the sidecar instead (about half the experts' bytes).

A layer's experts are joined, for each of the two: `tfq_words`, `tfq_desc` (each expert's first word, and twice its bits a
weight), and the half-precision `tfq_scales`, `tfq_su` and `tfq_sv`. With whole experts `tfq_place` has each expert's place
among this rank's, or their count for another's; the words are padded to the longest rank's, and config.json has a hash
of the placement, so that only parts of one split pair. The rest is what prune_hf.py makes of it. FORMAT_TFP6.md of
github.com/ashhart/TFQ has the format.

Every file's header is checked before anything is written. --check compares a folder already written with what would be,
and the ends of every expert's words with the download's. Python 3.9+, numpy, and prune_hf.py beside this file.
"""

import argparse
import hashlib
import json
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

import prune_hf

BLOCK = 128
NO_VECTOR = 0xFFFFFFFF
META = struct.Struct("<56s9If4Q")


def die(message):
    raise SystemExit(f"split_tfq: {message}")


class Matrix:
    """One expert's `up` or `down`, from its 128 bytes of a shard's header."""

    def __init__(self, raw):
        name, R, C, orig_r, orig_c, self.rate, self.flags, self.scale, su, sv, _, self.word, self.count, _, _ = META.unpack(raw)
        self.name = name.split(b"\0")[0].decode()
        self.su = su if self.flags & 1 else NO_VECTOR
        self.sv = sv if self.flags & 2 else NO_VECTOR
        self.shape, self.padded = [R, C], (orig_r or R, orig_c or C) != (R, C)
        self.rows, self.cols = R // BLOCK, C // BLOCK
        self.block = 256 * self.rate  # words


class Shard:
    """One layer's experts."""

    def __init__(self, path, experts, hidden, inter):
        self.path = path
        with open(path, "rb") as f:
            magic, version, count, _, meta, self.scales, self.vectors, self.words, n_scales, n_words = struct.unpack(
                "<4I6Q", prune_hf.read_exactly(f, 64)
            )
            if magic != 0x36504654 or version != 6:
                die(f"{path.name} is not a TFP6 file")
            f.seek(meta)
            raw = prune_hf.read_exactly(f, META.size * count)
        if path.stat().st_size < self.words + 4 * n_words:
            die(f"{path.name} is cut short")
        found = {m.name: m for m in map(Matrix, (raw[i : i + META.size] for i in range(0, len(raw), META.size)))}
        self.banks = {}
        for kind, shape in (("up", [inter, hidden]), ("down", [hidden, inter])):
            bank = self.banks[kind] = [found.get(f"e{e:03d}.{kind}") for e in range(experts)]
            for e, m in enumerate(bank):
                if m is None:
                    die(f"{path.name} has no e{e:03d}.{kind}")
                if m.shape != shape or m.padded or m.flags & ~15 or m.scale + m.rows * m.cols > n_scales:
                    die(f"{path.name} {m.name}: {m.shape}, expected {shape}")
                if m.flags & 4:
                    die(f"{path.name} {m.name} mixes rates, which the kernels do not read")
                if not 3 <= m.rate <= 12 or m.count != m.rows * m.cols * m.block or m.word + m.count > n_words:
                    die(f"{path.name} {m.name}: {m.count} words at rate {m.rate}")


class Bank:
    """A layer's `up`s or `down`s, those of `experts` or of all, cut to blocks rows[0]:rows[1] and cols[0]:cols[1]."""

    keep = None  # no expert is pruned

    def __init__(self, name, shard, kind, rows, cols, experts=None, room=0):
        self.name, self.shard, self.rows, self.cols = name, shard, rows, cols
        self.matrices = shard.banks[kind] if experts is None else [shard.banks[kind][e] for e in experts]
        self.source = shard.path.name
        n, r, c = len(self.matrices), rows[1] - rows[0], cols[1] - cols[0]
        self.desc, at = [], 0
        for m in self.matrices:
            self.desc.append((at, m.rate))
            at += r * c * m.block
        self.padding = max(0, room - at)
        self.outputs = [
            (name + ".tfq_words", "U32", [at + self.padding]),
            (name + ".tfq_desc", "U32", [n, 2]),
            (name + ".tfq_scales", "F16", [n, r, c]),
            (name + ".tfq_su", "F16", [n, c * BLOCK]),
            (name + ".tfq_sv", "F16", [n, r * BLOCK]),
        ]
        self.size = sum(m.count * 4 + 2 * (m.rows * m.cols + sum(m.shape)) for m in self.matrices)
        self.out_size = sum(prune_hf.nbytes(o) for o in self.outputs)

    def copy(self, src, dst):
        (r0, r1), (c0, c1) = self.rows, self.cols

        def read(at, count, dtype):
            src.seek(at)
            return np.frombuffer(prune_hf.read_exactly(src, count * np.dtype(dtype).itemsize), dtype)

        for m in self.matrices:
            width = m.cols * m.block
            words = read(self.shard.words + 4 * (m.word + r0 * width), (r1 - r0) * width, "<u4")
            dst.write(words.reshape(r1 - r0, width)[:, c0 * m.block : c1 * m.block].tobytes())
        dst.write(bytes(4 * self.padding))
        dst.write(np.array(self.desc, "<u4").tobytes())
        for m in self.matrices:
            scales = read(self.shard.scales + 2 * m.scale, m.rows * m.cols, "<f2").reshape(m.rows, m.cols)
            self.put(dst, m, scales[r0:r1, c0:c1])
        for at, (a, b) in (("su", self.cols), ("sv", self.rows)):
            for m in self.matrices:
                n, start = (b - a) * BLOCK, getattr(m, at)
                if start == NO_VECTOR:
                    self.put(dst, m, np.ones(n, "<f2"))
                else:
                    self.put(dst, m, read(self.shard.vectors + 2 * (start + a * BLOCK), n, "<f2"))

    def put(self, dst, m, values):
        if not np.isfinite(values).all():
            die(f"{self.source} {m.name}: a scale that is not finite")
        dst.write(values.tobytes())


class Place:
    """Each expert's place among this rank's, or their count for another rank's."""

    size, keep, out_size = 0, None, 0

    def __init__(self, name, source, owners, rank):
        self.name, self.source = name, source
        own = [e for e, owner in enumerate(owners) if owner == rank]
        self.places = [own.index(e) if e in own else len(own) for e in range(len(owners))]
        self.outputs = [(name, "U32", [len(owners)])]
        self.out_size = prune_hf.nbytes(self.outputs[0])

    def copy(self, src, dst):
        dst.write(np.array(self.places, "<u4").tobytes())


def load_placement(path, config, layers, ranks):
    """{layer: each expert's rank}; refuses one that leaves an expert out or gives a rank more than its share."""
    experts, moe = config["num_experts"], range(config["num_dense_blocks"], layers)
    if experts % ranks:
        die(f"{experts} experts do not divide by {ranks}")
    if path is None:
        return {layer: [e % ranks for e in range(experts)] for layer in moe}
    raw, out = json.loads(path.read_text()), {}
    for layer in moe:
        owners = out[layer] = raw.get(str(layer), [])
        if len(owners) != experts or any(owners.count(k) != experts // ranks for k in range(ranks)):
            die(f"{path.name}: layer {layer} must give each of {ranks} ranks {experts // ranks} of {experts} experts")
    return out


def plan(folder, config, layers, opts, placement=None):
    """[(safetensors metadata, [what to write])], one for each file."""
    files = []
    for path in sorted(p for p in folder.glob("*.safetensors") if not p.name.startswith(".")):
        metadata, entries, start = prune_hf.read_header(path)
        tensors = []
        for name, entry in entries.items():
            m = prune_hf.LAYER.fullmatch(name)
            if not m or int(m[1]) < layers:
                tensors.append(prune_hf.Tensor(name, path.name, entry, start, {}, opts))
        if tensors:
            files.append((metadata, tensors))
    names = [t.name for _, tensors in files for t in tensors]
    if len(set(names)) != len(names) or "tok_embeddings.weight" not in names:
        die(f"{folder}: a tensor in two files, or no tok_embeddings.weight")
    expected = {"attention.wqkv.weight", "attention.wo.weight", "feed_forward.gate_kernel", "feed_forward.shared_up_proj"}
    for layer in range(config["num_dense_blocks"], layers):
        missing = [t for t in sorted(expected) if f"layers.{layer}.{t}" not in names]
        if missing:
            die(f"layer {layer} lacks {missing}")
    hidden, inter = config["hidden_size"], config["moe_intermediate_size"]
    part = inter // opts.ranks
    if hidden % BLOCK or part % BLOCK or part * opts.ranks != inter:
        die(f"an intermediate width of {inter} does not cut into {opts.ranks} parts of whole blocks")
    mine, whole = (opts.rank * part // BLOCK, (opts.rank + 1) * part // BLOCK), (0, hidden // BLOCK)
    for layer in range(config["num_dense_blocks"], layers):
        shard = Shard(folder / f"moe_L{layer:02d}.tffp6", config["num_experts"], hidden, inter)
        name, tensors = f"layers.{layer}.feed_forward.", []
        full = (0, inter // BLOCK)
        for kind, rows, cols in (("up", mine, whole), ("down", whole, mine)):
            if kind == "down" and opts.no_down:
                continue
            if placement is None:
                tensors.append(Bank(f"{name}{kind}_proj", shard, kind, rows, cols))
                continue
            owners = placement[layer]
            room = max(sum(m.count for m, k in zip(shard.banks[kind], owners) if k == rank) for rank in range(opts.ranks))
            own = [e for e, k in enumerate(owners) if k == opts.rank]
            tensors.append(Bank(f"{name}{kind}_proj", shard, kind, *((full, whole) if kind == "up" else (whole, full)), own, room))
        if placement is not None:
            tensors.append(Place(name + "tfq_place", shard.path.name, placement[layer], opts.rank))
        files.append((None, tensors))
    if opts.ranks > 1:
        files[0][1].append(prune_hf.RankMark(opts.rank))
    return files


def report(files, opts):
    everything = [t for _, tensors in files for t in tensors]
    experts = [t for t in everything if isinstance(t, Bank)]
    for kind in ("up_proj", "down_proj"):
        rates = [m.rate / 2 for b in experts if b.name.endswith(kind) for m in b.matrices]
        if not rates:
            print(f"{kind}: left out")
            continue
        counts = ", ".join(f"{rates.count(r)} at {r:g}" for r in sorted(set(rates)))
        print(f"{kind}: {sum(rates) / len(rates):.2f} bits a weight; {counts}")
    total, routed = sum(t.out_size for t in everything), sum(t.out_size for t in experts)
    print(f"{f'rank {opts.rank} of {opts.ranks}' if opts.ranks > 1 else 'whole'}, {len(files)} files")
    print(f"experts: {routed} bytes ({prune_hf.gib(routed)}), {prune_hf.gib(4 * sum(b.padding for b in experts))} of it padding")
    print(f"the rest {'at 8 bits' if opts.trunk8 else 'as stored'}: {total - routed} bytes ({prune_hf.gib(total - routed)})")
    print(f"total: {total} bytes ({prune_hf.gib(total)})")
    return total


def write(folder, files, out, config):
    weight_map = {}
    for i, (metadata, tensors) in enumerate(files):
        name = f"model-{i + 1:05d}-of-{len(files):05d}.safetensors"
        with open(out / name, "xb") as dst, open(folder / tensors[0].source, "rb") as src:
            dst.write(prune_hf.header_bytes(metadata, tensors))
            for t in tensors:
                t.copy(src, dst)
                weight_map.update((o[0], name) for o in t.outputs)
        prune_hf.read_header(out / name)
        print(f"  wrote {name}", flush=True)
    for p in sorted(folder.iterdir()):
        ours = p.name in ("config.json", prune_hf.INDEX) or p.name.startswith(".")
        if p.is_file() and not ours and p.suffix not in (".safetensors", ".tffp6"):
            shutil.copyfile(p, out / p.name)
    total = sum(t.out_size for _, tensors in files for t in tensors)
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out / prune_hf.INDEX).write_text(json.dumps(index, indent=2) + "\n")
    # Last, so a run cut short leaves a folder that does not load.
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def check(folder, files, out, config):
    """Refuses `out` unless it is what `files` would write, as far as everything but most of the data goes."""
    if json.loads((out / "config.json").read_text()) != json.loads(json.dumps(config)):
        die(f"{out}: another config.json")
    ends = 0
    for i, (_, tensors) in enumerate(files):
        path = out / f"model-{i + 1:05d}-of-{len(files):05d}.safetensors"
        _, entries, start = prune_hf.read_header(path)
        if [(n, e["dtype"], e["shape"]) for n, e in entries.items()] != [tuple(o) for t in tensors for o in t.outputs]:
            die(f"{path.name}: other tensors than this split has")
        with open(path, "rb") as f, open(folder / tensors[0].source, "rb") as src:

            def read(file, at, count):
                file.seek(at)
                return np.frombuffer(prune_hf.read_exactly(file, 4 * count), "<u4")

            def stored(name):
                a, b = entries[name]["data_offsets"]
                return read(f, start + a, (b - a) // 4)

            for t in tensors:
                if isinstance(t, (Place, prune_hf.RankMark)):
                    want = t.places if isinstance(t, Place) else [t.rank]
                    if stored(t.outputs[0][0]).tolist() != want:
                        die(f"{path.name}: {t.name} is another rank's or placement's")
                if not isinstance(t, Bank):
                    continue
                if stored(t.name + ".tfq_desc").reshape(-1, 2).tolist() != [list(d) for d in t.desc]:
                    die(f"{path.name}: {t.name} has other experts")
                words = start + entries[t.name + ".tfq_words"]["data_offsets"][0]
                for m, (at, _) in zip(t.matrices, t.desc):
                    n = (t.rows[1] - t.rows[0]) * (t.cols[1] - t.cols[0]) * m.block
                    first = m.word + (t.rows[0] * m.cols + t.cols[0]) * m.block
                    last = m.word + ((t.rows[1] - 1) * m.cols + t.cols[1]) * m.block - 256
                    for here, there in ((at, first), (at + n - 256, last)):
                        if (read(f, words + 4 * here, 256) != read(src, t.shard.words + 4 * there, 256)).any():
                            die(f"{path.name}: {m.name} is not the download's")
                        ends += 1
    print(f"{out} is right: its tensors, its experts' places, and {ends} ends of their words")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="the download")
    parser.add_argument("--out", type=Path, help="a new folder")
    parser.add_argument("--rank", metavar="R/N", help="write only rank R's part for N Macs")
    parser.add_argument("--experts", choices=["halves", "whole"], default="halves", help="how --rank divides the experts")
    parser.add_argument("--placement", type=Path, help="which rank has each whole expert, instead of e %% N")
    parser.add_argument("--check", type=Path, metavar="FOLDER", help="write nothing; check this folder")
    parser.add_argument("--layers", type=int, help="keep only the first N decoder layers")
    parser.add_argument("--no-down", action="store_true", help="with --experts whole: leave out the TFP6 second products, for ERGO_SPARSE_DOWN")
    parser.add_argument("--trunk", choices=["stored", "8bit"], default="8bit")
    parser.add_argument("--dry-run", action="store_true", help="check the headers, print the sizes and write nothing")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.check and not args.out:
        parser.error("--out is required unless --dry-run or --check")
    rank = None
    if args.rank:
        m = re.fullmatch(r"(\d+)/(\d+)", args.rank)
        rank = (int(m[1]), int(m[2])) if m else (0, 0)
        if not 0 <= rank[0] < rank[1] or rank[1] < 2:
            parser.error("--rank takes R/N with R below N, such as 0/2")
    if args.placement and (args.experts != "whole" or not rank) or args.no_down and args.experts != "whole":
        parser.error("--placement needs --experts whole and --rank, and --no-down needs --experts whole")

    config = json.loads((args.input / "config.json").read_text())
    if config.get("model_type") != "ergo":
        die(f"model_type is {config.get('model_type')!r}, expected 'ergo'")
    config.pop("quantization_config", None)  # Amazon's, or the experts', which the tensors' names say
    layers = args.layers or config["num_hidden_layers"]
    if not config["num_dense_blocks"] < layers <= config["num_hidden_layers"]:
        die(f"--layers must be {config['num_dense_blocks'] + 1}..{config['num_hidden_layers']}")
    opts = prune_hf.Options(config, args.trunk == "8bit", rank)
    opts.no_down = args.no_down
    placement = load_placement(args.placement, config, layers, opts.ranks) if args.experts == "whole" else None
    files = plan(args.input, config, layers, opts, placement)
    new = opts.new_config(config["num_experts"], layers)
    if placement:
        new["tfq_placement"] = hashlib.sha256(json.dumps(placement).encode()).hexdigest()
    if args.check:
        return check(args.input, files, args.check, new)
    total = report(files, opts)
    if args.dry_run:
        return
    out = args.out
    if out.exists() and any(out.iterdir()):
        die(f"{out}: the output folder must be new or empty")
    parent = next(p for p in (out.resolve(), *out.resolve().parents) if p.exists())
    free = shutil.disk_usage(parent).free
    if free < total + (2 << 30):
        die(f"{parent}: needs {prune_hf.gib(total + (2 << 30))} free, has {prune_hf.gib(free)}")
    out.mkdir(parents=True, exist_ok=True)
    write(args.input, files, out, new)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
