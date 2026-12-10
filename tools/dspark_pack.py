"""Pack the local Amazon Ergo DSpark checkpoint for rank zero of mlx-serve.

Rank zero reuses its Ergo embedding. Its draft-only head comes from the whole,
unsplit Ergo checkpoint. The other rank needs no sidecar. Keep the sidecar
outside both tensor-parallel model folders so it stays out of their identity.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from prune_hf import DTYPE_BYTES, read_header, to_bf16, to_f32

GROUP = 64
TILE_ROWS = 256


def affine(weight, bits):
    groups = weight.reshape(len(weight), -1, GROUP)
    bias = to_bf16(groups.min(-1))
    lo = to_f32(bias, "BF16")
    limit = (1 << bits) - 1
    step = np.maximum((groups.max(-1) - lo) / limit, np.float32(1e-12))
    raw = step.view('<u4')
    scales = ((raw >> 16) + ((raw & 0xffff) != 0)).astype('<u2')
    scale = to_f32(scales, "BF16")
    codes = np.clip(np.rint((groups - lo[..., None]) / scale[..., None]), 0, limit).astype('<u4')
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype='<u4') * bits
    words = np.bitwise_or.reduce(codes.reshape(len(weight), -1, per_word) << shifts, axis=-1)
    return words, scales, bias


def unpack(words, scales, biases, bits):
    shifts = np.arange(32 // bits, dtype='<u4') * bits
    codes = ((words[..., None] >> shifts) & ((1 << bits) - 1)).reshape(len(words), -1, GROUP)
    value = codes * to_f32(scales, "BF16")[..., None] + to_f32(biases, "BF16")[..., None]
    return value.reshape(len(words), -1).astype(np.float32)


class Source:
    def __init__(self, folder):
        self.config = json.loads((folder / "config.json").read_text())
        self.tensors = {}
        for shard in sorted(folder.glob("*.safetensors")):
            _, entries, start = read_header(shard)
            for name, entry in entries.items():
                if name in self.tensors:
                    raise ValueError(f"duplicate tensor {name}")
                self.tensors[name] = shard, entry, start + entry["data_offsets"][0]

    def info(self, name):
        return self.tensors[name][1]

    def data(self, name):
        shard, entry, offset = self.tensors[name]
        dtype = {"F32": '<f4', "BF16": '<u2'}[entry["dtype"]]
        return np.memmap(shard, dtype=dtype, mode='r', offset=offset, shape=tuple(entry["shape"]))


def dspark_geometry(cfg):
    h, heads, kv, dim, inter, layers, vocab, rank = (cfg[k] for k in (
        "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
        "num_hidden_layers", "draft_vocab_size", "markov_rank"))
    dflash = cfg["dflash_config"]
    yield "fc.weight", [h, h * len(dflash["target_layer_ids"])], True
    yield "hidden_norm.weight", [h], False
    yield "norm.weight", [h], False
    for i in range(layers):
        for name, shape in (
            ("input_layernorm", [h]), ("post_attention_layernorm", [h]),
            ("self_attn.q_norm", [dim]), ("self_attn.k_norm", [dim]),
            ("self_attn.q_proj", [heads * dim, h]), ("self_attn.k_proj", [kv * dim, h]),
            ("self_attn.v_proj", [kv * dim, h]), ("self_attn.o_proj", [h, heads * dim]),
            ("mlp.gate_proj", [inter, h]), ("mlp.up_proj", [inter, h]), ("mlp.down_proj", [h, inter]),
        ):
            yield f"layers.{i}.{name}.weight", shape, len(shape) == 2
    yield "markov_head.markov_w1.weight", [vocab, rank], False
    yield "markov_head.markov_w2.weight", [vocab, rank], True
    yield "confidence_head.proj.weight", [1, h + rank], False
    yield "confidence_head.proj.bias", [1], False


def validate_config(cfg, target):
    dflash = cfg["dflash_config"]
    ids = dflash["target_layer_ids"]
    if (target["model_type"] != "ergo" or cfg["hidden_size"] != target["hidden_size"]
            or cfg["draft_vocab_size"] != target["vocab_size"]
            or not ids or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= target["num_hidden_layers"]
            or not 2 <= cfg["block_size"] <= min(8, cfg["sliding_window"])
            or not 0 <= dflash["mask_token_id"] < target["vocab_size"]
            or dflash["projector_type"] != "dspark" or cfg["markov_head_type"] != "vanilla"
            or not cfg["confidence_head_with_markov"] or not cfg["enable_confidence_head"]
            or cfg.get("attention_bias") or cfg["hidden_act"] != "silu"
            or cfg["layer_types"] != ["sliding_attention"] * cfg["num_hidden_layers"]):
        raise ValueError("unsupported Ergo DSpark config or target geometry")


def pack(draft_dir, target_dir, out, bits=4, head_bits=4):
    draft, target = Source(draft_dir), Source(target_dir)
    cfg = draft.config
    validate_config(cfg, target.config)
    geometry = list(dspark_geometry(cfg))
    if set(draft.tensors) != {name for name, _, _ in geometry}:
        raise ValueError("unexpected or missing DSpark tensors")
    sources = [(draft, name, name, shape, bits if quant else 0) for name, shape, quant in geometry]
    sources.append((target, "output.weight", "lm_head.weight", [cfg["draft_vocab_size"], cfg["hidden_size"]], head_bits))
    header = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for src, key, name, shape, width in sources:
        entry = src.info(key)
        if entry["shape"] != shape or entry["dtype"] not in ("BF16", "F32"):
            raise ValueError(f"{key}: need dense {shape}, got {entry}")
        outputs = [(name, entry["dtype"], shape)]
        if width:
            rows, cols = shape
            if cols % GROUP:
                raise ValueError(f"{key}: {cols} columns must be divisible by {GROUP}")
            base = name.removesuffix(".weight")
            outputs = [(name, "U32", [rows, cols * width // 32]),
                       (base + ".scales", "BF16", [rows, cols // GROUP]),
                       (base + ".biases", "BF16", [rows, cols // GROUP])]
        for tensor, dtype, dims in outputs:
            size = int(np.prod(dims)) * DTYPE_BYTES[dtype]
            header[tensor] = {"dtype": dtype, "shape": dims, "data_offsets": [offset, offset + size]}
            offset += size
    print(f"rank 0: {offset:,} tensor bytes ({offset / 2**30:.3f} GiB); rank 1: 0")
    if out is None:
        return
    out.mkdir()
    cfg = {**cfg, "model_type": "ergo_dspark_assistant", "ergo_dspark": True, "has_own_lm_head": True,
           "rope_is_neox_style": True,
           # A row that sees the masks after it guesses worse: 77% of first drafts kept, not 90%, with seven of them (2026-12-07).
           "is_causal": True,
           # Amazon counts Ergo's layers from zero, and the server from one.
           "dflash_config": {**cfg["dflash_config"], "target_layer_ids": [i + 1 for i in cfg["dflash_config"]["target_layer_ids"]]},
           # Drafting over the last 4,096 tokens keeps as many drafts as over 32,768, in half the time in a long conversation.
           "sliding_window": 4096,
           "quantization": {"bits": bits, "group_size": GROUP}}
    encoded = json.dumps(header, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    start = 8 + len(encoded)
    with (out / 'model.safetensors').open('xb') as f:
        f.write(struct.pack('<Q', len(encoded)) + encoded)
        f.truncate(start + offset)
        for src, key, name, shape, width in sources:
            data = src.data(key)
            names = [name]
            if width:
                base = name.removesuffix('.weight')
                names += [base + '.scales', base + '.biases']
            for row in range(0, shape[0], TILE_ROWS):
                tile = data[row:row + TILE_ROWS]
                chunks = affine(to_f32(tile, src.info(key)["dtype"]), width) if width else (tile,)
                for dst, chunk in zip(names, chunks, strict=True):
                    lo = header[dst]["data_offsets"][0]
                    f.seek(start + lo + row * chunk[0].nbytes)
                    f.write(chunk.tobytes())
    (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', required=True, type=Path, help='local Amazon Ergo DSpark download')
    parser.add_argument('--ergo', required=True, type=Path, help='local unsplit Ergo with a dense output.weight')
    parser.add_argument('--out', type=Path, help='new directory; omit to print the size only')
    parser.add_argument('--bits', choices=(4, 8), type=int, default=4)
    parser.add_argument('--head-bits', choices=(4, 8), type=int, default=4)
    args = parser.parse_args()
    try:
        pack(args.draft, args.ergo, args.out, args.bits, args.head_bits)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f'dspark_pack: {exc}\n')


if __name__ == '__main__':
    main()
