"""Export a checkpoint as flat half precision weights for the browser's WebGPU network.

Usage: python -m wren.export_web <model.pt> <weights.bin>

Layout: a header of 8 little endian uint32 (magic, dim, layers, heads, ffn, then zeros), then
float16 tensors in the order of `tensors()`. Linear weights are stored transposed as (in, out).
Each tensor is padded to a multiple of 64 values so every tensor starts 256 byte aligned once
the browser expands it to float32, which WebGPU needs for storage buffer binding offsets.
"""

import sys

import numpy as np
import torch

from wren.model import Wren, load

MAGIC = 0x4E455257  # "WREN"
ALIGN = 64


def tensors(model: Wren) -> list[torch.Tensor]:
    def linear(layer: torch.nn.Linear) -> list[torch.Tensor]:
        return [layer.weight.T, layer.bias]

    out = [model.piece.weight, model.square, model.ep.weight, *linear(model.castling)]
    for block in model.blocks:
        out += [block.norm1.weight, block.norm1.bias, *linear(block.qkv), *linear(block.proj)]
        out += [block.norm2.weight, block.norm2.bias, *linear(block.ff1), *linear(block.ff2)]
    out += [model.norm.weight, model.norm.bias]
    out += [torch.cat([model.query.weight.T, model.key.weight.T], dim=1), torch.cat([model.query.bias, model.key.bias])]
    out += [*linear(model.promo), *linear(model.value[0]), *linear(model.value[2])]
    return out


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    model = load(src)
    cfg = model.cfg
    header = np.array([MAGIC, cfg.dim, cfg.layers, cfg.heads, cfg.ffn, 0, 0, 0], dtype="<u4")
    parts = [header.tobytes()]
    count = 0
    with torch.no_grad():
        for tensor in tensors(model):
            flat = tensor.detach().float().contiguous().flatten().numpy()
            padded = np.zeros(-(-flat.size // ALIGN) * ALIGN, dtype="<f2")
            padded[: flat.size] = flat
            parts.append(padded.tobytes())
            count += flat.size
    with open(dst, "wb") as f:
        f.write(b"".join(parts))
    print(f"exported {dst}: {count} weights")


if __name__ == "__main__":
    main()
