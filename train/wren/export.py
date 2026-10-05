"""Export a checkpoint to ONNX for the Rust engine and the browser.

Usage: python -m wren.export <model.pt> <model.onnx> [--fp16 | --int8]
Inputs: pieces int64 (B, 64), meta int64 (B, 2). Outputs: policy float32 (B, 4168), value float32 (B,) as a logit.
With --fp16 the weights and arithmetic are half precision while inputs and outputs keep the same types.
With --int8 the weights are quantized to 8 bits, for the browser's CPU workers.
"""

import argparse
import os
import tempfile

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from wren.model import Wren, load


class Float32Outputs(nn.Module):
    def __init__(self, model: Wren):
        super().__init__()
        self.model = model

    def forward(self, pieces: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        policy, value = self.model(pieces, meta)
        return policy.float(), value.float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--int8", action="store_true")
    opts = parser.parse_args()
    device = "cuda" if opts.fp16 else "cpu"
    model = load(opts.src, device)
    if opts.fp16:
        model = model.half()
    pieces = torch.zeros(1, 64, dtype=torch.long, device=device)
    meta = torch.tensor([[15, 64]], dtype=torch.long, device=device)
    dst = tempfile.mktemp(suffix=".onnx") if opts.int8 else opts.dst
    torch.onnx.export(
        Float32Outputs(model), (pieces, meta), dst,
        input_names=["pieces", "meta"], output_names=["policy", "value"],
        dynamic_axes={"pieces": {0: "batch"}, "meta": {0: "batch"}, "policy": {0: "batch"}, "value": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    if opts.int8:
        quantize_dynamic(dst, opts.dst, weight_type=QuantType.QInt8)
        os.remove(dst)
    print(f"exported {opts.dst}")


if __name__ == "__main__":
    main()
