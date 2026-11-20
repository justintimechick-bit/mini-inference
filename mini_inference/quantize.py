"""Quantization: lower the precision of select pieces of the model.   [Exercise R3]

We do *weight-only int8*: each nn.Linear weight is stored as int8 plus one
float scale per output row. Embeddings and LayerNorms stay in fp32 (that's the
"select pieces" part).

On a laptop CPU this mostly saves MEMORY, not time: dequantizing on the fly in
Python is slower than a plain fp32 matmul. On GPUs, fused low-precision kernels
turn the memory savings into speed, because decode is memory-bandwidth bound.
That gap is itself a lesson: runtime gains need software AND hardware support.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def weight_bytes(model: nn.Module) -> int:
    """Bytes used by parameters + buffers (where int8 weights will live)."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return total


class Int8Linear(nn.Module):
    """Drop-in replacement for a bias-free nn.Linear with int8 weights.

    TODO(R3):
      __init__: compute a per-output-row scale so the row's max |w| maps to 127,
                store round(w / scale) as int8 in a buffer, and the scale in a buffer.
                Use self.register_buffer(...) so weight_bytes() counts them and
                the original fp32 weight is NOT kept.
      forward:  dequantize (int8 -> float * scale) and do the matmul.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        assert linear.bias is None, "this toy only handles bias-free Linear layers"
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        raise NotImplementedError("R3: implement Int8Linear.__init__ (see EXERCISES.md)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("R3: implement Int8Linear.forward (see EXERCISES.md)")


def quantize_model_int8(model: nn.Module) -> nn.Module:
    """Replace every nn.Linear in the model with an Int8Linear, in place."""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            setattr(model, name, Int8Linear(child))
        else:
            quantize_model_int8(child)
    return model
