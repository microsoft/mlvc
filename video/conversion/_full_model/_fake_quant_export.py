# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Export W8A8 residual-span fake quantization (``src/models/fake_quant.py``) to int8 QDQ ops and folded int8 weights.

Replaces each ``ResidualSpanBlock`` with ``Int8SpanBlock`` on trunk ``u = D^-1 R x``, folding ``R``, ``D``, ``s_f``,
and residual alphas into int8 conv weights and leaving only the span exit ``R^T D`` as an FP16 1x1 conv.
"""

import torch
import torch.nn.functional as F
from torch import nn

from src.models.dmc_6.layers import ActivationChunkAdd, ChunkMode
from src.models.fake_quant import _EPS, ActFakeQuant, QuantConv2d, ResidualSpanBlock


class QuantDequant(nn.Module):
    def __init__(self, quant: ActFakeQuant):
        super().__init__()
        if not bool(quant.calibrated):
            raise ValueError("Cannot export an uncalibrated activation quantizer (float checkpoint?)")
        self.scale = float(quant.scale.detach().abs().clamp_min(_EPS))

    def extra_repr(self) -> str:
        return f"scale={self.scale}"

    def forward(self, x):
        return torch.dequantize(torch.quantize_per_tensor(x, self.scale, 0, torch.qint8))


class Int8Conv2d(nn.Module):
    """Conv with per-output-channel symmetric int8 weights and optional quantize/dequantize at its input and output."""

    weight: torch.Tensor
    weight_scales: torch.Tensor
    weight_zero_points: torch.Tensor

    def __init__(
        self,
        conv: QuantConv2d,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        input_quant: ActFakeQuant | None,
        output_quant: ActFakeQuant | None,
    ):
        super().__init__()
        weight = weight.detach().float()
        scales = (weight.abs().flatten(1).amax(dim=1) / 127).clamp_min(_EPS)
        self.register_buffer("weight", weight.clone())
        self.register_buffer("weight_scales", scales.double())
        self.register_buffer("weight_zero_points", torch.zeros_like(scales, dtype=torch.long))
        self.bias = None if bias is None else nn.Parameter(bias.detach().float().clone())
        self.stride, self.padding, self.dilation, self.groups = conv.stride, conv.padding, conv.dilation, conv.groups
        self.input_quant = QuantDequant(input_quant) if input_quant is not None else None
        self.output_quant = QuantDequant(output_quant) if output_quant is not None else None

    def forward(self, x):
        if self.input_quant is not None:
            x = self.input_quant(x)
        if torch.onnx.is_in_onnx_export():
            # torch.onnx cannot export quantize_per_channel; this exports as QuantizeLinear -> DequantizeLinear
            weight = torch.fake_quantize_per_channel_affine(
                self.weight, self.weight_scales.float(), self.weight_zero_points.int(), 0, -128, 127
            )
        else:
            weight = torch.dequantize(
                torch.quantize_per_channel(self.weight, self.weight_scales, self.weight_zero_points, 0, torch.qint8)
            )
        x = F.conv2d(x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.output_quant is not None:
            x = self.output_quant(x)
        return x


class Int8GatedConv2d(nn.Module):
    """A gated FFN conv with separate gate/value output quantizers, split into a gate conv and a value conv."""

    def __init__(self, conv: QuantConv2d, weight: torch.Tensor, bias: torch.Tensor | None, gated: nn.Module):
        super().__init__()
        if (
            not isinstance(gated, ActivationChunkAdd)
            or gated.chunk_mode != ChunkMode.GATED
            or gated.gate_activation is None
        ):
            raise ValueError("a split_output QuantConv2d must be followed by a gated ActivationChunkAdd")
        half = conv.out_channels // 2
        self.input_quant = QuantDequant(conv.input_quant) if conv.input_quant is not None else None
        self.gate = Int8Conv2d(conv, weight[:half], None if bias is None else bias[:half], None, conv.output_quant)
        self.value = Int8Conv2d(
            conv, weight[half:], None if bias is None else bias[half:], None, conv.output_value_quant
        )
        self.gate_activation = gated.gate_activation

    def forward(self, x):
        if self.input_quant is not None:
            x = self.input_quant(x)
        # value first: ANE miscomputes clip(gate) * value when fused with the next quantizer
        return self.value(x) * self.gate_activation(self.gate(x))


def _export_branch(
    branch: nn.Sequential,
    *,
    alpha: torch.Tensor | None,
    d: torch.Tensor | None,
    r: torch.Tensor | None,
    inner_scale: torch.Tensor | None,
) -> nn.Sequential:
    """Mirrors ``fake_quant._branch_update`` in the trunk domain ``u``, where its channel scaling cancels."""
    layers: list[nn.Module] = []
    for i, layer in enumerate(branch):
        prev = branch[i - 1] if i > 0 else None
        if isinstance(prev, QuantConv2d) and prev.output_value_quant is not None:
            continue  # the gated activation, part of the preceding Int8GatedConv2d
        if not isinstance(layer, QuantConv2d):
            layers.append(layer)
            continue
        first, last = i == 0, i == len(branch) - 1
        # the weights as rounded in training (FP32); quantize_per_channel rounds in float64, which changes near-ties
        weight, bias = layer._effective_weight_and_bias(
            quantize_weights=True,
            output_multiplier=alpha if last else None,
            input_channel_scale=d if first else (inner_scale if last else None),
            output_channel_scale=d if last else None,
            input_rotation=r if first else None,
            output_rotation=r if last else None,
            output_value_channel_scale=inner_scale if first else None,
        )
        if layer.output_value_quant is not None:
            layers.append(Int8GatedConv2d(layer, weight, bias, branch[i + 1]))
        else:
            layers.append(Int8Conv2d(layer, weight, bias, layer.input_quant, layer.output_quant))
    return nn.Sequential(*layers)


def _conv1x1(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Conv2d:
    conv = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
    conv.weight.data = weight.float()[:, :, None, None].clone()
    if bias is not None:
        assert conv.bias is not None
        conv.bias.data = bias.float().clone()
    return conv


def _span_transforms(r: torch.Tensor | None, d: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The span entry ``D^-1 R`` and exit ``R^T D`` (float64), or None without rotation and stream scale."""
    ref = r if r is not None else d
    if ref is None:
        return None
    rot = torch.eye(ref.shape[0], dtype=torch.float64) if r is None else r.double()
    scale = torch.ones(ref.shape[0], dtype=torch.float64) if d is None else d.double()
    return rot / scale[:, None], rot.T * scale[None, :]


class Int8SpanBlock(nn.Module):
    """A ``ResidualSpanBlock`` on the int8 trunk ``u = D^-1 R x``; ``forward`` takes and returns ``u`` inside a span."""

    def __init__(self, block: ResidualSpanBlock, first: ResidualSpanBlock):
        """``first`` is the first block of the span, which holds the span's ``R`` and ``D``."""
        super().__init__()
        d, r = first.span_stream_scale(), first.span_rotation()
        transforms = _span_transforms(r, d)
        self.entry = block.adaptor if block.span_first else None
        if block.span_first and transforms is not None:
            # the span entry D^-1 R folds into the span's 1x1 adaptor conv (or becomes one)
            m, adaptor = transforms[0], block.adaptor
            weight = m if adaptor is None else m @ adaptor.weight.double()[:, :, 0, 0]
            bias = None if adaptor is None or adaptor.bias is None else m @ adaptor.bias.double()
            self.entry = _conv1x1(weight, bias)
        self.entry_quant = QuantDequant(block.entry_quant) if block.entry_quant is not None else None
        self.dc = _export_branch(block.dc, alpha=block.alpha1, d=d, r=r, inner_scale=None)
        self.dc_stream_quant = QuantDequant(block.dc_stream_quant)
        self.ffn = _export_branch(block.ffn, alpha=block.alpha2, d=d, r=r, inner_scale=block.ffn_scale())
        self.ffn_stream_quant = QuantDequant(block.ffn_stream_quant) if block.ffn_stream_quant is not None else None
        self.exit = _conv1x1(transforms[1]) if block.span_last and transforms is not None else None

    def forward(self, x, q_index=None):
        if self.entry is not None:
            x = self.entry(x)
        if self.entry_quant is not None:
            x = self.entry_quant(x)
        x = self.dc_stream_quant(x + self.dc(x))
        x = x + self.ffn(x)
        if self.ffn_stream_quant is not None:
            return self.ffn_stream_quant(x)
        return x if self.exit is None else self.exit(x)


@torch.no_grad()
def export_fake_quant(model: nn.Module) -> int:
    """Replaces all ``ResidualSpanBlock`` modules in place; returns the number of exported activation quantizers."""
    count = sum(1 for m in model.modules() if isinstance(m, ActFakeQuant))
    blocks = [(name, m) for name, m in model.named_modules() if isinstance(m, ResidualSpanBlock)]
    first = {b.span: b for _, b in blocks if b.span_first}
    for name, block in blocks:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, Int8SpanBlock(block, first[block.span]))

    leftover = [name for name, m in model.named_modules() if isinstance(m, (QuantConv2d, ActFakeQuant))]
    if leftover:
        raise ValueError(f"fake quantization modules outside residual spans cannot be exported: {leftover}")
    return count
