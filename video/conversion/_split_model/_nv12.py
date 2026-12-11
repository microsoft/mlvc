# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from .._full_model import BaseFullModel

_NV12_ZERO_POINT = 128.0
_NV12_SCALE = 255.0
_NV12_OFFSET = _NV12_ZERO_POINT / _NV12_SCALE


def _build_conv2d(conv: nn.Conv2d, weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Conv2d:
    assert isinstance(conv.padding, tuple) and len(conv.padding) == 2
    new_conv = nn.Conv2d(
        in_channels=weight.shape[1],
        out_channels=weight.shape[0],
        kernel_size=(conv.kernel_size[0], conv.kernel_size[1]),
        stride=(conv.stride[0], conv.stride[1]),
        padding=(conv.padding[0], conv.padding[1]),
        dilation=(conv.dilation[0], conv.dilation[1]),
        bias=bias is not None,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        new_conv.weight.copy_(weight.to(conv.weight.dtype))
        if bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(bias.to(new_conv.bias.dtype))
    return new_conv


def _fold_yuv444_axis_to_nv12(
    tensor: torch.Tensor,
    dim: int,
    blocksize: int,
    *,
    reduce: Literal["sum", "mean"],
) -> torch.Tensor:
    """Fold a `(3 * bs * bs)` pixel-shuffled YUV444 axis into `(3 * bs * bs // 2)` NV12 channels."""
    t = tensor.detach().to(torch.float64).movedim(dim, 0)
    tail = t.shape[1:]
    uv_bs = blocksize // 2
    t = t.reshape(3, blocksize, blocksize, *tail)
    y = t[0].reshape(blocksize * blocksize, *tail)
    uv_2x2 = t[1:].reshape(2, uv_bs, 2, uv_bs, 2, *tail)
    uv_reduced = uv_2x2.sum(dim=(2, 4)) if reduce == "sum" else uv_2x2.mean(dim=(2, 4))
    uv = uv_reduced.reshape(2 * uv_bs * uv_bs, *tail)
    return torch.cat((y, uv), dim=0).movedim(0, dim)


def validate_nv12_model(model: BaseFullModel) -> None:
    if model.model_params.pixel_range != 1.0:
        raise ValueError("NV12 image format requires pixel_range == 1.0")
    if getattr(model, "input_offset", None):
        raise ValueError("NV12 image format requires fused input_offset")


class Nv12EncoderStem(nn.Module):
    """Folds YUV420->YUV444 nearest upsampling + pixel_unshuffle + conv1 for packed NV12 uint8 input."""

    def __init__(self, conv: nn.Conv2d, blocksize: int, height: int, width: int):
        super().__init__()
        if (
            conv.groups != 1
            or conv.padding != (0, 0)
            or blocksize % 2 != 0
            or conv.in_channels != 3 * blocksize * blocksize
        ):
            raise ValueError(
                f"Unsupported encoder conv1 for NV12 folding: in_ch={conv.in_channels}, "
                f"groups={conv.groups}, padding={conv.padding}"
            )
        w_out = _fold_yuv444_axis_to_nv12(conv.weight, dim=1, blocksize=blocksize, reduce="sum")
        # Center input around 128/255 in FP64 so neutral chroma sits at 0.0 and conv1/fused biases stay small in FP16
        b_base = (
            conv.bias.detach().to(torch.float64)
            if conv.bias is not None
            else torch.zeros(w_out.shape[0], dtype=torch.float64)
        )
        b_out = b_base + w_out.sum(dim=(1, 2, 3)) * _NV12_OFFSET
        self.conv = _build_conv2d(conv, w_out, b_out)
        self.blocksize = blocksize
        self.height = height
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = (x.to(self.conv.weight.dtype) - _NV12_ZERO_POINT) * (1.0 / _NV12_SCALE)
        y_plane, uv_flat = torch.split(xf, [self.height, self.height // 2], dim=2)
        y_unshuf = F.pixel_unshuffle(y_plane, self.blocksize)
        uv_nchw = uv_flat.reshape(1, self.height // 2, self.width // 2, 2).permute(0, 3, 1, 2)
        uv_unshuf = F.pixel_unshuffle(uv_nchw, self.blocksize // 2)
        return self.conv(torch.cat((y_unshuf, uv_unshuf), dim=1))


class Nv12ReconHead(nn.Module):
    """Folds ReconGeneration.head + pixel_shuffle + YUV444->YUV420 2x2 average + uint8 quantization for NV12."""

    def __init__(self, head: nn.Conv2d, blocksize: int, height: int, width: int):
        super().__init__()
        if (
            head.groups != 1
            or head.bias is None
            or blocksize % 2 != 0
            or head.out_channels != 3 * blocksize * blocksize
        ):
            raise ValueError(
                f"Unsupported decoder head for NV12 folding: out_ch={head.out_channels}, groups={head.groups}"
            )
        # Keep weights unscaled (centered at -128/255) to preserve FP16 precision across all EPs
        w_out = _fold_yuv444_axis_to_nv12(head.weight, dim=0, blocksize=blocksize, reduce="mean")
        b_out = _fold_yuv444_axis_to_nv12(head.bias, dim=0, blocksize=blocksize, reduce="mean") - _NV12_OFFSET
        y_ch = blocksize * blocksize
        self.y_head = _build_conv2d(head, w_out[:y_ch], b_out[:y_ch])
        self.uv_head = _build_conv2d(head, w_out[y_ch:], b_out[y_ch:])
        self.blocksize = blocksize
        self.height = height
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_plane = F.pixel_shuffle(self.y_head(x), self.blocksize)
        uv = F.pixel_shuffle(self.uv_head(x), self.blocksize // 2)
        uv_rows = uv.permute(0, 2, 3, 1).reshape(1, 1, self.height // 2, self.width)
        nv12 = torch.cat((y_plane, uv_rows), dim=2)
        return torch.clamp(torch.round(nv12 * _NV12_SCALE + _NV12_ZERO_POINT), 0.0, _NV12_SCALE).to(torch.uint8)
