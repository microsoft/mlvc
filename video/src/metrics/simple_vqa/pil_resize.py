# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Pillow 13's 8-bit BILINEAR resize (libImaging/Resample.c) for CHW uint8 tensors on any device, bit-identical to
Pillow. torchvision's antialiased resize differs by up to one uint8 level, which raised SimpleVQA scores by 0.032 on
average (BD-rate -4.7%) on a 540p codec benchmark.
"""

import functools
import math

import numpy as np
import torch

PRECISION_BITS = 32 - 8 - 2


@functools.lru_cache(maxsize=64)
def _coefficients(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Pillow's precompute_coeffs + normalize_coeffs_8bpc: the source index and 22-bit weight of each tap."""
    scale = float(in_size) / out_size
    filterscale = max(scale, 1.0)
    support = 1.0 * filterscale
    ksize = math.ceil(support) * 2 + 1
    inv_filterscale = 1.0 / filterscale
    index = np.zeros((out_size, ksize), dtype=np.int64)
    weight = np.zeros((out_size, ksize), dtype=np.int32)
    used = 1
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        taps = []
        total = 0.0
        for x in range(xmax):
            w = abs((x + xmin - center + 0.5) * inv_filterscale)
            w = 1.0 - w if w < 1.0 else 0.0
            taps.append(w)
            total += w  # in order, as in C (sum() is compensated since Python 3.12)
        if total != 0.0:
            taps = [w / total for w in taps]
        index[xx, :xmax] = np.arange(xmin, xmin + xmax)
        index[xx, xmax:] = xmin
        weight[xx, :xmax] = [int(0.5 + w * (1 << PRECISION_BITS)) for w in taps]
        used = max(used, xmax)
    # drop the taps that are 0 for every output
    return np.ascontiguousarray(index[:, :used]), np.ascontiguousarray(weight[:, :used])


@functools.lru_cache(maxsize=64)
def _device_coefficients(in_size: int, out_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    index, weight = _coefficients(in_size, out_size)
    return torch.from_numpy(index).to(device), torch.from_numpy(weight).to(device)


def _resample_last_axis(image: torch.Tensor, out_size: int) -> torch.Tensor:
    """One Pillow pass along the last axis of a uint8 tensor."""
    index, weight = _device_coefficients(image.shape[-1], out_size, image.device)
    products = image.to(torch.int32)[..., index] * weight  # [..., out_size, taps]
    # int32 as in C; no overflow, since the weights are >= 0 and sum to about 2**22
    acc = products.sum(-1, dtype=torch.int32) + (1 << (PRECISION_BITS - 1))
    return (acc >> PRECISION_BITS).clamp_(0, 255).to(torch.uint8)


def pil_bilinear_resize(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize a [..., H, W] uint8 tensor to [..., height, width] exactly like Pillow's BILINEAR resize."""
    if image.dtype != torch.uint8:
        raise ValueError(f"pil_bilinear_resize expects uint8 images, got {image.dtype}")
    in_height, in_width = image.shape[-2:]
    horizontal_first = not (in_height - height > 0 and in_height - height > (in_width - width) * 2)

    def horizontal(x):
        return _resample_last_axis(x, width) if width != in_width else x

    def vertical(x):
        return _resample_last_axis(x.transpose(-1, -2), height).transpose(-1, -2) if height != in_height else x

    return vertical(horizontal(image)) if horizontal_first else horizontal(vertical(image))


class PILBilinearResize:
    """torchvision.transforms.Resize(size) with Pillow's resampling, for CHW uint8 tensors."""

    def __init__(self, size: int | list[int] | tuple[int, int]):
        self.size = size

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        if isinstance(self.size, int) or len(self.size) == 1:
            short = self.size if isinstance(self.size, int) else self.size[0]
            # torchvision's _compute_resized_output_size: the longer side is truncated
            if width <= height:
                new_width, new_height = short, int(short * height / width)
            else:
                new_width, new_height = int(short * width / height), short
        else:
            new_height, new_width = self.size
        if (new_height, new_width) == (height, width):
            return image
        return pil_bilinear_resize(image, new_height, new_width)
