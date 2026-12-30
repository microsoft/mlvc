# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal, overload

import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from torch import Tensor

YCBCR_WEIGHTS = {
    # Spec: (K_r, K_g, K_b) with K_g = 1 - K_r - K_b
    "ITU-R_BT.709": (0.2126, 0.7152, 0.0722)
}


def rgb_to_ycbcr420(rgb, *, color_range: Literal["full", "limited"] = "full"):
    """
    input is 3xhxw RGB float numpy array, in the range of [0, 1]
    output is y: 1xhxw, uv: 2x(h/2)x(w/2), in the range of [0, 1]
    color_range: full range (legacy chroma center 0.5) or limited range (16-235 Y, 16-240 chroma)
    """
    c, h, w = rgb.shape
    assert c == 3
    assert h % 2 == 0
    assert w % 2 == 0
    r, g, b = np.split(rgb, 3, axis=0)
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    y = Kr * r + Kg * g + Kb * b
    cb = 0.5 * (b - y) / (1 - Kb) + 0.5
    cr = 0.5 * (r - y) / (1 - Kr) + 0.5

    # to 420
    cb = np.mean(np.reshape(cb, (1, h // 2, 2, w // 2, 2)), axis=(-1, -3))
    cr = np.mean(np.reshape(cr, (1, h // 2, 2, w // 2, 2)), axis=(-1, -3))
    uv = np.concatenate((cb, cr), axis=0)

    y = np.clip(y, 0.0, 1.0)
    uv = np.clip(uv, 0.0, 1.0)
    if color_range == "limited":
        y = (219 * y + 16) / 255
        uv = (224 * (uv - 0.5) + 128) / 255

    return y, uv


def rgb_to_ycbcr444(rgb):
    """
    input is 3xhxw RGB float numpy array, in the range of [0, 1]
    output is y: 1xhxw, uv: 2xhxw, in the range of [0, 1]
    """
    c, _, _ = rgb.shape
    assert c == 3
    r, g, b = np.split(rgb, 3, axis=0)
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    y = Kr * r + Kg * g + Kb * b
    cb = 0.5 * (b - y) / (1 - Kb) + 0.5
    cr = 0.5 * (r - y) / (1 - Kr) + 0.5
    uv = np.concatenate((cb, cr), axis=0)

    y = np.clip(y, 0.0, 1.0)
    uv = np.clip(uv, 0.0, 1.0)

    return y, uv


def ycbcr420_to_rgb(y, uv, order=1, *, color_range: Literal["full", "limited"] = "full"):
    """
    y is 1xhxw Y float numpy array, in the range of [0, 1]
    uv is 2x(h/2)x(w/2) UV float numpy array, in the range of [0, 1]
    order: 0 nearest neighbor, 1: binear (default)
    color_range: full range (legacy chroma center 0.5) or limited range (16-235 Y, 16-240 chroma)
    return value is 3xhxw RGB float numpy array, in the range of [0, 1]
    """
    if color_range == "limited":
        y = (y * 255 - 16) / 219
        uv = (uv * 255 - 128) / 224 + 0.5
    uv = scipy.ndimage.zoom(uv, (1, 2, 2), order=order)
    cb = uv[0:1, :, :]
    cr = uv[1:2, :, :]
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    r = y + (2 - 2 * Kr) * (cr - 0.5)
    b = y + (2 - 2 * Kb) * (cb - 0.5)
    g = (y - Kr * r - Kb * b) / Kg
    rgb = np.concatenate((r, g, b), axis=0)
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def ycbcr444_to_rgb(y, uv):
    """
    y is 1xhxw Y float numpy array, in the range of [0, 1]
    uv is 2xhxw UV float numpy array, in the range of [0, 1]
    return value is 3xhxw RGB float numpy array, in the range of [0, 1]
    """
    cb = uv[0:1, :, :]
    cr = uv[1:2, :, :]
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    r = y + (2 - 2 * Kr) * (cr - 0.5)
    b = y + (2 - 2 * Kb) * (cb - 0.5)
    g = (y - Kr * r - Kb * b) / Kg
    rgb = np.concatenate((r, g, b), axis=0)
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def ycbcr420_to_444(y, uv, order=0, separate=False):
    """
    y is 1xhxw Y float numpy array, in the range of [0, 1]
    uv is 2x(h/2)x(w/2) UV float numpy array, in the range of [0, 1]
    order: 0 nearest neighbor (default), 1: binear
    return value is 3xhxw YCbCr float numpy array, in the range of [0, 1]
    """
    uv = np.asarray(scipy.ndimage.zoom(uv, (1, 2, 2), order=order))
    if separate:
        return y, uv
    yuv = np.concatenate((y, uv), axis=0)
    return yuv


def ycbcr444_to_420(yuv, uv=None):
    """
    input is 3xhxw YUV float numpy array, in the range of [0, 1]
    output is y: 1xhxw, uv: 2x(h/2)x(w/x), in the range of [0, 1]
    """
    if uv is None:
        c, h, w = yuv.shape
        assert c == 3
        assert h % 2 == 0
        assert w % 2 == 0
        y = yuv[0]
        uv = yuv[1:2]
    else:
        c, h, w = uv.shape
        assert c == 2
        assert h % 2 == 0
        assert w % 2 == 0
        assert (1, h, w) == yuv.shape
        y = yuv

    # to 420
    uv = np.mean(np.reshape(uv, (2, h // 2, 2, w // 2, 2)), axis=(-1, -3))

    y = np.clip(y, 0.0, 1.0)
    uv = np.clip(uv, 0.0, 1.0)

    return y, uv


def rgb_to_ycbcr(rgb):
    """
    input is 3xhxw RGB float numpy array, in the range of [0, 1]
    output is yuv: 3xhxw, in the range of [0, 1]
    """
    c, _h, _w = rgb.shape
    assert c == 3
    r, g, b = np.split(rgb, 3, axis=0)
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    y = Kr * r + Kg * g + Kb * b
    cb = 0.5 * (b - y) / (1 - Kb) + 0.5
    cr = 0.5 * (r - y) / (1 - Kr) + 0.5

    yuv = np.concatenate((y, cb, cr), axis=0)
    yuv = np.clip(yuv, 0.0, 1.0)

    return yuv


def ycbcr_to_rgb(yuv):
    """
    yuv is 3xhxw YCbCr float numpy array, in the range of [0, 1]
    return value is 3xhxw RGB float numpy array, in the range of [0, 1]
    """
    y, cb, cr = np.split(yuv, 3, axis=0)
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    r = y + (2 - 2 * Kr) * (cr - 0.5)
    b = y + (2 - 2 * Kb) * (cb - 0.5)
    g = (y - Kr * r - Kb * b) / Kg
    rgb = np.concatenate((r, g, b), axis=0)
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def _check_input_tensor(tensor: Tensor) -> None:
    if (
        not isinstance(tensor, Tensor)
        or not tensor.is_floating_point()
        or len(tensor.size()) not in (3, 4)
        or not tensor.size(-3) == 3
    ):
        raise ValueError("Expected a 3D or 4D tensor with shape (Nx3xHxW) or (3xHxW) as input")


def rgb2ycbcr(rgb: Tensor) -> Tensor:
    """RGB to YCbCr conversion for torch Tensor.
    Using ITU-R BT.709 coefficients.

    Args:
        rgb (torch.Tensor): 3D or 4D floating point RGB tensor

    Returns:
        ycbcr (torch.Tensor): converted tensor
    """
    _check_input_tensor(rgb)

    r, g, b = rgb.chunk(3, -3)
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    y = Kr * r + Kg * g + Kb * b
    cb = 0.5 * (b - y) / (1 - Kb) + 0.5
    cr = 0.5 * (r - y) / (1 - Kr) + 0.5
    ycbcr = torch.cat((y, cb, cr), dim=-3)
    ycbcr = torch.clamp(ycbcr, 0.0, 1.0)
    return ycbcr


def down_and_upsample(yuv: Tensor) -> Tensor:
    y, u, v = yuv.chunk(3, 1)
    u = F.avg_pool2d(u, kernel_size=2, stride=2)
    u = F.interpolate(u, scale_factor=2, mode="nearest")
    v = F.avg_pool2d(v, kernel_size=2, stride=2)
    v = F.interpolate(v, scale_factor=2, mode="nearest")
    return torch.cat((y, u, v), dim=1)


def ycbcr2rgb(ycbcr: Tensor, *, color_range: Literal["full", "limited"] = "full") -> Tensor:
    """YCbCr to RGB conversion for torch Tensor.
    Using ITU-R BT.709 coefficients.

    Args:
        ycbcr (torch.Tensor): 3D or 4D floating point RGB tensor
        color_range: Full range (legacy chroma center 0.5) or limited range (16-235 Y, 16-240 chroma).

    Returns:
        rgb (torch.Tensor): converted tensor
    """
    _check_input_tensor(ycbcr)

    y, cb, cr = ycbcr.chunk(3, -3)
    if color_range == "limited":
        y = (y - 16 / 255) * (255 / 219)
        cb = (cb - 128 / 255) * (255 / 224)
        cr = (cr - 128 / 255) * (255 / 224)
    else:
        cb = cb - 0.5
        cr = cr - 0.5
    Kr, Kg, Kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    r = y + (2 - 2 * Kr) * cr
    b = y + (2 - 2 * Kb) * cb
    g = (y - Kr * r - Kb * b) / Kg
    rgb = torch.cat((r, g, b), dim=-3)
    rgb = torch.clamp(rgb, 0.0, 1.0)
    return rgb


def yuv_444_to_420(
    yuv: Tensor | tuple[Tensor, Tensor, Tensor],
    mode: str = "avg_pool",
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert a 444 tensor to a 420 representation.

    Args:
        yuv (torch.Tensor or (torch.Tensor, torch.Tensor, torch.Tensor)): 444
            input to be downsampled. Takes either a (Nx3xHxW) tensor or a tuple
            of 3 (Nx1xHxW) tensors.
        mode (str): algorithm used for downsampling: ``'avg_pool'``. Default
            ``'avg_pool'``

    Returns:
        (torch.Tensor, torch.Tensor, torch.Tensor): Converted 420
    """
    if mode not in ("avg_pool",):
        raise ValueError(f'Invalid downsampling mode "{mode}".')

    if mode == "avg_pool":

        def _downsample(tensor):
            return F.avg_pool2d(tensor, kernel_size=2, stride=2)

    if isinstance(yuv, torch.Tensor):
        y, u, v = yuv.chunk(3, 1)
    else:
        y, u, v = yuv

    return (y, _downsample(u), _downsample(v))


@overload
def yuv_420_to_444(
    yuv: tuple[Tensor, Tensor, Tensor],
    mode: str = ...,
    return_tuple: Literal[False] = ...,
) -> Tensor: ...


@overload
def yuv_420_to_444(
    yuv: tuple[Tensor, Tensor, Tensor],
    mode: str = ...,
    return_tuple: Literal[True] = ...,
) -> tuple[Tensor, Tensor, Tensor]: ...


def yuv_420_to_444(
    yuv: tuple[Tensor, Tensor, Tensor],
    mode: str = "bilinear",
    return_tuple: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """Convert a 420 input to a 444 representation.

    Args:
        yuv (torch.Tensor, torch.Tensor, torch.Tensor): 420 input frames in
            (Nx1xHxW) format
        mode (str): algorithm used for upsampling: ``'bilinear'`` |
            ``'nearest'`` Default ``'bilinear'``
        return_tuple (bool): return input as tuple of tensors instead of a
            concatenated tensor, 3 (Nx1xHxW) tensors instead of one (Nx3xHxW)
            tensor (default: False)

    Returns:
        (torch.Tensor or (torch.Tensor, torch.Tensor, torch.Tensor)): Converted
            444
    """
    if len(yuv) != 3 or any(not isinstance(c, torch.Tensor) for c in yuv):
        raise ValueError("Expected a tuple of 3 torch tensors")

    if mode not in ("bilinear", "nearest"):
        raise ValueError(f'Invalid upsampling mode "{mode}".')

    if mode == "bilinear":

        def _upsample(tensor):
            return F.interpolate(tensor, scale_factor=2, mode=mode, align_corners=False)
    else:

        def _upsample(tensor):
            return F.interpolate(tensor, scale_factor=2, mode=mode)

    y, u, v = yuv
    u, v = _upsample(u), _upsample(v)
    if return_tuple:
        return y, u, v
    return torch.cat((y, u, v), dim=1)
