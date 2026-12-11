# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# Portions adapted from AMD FidelityFX FSR 1 (ffx_fsr1.h v1.20210629):
# Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT license (see NOTICE).

from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from .video_writer import VideoWriter

__all__ = ["FSR1_UPSCALERS", "Fsr1Upscaler", "Fsr1Writer"]

FSR1_UPSCALERS = ("fsr1",)

_F32 = torch.float32
_RCAS_LIMIT = 0.25 - 1.0 / 16.0

_BT709_FULL = (
    np.array([[1.0, 0.0, 1.5748], [1.0, -0.187324, -0.468124], [1.0, 1.8556, 0.0]]),
    np.array([0.0, 128.0 / 255.0, 128.0 / 255.0]),
)
# 6-digit BT.709 limited-range YUV-to-RGB shader coefficients.
_BT709_LIMITED = (
    np.array([[1.164383, 0.0, 1.792741], [1.164383, -0.213082, -0.532909], [1.164383, 2.112401, 0.0]]),
    np.array([0.062745, 0.501960, 0.501960]),
)


def _prx_lo_rcp(a: torch.Tensor) -> torch.Tensor:
    return (0x7EF07EBB - a.view(torch.int32)).view(_F32)


def _prx_lo_rsq(a: torch.Tensor) -> torch.Tensor:
    return (0x5F347D74 - (a.view(torch.int32) >> 1)).view(_F32)


def _prx_med_rcp(a: torch.Tensor) -> torch.Tensor:
    b = (0x7EF19FFF - a.view(torch.int32)).view(_F32)
    return b * (-b * a + 2.0)


def _f32(x: float) -> float:
    return float(np.float32(x))


def _div255(k: torch.Tensor) -> torch.Tensor:
    # Tensor division preserves CPU/CUDA rounding.
    return k / k.new_full((), 255.0)


def _rcp(a: torch.Tensor) -> torch.Tensor:
    return a.new_ones(()) / a


def _quantize8(x: torch.Tensor) -> torch.Tensor:
    return _div255(torch.round(x.clamp(0.0, 1.0) * 255.0))


def _upsample2x(c: torch.Tensor, dim: int) -> torch.Tensor:
    """2x linear upsampling at x / 2 - 0.25, with clamped edges."""
    n = c.shape[dim]
    prev = torch.cat((c.narrow(dim, 0, 1), c.narrow(dim, 0, n - 1)), dim)
    next_ = torch.cat((c.narrow(dim, 1, n - 1), c.narrow(dim, n - 1, 1)), dim)
    even = prev * 0.25 + c * 0.75
    odd = c * 0.75 + next_ * 0.25
    even.narrow(dim, 0, 1).copy_(c.narrow(dim, 0, 1))
    odd.narrow(dim, n - 1, 1).copy_(c.narrow(dim, n - 1, 1))
    return torch.stack((even, odd), dim + 1).flatten(dim, dim + 1)


class Fsr1Upscaler:
    """AMD FidelityFX FSR1 (ffx_fsr1.h v1.20210629) on I420 tensors in [0, 1]."""

    def __init__(self, name: str = "fsr1", *, full_range: bool = True, rcas_stops: float = 0.2):
        if name not in FSR1_UPSCALERS:
            raise ValueError(f"Unknown FSR1 upscaler {name!r}; expected one of {FSR1_UPSCALERS}")
        self.rcas_con = _f32(np.exp2(-rcas_stops))
        matrix, offset = _BT709_FULL if full_range else _BT709_LIMITED
        self._rows = [tuple(_f32(c) for c in row) for row in matrix]
        self._inv_rows = [tuple(_f32(c) for c in row) for row in np.linalg.inv(matrix)]
        self._offset = offset

    def __call__(
        self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor, out_width: int, out_height: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.rgb_to_i420(self.render_rgb(y, u, v, out_width, out_height))

    def render_rgb(self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor, out_width: int, out_height: int):
        """RGB (3, H, W), quantized to 8-bit codes / 255."""
        y, u, v = (p.to(_F32) for p in (y, u, v))
        in_h, in_w = y.shape
        if u.shape != (in_h // 2, in_w // 2) or v.shape != u.shape or in_w % 2 or in_h % 2:
            raise ValueError(f"Expected even I420 planes, got {tuple(y.shape)}, {tuple(u.shape)}, {tuple(v.shape)}")
        if out_width % 2 or out_height % 2:
            raise ValueError(f"Output size must be even, got {out_width}x{out_height}")
        if out_width <= in_w or out_height <= in_h:
            raise ValueError(f"FSR1 needs upscaling in both dimensions, got {in_w}x{in_h} -> {out_width}x{out_height}")

        rgb = self._decode(torch.stack([y, self._chroma_at_luma(u), self._chroma_at_luma(v)]))
        rgb = _quantize8(self._easu(rgb, out_width, out_height))
        return _quantize8(self._rcas(rgb))

    def rgb_to_i420(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        yuv = self._affine(self._inv_rows, rgb) + self._offset_column(rgb.device)
        y = _div255(torch.round(yuv[0] * 255.0).clamp(0, 255))
        c = yuv[1:]
        c = (c[:, 0::2, 0::2] + c[:, 0::2, 1::2] + c[:, 1::2, 0::2] + c[:, 1::2, 1::2]) * 0.25
        c = _div255(torch.round(c * 255.0).clamp(0, 255))
        return y, c[0], c[1]

    def _offset_column(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(self._offset, dtype=_F32, device=device)[:, None, None]

    @staticmethod
    def _affine(rows, x: torch.Tensor) -> torch.Tensor:
        # Avoid TF32 matmul.
        return torch.stack([x[0] * r0 + x[1] * r1 + x[2] * r2 for r0, r1, r2 in rows])

    def _decode(self, yuv: torch.Tensor) -> torch.Tensor:
        return self._affine(self._rows, yuv - self._offset_column(yuv.device)).clamp(0.0, 1.0)

    @staticmethod
    def _chroma_at_luma(c: torch.Tensor) -> torch.Tensor:
        return _upsample2x(_upsample2x(c, 1), 0)

    @staticmethod
    def _easu(src: torch.Tensor, out_w: int, out_h: int) -> torch.Tensor:
        _, in_h, in_w = src.shape
        dev = src.device

        f = np.float32
        ox, oy = f(1) / f(out_w), f(1) / f(out_h)
        c0x, c0y = float(f(in_w) * ox), float(f(in_h) * oy)
        c0z, c0w = float(f(f(f(0.5) * f(in_w)) * ox) - f(0.5)), float(f(f(f(0.5) * f(in_h)) * oy) - f(0.5))

        ppx = torch.arange(out_w, dtype=_F32, device=dev) * c0x + c0z
        ppy = torch.arange(out_h, dtype=_F32, device=dev) * c0y + c0w
        fpx, fpy = torch.floor(ppx), torch.floor(ppy)
        fx, fy = (ppx - fpx)[None, :], (ppy - fpy)[:, None]
        cols = {d: (fpx.long() + d).clamp(0, in_w - 1) for d in (-1, 0, 1, 2)}
        rows = {d: (fpy.long() + d).clamp(0, in_h - 1) for d in (-1, 0, 1, 2)}

        def tap(dx: int, dy: int) -> torch.Tensor:
            return src[:, rows[dy][:, None], cols[dx][None, :]]

        b, c = tap(0, -1), tap(1, -1)
        e, f_, g, h = tap(-1, 0), tap(0, 0), tap(1, 0), tap(2, 0)
        i, j, k, l_ = tap(-1, 1), tap(0, 1), tap(1, 1), tap(2, 1)
        n, o = tap(0, 2), tap(1, 2)

        def luma(t: torch.Tensor) -> torch.Tensor:
            return t[2] * 0.5 + (t[0] * 0.5 + t[1])

        bL, cL, eL, fL, gL, hL, iL, jL, kL, lL, nL, oL = (luma(t) for t in (b, c, e, f_, g, h, i, j, k, l_, n, o))
        dir_x = torch.zeros((out_h, out_w), dtype=_F32, device=dev)
        dir_y = torch.zeros_like(dir_x)
        edge = torch.zeros_like(dir_x)

        def direction(w, a_, b_, c_, d_, e_):
            nonlocal dir_x, dir_y, edge
            dx = d_ - b_
            dy = e_ - a_
            dir_x = dir_x + dx * w
            dir_y = dir_y + dy * w
            len_x = (dx.abs() * _prx_lo_rcp(torch.maximum((d_ - c_).abs(), (c_ - b_).abs()))).clamp(0.0, 1.0)
            len_y = (dy.abs() * _prx_lo_rcp(torch.maximum((e_ - c_).abs(), (c_ - a_).abs()))).clamp(0.0, 1.0)
            edge = edge + len_x * len_x * w
            edge = edge + len_y * len_y * w

        direction((1.0 - fx) * (1.0 - fy), bL, eL, fL, gL, jL)
        direction(fx * (1.0 - fy), cL, fL, gL, hL, kL)
        direction((1.0 - fx) * fy, fL, iL, jL, kL, nL)
        direction(fx * fy, gL, jL, kL, lL, oL)

        dir2 = dir_x * dir_x + dir_y * dir_y
        near_zero = dir2 < (1.0 / 32768.0)
        inv_len = torch.where(near_zero, torch.ones_like(dir2), _prx_lo_rsq(dir2))
        dir_x = torch.where(near_zero, torch.ones_like(dir_x), dir_x) * inv_len
        dir_y = dir_y * inv_len
        edge = edge * 0.5
        edge = edge * edge
        stretch = (dir_x * dir_x + dir_y * dir_y) * _prx_lo_rcp(torch.maximum(dir_x.abs(), dir_y.abs()))
        len2_x = 1.0 + (stretch - 1.0) * edge
        len2_y = 1.0 - 0.5 * edge
        lobe = 0.5 + _f32((1.0 / 4.0 - 0.04) - 0.5) * edge
        clip_dist = _prx_lo_rcp(lobe)

        acc = torch.zeros((3, out_h, out_w), dtype=_F32, device=dev)
        weight = torch.zeros((out_h, out_w), dtype=_F32, device=dev)
        for tx, ty, val in (
            (0, -1, b), (1, -1, c), (-1, 1, i), (0, 1, j), (0, 0, f_), (-1, 0, e),
            (1, 1, k), (2, 1, l_), (2, 0, h), (1, 0, g), (1, 2, o), (0, 2, n),
        ):  # fmt: skip
            off_x = float(tx) - fx
            off_y = float(ty) - fy
            vx = (off_x * dir_x + off_y * dir_y) * len2_x
            vy = (off_x * -dir_y + off_y * dir_x) * len2_y
            d2 = torch.minimum(vx * vx + vy * vy, clip_dist)
            base = _f32(2.0 / 5.0) * d2 - 1.0
            window = lobe * d2 - 1.0
            base = base * base
            window = window * window
            base = _f32(25.0 / 16.0) * base - _f32(25.0 / 16.0 - 1.0)
            w = base * window
            acc = acc + val * w
            weight = weight + w

        lo = torch.minimum(torch.minimum(f_, g), torch.minimum(j, k))
        hi = torch.maximum(torch.maximum(f_, g), torch.maximum(j, k))
        return torch.minimum(torch.maximum(acc / weight, lo), hi)

    def _rcas(self, src: torch.Tensor) -> torch.Tensor:
        p = F.pad(src[None], (1, 1, 1, 1), mode="replicate")[0]
        b, d, e, f, h = p[:, :-2, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 1:-1], p[:, 1:-1, 2:], p[:, 2:, 1:-1]
        mn4 = torch.minimum(torch.minimum(b, torch.minimum(d, f)), h)
        mx4 = torch.maximum(torch.maximum(b, torch.maximum(d, f)), h)
        hit_min = torch.minimum(mn4, e) * _rcp(4.0 * mx4)
        hit_max = (1.0 - torch.maximum(mx4, e)) * _rcp(4.0 * mn4 - 4.0)
        # GPU min/max return the non-NaN operand (0 * inf on flat black or white rings)
        lobes = torch.fmax(-hit_min, hit_max)
        lobe = torch.fmax(lobes[0], torch.fmax(lobes[1], lobes[2]))
        lobe = torch.fmax(torch.full_like(lobe, -_RCAS_LIMIT), torch.fmin(lobe, torch.zeros_like(lobe))) * self.rcas_con
        rcp_l = _prx_med_rcp(4.0 * lobe + 1.0)
        return (lobe * b + lobe * d + lobe * h + lobe * f + e) * rcp_l


class Fsr1Writer(VideoWriter):
    """Upscales I420 frames with FSR1 to the size of the wrapped writer before writing them."""

    def __init__(
        self,
        writer: VideoWriter,
        *,
        name: str = "fsr1",
        color_range: Literal["full", "limited"] = "full",
        device: torch.device,
    ):
        if color_range not in ("full", "limited"):
            raise ValueError(f"Unsupported color range: {color_range!r}")
        super().__init__(writer.dst_path, writer.width, writer.height)
        self._writer = writer
        self._upscaler = Fsr1Upscaler(name, full_range=color_range == "full")
        self._device = device

    @torch.inference_mode()
    def write_one_frame(self, rgb=None, y=None, uv=None, src_format="420"):
        if src_format != "420" or rgb is not None or y is None or uv is None:
            raise ValueError("FSR1 upscaling needs I420 frames")
        # Snap in fp32 to 8-bit codes as in decoded video; model outputs (e.g. app.py benchmarks) are off-grid.
        y_t, uv_t = (_quantize8(torch.from_numpy(p).to(device=self._device, dtype=_F32)) for p in (y, uv))
        y_out, u_out, v_out = self._upscaler(y_t[0], uv_t[0], uv_t[1], self.width, self.height)
        self._writer.write_one_frame(
            y=y_out[None].cpu().numpy(), uv=torch.stack((u_out, v_out)).cpu().numpy(), src_format="420"
        )

    def close(self):
        self._writer.close()
