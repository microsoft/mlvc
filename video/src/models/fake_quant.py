# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Out-of-loop W8A8 fake quantization (symmetric int8 residual spans) for MLVC encoder and recon_generation_net.

Supports learned trunk rotations ``R``, per-channel stream scales ``D``, calibration branch equalization, learnable
gated-FFN inner scales ``s_f``, and KURE activation-kurtosis regularization. Exported by
``conversion/_full_model/_fake_quant_export.py``.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.models.dmc_6.layers import Activation, ChunkMode, DepthConvBlock, DMCConv2d

_EPS = 1e-6
_QMAX = 127  # symmetric int8 codes [-127, 127]
_BRANCH_EQUALIZE_CAP = 8.0
_LOG_SCALE_CLAMP = 4.0  # D and s_f factors within [exp(-4), exp(4)] ~ [0.018, 55]
_LEGACY_OBSERVER_BUFFERS = ("min_val", "max_val", "num_observed")

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "modules",
        "rotation",
        "rotation_seed",
        "stream_scale",
        "branch_equalize",
        "ffn_scale_learnable",
    }
)


def _exact(fn):
    """Runs ``fn`` in exact FP32, disabling both ANE FP16 simulation and AMP autocast."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            if not torch.compiler.is_compiling() and torch._C._is_torch_function_mode_enabled():
                with torch._C.DisableTorchFunction():
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)

    return wrapped


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x - x * scale).detach() + x * scale


def _lsq_grad_scale(x: torch.Tensor) -> float:
    return 1.0 / math.sqrt(max(x.numel() * _QMAX, 1))


def _excess_kurtosis(x: torch.Tensor) -> torch.Tensor:
    """Per-sample ``log(max(Kurt(x) / 3, 1))``: scale-invariant, 0 up to Gaussian kurtosis, finite gradient at x = 0."""
    z = x.float()
    m2 = z.pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    kurt = z.pow(4).mean(dim=(1, 2, 3)) / (m2 * m2)
    return torch.log((kurt / 3.0).clamp_min(1.0))


@_exact
def _log_scale_to_d(log_d: torch.Tensor) -> torch.Tensor:
    centered = log_d - log_d.mean()
    return centered.clamp(-_LOG_SCALE_CLAMP, _LOG_SCALE_CLAMP).exp()


def _rotate(r: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.einsum("dc,nc...->nd...", r, x)


def random_rotation(size: int, seed: int) -> torch.Tensor:
    """Deterministic Haar-uniform orthogonal matrix of shape ``(size, size)``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(size, size, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    signs = torch.where(torch.diagonal(r) >= 0, 1.0, -1.0)
    return (q * signs).float().contiguous()


@_exact
def orthogonal_from_skew(skew: torch.Tensor) -> torch.Tensor:
    """Orthogonal matrix ``exp(skew - skew.T)`` from matrix multiplies only (CUDA-graph and ANE-simulation safe).

    Scaling and squaring with a degree-10 Taylor polynomial; error < 1e-5 for ``||skew - skew.T||_F <= 16``.
    """
    m = (skew - skew.T).float()
    s = m * (1.0 / 32.0)  # 2**5 squarings
    eye = torch.eye(m.shape[0], device=m.device, dtype=s.dtype)
    acc = eye * (1.0 / 3628800.0)
    for inv_k in (
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        1.0 / 2.0,
        1.0,
        1.0,
    ):
        acc = torch.addmm(eye * inv_k, s, acc)
    for _ in range(5):
        acc = acc @ acc
    return acc.to(skew.dtype)


@_exact
def fake_quant_weight(weight: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric int8 weight fake quantization with STE."""
    w = weight.float()
    max_abs = w.abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True)
    scale = (max_abs / _QMAX).clamp_min(_EPS)
    q = _ste_round((w / scale).clamp(-_QMAX, _QMAX))
    return (q * scale).to(weight.dtype)


class ActFakeQuant(nn.Module):
    """Per-tensor symmetric int8 LSQ activation fake quantizer (zero point 0, codes ``[-127, 127]``).

    The calibration statistics are rank-local attributes, not buffers: DDP broadcasts the buffers from rank 0 every
    step, which would overwrite the other ranks' observations before ``finish_calibration`` reduces them.
    """

    scale: nn.Parameter
    calibrated: torch.Tensor

    def __init__(self, *, observe_per_channel: bool = False):
        super().__init__()
        self.observe_per_channel = observe_per_channel
        self.scale = nn.Parameter(torch.ones(()))
        self.register_buffer("calibrated", torch.zeros((), dtype=torch.bool))
        self.observing = False
        self.enabled = False
        self._obs_min: torch.Tensor | None = None
        self._obs_max: torch.Tensor | None = None
        self._obs_peak: torch.Tensor | None = None
        self._obs_count = 0

    def reset_calibration_state(self) -> None:
        self.observing = False
        self.enabled = False
        self._obs_min = None
        self._obs_max = None
        self._obs_peak = None
        self._obs_count = 0

    def forward(self, x: torch.Tensor, *, channel_scale: torch.Tensor | None = None) -> torch.Tensor:
        if self.observing:
            self._observe(x)
            if self.training:
                # zero-valued use of scale and D: DDP requires a gradient for every trainable parameter
                dummy = 0.0 * self.scale
                if channel_scale is not None:
                    dummy = dummy + 0.0 * channel_scale.sum()
                return x + dummy.to(x.dtype)
            return x
        if not self.enabled:
            return x
        return self._quantize(x, channel_scale)

    @torch.no_grad()
    def _observe(self, x: torch.Tensor) -> None:
        xf = x.detach().float()
        if self.observe_per_channel:
            reduce_dims = tuple(i for i in range(xf.ndim) if i != 1)
            cur_min, cur_max = xf.amin(dim=reduce_dims), xf.amax(dim=reduce_dims)
            cur_peak = torch.maximum(cur_min.abs(), cur_max.abs())
        else:
            cur_min, cur_max = xf.amin(), xf.amax()
            cur_peak = None
        if self._obs_count == 0:
            self._obs_min = cur_min.clone()
            self._obs_max = cur_max.clone()
            self._obs_peak = cur_peak.clone() if cur_peak is not None else None
        else:
            assert self._obs_min is not None and self._obs_max is not None
            w = 1.0 / (self._obs_count + 1)
            self._obs_min.lerp_(cur_min, w)
            self._obs_max.lerp_(cur_max, w)
            if cur_peak is not None and self._obs_peak is not None:
                torch.maximum(self._obs_peak, cur_peak, out=self._obs_peak)
        self._obs_count += 1

    @_exact
    def _quantize(self, x: torch.Tensor, channel_scale: torch.Tensor | None) -> torch.Tensor:
        s = _grad_scale(self.scale.float(), _lsq_grad_scale(x)).abs().clamp_min(_EPS)
        if channel_scale is not None:
            d = channel_scale.float().view(1, -1, *([1] * (x.ndim - 2)))
            s = s * d
        q = _ste_round((x.float() / s).clamp(-_QMAX, _QMAX))
        return (q * s).to(x.dtype)

    @torch.no_grad()
    def finalize(self, *, channel_scale: torch.Tensor | None = None) -> None:
        if self._obs_count == 0 or self._obs_min is None or self._obs_max is None:
            raise RuntimeError("ActFakeQuant.finalize called with zero observed batches")
        lo, hi = self._obs_min.float(), self._obs_max.float()
        if channel_scale is not None:
            d = channel_scale.float()
            lo, hi = lo / d, hi / d
        abs_max = torch.maximum(lo.abs(), hi.abs()).max()
        self.scale.fill_(float((abs_max / _QMAX).clamp_min(_EPS).item()))
        self.calibrated.fill_(True)
        self.observing = False
        self.enabled = True
        self._obs_min = self._obs_max = self._obs_peak = None
        self._obs_count = 0

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # observer buffers of checkpoints from an earlier version of this module
        for name in _LEGACY_OBSERVER_BUFFERS:
            state_dict.pop(prefix + name, None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self.observing = False
        self.enabled = bool(self.calibrated.item())


class QuantConv2d(nn.Module):
    """Wraps a ``DMCConv2d`` with W8A8 fake quantization and exact offline folding of ``R``, ``D``, ``alpha``, ``s_f``."""

    _is_conv_layer = True
    input_quant: ActFakeQuant | None
    output_quant: ActFakeQuant
    output_value_quant: ActFakeQuant | None

    def __init__(
        self,
        conv: DMCConv2d,
        *,
        quantize_input: bool = True,
        split_output: bool = False,
        observe_input_per_channel: bool = False,
        observe_output_per_channel: bool = False,
    ):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.add_module(
            "input_quant",
            ActFakeQuant(observe_per_channel=observe_input_per_channel) if quantize_input else None,
        )
        self.add_module(
            "output_quant",
            ActFakeQuant(observe_per_channel=observe_output_per_channel and not split_output),
        )
        if split_output:
            if conv.out_channels % 2 != 0:
                raise ValueError(f"split_output needs even out_channels, got {conv.out_channels}")
            self.add_module("output_value_quant", ActFakeQuant(observe_per_channel=observe_output_per_channel))
        else:
            self.add_module("output_value_quant", None)

    @_exact
    def _effective_weight_and_bias(
        self,
        *,
        quantize_weights: bool,
        output_multiplier: torch.Tensor | None,
        input_channel_scale: torch.Tensor | None,
        output_channel_scale: torch.Tensor | None,
        input_rotation: torch.Tensor | None,
        output_rotation: torch.Tensor | None,
        output_value_channel_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Folds alpha, R, D and s_f into the weight and bias in exact FP32 and fake-quantizes the weight."""
        w = self.weight.float()
        b = self.bias.float() if self.bias is not None else None
        if output_multiplier is not None:
            m = output_multiplier.float()
            w = w * m.view(-1, 1, 1, 1)
            if b is not None:
                b = b * m.view(-1)
        if input_rotation is not None:
            w = torch.einsum("oihw,di->odhw", w, input_rotation.float())
        if input_channel_scale is not None:
            w = w * input_channel_scale.float().view(1, -1, 1, 1)
        if output_rotation is not None:
            r = output_rotation.float()
            w = torch.einsum("do,oihw->dihw", r, w)
            if b is not None:
                b = r @ b
        if output_channel_scale is not None:
            inv_d = output_channel_scale.float().reciprocal()
            w = w * inv_d.view(-1, 1, 1, 1)
            if b is not None:
                b = b * inv_d
        if output_value_channel_scale is not None:
            inv_s = output_value_channel_scale.float().reciprocal()
            half = w.shape[0] // 2
            w = torch.cat((w[:half], w[half:] * inv_s.view(-1, 1, 1, 1)), dim=0)
            if b is not None:
                b = torch.cat((b[:half], b[half:] * inv_s), dim=0)
        if quantize_weights:
            w = fake_quant_weight(w)
        return w.to(self.weight.dtype), (b.to(self.weight.dtype) if b is not None else None)

    def forward(
        self,
        x: torch.Tensor,
        q_index=None,
        *,
        output_multiplier: torch.Tensor | None = None,
        input_channel_scale: torch.Tensor | None = None,
        output_channel_scale: torch.Tensor | None = None,
        input_rotation: torch.Tensor | None = None,
        output_rotation: torch.Tensor | None = None,
        output_value_channel_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.input_quant is not None:
            x = self.input_quant(x, channel_scale=input_channel_scale)
        if input_channel_scale is not None:
            x = x / input_channel_scale.to(x.dtype).view(1, -1, 1, 1)
        w, b = self._effective_weight_and_bias(
            quantize_weights=self.output_quant.enabled,
            output_multiplier=output_multiplier,
            input_channel_scale=input_channel_scale,
            output_channel_scale=output_channel_scale,
            input_rotation=input_rotation,
            output_rotation=output_rotation,
            output_value_channel_scale=output_value_channel_scale,
        )
        y = F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
        if self.output_value_quant is not None:
            gate, value = y.chunk(2, dim=1)
            gate = self.output_quant(gate)
            value = self.output_value_quant(value)
            if output_value_channel_scale is not None:
                value = value * output_value_channel_scale.to(value.dtype).view(1, -1, 1, 1)
            return torch.cat((gate, value), dim=1)
        if output_channel_scale is not None:
            y = y * output_channel_scale.to(y.dtype).view(1, -1, 1, 1)
        return self.output_quant(y, channel_scale=output_channel_scale)


class SpanState(NamedTuple):
    """State passed between consecutive blocks of a pure int8 residual span."""

    stream: torch.Tensor
    span: int
    stream_scale: torch.Tensor | None = None
    rotation: torch.Tensor | None = None


def _branch_update(
    branch: nn.Sequential,
    alpha: torch.Tensor | None,
    x: torch.Tensor,
    q_index,
    d: torch.Tensor | None,
    r: torch.Tensor | None,
    *,
    inner_scale: torch.Tensor | None = None,
    collect_kurtosis: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    first, *layers, last = branch
    x = first(
        x,
        q_index=q_index,
        input_channel_scale=d,
        input_rotation=r,
        output_value_channel_scale=inner_scale,
    )
    for layer in layers:
        x = layer(x, q_index=q_index)
    kurt = None
    if collect_kurtosis:
        z = x if inner_scale is None else x / inner_scale.view(1, -1, 1, 1)
        kurt = _excess_kurtosis(z)
    out = last(
        x,
        q_index=q_index,
        output_multiplier=alpha,
        input_channel_scale=inner_scale,
        output_channel_scale=d,
        output_rotation=r,
    )
    return out, kurt


class ResidualSpanBlock(DepthConvBlock):
    """``DepthConvBlock`` running on a pure int8 residual trunk with float exit on the last block."""

    span: int
    span_first: bool
    span_last: bool
    branch_equalize: bool
    stream_scale: torch.Tensor | None
    stream_scale_log: nn.Parameter | None
    rotation: torch.Tensor | None
    rotation_skew: nn.Parameter | None
    ffn_scale_log: nn.Parameter | None
    entry_quant: ActFakeQuant | None
    dc_stream_quant: ActFakeQuant
    ffn_stream_quant: ActFakeQuant | None

    def init_span(
        self,
        span: int,
        *,
        first: bool,
        last: bool,
        per_channel: bool,
        rotation_seed: int | None,
        branch_equalize: bool,
        ffn_scale_learnable: bool,
    ) -> None:
        device = next(self.parameters()).device
        branch_convs = [(cast(QuantConv2d, branch[0]), cast(QuantConv2d, branch[-1])) for branch in (self.dc, self.ffn)]
        channels = branch_convs[0][0].in_channels

        if per_channel or rotation_seed is not None:
            for branch_first, branch_last in branch_convs:
                if branch_first.groups != 1 or branch_last.groups != 1 or branch_last.output_value_quant is not None:
                    raise ValueError(
                        "w8a8_quant stream_scale and rotation require dense first/last branch convs and unsplit last convs"
                    )

        self.span, self.span_first, self.span_last = span, first, last
        self.branch_equalize = branch_equalize

        stream_scale = torch.ones(channels, device=device) if (per_channel and first) else None
        stream_scale_log = nn.Parameter(torch.zeros_like(stream_scale)) if stream_scale is not None else None
        self.register_buffer("stream_scale", stream_scale)
        self.register_parameter("stream_scale_log", stream_scale_log)

        rotation = (
            random_rotation(channels, rotation_seed).to(device) if (rotation_seed is not None and first) else None
        )
        skew = nn.Parameter(torch.zeros_like(rotation)) if rotation is not None else None
        self.register_buffer("rotation", rotation)
        self.register_parameter("rotation_skew", skew)

        ffn_scale_log = None
        if ffn_scale_learnable:
            if not _has_equalizable_ffn(self):
                raise ValueError("w8a8_quant.ffn_scale_learnable requires a split gated FFN with dense ffn.2")
            ffn_scale_log = nn.Parameter(torch.zeros(cast(QuantConv2d, self.ffn[2]).in_channels, device=device))
        self.register_parameter("ffn_scale_log", ffn_scale_log)

        if per_channel:
            for _, branch_last in branch_convs:
                branch_last.output_quant.observe_per_channel = True

        self.add_module("entry_quant", ActFakeQuant(observe_per_channel=per_channel).to(device) if first else None)
        self.add_module("dc_stream_quant", ActFakeQuant(observe_per_channel=per_channel).to(device))
        self.add_module("ffn_stream_quant", None if last else ActFakeQuant(observe_per_channel=per_channel).to(device))

    @_exact
    def span_stream_scale(self) -> torch.Tensor | None:
        if self.stream_scale is None or self.stream_scale_log is None:
            return self.stream_scale
        return self.stream_scale * _log_scale_to_d(self.stream_scale_log)

    def ffn_scale(self) -> torch.Tensor | None:
        return None if self.ffn_scale_log is None else _log_scale_to_d(self.ffn_scale_log)

    @_exact
    def span_rotation(self) -> torch.Tensor | None:
        if self.rotation is None or self.rotation_skew is None:
            return self.rotation
        return self.rotation @ orthogonal_from_skew(self.rotation_skew)

    def _step(self, x, q_index=None, *, collect_kurtosis: bool = False) -> tuple[Any, torch.Tensor | None]:
        if self.span_first:
            if isinstance(x, SpanState):
                raise RuntimeError(f"residual span {self.span} starts with the state of span {x.span}")
            if self.adaptor is not None:
                x = self.adaptor(x, q_index=q_index)
            assert self.entry_quant is not None
            d, r = self.span_stream_scale(), self.span_rotation()
            stream = self.entry_quant(x if r is None else _rotate(r, x), channel_scale=d)
        else:
            if not isinstance(x, SpanState) or x.span != self.span:
                got = f"the state of span {x.span}" if isinstance(x, SpanState) else "a tensor"
                raise RuntimeError(f"residual span {self.span} block expected previous SpanState, got {got}")
            stream, _, d, r = x

        dc_update, _ = _branch_update(self.dc, self.alpha1, stream, q_index, d, r)
        stream = self.dc_stream_quant(stream + dc_update, channel_scale=d)

        ffn_update, kurt = _branch_update(
            self.ffn,
            self.alpha2,
            stream,
            q_index,
            d,
            r,
            inner_scale=self.ffn_scale(),
            collect_kurtosis=collect_kurtosis,
        )

        if self.span_last:
            out = stream + ffn_update
            return (out if r is None else _rotate(r.T, out)), kurt

        assert self.ffn_stream_quant is not None
        return SpanState(self.ffn_stream_quant(stream + ffn_update, channel_scale=d), self.span, d, r), kurt

    def forward(self, x, q_index=None):
        out, _ = self._step(x, q_index=q_index, collect_kurtosis=False)
        return out

    def stream_quantizers(self) -> list[ActFakeQuant]:
        return [q for q in (self.entry_quant, self.dc_stream_quant, self.ffn_stream_quant) if q is not None]

    def update_quantizers(self) -> list[ActFakeQuant]:
        return [cast(QuantConv2d, branch[-1]).output_quant for branch in (self.dc, self.ffn)]


def run_recon_with_ffn_kurtosis(
    recon_net: nn.Module, feature: torch.Tensor, quant_step: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``recon_net(feature, quant_step)`` and the per-sample mean ``_excess_kurtosis`` of its blocks' ``ffn.2`` inputs."""

    def _forward(feat: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kurts: list[torch.Tensor] = []
        h: Any = feat
        for block in cast(nn.Sequential, recon_net.conv):
            if isinstance(block, ResidualSpanBlock):
                h, kurt = block._step(h, collect_kurtosis=True)
                if kurt is not None:
                    kurts.append(kurt)
            else:
                h = block(h)
        head = cast(nn.Module, recon_net.head)
        out = head(h * q)
        out = F.pixel_shuffle(out, cast(int, recon_net.pixel_shuffle_factor))
        mean_kurt = (
            torch.stack(kurts).mean(dim=0)
            if kurts
            else torch.zeros(feat.shape[0], device=feat.device, dtype=feat.dtype)
        )
        return out, mean_kurt

    if getattr(recon_net, "use_ckpt", False):
        return cast(tuple[torch.Tensor, torch.Tensor], checkpoint(_forward, feature, quant_step, use_reentrant=False))
    return _forward(feature, quant_step)


def _has_equalizable_dc(block: DepthConvBlock) -> bool:
    dc = block.dc
    return (
        len(dc) == 4
        and isinstance(dc[0], QuantConv2d)
        and isinstance(dc[1], Activation)
        and dc[1].activation in ("ReLU", "LeakyReLU")
        and isinstance(dc[2], QuantConv2d)
        and dc[2].groups == dc[2].in_channels == dc[2].out_channels
        and isinstance(dc[3], QuantConv2d)
        and dc[3].groups == 1
        and dc[2].input_quant is not None
    )


def _has_equalizable_ffn(block: DepthConvBlock) -> bool:
    ffn = block.ffn
    return (
        len(ffn) == 3
        and isinstance(ffn[0], QuantConv2d)
        and ffn[0].output_value_quant is not None
        and isinstance(ffn[2], QuantConv2d)
        and ffn[2].groups == 1
        and ffn[2].input_quant is not None
    )


def _quantize_block_branches(block: DepthConvBlock, *, branch_equalize: bool) -> int:
    count = 0
    is_gated = len(block.ffn) > 1 and getattr(block.ffn[1], "chunk_mode", None) == ChunkMode.GATED
    for branch in (block.dc, block.ffn):
        for i, layer in enumerate(branch):
            if not isinstance(layer, DMCConv2d):
                continue
            is_first = i == 0
            is_last = i == len(branch) - 1
            follows_quant_conv = i > 0 and isinstance(branch[i - 1], QuantConv2d)
            split_out = branch is block.ffn and is_gated and is_first
            branch[i] = QuantConv2d(
                layer,
                quantize_input=not is_first and not follows_quant_conv,
                split_output=split_out,
                observe_input_per_channel=branch_equalize and not is_first and not follows_quant_conv,
                observe_output_per_channel=branch_equalize and not is_last,
            )
            count += 1
    return count


@torch.no_grad()
def _float_checkpoint_pre_hook(module: nn.Module, state_dict, prefix, *unused) -> None:
    """Lets a fake-quant model load an FP16 checkpoint strictly, with its fake-quant state reset to the defaults.

    Module-level, so that ``torch.save`` can pickle the model.
    """
    fq_keys: set[str] = set()
    scale_keys: set[str] = set()
    for name, sub in module.named_modules():
        full = f"{prefix}{name}." if name else prefix
        if isinstance(sub, ActFakeQuant):
            scale_keys.add(full + "scale")
            fq_keys.update((full + "scale", full + "calibrated"))
        elif isinstance(sub, ResidualSpanBlock):
            for attr in ("stream_scale", "stream_scale_log", "rotation", "rotation_skew", "ffn_scale_log"):
                if getattr(sub, attr, None) is not None:
                    fq_keys.add(full + attr)

    if any(k in state_dict for k in scale_keys):
        # a QAT checkpoint: strict loading reports its missing keys
        return

    for sub in module.modules():
        if isinstance(sub, ActFakeQuant):
            sub.scale.fill_(1.0)
            sub.calibrated.fill_(False)
            sub.reset_calibration_state()
        elif isinstance(sub, ResidualSpanBlock):
            if sub.stream_scale is not None:
                sub.stream_scale.fill_(1.0)
            for p in (sub.stream_scale_log, sub.rotation_skew, sub.ffn_scale_log):
                if p is not None:
                    p.zero_()

    current = module.state_dict()
    for k in fq_keys:
        local_k = k[len(prefix) :]
        if k not in state_dict and local_k in current:
            state_dict[k] = current[local_k]


def _consecutive_blocks(seq: nn.Sequential) -> list[DepthConvBlock] | None:
    positions = [i for i, m in enumerate(seq) if isinstance(m, DepthConvBlock)]
    if not positions or positions != list(range(positions[0], positions[0] + len(positions))):
        return None
    return [cast(DepthConvBlock, seq[i]) for i in positions]


def _collect_span_blocks(name: str, root: nn.Module) -> list[tuple[str, DepthConvBlock]]:
    """Returns the single uninterrupted DepthConvBlock span of ``root``, or raises if its blocks are split."""
    all_blocks = [(n, m) for n, m in root.named_modules(prefix=name) if isinstance(m, DepthConvBlock)]
    if not all_blocks:
        raise ValueError(f"w8a8_quant: module {name!r} has no DepthConvBlock to quantize")
    if any(b.adaptor is not None for _, b in all_blocks[1:]):
        raise ValueError(f"w8a8_quant: module {name!r} has an adaptor inside the span")
    # Single nn.Sequential with one consecutive run of DepthConvBlocks (e.g. ReconGeneration.conv, Decoder.conv1),
    # or Encoder's conv2 (nn.Sequential) directly followed by conv3 (DepthConvBlock).
    if isinstance(root, nn.Sequential):
        seq_blocks = _consecutive_blocks(root)
        if seq_blocks is not None and len(seq_blocks) == len(all_blocks):
            return all_blocks
    for child in root.children():
        if isinstance(child, nn.Sequential):
            seq_blocks = _consecutive_blocks(child)
            if seq_blocks is None:
                continue
            if len(seq_blocks) == len(all_blocks):
                return all_blocks
            conv3 = getattr(root, "conv3", None)
            if (
                child is getattr(root, "conv2", None)
                and len(seq_blocks) == len(child)
                and isinstance(conv3, DepthConvBlock)
                and len(seq_blocks) + 1 == len(all_blocks)
            ):
                return all_blocks
    raise ValueError(
        f"w8a8_quant: module {name!r} ({type(root).__name__}) does not have a single uninterrupted DepthConvBlock span"
    )


def apply_fake_quant(model: nn.Module, config: dict[str, Any]) -> nn.Module:
    """Applies pure-int8 residual-span W8A8 fake quantization in place according to ``config``."""
    unknown = set(config) - _ALLOWED_CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown w8a8_quant keys: {sorted(unknown)}")

    module_names = config.get("modules")
    if not module_names or not isinstance(module_names, list):
        raise ValueError("w8a8_quant.modules must be a non-empty list of module names")
    branch_equalize = bool(config.get("branch_equalize", True))
    ffn_scale_learnable = bool(config.get("ffn_scale_learnable", True))
    rotation_seed = int(config.get("rotation_seed", 0))

    rotated = set(config.get("rotation", module_names))
    if not rotated.issubset(module_names):
        raise ValueError(f"w8a8_quant.rotation modules {sorted(rotated - set(module_names))} not in w8a8_quant.modules")

    stream_scaled = set(config.get("stream_scale", []))
    if not stream_scaled.issubset(module_names):
        raise ValueError(
            f"w8a8_quant.stream_scale modules {sorted(stream_scaled - set(module_names))} not in w8a8_quant.modules"
        )

    # one residual span per module: validate layout and non-overlap before mutating any module
    spans: dict[str, list[tuple[str, DepthConvBlock]]] = {
        name: _collect_span_blocks(name, model.get_submodule(name)) for name in module_names
    }
    seen_blocks: set[int] = set()
    for span in spans.values():
        for block_name, block in span:
            if id(block) in seen_blocks:
                raise ValueError(f"w8a8_quant: overlapping modules share DepthConvBlock {block_name!r}")
            seen_blocks.add(id(block))
    for name, span in spans.items():
        conv_count = sum(_quantize_block_branches(block, branch_equalize=branch_equalize) for _, block in span)
        logging.info(f"w8a8_quant (W8A8, symmetric): {name}: {conv_count} branch convs in {len(span)} blocks")

    for span_idx, (mod_name, span) in enumerate(spans.items()):
        per_ch = mod_name in stream_scaled
        seed = rotation_seed + span_idx if mod_name in rotated else None
        for pos, (_, block) in enumerate(span):
            block.__class__ = ResidualSpanBlock
            cast(ResidualSpanBlock, block).init_span(
                span_idx,
                first=pos == 0,
                last=pos == len(span) - 1,
                per_channel=per_ch,
                rotation_seed=seed,
                branch_equalize=branch_equalize,
                ffn_scale_learnable=ffn_scale_learnable,
            )
        logging.info(
            f"w8a8_quant span {span_idx} ({mod_name}, D={'per_channel' if per_ch else 'none'}, "
            f"R={seed is not None}, ffn_s={ffn_scale_learnable}): {', '.join(name for name, _ in span)}"
        )

    model.register_load_state_dict_pre_hook(_float_checkpoint_pre_hook)
    return model


def _quantizers(model: nn.Module) -> Iterable[ActFakeQuant]:
    return (m for m in model.modules() if isinstance(m, ActFakeQuant))


def uncalibrated_quantizers(model: nn.Module) -> list[ActFakeQuant]:
    return [q for q in _quantizers(model) if not bool(q.calibrated)]


def _normalized_scale(peak: torch.Tensor) -> torch.Tensor:
    s = peak.clamp_min(peak.max().clamp_min(_EPS) * 2**-10)
    s = s / s.log().mean().exp()
    s = s.clamp(1.0 / _BRANCH_EQUALIZE_CAP, _BRANCH_EQUALIZE_CAP)
    return s / s.log().mean().exp()


def start_calibration(model: nn.Module) -> int:
    """Starts observing activation ranges of all uncalibrated quantizers; returns their count."""
    quantizers = uncalibrated_quantizers(model)
    for q in quantizers:
        q.reset_calibration_state()
        q.observing = True
    return len(quantizers)


@torch.no_grad()
def _reduce_observers_ddp(quantizers: list[ActFakeQuant]) -> None:
    """Reduces the rank-local calibration statistics across DDP ranks: mean of min/max, max of peak."""
    if not (dist.is_available() and dist.is_initialized() and quantizers):
        return

    ws = dist.get_world_size()
    mins = torch.cat([cast(torch.Tensor, q._obs_min).reshape(-1) for q in quantizers])
    maxs = torch.cat([cast(torch.Tensor, q._obs_max).reshape(-1) for q in quantizers])
    dist.all_reduce(mins)
    dist.all_reduce(maxs)
    offset = 0
    for q in quantizers:
        assert q._obs_min is not None and q._obs_max is not None
        sz = q._obs_min.numel()
        q._obs_min.copy_(mins[offset : offset + sz].view_as(q._obs_min) / ws)
        q._obs_max.copy_(maxs[offset : offset + sz].view_as(q._obs_max) / ws)
        offset += sz

    peak_qs = [q for q in quantizers if q._obs_peak is not None]
    if peak_qs:
        peaks = torch.cat([cast(torch.Tensor, q._obs_peak).reshape(-1) for q in peak_qs])
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        offset = 0
        for q in peak_qs:
            assert q._obs_peak is not None
            sz = q._obs_peak.numel()
            q._obs_peak.copy_(peaks[offset : offset + sz].view_as(q._obs_peak))
            offset += sz


@torch.no_grad()
def _apply_branch_equalization(model: nn.Module) -> list[torch.Tensor]:
    """Folds per-channel peak-absmax equalization scales into ``dc`` and ``ffn`` branch conv weights/biases."""
    modified: list[torch.Tensor] = []
    for block in model.modules():
        if not (isinstance(block, ResidualSpanBlock) and block.branch_equalize):
            continue
        if _has_equalizable_dc(block):
            dc0, dc2, dc3 = (
                cast(QuantConv2d, block.dc[0]),
                cast(QuantConv2d, block.dc[2]),
                cast(QuantConv2d, block.dc[3]),
            )
            q0, q2in, q2out = dc0.output_quant, dc2.input_quant, dc2.output_quant
            assert q2in is not None
            if q0.observing and q2in.observing and q2out.observing and q0._obs_peak is not None:
                assert q2in._obs_peak is not None and q2out._obs_peak is not None
                s1 = _normalized_scale(torch.maximum(q0._obs_peak, q2in._obs_peak))
                s2 = _normalized_scale(q2out._obs_peak)
                s1_w, s2_w = s1.to(dc0.weight.dtype), s2.to(dc2.weight.dtype)
                dc0.weight.div_(s1_w.view(-1, 1, 1, 1))
                if dc0.bias is not None:
                    dc0.bias.div_(s1_w)
                dc2.weight.mul_((s1_w / s2_w).view(-1, 1, 1, 1))
                if dc2.bias is not None:
                    dc2.bias.div_(s2_w)
                dc3.weight.mul_(s2_w.view(1, -1, 1, 1))
                modified.extend(p for p in (dc0.weight, dc0.bias, dc2.weight, dc2.bias, dc3.weight) if p is not None)
                for q, scale in ((q0, s1), (q2in, s1), (q2out, s2)):
                    assert q._obs_min is not None and q._obs_max is not None
                    q._obs_min = (q._obs_min / scale).min()
                    q._obs_max = (q._obs_max / scale).max()
        if _has_equalizable_ffn(block):
            ffn0, ffn2 = cast(QuantConv2d, block.ffn[0]), cast(QuantConv2d, block.ffn[2])
            qv, q2 = ffn0.output_value_quant, ffn2.input_quant
            assert qv is not None and q2 is not None
            if qv.observing and q2.observing and qv._obs_peak is not None:
                assert q2._obs_peak is not None
                sf = _normalized_scale(torch.maximum(qv._obs_peak, q2._obs_peak))
                sf_w = sf.to(ffn0.weight.dtype)
                half = sf_w.numel()
                ffn0.weight[half:].div_(sf_w.view(-1, 1, 1, 1))
                if ffn0.bias is not None:
                    ffn0.bias[half:].div_(sf_w)
                ffn2.weight.mul_(sf_w.view(1, -1, 1, 1))
                modified.extend(p for p in (ffn0.weight, ffn0.bias, ffn2.weight) if p is not None)
                for q in (qv, q2):
                    assert q._obs_min is not None and q._obs_max is not None
                    q._obs_min = (q._obs_min / sf).min()
                    q._obs_max = (q._obs_max / sf).max()
    return modified


def _calibrated_stream_scale(blocks: list[ResidualSpanBlock]) -> torch.Tensor:
    """Per-channel trunk scale ``D``: geometric mean of the RMS stream and branch-update ranges, scaled to geomean 1."""

    def _rms_range(quants: list[ActFakeQuant]) -> torch.Tensor:
        ranges = [
            torch.maximum(cast(torch.Tensor, q._obs_min).float().abs(), cast(torch.Tensor, q._obs_max).float().abs())
            for q in quants
        ]
        return torch.stack(ranges).pow(2).mean(dim=0).sqrt().clamp_min(_EPS)

    s_stream = _rms_range([q for b in blocks for q in b.stream_quantizers()])
    s_update = _rms_range([q for b in blocks for q in b.update_quantizers()])
    d = (s_stream.log() * 0.5 + s_update.log() * 0.5).exp()
    d = d / d.log().mean().exp()
    return d.clamp(math.exp(-_LOG_SCALE_CLAMP), math.exp(_LOG_SCALE_CLAMP))


@torch.no_grad()
def finish_calibration(model: nn.Module, optimizer: torch.optim.Optimizer | None = None) -> int:
    """Merges rank-local calibration stats across DDP, applies branch equalization and ``D``, and enables quantization."""
    named_quantizers = [(name, m) for name, m in model.named_modules() if isinstance(m, ActFakeQuant) and m.observing]
    for name, q in named_quantizers:
        if q._obs_count == 0 or q._obs_min is None or q._obs_max is None:
            raise RuntimeError(f"finish_calibration: {name or '<root>'!r} saw zero batches")
    quantizers = [q for _, q in named_quantizers]
    _reduce_observers_ddp(quantizers)
    for name, q in named_quantizers:
        for stat, value in (("min", q._obs_min), ("max", q._obs_max), ("peak", q._obs_peak)):
            if value is not None and not torch.isfinite(value).all():
                raise RuntimeError(f"finish_calibration: {name or '<root>'!r} activation {stat} contains NaN or Inf")

    equalized = _apply_branch_equalization(model)
    if optimizer is not None and equalized:
        flat_by_ptr = {
            p.untyped_storage().data_ptr(): (p, state)
            for p, state in optimizer.state.items()
            if isinstance(p, torch.Tensor)
        }
        for param in equalized:
            if param in optimizer.state:
                optimizer.state.pop(param, None)
            elif param.is_contiguous():
                match = flat_by_ptr.get(param.untyped_storage().data_ptr())
                if match is not None:
                    flat_p, state = match
                    start, end = param.storage_offset(), param.storage_offset() + param.numel()
                    for buf in state.values():
                        if isinstance(buf, torch.Tensor) and buf.shape == flat_p.shape:
                            buf[start:end].zero_()
        graphs = getattr(optimizer, "_graphs", None)
        if graphs is not None:
            graphs.clear()

    spans: dict[int, list[ResidualSpanBlock]] = {}
    for m in model.modules():
        if isinstance(m, ResidualSpanBlock):
            spans.setdefault(m.span, []).append(m)

    channel_scales: dict[int, torch.Tensor] = {}
    for blocks in spans.values():
        first = next(b for b in blocks if b.span_first)
        if first.stream_scale is None:
            continue
        span_quants = [q for b in blocks for q in (*b.stream_quantizers(), *b.update_quantizers())]
        observing = [q.observing for q in span_quants]
        if not any(observing):
            continue
        if not all(observing):
            raise RuntimeError(f"residual span {first.span}: its quantizers must be calibrated together")
        d = _calibrated_stream_scale(blocks)
        first.stream_scale.copy_(d)
        channel_scales.update((id(q), d) for q in span_quants)

    for q in quantizers:
        q.finalize(channel_scale=channel_scales.get(id(q)))
    return len(quantizers)


class FakeQuantCalibrator:
    """Drives eager activation-quantizer calibration over the first ``steps`` training steps."""

    def __init__(self) -> None:
        self.steps_left = 0
        self.steps_done = 0

    def prepare(self, model: nn.Module, steps: int) -> None:
        count = start_calibration(model)
        if count == 0:
            return
        if steps <= 0:
            raise ValueError(
                f"{count} fake quantizers are not calibrated; train.w8a8_quant_calibration_steps must be > 0"
            )
        self.steps_left = steps
        self.steps_done = 0
        logging.info(f"Calibrating {count} activation fake quantizers during the first {steps} train steps (eager)")

    def start_epoch(self) -> None:
        self.steps_done = 0

    def effective_step(self, step: int) -> int:
        return step - self.steps_done

    def run_step(
        self,
        epoch: int,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        torch_compile: Any,
        step_fn: Callable[..., None],
    ) -> None:
        if self.steps_left <= 0:
            step_fn(allow_guard_skip=True)
            return
        # eager, so that no graphs compile for the observing quantizers; guard skipping counts only the steps after
        # calibration (effective_step), when the quantizers are final
        with torch_compile.eval_scope():
            step_fn(allow_guard_skip=False)
        self.steps_left -= 1
        self.steps_done += 1
        if self.steps_left == 0:
            count = finish_calibration(model, optimizer=optimizer)
            logging.info(f"Epoch {epoch}, step {step}: calibrated {count} activation fake quantizers")
