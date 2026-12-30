# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Teacher-anchored distillation and KURE activation-kurtosis regularization for QAT."""

import logging
from typing import Any

import torch

from ..models.fake_quant import run_recon_with_ffn_kurtosis
from ..utils.model_factory import create_video_model
from ..utils.stream_helper import get_state_dict

__all__ = ["DistillationLoss"]

_CONFIG_KEYS = frozenset(
    {
        "latent_weight",
        "pixel_weight",
        "temporal_pixel_weight",
        "grad_pixel_weight",
        "ffn_kurtosis_weight",
        "rd_loss_weight",
        "teacher_ckpt_path",
    }
)

_LOSS_TERMS = (
    ("distill_latent", "latent_weight"),
    ("distill_pixel", "pixel_weight"),
    ("distill_temporal", "temporal_pixel_weight"),
    ("distill_grad", "grad_pixel_weight"),
    ("distill_kurt", "ffn_kurtosis_weight"),
)


class DistillationLoss:
    """Computes float-teacher distillation (latent/pixel/temporal/grad) and recon FFN kurtosis terms."""

    def __init__(self) -> None:
        self.weights: dict[str, float] | None = None
        self._teacher: Any | None = None
        self._teacher_path: str | None = None
        self._prev_err: torch.Tensor | None = None

    @property
    def active(self) -> bool:
        return self.weights is not None

    def close(self) -> None:
        self.weights = None
        self._teacher = None
        self._teacher_path = None
        self._prev_err = None

    def configure(
        self,
        model: Any,
        config: dict[str, Any] | None,
        *,
        model_config: dict[str, Any],
        teacher_ckpt_path: str | None,
        device: torch.device,
    ) -> None:
        """``teacher_ckpt_path``: resolved, from train.distillation.teacher_ckpt_path or model.p_frame.ckpt_path."""
        if not config:
            self.close()
            if hasattr(model, "return_distillation_inputs"):
                model.return_distillation_inputs = False
            return

        unknown = set(config) - _CONFIG_KEYS
        if unknown:
            raise ValueError(f"unknown train.distillation keys: {sorted(unknown)}")
        if not hasattr(model, "return_distillation_inputs"):
            raise ValueError(f"train.distillation is not supported by {type(model).__name__}")

        self.weights = {
            "latent_weight": float(config.get("latent_weight", 1.0)),
            "pixel_weight": float(config.get("pixel_weight", 0.0)),
            "temporal_pixel_weight": float(config.get("temporal_pixel_weight", 0.0)),
            "grad_pixel_weight": float(config.get("grad_pixel_weight", 0.0)),
            "ffn_kurtosis_weight": float(config.get("ffn_kurtosis_weight", 0.0)),
            "rd_loss_weight": float(config.get("rd_loss_weight", 1.0)),
        }
        model.return_distillation_inputs = True

        needs_teacher = any(
            self.weights[k] != 0
            for k in ("latent_weight", "pixel_weight", "temporal_pixel_weight", "grad_pixel_weight")
        )
        if not needs_teacher:
            self._teacher = None
            self._teacher_path = None
            return

        if not teacher_ckpt_path:
            raise ValueError("train.distillation needs teacher_ckpt_path or model.p_frame.ckpt_path")
        if self._teacher is None or self._teacher_path != teacher_ckpt_path:
            teacher = create_video_model({k: v for k, v in model_config.items() if k != "w8a8_quant"})
            teacher.load_state_dict(get_state_dict(teacher_ckpt_path))
            teacher.requires_grad_(False)
            logging.info(f"distillation teacher loaded from {teacher_ckpt_path}")
            self._teacher = teacher.to(device).eval()
            self._teacher_path = teacher_ckpt_path

    def __call__(
        self,
        unwrapped_model: Any,
        rd: dict[str, Any],
        target: torch.Tensor,
        rd_loss: torch.Tensor,
        *,
        reset_sequence: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        assert self.weights is not None
        if reset_sequence:
            self._prev_err = None

        metrics = self._compute_terms(unwrapped_model, rd, target)
        rd_w = self.weights["rd_loss_weight"]
        loss = rd_w * rd_loss if rd_w != 0 else 0.0 * rd_loss.detach()
        for key, weight_key in _LOSS_TERMS:
            term = metrics.get(key)
            if term is not None:
                loss = loss + self.weights[weight_key] * term
        return loss, metrics

    def _compute_terms(
        self, unwrapped_model: Any, rd: dict[str, Any], target: torch.Tensor
    ) -> dict[str, torch.Tensor | None]:
        distill_inputs = rd.get("distillation_inputs")
        if distill_inputs is None:
            raise RuntimeError("train.distillation: the model forward returned no distillation_inputs")
        assert self.weights is not None
        w = self.weights
        q_index = distill_inputs["q_index"]
        out: dict[str, torch.Tensor | None] = {}

        if w["latent_weight"] != 0:
            teacher = self._teacher
            assert teacher is not None
            with torch.no_grad():
                y_teacher = teacher.encoder(distill_inputs["x"], distill_inputs["ctx"], teacher.q_encoder[q_index])
            inv_step = distill_inputs["y_quant_step"].detach().reciprocal()
            out["distill_latent"] = ((distill_inputs["y"] - y_teacher) * inv_step).pow(2).flatten(1).mean(dim=1)

        need_pixel = w["pixel_weight"] != 0
        need_temp = w["temporal_pixel_weight"] != 0
        need_grad = w["grad_pixel_weight"] != 0
        need_kurt = w["ffn_kurtosis_weight"] != 0
        if not (need_pixel or need_temp or need_grad or need_kurt):
            return out

        # Detached-feature recon pass keeps recon distillation/KURE gradients out of the encoder.
        recon_in = distill_inputs["recon_input"].detach()
        q_recon = unwrapped_model.q_recon[q_index]
        if need_kurt:
            x_hat_raw, kurt = run_recon_with_ffn_kurtosis(unwrapped_model.recon_generation_net, recon_in, q_recon)
            out["distill_kurt"] = kurt
        else:
            x_hat_raw = unwrapped_model.recon_generation_net(recon_in, q_recon)

        if not (need_pixel or need_temp or need_grad):
            return out

        teacher = self._teacher
        assert teacher is not None
        with torch.no_grad():
            x_hat_teacher = teacher.unshift_output(teacher.recon_generation_net(recon_in, teacher.q_recon[q_index]))
            teacher_mse = (x_hat_teacher - target).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)

        err = unwrapped_model.unshift_output(x_hat_raw) - x_hat_teacher
        if need_pixel:
            out["distill_pixel"] = err.pow(2).flatten(1).mean(dim=1) / teacher_mse
        if need_grad:
            dx = (err[..., :, 1:] - err[..., :, :-1]).pow(2).flatten(1).mean(dim=1)
            dy = (err[..., 1:, :] - err[..., :-1, :]).pow(2).flatten(1).mean(dim=1)
            out["distill_grad"] = 0.25 * (dx + dy) / teacher_mse
        if need_temp:
            prev = self._prev_err
            if prev is not None and prev.shape == err.shape:
                out["distill_temporal"] = (err - prev).pow(2).flatten(1).mean(dim=1) / teacher_mse
            else:
                out["distill_temporal"] = 0.0 * err.pow(2).flatten(1).mean(dim=1)
            self._prev_err = err.detach().clone()
        return out
