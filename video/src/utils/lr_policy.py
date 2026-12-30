# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Learning rate policies configured by ``train.lr_policy``.

A policy is a list of segments, each starting at its ``epoch`` and lasting until the next one starts. A linear or
cosine segment goes from ``start_lr`` to ``end_lr``. The last segment is constant, so the policy does not depend on
``train.n_epoch``. E.g. a warmup and a cosine decay, restarted at epoch 384::

    train:
      start_epoch: 344
      lr_policy:
        - { epoch: 344,   type: linear,   start_lr: 0,     end_lr: 5.e-5 }
        - { epoch: 345,   type: cosine,   start_lr: 5.e-5, end_lr: 1.e-6 }
        - { epoch: 384,   type: linear,   start_lr: 0,     end_lr: 5.e-5 }
        - { epoch: 384.5, type: cosine,   start_lr: 5.e-5, end_lr: 1.e-6 }
        - { epoch: 398,   type: constant, lr: 5.e-6 }

Epochs are absolute and may be fractional, and the first segment must start no later than ``train.start_epoch``. The
rate is a function of the fractional epoch ``epoch + (step + 1) / epoch_steps``, so it changes every step and a
restarted run continues on the same curve.

The policy is built once, when training starts, so ``train.schedule`` cannot change ``train.lr_policy``, nor
``train.learning_rate`` when a policy is configured.
"""

import dataclasses
import fnmatch
import itertools
import math
from typing import Any

from torch import nn

_SEGMENT_KEYS = {
    "linear": {"epoch", "type", "start_lr", "end_lr"},
    "cosine": {"epoch", "type", "start_lr", "end_lr"},
    "constant": {"epoch", "type", "lr"},
}


@dataclasses.dataclass(frozen=True)
class LRPolicySegment:
    """From ``start_lr`` at ``start_epoch`` to ``end_lr`` at ``end_epoch``: linear, cosine or constant."""

    type: str
    start_epoch: float
    end_epoch: float
    start_lr: float
    end_lr: float

    def lr_at(self, epoch: float) -> float:
        if self.type == "constant":
            return self.start_lr
        progress = min(max((epoch - self.start_epoch) / (self.end_epoch - self.start_epoch), 0.0), 1.0)
        if self.type == "cosine":
            progress = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.start_lr + (self.end_lr - self.start_lr) * progress

    def __str__(self) -> str:
        end = f"{self.end_epoch:g}" if math.isfinite(self.end_epoch) else ""
        lrs = f"{self.start_lr:g}" if self.type == "constant" else f"{self.start_lr:g} -> {self.end_lr:g}"
        return f"{self.start_epoch:g}-{end}: {self.type} {lrs}"


@dataclasses.dataclass(frozen=True)
class LRPolicy:
    """Consecutive segments; each one lasts until the next one starts, and the last one is constant."""

    segments: tuple[LRPolicySegment, ...]

    def lr_at(self, epoch: float) -> float:
        """Learning rate at a fractional epoch.

        A step's rate is taken where the step ends, so a step ending exactly where a segment ends is the last step of
        that segment.
        """
        return next(segment for segment in self.segments if epoch <= segment.end_epoch).lr_at(epoch)

    def __str__(self) -> str:
        return "; ".join(str(segment) for segment in self.segments)


def create_lr_policy(config: Any, *, start_epoch: float = 0) -> LRPolicy:
    """Policy for a ``train.lr_policy`` config, a list of segments."""
    if not (isinstance(config, list) and config and all(isinstance(segment, dict) for segment in config)):
        raise ValueError(f"train.lr_policy must be a non-empty list of segments, got {config!r}")
    for segment in config:
        keys = _SEGMENT_KEYS.get(segment.get("type"))
        if keys is None:
            raise ValueError(f"train.lr_policy segment type must be one of {tuple(_SEGMENT_KEYS)}: {dict(segment)}")
        if set(segment) != keys:
            raise ValueError(f"A {segment['type']} train.lr_policy segment takes {sorted(keys)}: {dict(segment)}")
    if config[-1]["type"] != "constant":
        raise ValueError(f"The last train.lr_policy segment must be constant, got {dict(config[-1])}")

    epochs = [float(segment["epoch"]) for segment in config]
    if not (
        all(math.isfinite(epoch) for epoch in epochs)
        and epochs[0] >= 0
        and all(end > start for start, end in itertools.pairwise(epochs))
    ):
        raise ValueError(f"train.lr_policy epochs must be finite, >= 0 and increasing, got {epochs}")
    if epochs[0] > start_epoch:
        raise ValueError(
            f"train.lr_policy starts at epoch {epochs[0]:g}, after train.start_epoch {start_epoch}: "
            "it defines no learning rate for the epochs in between"
        )

    segments = []
    for segment, start, end in zip(config, epochs, epochs[1:] + [math.inf]):
        if segment["type"] == "constant":
            start_lr = end_lr = float(segment["lr"])
        else:
            start_lr, end_lr = float(segment["start_lr"]), float(segment["end_lr"])
        if not all(math.isfinite(lr) and lr >= 0 for lr in (start_lr, end_lr)):
            raise ValueError(f"train.lr_policy learning rates must be finite and >= 0: {dict(segment)}")
        segments.append(LRPolicySegment(segment["type"], start, end, start_lr, end_lr))
    return LRPolicy(tuple(segments))


def _validate_lr_ratio(key: str, value: Any) -> float:
    ratio = float(value)
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError(f"train.lr_ratios[{key!r}] must be finite and >= 0, got {value!r}")
    return ratio


def _param_lr_ratios(model: nn.Module, lr_ratios: dict[str, Any]) -> list[tuple[nn.Parameter, float]]:
    """The ``train.lr_ratios`` ratio of every parameter: exact/prefix matches and ``fnmatch`` globs, longest first."""
    default = _validate_lr_ratio("default", lr_ratios.get("default", 1.0))
    validated = {k: _validate_lr_ratio(str(k), v) for k, v in lr_ratios.items() if k != "default"}
    patterns = sorted(validated, key=len, reverse=True)
    unused = set(patterns)
    ratios = []
    for name, param in model.named_parameters():
        matched = next(
            (p for p in patterns if name == p or name.startswith(p + ".") or fnmatch.fnmatchcase(name, p)),
            None,
        )
        unused.discard(matched)
        ratios.append((param, validated[matched] if matched is not None else default))
    if unused:
        raise ValueError(f"train.lr_ratios: no parameters match {sorted(unused)}")
    return ratios


def build_lr_ratio_groups(model: nn.Module, lr_ratios: dict[str, Any]) -> list[dict[str, Any]]:
    """Builds optimizer param groups for ``train.lr_ratios``, one per ratio."""
    groups: dict[float, list[nn.Parameter]] = {}
    for param, ratio in _param_lr_ratios(model, lr_ratios):
        groups.setdefault(ratio, []).append(param)
    return [{"params": params, "lr_ratio": ratio} for ratio, params in groups.items()]


def lr_ratios_by_param(model: nn.Module, lr_ratios: dict[str, Any]) -> dict[int, float]:
    """The ``train.lr_ratios`` ratio of every parameter, by ``id``, for ``apply_lr_ratios``."""
    return {id(param): ratio for param, ratio in _param_lr_ratios(model, lr_ratios)}


def apply_lr_ratios(param_groups: list[dict[str, Any]], ratio_by_param: dict[int, float] | None) -> None:
    """Sets the ``lr_ratio`` of every param group from ``train.lr_ratios`` (None: 1), also of restored param groups.

    Raises when the parameters of one group get different ratios, which needs a new optimizer.
    """
    for group in param_groups:
        if ratio_by_param is None:
            if "lr_ratio" in group:
                group["lr_ratio"] = 1.0
            continue
        ratios = {ratio_by_param[id(param)] for param in group["params"]}
        if len(ratios) > 1:
            raise ValueError(
                f"train.lr_ratios gives the parameters of one optimizer param group the ratios {sorted(ratios)}, "
                "which needs a new optimizer"
            )
        group["lr_ratio"] = ratios.pop()


def optimizer_param_names(model: nn.Module, param_groups: list[dict[str, Any]]) -> list[list[str]]:
    """Ordered parameter names for each optimizer param group."""
    name_by_id = {id(p): n for n, p in model.named_parameters()}
    return [[name_by_id[id(p)] for p in g["params"]] for g in param_groups]


def remap_optimizer_state_by_name(
    saved_state: dict[str, Any],
    saved_names: list[list[str]],
    current_names: list[list[str]],
) -> dict[str, Any]:
    """Remaps a saved optimizer ``state_dict`` by parameter name when param-group ordering or partitioning changed."""
    if saved_names == current_names:
        return saved_state

    saved_groups = saved_state["param_groups"]
    if len(saved_groups) != len(saved_names) or any(
        len(g["params"]) != len(ns) for g, ns in zip(saved_groups, saved_names, strict=True)
    ):
        raise ValueError("optimizer_param_names does not match saved optimizer param_groups")

    state_by_name: dict[str, Any] = {}
    group_by_name: dict[str, dict[str, Any]] = {}
    saved_param_state = saved_state["state"]
    for group, names in zip(saved_groups, saved_names, strict=True):
        for idx, name in zip(group["params"], names, strict=True):
            if idx in saved_param_state:
                state_by_name[name] = saved_param_state[idx]
            group_by_name[name] = group

    cur_flat = [n for ns in current_names for n in ns]
    if set(cur_flat) != set(group_by_name):
        missing = sorted(set(cur_flat) - set(group_by_name))
        extra = sorted(set(group_by_name) - set(cur_flat))
        raise ValueError(
            f"saved optimizer parameters differ from current model (missing={missing[:5]}, extra={extra[:5]})"
        )

    new_state: dict[int, Any] = {}
    new_groups: list[dict[str, Any]] = []
    pos = 0
    for names in current_names:
        template = {k: v for k, v in group_by_name[names[0]].items() if k != "params"} if names else {}
        indices = []
        for name in names:
            indices.append(pos)
            if name in state_by_name:
                new_state[pos] = state_by_name[name]
            pos += 1
        template["params"] = indices
        new_groups.append(template)

    return {**saved_state, "state": new_state, "param_groups": new_groups}
