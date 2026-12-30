# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import contextlib
import logging
import math
import numbers
import random
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
from typing import Any

import torch
from torch import nn
from torch.nn.parallel.distributed import DistributedDataParallel

from src.datasets.video_dataset import FastVideoFolder
from src.datasets.weighted_dataset import WeightedDataset
from src.losses.distillation import DistillationLoss
from src.models.fake_quant import FakeQuantCalibrator
from src.transforms.functional import rgb2ycbcr
from src.utils.ane_mode import drift_simulation
from src.utils.app import BaseTrainVideoApp, keep_optimizer_implementation
from src.utils.flat_parameters import FlatParameters
from src.utils.lr_policy import (
    apply_lr_ratios,
    build_lr_ratio_groups,
    lr_ratios_by_param,
    optimizer_param_names,
    remap_optimizer_state_by_name,
)
from src.utils.stream_helper import get_state_dict
from src.utils.torch_compile import CompileSettings, TorchCompileManager, with_standard_strides


class ForwardPassWrapper(nn.Module):
    """
    Wrapper to call model and loss in DDP forward pass (required for find_unused_parameters = True)
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, forward: Callable, *args, **kwargs):
        return forward(self.module, *args, **kwargs)


def stack_frame_metrics(loss: torch.Tensor, rd: dict, ld: dict, **extra: torch.Tensor | None):
    metrics = {"loss": loss.detach()}
    metrics.update((n, v.detach()) for n, v in rd.items() if n.startswith("bpp_"))
    metrics.update((n, v.detach()) for n, v in ld.items())
    metrics.update((n, v.detach()) for n, v in extra.items() if v is not None)

    metric_names = {n: i for i, n in enumerate(metrics.keys())}
    return metric_names, torch.stack(list(metrics.values()), dim=-1)


class FrameLossStep(nn.Module):
    """Runs the codec model and the frame loss, so that torch.compile captures both in one graph."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x, dpb, *, q_index, fa_idx, loss_func, target, lambdas, mask=None, **kwargs):
        rd = self.model(x, dpb, q_index=q_index, fa_idx=fa_idx, **kwargs)
        ld = loss_func(rd, target, lambdas=lambdas, mask=mask)
        loss = ld.pop("loss")
        metric_names, metric_values = stack_frame_metrics(loss, rd, ld)
        return loss.mean(), rd["dpb"], metric_names, metric_values


class FrameGradClipper:
    def __init__(self, max_norm: float, device: torch.device):
        self._max_norm = torch.tensor(max_norm, device=device)
        self._frame_count = 0
        self._stats = torch.zeros(2, device=device)
        self._grad_norm, self._grad_scale = self._stats

    def clip(self, dpb):
        to_pack = []
        split = []
        offset = 0
        for n, v in dpb.items():
            if v.requires_grad:
                vf = v.flatten()
                to_pack.append(vf)
                size = len(vf)
                split.append((n, v.shape, offset, size))
                offset += size

        packed = torch.cat(to_pack)

        packed.register_hook(self._clip_grad)

        for n, shape, offset, size in split:
            dpb[n] = packed[offset : offset + size].view(shape)

        return dpb

    def _clip_grad(self, g: torch.Tensor):
        norm = torch.linalg.norm(g, 2)
        scale = self._max_norm / torch.maximum(norm, self._max_norm)

        self._frame_count += 1
        self._grad_norm += norm
        self._grad_scale += scale

        return g * scale

    @property
    def stats(self):
        return self._stats / max(1, self._frame_count)


class TrainVideoApp(BaseTrainVideoApp):
    def __init__(self):
        super().__init__()

        self.p_frame_offset = 1
        self.is_cascaded = False
        self.cascade_frame_ranges: tuple[int, ...] | None = None
        self.is_ref_image_cascaded = False
        self.is_mv_feature_cascaded = False
        self.is_rand_rate = False
        self._per_frame_qp_prob = 0.0
        self._qp_transition_prob = 0.0
        self.loss_func = None
        self._loss_func_args: dict[str, Any] | None = None
        self.only_me = False
        self.frame_index_map: tuple[int, ...] | None = None
        self.i_qp_map = None
        self.distortion_weights = None
        self.clear_grad_for_y_q = False
        self._y_q_parameter_names: list[str] | None = None
        self._brightness_aug = None

        self._i_frame_model = None
        self._optic_flow_loss = None
        self._on_train_step: Callable[[int], None] | None = None
        self._optimize_ddp: Any | None = None
        self._fq_calibrator = FakeQuantCalibrator()
        self._distillation = DistillationLoss()
        self._applied_lr_ratios_key: Any = None

    def close(self):
        super().close()
        self._i_frame_model = None
        self._optic_flow_loss = None
        self._distillation.close()

    @property
    def i_frame_model(self):
        model = self._i_frame_model
        if model is None:
            self._i_frame_model = model = self.load_i_frame_model()
        return model

    def load_i_frame_model(self):
        config = self.config["model"]["i_frame"]

        from src.utils.model_factory import create_image_model

        model = create_image_model(config)

        model_path = self.resolve_path(config["ckpt_path"], default_source="checkpoints_mount")
        logging.info(f"loading image model from: {model_path}")

        state_dict = get_state_dict(model_path)
        model.load_state_dict(state_dict)
        model.eval()
        model.to(self.device)

        for p in model.parameters():
            p.requires_grad = False

        return model
        # could also compile the I-frame model here, but no big benefit
        # return self.torch_compile.compile(model, "I-frame model")

    @property
    def model_config(self) -> dict[str, Any]:
        return self.config["model"]["p_frame"]

    def create_model(self):
        from src.utils.model_factory import create_video_model

        config = self._resolve_nested_ckpt_paths(self.model_config)
        assert isinstance(config, dict)
        return create_video_model(config)

    @property
    def use_flat_parameters(self) -> bool:
        return self.get_config_by_path("train.flat_parameters", default=False, expected_type=bool)

    @property
    def compile_loss(self) -> bool:
        return self.get_config_by_path("train.compile_loss", default=True, expected_type=bool)

    def load_model(self, model_state, pretrained: bool | None = None):
        model = super().load_model(model_state, pretrained)
        if self.use_flat_parameters or self.compile_loss:
            # make_train_model compiles the wrapper that runs the model instead
            return model
        return self.torch_compile.compile(model, "training model")

    # Non-compile config keys read by Python-level guards in the compiled forward; changing them invalidates graphs.
    TORCH_COMPILE_GUARD_KEYS = (
        "train.dataset.patch_size",
        "train.dataset.batch_size",
        "train.cascade",
        "train.use_backprop_checkpoints",
    )

    @cached_property
    def torch_compile(self) -> TorchCompileManager:
        return TorchCompileManager(
            config=lambda: self.config,
            device=lambda: self.device,
            rank=lambda: self.rank,
            extra_reset_keys=self.TORCH_COMPILE_GUARD_KEYS,
        )

    def get_immutable_config_keys(self) -> tuple[str, ...]:
        return (
            *super().get_immutable_config_keys(),
            # the patch is installed at the first compile and stays for the rest of the process
            CompileSettings.FAST_CUDAGRAPH_RECORDING_KEY,
            # the training wrappers are built, and DDP is configured, when training starts
            "train.flat_parameters",
            "train.compile_loss",
            "train.ddp_gradient_as_bucket_view",
        )

    def on_config_changed(self, change_set: dict[str, bool]):
        super().on_config_changed(change_set)
        self.torch_compile.on_config_changed(change_set, self._compiled_model)

    def _resolve_nested_ckpt_paths(self, config):
        """Recursively resolve every ckpt_path string in a config tree. Needed for MoE models."""
        if isinstance(config, dict):
            return {
                k: (
                    self.resolve_path(v, default_source="checkpoints_mount")
                    if k == "ckpt_path" and isinstance(v, str)
                    else self._resolve_nested_ckpt_paths(v)
                )
                for k, v in config.items()
            }
        if isinstance(config, list):
            return [self._resolve_nested_ckpt_paths(v) for v in config]
        return config

    def initialize_model(self, model):
        if self._initialize_pretrained_part(model, "movement estimator", "train.mv_pretrain_path", "mv_module_names"):
            return
        if self._initialize_pretrained_part(model, "optic flow", "train.me_pretrain_path", "me_module_names"):
            return

    def _initialize_pretrained_part(self, model, part_name, config_path, module_names_attr):
        pretrain_path = self.resolve_path(
            self.get_config_by_path(config_path, default=None), default_source="checkpoints_mount"
        )
        if pretrain_path is None:
            return False

        logging.info(f"loading {part_name} weigths from {pretrain_path}")
        state = get_state_dict(pretrain_path)
        for prefix in getattr(model, module_names_attr):
            module = getattr(model, prefix)
            if isinstance(module, nn.Parameter):
                with torch.no_grad():
                    module.copy_(state[prefix])
            else:
                prefix_states = {}
                for n, p in state.items():
                    if len(n) > len(prefix) and n.startswith(prefix) and n[len(prefix)] == ".":
                        prefix_states[n[len(prefix) + 1 :]] = p

                getattr(model, prefix).load_state_dict(prefix_states)

        return True

    def make_train_model(self, model):
        if self.use_flat_parameters:
            # Under DDP, dynamo's DDPOptimizer splits compiled graphs at gradient bucket boundaries; the parameter
            # views would then cross split points as non-static CUDA graph inputs that are copied on every replay.
            if self._optimize_ddp is None:
                self._optimize_ddp = torch._dynamo.config.optimize_ddp
            torch._dynamo.config.optimize_ddp = False
            model = FlatParameters(model)
        if self.compile_loss:
            model = FrameLossStep(model)
        if self.use_flat_parameters or self.compile_loss:
            model = self.torch_compile.compile(model, f"training model ({type(model).__name__})")
        # model will be wrapped into DDP in prepare_for_epoch
        return ForwardPassWrapper(model)

    @staticmethod
    def get_unwrapped_model(model: torch.nn.Module | None):
        if isinstance(model, DistributedDataParallel):
            model = model.module
        if isinstance(model, ForwardPassWrapper):
            model = model.module
        if isinstance(model, FrameLossStep):
            model = model.model
        if isinstance(model, FlatParameters):
            model = model.module
        return model

    @property
    def _compiled_model(self) -> nn.Module | None:
        """The module compiled for training: the codec model or the wrapper that runs it."""
        model = self.model
        if isinstance(model, DistributedDataParallel):
            model = model.module
        if isinstance(model, ForwardPassWrapper):
            model = model.module
        return model

    @property
    def flat_parameters(self) -> FlatParameters | None:
        model = self._compiled_model
        if isinstance(model, FrameLossStep):
            model = model.model
        return model if isinstance(model, FlatParameters) else None

    def get_trainable_parameters(self):
        flat_parameters = self.flat_parameters
        if flat_parameters is not None:
            return list(flat_parameters.flats)
        return super().get_trainable_parameters()

    def load_optimizer(self, train_state):
        self._applied_lr_ratios_key = None
        optimizer = self.create_optimizer()
        if train_state is None:
            return optimizer
        opt_state = train_state["optimizer"]
        flat_parameters = self.flat_parameters
        if "optimizer_param_names" in train_state and self.model is not None:
            model = self.get_unwrapped_model(self.model)
            assert model is not None
            target_names = (
                [[n for n, _ in model.named_parameters()]]
                if flat_parameters is not None
                else optimizer_param_names(model, optimizer.param_groups)
            )
            opt_state = remap_optimizer_state_by_name(opt_state, train_state["optimizer_param_names"], target_names)
        if flat_parameters is not None:
            opt_state = flat_parameters.flatten_optimizer_state(opt_state)
        optimizer.load_state_dict(opt_state)
        keep_optimizer_implementation(optimizer)
        return optimizer

    def get_train_state(self, epoch):
        train_state = super().get_train_state(epoch)
        flat_parameters = self.flat_parameters
        if flat_parameters is not None:
            # Saved in the per-parameter layout so that training can resume with or without flat parameters.
            train_state["optimizer"] = flat_parameters.unflatten_optimizer_state(train_state["optimizer"])
            train_state["optimizer_param_names"] = [[n for n, _ in flat_parameters.module.named_parameters()]]
        elif self.optimizer is not None and self.model is not None:
            model = self.get_unwrapped_model(self.model)
            assert model is not None
            train_state["optimizer_param_names"] = optimizer_param_names(model, self.optimizer.param_groups)
        return train_state

    def create_optimizer(self):
        assert self.model is not None
        model = self.get_unwrapped_model(self.model)
        assert model is not None

        kwargs = self.get_config_by_path("train.optimizer.params", default=None)
        if kwargs is None:
            kwargs = {}
        else:
            kwargs = kwargs.copy()

        kwargs["lr"] = self.get_learning_rate(
            self.get_config_by_path("train.start_epoch", default=0, expected_type=numbers.Real)
        )

        from src.utils.optimizers import MuonAdamW, get_optimizer_type, muon_adamw_kwargs

        optimizer_type = get_optimizer_type(
            self.get_config_by_path("train.optimizer.type", default="AdamW", expected_type=str)
        )

        me_module_names = getattr(model, "me_module_names", None)
        lr_ratios = self.get_config_by_path("train.lr_ratios", default=None, expected_type=(dict, type(None)))
        flat_parameters = self.flat_parameters
        if optimizer_type is MuonAdamW:
            kwargs.update(muon_adamw_kwargs(model, flat_parameters, kwargs.get("muon_scope", "shape")))
        if flat_parameters is not None:
            if me_module_names is not None or lr_ratios:
                raise ValueError("train.flat_parameters does not support per-module optimizer parameter groups")
            return optimizer_type(flat_parameters.flats.parameters(), **kwargs)

        if lr_ratios:
            if me_module_names is not None:
                raise ValueError("train.lr_ratios cannot be combined with the motion estimation learning rate ratio")
            return optimizer_type(build_lr_ratio_groups(model, lr_ratios), **kwargs)

        if me_module_names is not None:
            me_params = []
            remainder = []
            for n, p in model.named_parameters():
                if self._has_prefix(n, me_module_names):
                    me_params.append(p)
                else:
                    remainder.append(p)

            return optimizer_type(
                [
                    {"params": me_params, "ratio": 0.01},
                    {"params": remainder, "ratio": 1.0},
                ],
                **kwargs,
            )
        else:
            return optimizer_type(model.parameters(), **kwargs)

    def prepare_for_training(self):
        super().prepare_for_training()
        model = self.get_unwrapped_model(self.model)
        assert model is not None
        steps = self.get_config_by_path("train.w8a8_quant_calibration_steps", default=4, expected_type=int)
        self._fq_calibrator.prepare(model, steps)

    @staticmethod
    def _has_prefix(name: str, prefixes: Iterable[str]):
        ln = len(name)
        for prefix in prefixes:
            lp = len(prefix)
            if ln > lp:
                if name.startswith(prefix) and name[lp] == ".":
                    return True
            elif ln == lp and name == prefix:
                return True

        return False

    def create_video_dataset(self, config, patch_w, patch_h, default_config):
        target_resolution = config.get("target_resolution", default_config.get("target_resolution"))
        exact_resizing = config.get("exact_resizing", default_config.get("exact_resizing", False))
        allow_tiling = config.get("allow_tiling", default_config.get("allow_tiling"))
        resampling_method = config.get("resampling_method", default_config.get("resampling_method"))
        frame_selection = config.get("frame_selection", default_config.get("frame_selection", "random"))
        max_frame_distance = config.get("max_frame_distance", default_config.get("max_frame_distance"))
        frame_distance = config.get("frame_distance", default_config.get("frame_distance"))
        random_flip = config.get("random_flip", default_config["random_flip"])
        n_frames = config.get("n_frames", default_config["n_frames"])
        thread_count = config.get("thread_count", default_config.get("thread_count"))
        precomputed_masks_path = config.get("precomputed_masks_path", default_config.get("precomputed_masks_path"))
        padding_simulation_prob = config.get(
            "padding_simulation_prob", default_config.get("padding_simulation_prob", 0.0)
        )
        padding_simulation_min = config.get("padding_simulation_min", default_config.get("padding_simulation_min", 0.0))
        padding_simulation_max = config.get(
            "padding_simulation_max", default_config.get("padding_simulation_max", 0.15)
        )
        padding_simulation_color = config.get(
            "padding_simulation_color", default_config.get("padding_simulation_color", "gray")
        )
        padding_simulation_alignment = config.get(
            "padding_simulation_alignment", default_config.get("padding_simulation_alignment", "bottom_right")
        )
        target_path = config.get("target_path")
        if target_path in (None, ""):
            target_description_path = None
        else:
            target_description_path = self.resolve_path(target_path)
        target_prob = config.get("target_prob", default_config.get("target_prob", 1.0))

        return FastVideoFolder(
            self.resolve_path(config["path"]),
            patch_w,
            patch_h,
            crop_method="random",
            target_resolution=target_resolution,
            exact_resizing=exact_resizing,
            allow_tiling=allow_tiling,
            resampling_method=resampling_method,
            frame_selection=frame_selection,
            max_frame_distance=max_frame_distance,
            frame_distance=frame_distance,
            random_flip=random_flip,
            frame_num=n_frames,
            thread_count=thread_count,
            precomputed_masks_path=precomputed_masks_path,
            padding_simulation_prob=padding_simulation_prob,
            padding_simulation_min=padding_simulation_min,
            padding_simulation_max=padding_simulation_max,
            padding_simulation_color=padding_simulation_color,
            padding_simulation_alignment=padding_simulation_alignment,
            target_description_path=target_description_path,
            target_prob=target_prob,
        )

    @staticmethod
    def _validate_data_sources_target_path(top_level_config, data_sources):
        """Validate `target_path` semantics when `train.dataset.data_sources` is used.

        Constraints enforced:
        - `train.dataset.target_path` must NOT be set alongside `data_sources`.
          The two are ambiguous together: a top-level value cannot be safely
          inherited (different sources may need different restored targets,
          or none at all), so we require the per-source declaration.
        - All active sources must agree on target presence: either every active source
          declares a non-empty real `target_path`, or none do. Mixed batches
          would emit a `target_video` key for some samples and not others,
          which crashes PyTorch's default_collate (KeyError on heterogeneous
          dict keys).
        """
        top_level_target_path = top_level_config.get("target_path")
        if top_level_target_path not in (None, ""):
            raise ValueError(
                "train.dataset.target_path must not be set when "
                "train.dataset.data_sources is used. Declare target_path "
                "inside each data source instead (it is strictly per-source)."
            )
        presences = {name: bool(ds.get("target_path")) for name, ds in data_sources.items()}
        if len(set(presences.values())) > 1:
            with_target = sorted(n for n, p in presences.items() if p)
            without_target = sorted(n for n, p in presences.items() if not p)
            raise ValueError(
                "Inconsistent target_path across data sources: "
                f"sources with target={with_target}, "
                f"sources without target={without_target}. "
                "All sources must agree on target presence "
                "(mixed batches would crash default_collate). "
            )

    def create_train_dataset(self):
        config = self.get_config_by_path("train.dataset", expected_type=dict)

        patch_w, patch_h = config["patch_size"]
        desired_length = config.get("desired_length")

        raw_data_sources = config.get("data_sources")
        data_sources = {"dataset": config} if raw_data_sources is None else raw_data_sources
        weights = [ds.get("weight") for ds in data_sources.values()]
        if all(w is None for w in weights):
            weights = None
        elif any(w is None for w in weights):
            raise ValueError("Either all or no datasets must have weights specified")
        elif raw_data_sources is not None:
            for name, ds in data_sources.items():
                w = ds["weight"]
                if not isinstance(w, numbers.Real) or not math.isfinite(w) or w < 0:
                    raise ValueError(f"Data source {name!r} weight must be finite and non-negative, got {w!r}")
            data_sources = {name: ds for name, ds in data_sources.items() if ds["weight"] > 0}
            weights = [ds["weight"] for ds in data_sources.values()]

        if not data_sources:
            raise ValueError("No active data sources are defined")
        if raw_data_sources is not None:
            self._validate_data_sources_target_path(config, data_sources)
        datasets = [self.create_video_dataset(ds, patch_w, patch_h, config) for ds in data_sources.values()]
        if desired_length is None and len(datasets) == 1:
            return datasets[0]
        if weights is None and desired_length is None:
            return torch.utils.data.ConcatDataset(datasets)

        return WeightedDataset(datasets, weights, desired_length)

    def prepare_for_epoch(self, epoch):
        super().prepare_for_epoch(epoch)

        assert self.model is not None
        assert self.optimizer is not None

        config = self.get_config_by_path("train", expected_type=dict)

        param_group = config.get("param_group", None)
        loss_type = config["loss_type"]
        is_cascaded = config["cascade"]
        is_rand_rate = config["random_rate"]
        transfer_weights = config["transfer_weights"]

        self._update_optimizer_params()

        self.drift_loss_weight = float(config.get("drift_loss_weight", 0.0))
        self.drift_feature_loss_weight = float(config.get("drift_feature_loss_weight", 0.0))
        self.use_drift_loss = self.drift_loss_weight > 0 or self.drift_feature_loss_weight > 0
        if self.use_drift_loss and self._compiled_model is not self.get_unwrapped_model(self.model):
            # The drift decoder bypasses the wrappers. Removing them unfreezes all parameters, so it comes first.
            self._remove_model_wrappers("drift losses")
        if config.get("distillation") and self._compiled_model is not self.get_unwrapped_model(self.model):
            self._remove_model_wrappers("distillation")
        if self.flat_parameters is not None:
            self._check_flat_parameters_support(config)

        model = self.get_unwrapped_model(self.model)
        assert model is not None
        if transfer_weights != "none":
            logging.info(f"running weight transfer: {transfer_weights}")
            model.copy_feature_extractor_weight(transfer_weights)

        only_me = False
        if param_group == "inter":
            only_me = True
            # train motion estimation and compensation blocks
            self._require_grad(model, model.mv_module_names, invert=False)
        elif param_group == "residue":
            # train residue network
            self._require_grad(model, model.mv_module_names, invert=True)
        elif param_group in (None, "both", "all"):
            modules_to_train = config.get("modules_to_train")
            if modules_to_train is not None:
                self._require_grad(model, modules_to_train, invert=False)
            elif self.flat_parameters is None:
                # train all parameters (flat parameters always train all of them)
                model.requires_grad_()
        else:
            assert False

        self.only_me = only_me

        noise_level = config.get("noise_level", 0.5)
        model.set_noise_level(noise_level)

        use_ckpt = bool(config.get("use_backprop_checkpoints", False))
        recon_ckpt = bool(config.get("backprop_checkpoint_recon", False))
        if recon_ckpt and not use_ckpt:
            raise ValueError("train.backprop_checkpoint_recon needs train.use_backprop_checkpoints")
        model.set_use_ckpt(use_ckpt, recon_module=recon_ckpt)
        distillation = config.get("distillation")
        resolved_model_cfg = self._resolve_nested_ckpt_paths(self.model_config)
        assert isinstance(resolved_model_cfg, dict)
        teacher_path = (distillation or {}).get("teacher_ckpt_path")
        self._distillation.configure(
            model,
            distillation,
            model_config=resolved_model_cfg,
            teacher_ckpt_path=self.resolve_path(teacher_path, default_source="checkpoints_mount")
            or self.pretrained_checkpoint_path,
            device=self.device,
        )

        self.is_cascaded = is_cascaded
        self.is_rand_rate = is_rand_rate

        if is_rand_rate:
            self._per_frame_qp_prob = float(config.get("random_rate_per_frame", 0.0))
            self._qp_transition_prob = float(config.get("qp_transition_prob", 0.0))
            if not (0.0 <= self._per_frame_qp_prob <= 1.0):
                raise ValueError(f"train.random_rate_per_frame ({self._per_frame_qp_prob}) must be within [0, 1]")
            if not (0.0 <= self._qp_transition_prob <= 1.0):
                raise ValueError(f"train.qp_transition_prob ({self._qp_transition_prob}) must be within [0, 1]")
            if self._per_frame_qp_prob + self._qp_transition_prob > 1.0 + 1e-6:
                raise ValueError(
                    f"train.random_rate_per_frame ({self._per_frame_qp_prob}) + "
                    f"train.qp_transition_prob ({self._qp_transition_prob}) must be <= 1.0"
                )

        from src.losses.codec import get_loss_func

        loss_args = {
            "loss_type": loss_type,
            "is_yuv420": self.is_yuv420,
            "mse_lambda_exponent": config.get("mse_lambda_exponent"),
            "bpp_weight": config.get("bpp_loss_weight"),
            "mse_y_weight": config.get("mse_y_weight"),
            "mse_yuv_420": config.get("mse_yuv_420"),
            "mse_yuv_mean_in_psnr": config.get("mse_yuv_mean_in_psnr"),
            "mse_rgb_weight": config.get("mse_rgb_weight"),
            "create_optic_flow_loss": self._create_optic_flow_loss,
            "auxiliary_models": self.auxiliary_models,
            "perceptual_loss_weight": config.get("perceptual_loss_weight"),
            "distortion_loss_weight": config.get("distortion_loss_weight"),
            "roi_weight": config.get("roi_weight"),
            "perceptual_rgb_weight": config.get("perceptual_rgb_weight"),
            "roi_bg_ratio": config.get("roi_bg_ratio"),
            "p_roi": config.get("p_roi"),
            "grid_loss_weight": config.get("grid_loss_weight"),
            "grid_chroma_weight": config.get("grid_chroma_weight"),
        }
        # A compiled loss is guarded on the loss module: keep it while its configuration is unchanged, and drop the
        # graphs compiled with the previous one when it changes.
        if not (self.compile_loss and self.loss_func is not None and loss_args == self._loss_func_args):
            if self.compile_loss and self.loss_func is not None:
                self.torch_compile.reset()
            self.loss_func = get_loss_func(**loss_args)
            self._loss_func_args = loss_args
        self.loss_func.to(self.device)

        self.clear_grad_for_y_q = config.get("clear_grad_for_y_q", False)

        # read brightness augmentation config
        ds_cfg = self.get_config_by_path("train.dataset", expected_type=dict)
        aug = ds_cfg.get("brightness_aug", None)
        if isinstance(aug, dict):
            self._brightness_aug = {
                "enabled": bool(aug.get("enabled", False)),
                "alpha_min": float(aug.get("alpha_min", 1.0)),
                "alpha_max": float(aug.get("alpha_max", 1.0)),
                "beta_min": float(aug.get("beta_min", 0.0)),
                "beta_max": float(aug.get("beta_max", 0.0)),
                "only_y_channel": bool(aug.get("only_y_channel", True)),
            }
        else:
            self._brightness_aug = None

        if (
            self.rank <= 0
            and self._brightness_aug is not None
            and self._brightness_aug["enabled"]
            and self._brightness_aug["only_y_channel"]
            and not self.is_yuv420
        ):
            logging.warning(
                "brightness_aug.only_y_channel=True has no effect when not using YUV420 mode; "
                "augmentation will be applied to all RGB channels"
            )

        n_frames = config["dataset"]["n_frames"]
        self.is_ref_image_cascaded = config.get("is_ref_image_cascaded", False)
        self.is_mv_feature_cascaded = config.get("is_mv_feature_cascaded", is_cascaded and n_frames < 8)

        frame_index_map: tuple[int, ...] | None = model.frame_index_map
        if frame_index_map is not None and n_frames < 15 and len(frame_index_map) > 4:
            frame_index_map = frame_index_map[:4]
        self.frame_index_map = frame_index_map

        self.initialize_lambdas(model)

        distortion_weights = config.get("distortion_weights")
        if distortion_weights is None:
            if "ssim" in loss_type:
                distortion_weights = [0.9, 1.1, 1.0]
            elif is_cascaded and n_frames >= 8:
                distortion_weights = [0.5, 1.2, 0.9]
            else:
                distortion_weights = [1.0, 2.0, 1.5]

        if len(distortion_weights) > 0:
            if frame_index_map is not None and config.get("reindex_distortion_weights", True):
                distortion_weights = [
                    distortion_weights[frame_index_map[idx % len(frame_index_map)]]
                    for idx in range(self.p_frame_offset, n_frames)
                ]

            if is_cascaded:
                first_frame_distortion_weight = config.get("first_frame_distortion_weight")
                if first_frame_distortion_weight is not None:
                    distortion_weights[0] = first_frame_distortion_weight

        if any(x != 1 for x in distortion_weights):
            self.distortion_weights = torch.tensor(distortion_weights, dtype=torch.float).to(self.device)
        else:
            self.distortion_weights = None

        frame_0_type = config.get("frame_0_type")
        if frame_0_type is None:
            frame_0_type = "i-frame" if n_frames > 3 else "pass-through"

        if frame_0_type == "i-frame":
            self.p_frame_offset = 1
            self.i_qp_map = self.get_i_frame_qp_map(self.qp_num)
        elif frame_0_type == "pass-through":
            self.p_frame_offset = 1
            self.i_qp_map = None
        elif frame_0_type == "none":
            self.p_frame_offset = 0
            self.i_qp_map = None
        else:
            raise ValueError(f"Unknown frame #0 type: {frame_0_type}")

        self.i_frame_dropout = config.get("i_frame_dropout", 0.0)

        self.drift_mode = config.get("drift_mode", "ane")
        _bptt = config.get("drift_bptt", 0)
        self.drift_bptt = 10**9 if _bptt == "full" else int(_bptt)
        self.drift_y_noise_level = float(config.get("drift_y_noise_level", 0.0))
        self.drift_feature_noise_level = float(config.get("drift_feature_noise_level", 0.0))
        self.drift_memory_noise_level = float(config.get("drift_memory_noise_level", 0.0))
        self.drift_lambda_exponent = float(config.get("drift_lambda_exponent", 1.0))
        self.drift_noise_dist = config.get("drift_noise_dist", "uniform")
        if self.drift_noise_dist not in ("uniform", "gaussian"):
            raise ValueError(f"drift_noise_dist must be 'uniform' or 'gaussian', got {self.drift_noise_dist!r}")
        drift_ane_opts = config.get("drift_ane") or {}
        self.drift_ane_simulate_ops = drift_ane_opts.get("simulate_ops", None)
        self.drift_ane_exact_conv = bool(drift_ane_opts.get("exact_conv", False))
        self._dpb_drift = None
        self._drift_bptt_count = 0

        if not is_cascaded:
            self.cascade_frame_ranges = None
        else:
            cascade_partition_frames = config.get("cascade_partition_frames", [])
            cascade_partition_frames = sorted(
                idx for idx in cascade_partition_frames if self.p_frame_offset < idx < n_frames
            )
            cascade_partition_frames.append(n_frames)
            self.cascade_frame_ranges = tuple(cascade_partition_frames)

        if self.rank >= 0:
            find_unused = not is_cascaded or (
                self.cascade_frame_ranges is not None and len(self.cascade_frame_ranges) > 1
            )
            if not find_unused:
                unwrapped = self.get_unwrapped_model(self.model)
                expert_schedule = getattr(unwrapped, "expert_schedule", None)
                num_experts = getattr(unwrapped, "num_experts", 1)
                if expert_schedule is not None and num_experts > 1:
                    all_experts_in_schedule = len(set(expert_schedule)) == num_experts
                    if not all_experts_in_schedule:
                        find_unused = True
            self._update_ddp_model(find_unused)

    def get_i_frame_qp_map(self, qp_num, *, suppress_rescale_mapping=False):
        i_qp_range = self.get_config_by_path("model.p_frame.i_qp_range", default=None)
        if i_qp_range is None and suppress_rescale_mapping:
            # suppress mapping when full i-frame q-point range is used
            return None

        i_qp_num = self.i_frame_model.get_qp_num()
        if i_qp_range is None:
            i_qp_min, i_qp_max = 0, i_qp_num - 1
        else:
            if not isinstance(i_qp_range, Sequence) or len(i_qp_range) != 2:
                raise ValueError(f"Invalid i-frame q-point range: {i_qp_range}")

            i_qp_min, i_qp_max = i_qp_range
            i_qp_min, i_qp_max = int(i_qp_min), int(i_qp_max)
            if not (0 <= i_qp_min <= i_qp_max < i_qp_num):
                raise ValueError(f"Invalid i-frame q-point range: {i_qp_min}, {i_qp_max}")

        if suppress_rescale_mapping and i_qp_min == 0 and i_qp_max == i_qp_num - 1:
            # suppress mapping when full i-frame q-point range is used
            return None

        return torch.linspace(i_qp_min, i_qp_max, qp_num, dtype=torch.int64, device=self.device)

    def _check_flat_parameters_support(self, config):
        unsupported = {
            "param_group": config.get("param_group") not in (None, "both", "all"),
            "modules_to_train": config.get("modules_to_train") is not None,
            "transfer_weights": config["transfer_weights"] != "none",
            "grad_norm_tracker": self.grad_norm_tracker is not None,
            # eager activation checkpointing would recompute with the frozen original parameters
            "train.compile_model: false": not self.torch_compile.enabled,
            # experts can share submodules, so a flat tensor could hold parameters that the active expert doesn't use
            "mixture-of-experts models": getattr(self.get_unwrapped_model(self.model), "num_experts", 1) > 1,
        }
        names = [name for name, is_used in unsupported.items() if is_used]
        if names:
            raise ValueError(f"train.flat_parameters does not support {', '.join(names)}")

    def _remove_model_wrappers(self, reason: str):
        """Continues training without flat parameters and the compiled loss, which do not support ``reason``."""
        assert self.optimizer is not None
        model = self.get_unwrapped_model(self.model)
        assert model is not None
        logging.warning(
            f"train.flat_parameters and train.compile_loss do not support {reason}; continuing without them"
        )

        optimizer_state = self.optimizer.state_dict()
        flat_parameters = self.flat_parameters
        if flat_parameters is not None:
            optimizer_state = flat_parameters.unflatten_optimizer_state(optimizer_state)
            with torch.no_grad():
                for p in model.parameters():
                    # own storage instead of views of the flat tensors
                    p.data = p.data.clone()
            model.requires_grad_()
            if self._optimize_ddp is not None:
                torch._dynamo.config.optimize_ddp = self._optimize_ddp

        # DDP is rebuilt in prepare_for_epoch
        self.model = None
        self.optimizer = None
        self.torch_compile.reset()
        self.model = ForwardPassWrapper(self.torch_compile.compile(model, "training model"))
        self.optimizer = optimizer = self.create_optimizer()
        optimizer.load_state_dict(optimizer_state)
        keep_optimizer_implementation(optimizer)

    def _clear_grad_for_y_q(self):
        model = self.get_unwrapped_model(self.model)
        assert model is not None
        flat_parameters = self.flat_parameters
        if flat_parameters is None:
            model.clear_grad_for_y_q()
            return

        names = self._y_q_parameter_names
        if names is None:
            # The model clears the gradients of its own parameters, which the flat tensors replace in training:
            # find out once which parameters it clears.
            parameters = dict(model.named_parameters())
            for p in parameters.values():
                p.grad = torch.zeros_like(p)
            model.clear_grad_for_y_q()
            self._y_q_parameter_names = names = [n for n, p in parameters.items() if p.grad is None]
            for p in parameters.values():
                p.grad = None
        flat_parameters.clear_grads(names)

    def _require_grad(self, model: nn.Module, prefixes: Sequence[str], *, invert: bool):
        trainable_count = 0
        frozen_count = 0
        trainable_params = 0
        frozen_params = 0

        for n, p in model.named_parameters():
            require_grad = self._has_prefix(n, prefixes)
            if invert:
                require_grad = not require_grad

            p.requires_grad = require_grad

            num_params = p.numel()
            if require_grad:
                trainable_count += 1
                trainable_params += num_params
            else:
                frozen_count += 1
                frozen_params += num_params

        logging.info(
            f"Parameter gradients configured: "
            f"{trainable_count} trainable ({trainable_params:,} params), "
            f"{frozen_count} frozen ({frozen_params:,} params)"
        )

    def _update_ddp_model(self, find_unused_parameters):
        model = self.model
        if isinstance(model, DistributedDataParallel):
            if model.find_unused_parameters == find_unused_parameters:
                return

            model = model.module

        self.model = DistributedDataParallel(
            model,
            find_unused_parameters=find_unused_parameters,
            # Lets param.grad alias the allreduce buckets so DDP skips copying gradients back after allreduce.
            gradient_as_bucket_view=self.get_config_by_path(
                "train.ddp_gradient_as_bucket_view", default=False, expected_type=bool
            ),
        )

    def _create_optic_flow_loss(self):
        optic_flow_loss = self._optic_flow_loss
        if optic_flow_loss is None:
            optic_flow_path = self.resolve_path(
                self.get_config_by_path("train.optic_flow_loss_path"), default_source="checkpoints_mount"
            )

            logging.info(f"loading optic flow loss weigths from {optic_flow_path}")

            from src.models.spynet import ME_Spynet

            optic_flow = ME_Spynet(3, 3, 0, 0, False)
            optic_flow.load_state_dict(get_state_dict(optic_flow_path))
            optic_flow.eval()

            from src.losses.optic_flow import OpticFlowLoss

            self._optic_flow_loss = optic_flow_loss = OpticFlowLoss(optic_flow)

        return optic_flow_loss

    def set_learning_rate(self, lr: float):
        assert self.optimizer is not None
        self._learning_rate = lr
        self._ensure_lr_ratios_applied()
        # in cascaded training, per-group ratios scale the learning rate (e.g. 0.01 for motion estimation);
        # lr_ratio (train.lr_ratios) always does
        is_cascaded = self.get_config_by_path("train.cascade", expected_type=bool)
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_ratio", 1) * (g.get("ratio", 1) if is_cascaded else 1)

    def _ensure_lr_ratios_applied(self) -> None:
        assert self.optimizer is not None
        lr_ratios = self.get_config_by_path("train.lr_ratios", default=None, expected_type=(dict, type(None)))
        if not lr_ratios:
            key: Any = (id(self.optimizer), None)
            if self._applied_lr_ratios_key != key:
                apply_lr_ratios(self.optimizer.param_groups, None)
                self._applied_lr_ratios_key = key
            return
        model = self.get_unwrapped_model(self.model)
        assert model is not None
        first_param = next(model.parameters(), None)
        ratios_key = tuple(sorted((str(k), float(v)) for k, v in lr_ratios.items()))
        key = (id(self.optimizer), id(model), id(first_param), ratios_key)
        if self._applied_lr_ratios_key == key:
            return
        apply_lr_ratios(self.optimizer.param_groups, lr_ratios_by_param(model, lr_ratios))
        self._applied_lr_ratios_key = key

    def _update_optimizer_params(self):
        params = self.get_config_by_path("train.optimizer.params", default=None)
        if params is None:
            return

        assert self.optimizer is not None
        groups = self.optimizer.param_groups
        for n, v in params.items():
            changed = False
            for g in groups:
                if g[n] == v:
                    continue

                if not changed:
                    logging.info(f"Setting optimizer parameter {n} = {v}")
                    changed = True

                g[n] = v

    def train_one_epoch(self, epoch):
        self._fq_calibrator.start_epoch()
        with self.torch_compile.epoch_scope() as on_step:
            self._on_train_step = on_step
            try:
                super().train_one_epoch(epoch)
            finally:
                self._on_train_step = None

    def train_step(self, epoch, step, batch):
        model = self.get_unwrapped_model(self.model)
        assert model is not None
        self._fq_calibrator.run_step(
            epoch,
            step,
            model,
            self.optimizer,
            self.torch_compile,
            lambda *, allow_guard_skip: self._train_step(epoch, step, batch, allow_guard_skip=allow_guard_skip),
        )

    def _train_step(self, epoch, step, batch, *, allow_guard_skip: bool = True):
        assert self.qp_num is not None
        assert self.training_lambdas is not None

        if allow_guard_skip and self._on_train_step is not None:
            self._on_train_step(self._fq_calibrator.effective_step(step))

        control_at_step = self.get_config_by_path("train.controller.at_step", default=False)
        if control_at_step:
            self.control_lambdas()

        videos = batch["video"]
        masks = batch.get("mask")
        target_videos = batch.get("target_video")

        # reshape batch to [batch x frame x channel x height x width]
        batch_size = videos.size(0)
        videos = videos.reshape(batch_size, -1, 3, *videos.shape[2:])
        n_frames = videos.size(1)
        assert n_frames > self.p_frame_offset

        if target_videos is not None:
            target_videos = target_videos.reshape(batch_size, n_frames, 3, *target_videos.shape[2:])

        if self.is_yuv420:
            # convert to yuv444
            videos = videos.flatten(0, 1)
            videos = rgb2ycbcr(videos)
            videos = videos.reshape(batch_size, n_frames, *videos.shape[1:])
            if target_videos is not None:
                target_videos = target_videos.flatten(0, 1)
                target_videos = rgb2ycbcr(target_videos)
                target_videos = target_videos.reshape(batch_size, n_frames, *target_videos.shape[1:])

        # apply brightness augmentation (identical draw on input and target)
        if self._brightness_aug is not None and self._brightness_aug["enabled"]:
            a, b = self._sample_alpha_beta((batch_size, 1, 1, 1, 1), videos.device)
            if self.is_yuv420:
                if self._brightness_aug.get("only_y_channel", True):
                    videos = self._apply_brightness_yuv_y(videos, a, b)
                    if target_videos is not None:
                        target_videos = self._apply_brightness_yuv_y(target_videos, a, b)
                else:
                    videos = self._apply_brightness_yuv_all(videos, a, b)
                    if target_videos is not None:
                        target_videos = self._apply_brightness_yuv_all(target_videos, a, b)
            else:
                videos = self._apply_brightness_rgb(videos, a, b)
                if target_videos is not None:
                    target_videos = self._apply_brightness_rgb(target_videos, a, b)

        # sample q-indices
        if self.is_rand_rate:
            per_frame_qp_prob = self._per_frame_qp_prob
            qp_transition_prob = self._qp_transition_prob
            if per_frame_qp_prob > 0.0 or qp_transition_prob > 0.0:
                q_index = torch.randint(self.qp_num, size=(batch_size, 1)).repeat(1, n_frames)
                for b in range(batch_size):
                    r = torch.rand(()).item()
                    if r < per_frame_qp_prob:
                        q_index[b] = torch.randint(self.qp_num, size=(n_frames,))
                    elif r < per_frame_qp_prob + qp_transition_prob and n_frames > 1:
                        n_trans = int(torch.randint(1, 3, size=()).item())
                        positions = torch.randperm(n_frames - 1)[: min(n_trans, n_frames - 1)] + 1
                        for tf in positions.sort().values.tolist():
                            q_index[b, tf:] = int(torch.randint(self.qp_num, size=()).item())
                    # else: keep the constant qp set above
            else:
                q_index = torch.randint(self.qp_num, size=(batch_size,))
        else:
            assert self.training_lambdas.size(0) == 64
            q_index = torch.randint(4, size=(batch_size,)) * 21

        if q_index.dim() == 1:
            q_index = q_index.unsqueeze(1).expand(-1, n_frames).contiguous()
        lambdas = self.training_lambdas[q_index]

        q_index = q_index.to(videos.device)
        lambdas = lambdas.to(videos.device)

        kwargs = {}
        if n_frames <= self.p_frame_offset + 1 and self.only_me:
            kwargs["only_me"] = self.only_me

        dpb: dict[str, Any] = {
            "ref_frame": None,
            "ref_feature": None,
            "ref_mv_feature": None,
            "ref_y": None,
            "ref_mv_y": None,
        }

        if self.use_drift_loss:
            self._dpb_drift = {
                "ref_frame": None,
                "ref_feature": None,
                "ref_mv_feature": None,
                "ref_y": None,
                "ref_mv_y": None,
            }
            self._drift_bptt_count = 0

        # obtain i-frame
        if self.p_frame_offset > 0:
            ref_frame = videos[:, 0]
            if self.i_frame_dropout > 0 and random.random() < self.i_frame_dropout:
                ref_frame = torch.full_like(ref_frame, 0.5)
            elif self.i_qp_map is not None:
                q_index_i = self.i_qp_map[q_index[:, 0]]
                with torch.no_grad():
                    ref_frame = self.i_frame_model(ref_frame, q_index=q_index_i, recon_only=True)
                    # make sure i-frame model does not produce NaNs
                    torch.nan_to_num_(ref_frame, 0.0, 0.0, 1.0)

            dpb["ref_frame"] = ref_frame

        # step over batch
        if n_frames <= self.p_frame_offset + 1 or not self.is_cascaded:
            metric_names, metric_values = self._step_by_frame(
                videos, dpb=dpb, q_index=q_index, lambdas=lambdas, masks=masks, target_videos=target_videos, **kwargs
            )
        else:
            metric_names, metric_values = self._step_by_clip(
                videos, dpb=dpb, q_index=q_index, lambdas=lambdas, masks=masks, target_videos=target_videos, **kwargs
            )

        # average and reduce metrics
        if n_frames > self.p_frame_offset + 1:
            metric_values /= n_frames - self.p_frame_offset
        assert metric_values is not None
        # Bin each clip by its first-frame q-index (approximate when q-index varies per frame).
        q_index_for_bins = q_index[:, 0].contiguous()
        q_index_for_bins, metric_values = self.all_gather_tensors(q_index_for_bins, metric_values)

        # accumulate metrics
        assert metric_names is not None
        self.add_step_metric("loss", metric_values[:, metric_names["loss"]].mean())
        for name in ("drift_pixel", "drift_feature"):
            if name in metric_names:
                self.add_step_metric(name, metric_values[:, metric_names[name]].mean())
        self.add_step_info(metric_names, metric_values, qp_num=self.qp_num, q_index=q_index_for_bins)

    def _step_by_frame(
        self,
        videos: torch.Tensor,
        *,
        dpb,
        q_index: torch.Tensor,
        lambdas: torch.Tensor,
        masks: torch.Tensor | None = None,
        target_videos: torch.Tensor | None = None,
        **kwargs,
    ):
        """Runs forward/backward pass over frames - optimizer takes a step after each frame and zeros gradients."""
        assert self.model is not None
        assert self.optimizer is not None
        assert self.loss_func is not None

        n_frames = videos.shape[1]
        clip_metric_names = None
        clip_metric_values = None
        for frame_idx in range(self.p_frame_offset, n_frames):
            x = videos[:, frame_idx]
            target_x = target_videos[:, frame_idx] if target_videos is not None else None
            mask = masks[:, frame_idx] if masks is not None else None

            self.optimizer.zero_grad()

            loss, dpb, metric_names, metric_values = self.model(
                self._frame_forward,
                x,
                dpb=dpb,
                q_index=q_index,
                frame_idx=frame_idx,
                lambdas=lambdas,
                is_last_frame=frame_idx == n_frames - 1,
                mask=mask,
                target_x=target_x,
                **kwargs,
            )

            loss.backward()
            if self.use_drift_loss:
                self._truncate_drift_bptt()
            if self.loss_func.bpp_weight == 0 and self.clear_grad_for_y_q:
                self._clear_grad_for_y_q()

            self.optimizer_step()

            if clip_metric_names is None:
                clip_metric_names = metric_names
                clip_metric_values = metric_values
            else:
                assert clip_metric_names == metric_names
                assert clip_metric_values is not None
                clip_metric_values += metric_values

        return clip_metric_names, clip_metric_values

    def _base_frame_forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        *,
        dpb,
        q_index: torch.Tensor,
        frame_idx: int,
        lambdas: torch.Tensor,
        mask: torch.Tensor | None = None,
        target_x: torch.Tensor | None = None,
        **kwargs,
    ):
        """Runs a forward pass over one frame, calculates frame loss and returns the metrics."""
        assert self.frame_index_map is not None
        assert self.loss_func is not None
        fa_idx = self.frame_index_map[frame_idx % len(self.frame_index_map)]

        frame_q_index = q_index[:, frame_idx]
        frame_lambdas = lambdas[:, frame_idx]

        if self.torch_compile.enabled:
            # Frame views inherit clip-length strides; normalize them so n_frames changes do not recompile.
            frame_q_index = with_standard_strides(frame_q_index)
            x = with_standard_strides(x)
            dpb["ref_frame"] = with_standard_strides(dpb.get("ref_frame"))

        if self.distortion_weights is not None:
            weight_idx = min(frame_idx - self.p_frame_offset, len(self.distortion_weights) - 1)
            frame_lambdas = frame_lambdas * self.distortion_weights[weight_idx]

        loss_target = target_x if target_x is not None else x

        if isinstance(model, FrameLossStep):
            if self.torch_compile.enabled:
                loss_target = with_standard_strides(loss_target)
                frame_lambdas = with_standard_strides(frame_lambdas)
                mask = with_standard_strides(mask)
            loss, dpb, metric_names, metric_values = model(
                x,
                dpb,
                q_index=frame_q_index,
                fa_idx=fa_idx,
                loss_func=self.loss_func,
                target=loss_target,
                lambdas=frame_lambdas,
                mask=mask,
                **kwargs,
            )
            # metrics are accumulated over frames, while the next CUDA graph replay may overwrite the output
            return loss, dpb, metric_names, metric_values.clone()

        rd = model(x, dpb, q_index=frame_q_index, fa_idx=fa_idx, **kwargs)

        ld = self.loss_func(rd, loss_target, lambdas=frame_lambdas, mask=mask)
        loss = ld.pop("loss")

        distill_metrics: dict[str, torch.Tensor | None] = {}
        if self._distillation.active:
            loss, distill_metrics = self._distillation(
                self.get_unwrapped_model(model), rd, loss_target, loss, reset_sequence=frame_idx == self.p_frame_offset
            )

        drift_pixel = drift_feature = None
        if self.use_drift_loss:
            drift_pixel, drift_feature = self._drift_step(model, rd, dpb, frame_q_index, fa_idx)
            drift_scale = frame_lambdas**self.drift_lambda_exponent
            loss = loss + drift_scale * (
                self.drift_loss_weight * drift_pixel + self.drift_feature_loss_weight * drift_feature
            )

        metric_names, metric_values = stack_frame_metrics(
            loss, rd, ld, drift_pixel=drift_pixel, drift_feature=drift_feature, **distill_metrics
        )
        return loss.mean(), rd["dpb"], metric_names, metric_values

    def _drift_step(self, model, rd, dpb, q_index, fa_idx):
        dpb_drift = self._dpb_drift
        if dpb_drift is not None and dpb_drift.get("ref_frame") is None and dpb.get("ref_frame") is not None:
            dpb_drift["ref_frame"] = dpb["ref_frame"].detach()

        dpb_out = rd["dpb"]
        y_res_q = rd["y_q"]
        if self.drift_y_noise_level > 0:
            y_res_q = tuple((self._drift_perturb(sym, self.drift_y_noise_level), scales) for sym, scales in y_res_q)

        with drift_simulation(
            self.drift_mode,
            device_type=dpb_out["ref_frame"].device.type,
            simu=self.drift_ane_simulate_ops,
            exact_conv=self.drift_ane_exact_conv,
        ):
            x_hat_drift, feat_drift, dpb_drift_out, _, _ = model.decode_core(
                dpb_drift, q_index, fa_idx, z_hat=rd["z_hat"], y_res_q=y_res_q
            )

        perturb_feature = self.drift_feature_noise_level > 0 or self.drift_memory_noise_level > 0
        if perturb_feature:
            dpb_drift_out, feat_drift = self._drift_perturb_dpb_feature(dpb_drift_out, feat_drift)

        self._dpb_drift = dpb_drift_out
        self._drift_bptt_count += 1
        if self._drift_bptt_count > self.drift_bptt:
            self._truncate_drift_bptt()

        drift_pixel = (dpb_out["ref_frame"] - x_hat_drift).pow(2).flatten(1).mean(dim=1)
        drift_feature = (dpb_out["ref_feature"] - feat_drift).pow(2).flatten(1).mean(dim=1)
        return drift_pixel, drift_feature

    def _drift_perturb_dpb_feature(self, dpb, feature):
        if dpb is None or feature is None:
            return dpb, feature

        if feature.shape[1] % 2 != 0:
            raise ValueError(f"drift feature noise expects an even channel count, got {feature.shape[1]}")

        feature_part, memory_part = feature.chunk(2, dim=1)
        if self.drift_feature_noise_level > 0:
            feature_part = self._drift_perturb(feature_part, self.drift_feature_noise_level)
        if self.drift_memory_noise_level > 0:
            memory_part = self._drift_perturb(memory_part, self.drift_memory_noise_level)
        feature = torch.cat((feature_part, memory_part), dim=1)
        dpb = dict(dpb)
        dpb["ref_feature"] = feature
        return dpb, feature

    def _drift_perturb(self, x, noise_level):
        if self.drift_noise_dist == "gaussian":
            noise = torch.randn_like(x) * (noise_level / 3**0.5)
        else:
            noise = torch.empty_like(x).uniform_(-noise_level, noise_level)
        return x + noise.detach()

    def _truncate_drift_bptt(self):
        if self._dpb_drift is not None:
            self._dpb_drift = {n: (v.detach() if torch.is_tensor(v) else v) for n, v in self._dpb_drift.items()}
        self._drift_bptt_count = 0

    def _frame_forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        *,
        dpb,
        q_index: torch.Tensor,
        frame_idx: int,
        lambdas: torch.Tensor,
        is_last_frame: bool,
        mask: torch.Tensor | None = None,
        **kwargs,
    ):
        """Runs a forward pass over one frame, updates the buffer and returns the metrics."""
        loss, dpb, metric_names, metric_values = self._base_frame_forward(
            model, x, dpb=dpb, q_index=q_index, frame_idx=frame_idx, lambdas=lambdas, mask=mask, **kwargs
        )
        if is_last_frame:
            dpb = None
        else:
            dpb = self.torch_compile.detach_carried(dpb)

        return loss, dpb, metric_names, metric_values

    def _step_by_clip(
        self,
        videos: torch.Tensor,
        *,
        dpb,
        q_index: torch.Tensor,
        lambdas: torch.Tensor,
        masks: torch.Tensor | None = None,
        target_videos: torch.Tensor | None = None,
        **kwargs,
    ):
        """Runs forward/backward pass over clip - optimizer takes a step after each clip, gradients
        are accumulated over frames."""
        assert self.model is not None
        assert self.optimizer is not None
        assert self.cascade_frame_ranges is not None

        frame_grad_clipper = self._create_frame_grad_clipper()

        clip_metric_names = None
        clip_metric_values = None

        self.optimizer.zero_grad()

        start_idx = self.p_frame_offset
        for frame_idx in self.cascade_frame_ranges:
            is_last = frame_idx == self.cascade_frame_ranges[-1]
            if not is_last and self.rank >= 0:
                context = self.model.no_sync()  # ty: ignore[not-callable]
            else:
                context = contextlib.nullcontext()

            with context:
                loss, dpb, metric_names, metric_values = self.model(
                    self._frame_range_forward,
                    videos,
                    start_idx,
                    frame_idx,
                    dpb=dpb,
                    q_index=q_index,
                    lambdas=lambdas,
                    return_dpb_frame=None if is_last else frame_idx - 1,
                    frame_grad_clipper=frame_grad_clipper,
                    masks=masks,
                    target_videos=target_videos,
                    **kwargs,
                )
                loss.backward()
                if self.use_drift_loss:
                    self._truncate_drift_bptt()
                if not is_last:
                    self.torch_compile.own_accumulated_grads(self.model.parameters())

            del loss

            if clip_metric_names is None:
                clip_metric_names = metric_names
                clip_metric_values = metric_values
            else:
                assert clip_metric_names == metric_names
                assert clip_metric_values is not None
                clip_metric_values += metric_values

            start_idx = frame_idx

        self.optimizer_step()

        if frame_grad_clipper is not None:
            self._add_frame_grad_stats(frame_grad_clipper)

        return clip_metric_names, clip_metric_values

    def _frame_range_forward(
        self,
        model: nn.Module,
        videos: torch.Tensor,
        start,
        stop,
        *,
        dpb,
        return_dpb_frame,
        q_index: torch.Tensor,
        lambdas: torch.Tensor,
        frame_grad_clipper: FrameGradClipper | None = None,
        masks: torch.Tensor | None = None,
        target_videos: torch.Tensor | None = None,
    ):
        """Runs a forward pass over a clip by frames and returns the average loss."""
        return_dpb = None
        clip_loss = None
        clip_metric_names = None
        clip_metric_values = None
        for frame_idx in range(start, stop):
            x = videos[:, frame_idx]
            target_x = target_videos[:, frame_idx] if target_videos is not None else None
            mask = masks[:, frame_idx] if masks is not None else None

            loss, dpb, metric_names, metric_values = self._base_frame_forward(
                model,
                x,
                dpb=dpb,
                q_index=q_index,
                frame_idx=frame_idx,
                lambdas=lambdas,
                mask=mask,
                target_x=target_x,
            )

            # Prepare dpb for next frame range
            if frame_idx == return_dpb_frame:
                # detach dpb tensors to avoid backpropagating through them; clone under compile since
                # CUDA graph replays in the next frame range would overwrite the output buffers
                return_dpb = self.torch_compile.detach_carried(dpb)

            # Prepare dpb for next frame
            if frame_idx != stop - 1:
                # If cascaded, detach only the tensors that are not cascaded
                if not self.is_ref_image_cascaded:
                    ref_frame = dpb.get("ref_frame")
                    if ref_frame is not None:
                        dpb["ref_frame"] = ref_frame.detach()
                if not self.is_mv_feature_cascaded:
                    ref_mv_feature = dpb.get("ref_mv_feature")
                    if ref_mv_feature is not None:
                        dpb["ref_mv_feature"] = ref_mv_feature.detach()

                if frame_grad_clipper is not None:
                    dpb = frame_grad_clipper.clip(dpb)

            if clip_loss is None:
                clip_loss = loss
            else:
                # not in place: with a compiled loss, the first frame's loss is a CUDA graph output
                clip_loss = clip_loss + loss

            if clip_metric_names is None:
                clip_metric_names = metric_names
                clip_metric_values = metric_values
            else:
                assert clip_metric_names == metric_names
                assert clip_metric_values is not None
                clip_metric_values += metric_values

        average_frame_loss = self.get_config_by_path("train.average_frame_loss", default=True)
        if average_frame_loss and (stop - start) > 1:
            clip_loss /= stop - start
        return clip_loss, return_dpb, clip_metric_names, clip_metric_values

    def _create_frame_grad_clipper(self):
        grad_limit = self.get_config_by_path("train.frame_grad_max_norm", expected_type=numbers.Real, default=0.0)
        if grad_limit <= 0:
            return None

        return FrameGradClipper(grad_limit, self.device)

    def _add_frame_grad_stats(self, frame_grad_clipper: FrameGradClipper):
        stats = frame_grad_clipper.stats
        self.all_reduce(stats)

        self.add_step_metric("frame_grad_norm", stats[0].item())
        self.add_step_metric("frame_grad_scale", stats[1].item())

    def test_model(self, epoch, model: Any):
        # DeQA-Score loads a large model; free CUDA graph memory pools only when it is going to run.
        with self.torch_compile.eval_scope(free_cudagraph_pools=self.is_benchmark_deqa_epoch(epoch)):
            self._test_model(epoch, model)

    def _test_model(self, epoch, model: Any):
        # Optional model optimizations for eval (may return a copy)
        eval_config = self.get_config_by_path("model.p_frame", expected_type=dict, default={})
        model = model.prepare_for_eval(eval_config)

        model.eval()
        # clear outdated PMF distributions
        model.reset_encoder_pmf()
        self.run_benchmark_test(
            epoch,
            i_frame_model=lambda: self.i_frame_model,
            p_frame_model=model,
            i_frame_qp_map=self.get_i_frame_qp_map(model.get_qp_num(), suppress_rescale_mapping=True),
        )
        if self._auxiliary_models is not None:
            self._auxiliary_models.offload_heavy_models()

    def _sample_alpha_beta(self, shape, device):
        assert self._brightness_aug is not None
        a = torch.empty(shape, device=device).uniform_(
            self._brightness_aug["alpha_min"], self._brightness_aug["alpha_max"]
        )
        b = torch.empty(shape, device=device).uniform_(
            self._brightness_aug["beta_min"], self._brightness_aug["beta_max"]
        )
        return a, b

    def _apply_brightness_rgb(self, videos: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # videos: [B, F, 3, H, W] in [0,1]; apply the given per-video a,b to all frames
        return (a * videos + b).clamp_(0.0, 1.0)

    def _apply_brightness_yuv_y(self, videos: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # videos: [B, F, 3, H, W] in [0,1]; apply the given per-video a,b to the Y channel
        y = videos[:, :, :1, :, :]  # [B, F, 1, H, W]
        videos[:, :, :1, :, :] = (a * y + b).clamp_(0.0, 1.0)
        return videos

    def _apply_brightness_yuv_all(self, videos: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # videos: [B, F, 3, H, W] in [0,1]; apply the given per-video a,b to all YUV channels
        return (a * videos + b).clamp_(0.0, 1.0)


if __name__ == "__main__":
    TrainVideoApp().main()
