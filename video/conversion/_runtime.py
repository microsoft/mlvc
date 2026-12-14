# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import logging
import sys
from dataclasses import dataclass
from typing import Any

import torch

from .types import (
    ComputeUnit,
    OnnxExecutionProvider,
    TargetDevice,
)


@dataclass(frozen=True)
class OnnxEpSpec:
    ort_name: str
    plugin_module: str | None = None
    npu_target_device: TargetDevice | None = None


# Insertion order defines NPU auto-detection priority when npu_target_device is set.
ONNX_EP_SPECS: dict[OnnxExecutionProvider, OnnxEpSpec] = {
    OnnxExecutionProvider.CPU: OnnxEpSpec("CPUExecutionProvider"),
    OnnxExecutionProvider.CUDA: OnnxEpSpec("CUDAExecutionProvider"),
    OnnxExecutionProvider.QNN: OnnxEpSpec("QNNExecutionProvider", "onnxruntime_qnn", TargetDevice.QUALCOMM),
    OnnxExecutionProvider.OPENVINO: OnnxEpSpec(
        "OpenVINOExecutionProvider", "onnxruntime_ep_openvino", TargetDevice.INTEL
    ),
}

_GPU_PROVIDERS: tuple[OnnxExecutionProvider, ...] = (
    OnnxExecutionProvider.CUDA,
    OnnxExecutionProvider.QNN,
    OnnxExecutionProvider.OPENVINO,
)

_COMPUTE_UNIT_PRIORITY: tuple[ComputeUnit, ...] = (
    ComputeUnit.NPU,
    ComputeUnit.GPU,
    ComputeUnit.CPU,
)


def ensure_plugin_ep_registered(provider: OnnxExecutionProvider, *, ignore_errors: bool = False) -> bool:
    spec = ONNX_EP_SPECS[provider]
    if spec.plugin_module is None:
        return True

    import onnxruntime as ort

    if spec.ort_name in ort.get_available_providers():
        return True

    try:
        plugin = importlib.import_module(spec.plugin_module)
        ort.register_execution_provider_library(spec.ort_name, plugin.get_library_path())
    except ModuleNotFoundError as exc:
        if exc.name == spec.plugin_module:
            if ignore_errors:
                return False
            raise RuntimeError(
                f"ONNX plugin EP {spec.ort_name} requires package '{spec.plugin_module}', which is not installed"
            ) from exc
        if ignore_errors:
            logging.warning(f"Failed to import ONNX plugin EP {spec.ort_name}: {exc}")
            return False
        raise
    except Exception as exc:
        if "already registered" in str(exc).lower():
            return True
        if ignore_errors:
            logging.warning(f"Failed to register ONNX plugin EP {spec.ort_name}: {exc}")
            return False
        raise

    return True


def _register_available_plugin_eps() -> None:
    for provider, spec in ONNX_EP_SPECS.items():
        if spec.plugin_module is not None:
            ensure_plugin_ep_registered(provider, ignore_errors=True)


def _get_ort_device_type(ort: Any, compute_unit: ComputeUnit) -> Any:
    return {
        ComputeUnit.CPU: ort.OrtHardwareDeviceType.CPU,
        ComputeUnit.GPU: ort.OrtHardwareDeviceType.GPU,
        ComputeUnit.NPU: ort.OrtHardwareDeviceType.NPU,
    }[compute_unit]


def find_ep_devices(provider: OnnxExecutionProvider, compute_unit: ComputeUnit) -> list[Any]:
    import onnxruntime as ort

    provider_name = ONNX_EP_SPECS[provider].ort_name
    hw_device_type = _get_ort_device_type(ort, compute_unit)
    return [d for d in ort.get_ep_devices() if d.ep_name == provider_name and d.device.type == hw_device_type]


def has_cuda_gpu() -> bool:
    import onnxruntime as ort

    if find_ep_devices(OnnxExecutionProvider.CUDA, ComputeUnit.GPU):
        return True
    provider_name = ONNX_EP_SPECS[OnnxExecutionProvider.CUDA].ort_name
    return provider_name in ort.get_available_providers() and torch.cuda.is_available()


def _has_ep_device(provider: OnnxExecutionProvider, compute_unit: ComputeUnit) -> bool:
    if provider == OnnxExecutionProvider.CUDA and compute_unit == ComputeUnit.GPU:
        return has_cuda_gpu()
    return bool(find_ep_devices(provider, compute_unit))


def _find_onnx_npu() -> tuple[OnnxExecutionProvider, TargetDevice] | None:
    for provider, spec in ONNX_EP_SPECS.items():
        if spec.npu_target_device is not None and find_ep_devices(provider, ComputeUnit.NPU):
            return provider, spec.npu_target_device
    return None


def select_ep_device(ep_devices: list[Any], compute_unit: ComputeUnit) -> Any:
    if compute_unit != ComputeUnit.GPU or len(ep_devices) == 1:
        return ep_devices[0]

    def _gpu_rank(device: Any) -> int:
        raw = device.device.metadata.get("DxgiHighPerformanceIndex")
        try:
            value = int(raw)
            return value if value >= 0 else sys.maxsize
        except (TypeError, ValueError):
            return sys.maxsize

    return min(ep_devices, key=_gpu_rank)


def has_onnx_device(provider: OnnxExecutionProvider, compute_unit: ComputeUnit) -> bool:
    if provider == OnnxExecutionProvider.AUTO or compute_unit == ComputeUnit.AUTO:
        raise ValueError("has_onnx_device requires concrete provider and compute_unit values")
    if not ensure_plugin_ep_registered(provider, ignore_errors=True):
        return False
    return _has_ep_device(provider, compute_unit)


def detect_onnx_npu_target_device() -> TargetDevice:
    _register_available_plugin_eps()
    detected = _find_onnx_npu()
    return detected[1] if detected is not None else TargetDevice.GENERIC


def resolve_onnx_runtime(
    provider: OnnxExecutionProvider = OnnxExecutionProvider.AUTO,
    compute_unit: ComputeUnit = ComputeUnit.AUTO,
) -> tuple[OnnxExecutionProvider, ComputeUnit]:
    if provider == OnnxExecutionProvider.AUTO:
        if compute_unit == ComputeUnit.CPU:
            return OnnxExecutionProvider.CPU, ComputeUnit.CPU

        _register_available_plugin_eps()
        if compute_unit in (ComputeUnit.AUTO, ComputeUnit.NPU):
            detected = _find_onnx_npu()
            if detected is not None:
                return detected[0], ComputeUnit.NPU
            if compute_unit == ComputeUnit.NPU:
                raise RuntimeError("No supported ONNX NPU execution provider device found")

        if compute_unit in (ComputeUnit.AUTO, ComputeUnit.GPU):
            for gpu_provider in _GPU_PROVIDERS:
                if _has_ep_device(gpu_provider, ComputeUnit.GPU):
                    return gpu_provider, ComputeUnit.GPU
            if compute_unit == ComputeUnit.GPU:
                raise RuntimeError("No supported ONNX GPU execution provider device found")

        return OnnxExecutionProvider.CPU, ComputeUnit.CPU

    ensure_plugin_ep_registered(provider, ignore_errors=False)

    if compute_unit != ComputeUnit.AUTO:
        return provider, compute_unit

    if provider == OnnxExecutionProvider.CPU:
        return OnnxExecutionProvider.CPU, ComputeUnit.CPU
    if provider == OnnxExecutionProvider.CUDA:
        return OnnxExecutionProvider.CUDA, ComputeUnit.GPU

    for candidate_unit in _COMPUTE_UNIT_PRIORITY:
        if _has_ep_device(provider, candidate_unit):
            return provider, candidate_unit
    raise RuntimeError(f"No available device found for ONNX EP {provider.value}")


def resolve_coreml_compute_unit(compute_unit: ComputeUnit) -> ComputeUnit:
    return ComputeUnit.NPU if compute_unit == ComputeUnit.AUTO else compute_unit


def to_coreml_compute_units(compute_unit: ComputeUnit) -> Any:
    import coremltools as ct

    resolved = resolve_coreml_compute_unit(compute_unit)
    return {
        ComputeUnit.CPU: ct.ComputeUnit.CPU_ONLY,
        ComputeUnit.GPU: ct.ComputeUnit.CPU_AND_GPU,
        ComputeUnit.NPU: ct.ComputeUnit.CPU_AND_NE,
    }[resolved]


def resolve_torch_device(compute_unit: ComputeUnit) -> torch.device:
    if compute_unit in (ComputeUnit.AUTO, ComputeUnit.CPU):
        return torch.device("cpu")
    if compute_unit == ComputeUnit.NPU:
        raise ValueError("PyTorch models do not support NPU compute unit")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("No supported PyTorch GPU device available")
