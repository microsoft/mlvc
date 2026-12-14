# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import shutil
import sys
import tarfile
import tempfile
import time
from collections import namedtuple
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from ._runtime import (
    ONNX_EP_SPECS,
    find_ep_devices,
    has_cuda_gpu,
    resolve_onnx_runtime,
    resolve_torch_device,
    select_ep_device,
    to_coreml_compute_units,
)
from .types import (
    ComputeUnit,
    ModelPartMetadata,
    ModelPrecision,
    ModelType,
    OnnxExecutionProvider,
    RuntimeParams,
    TensorLayout,
)


class ModelWrapper:
    def __init__(
        self,
        model_type: ModelType,
        model: Any,
        metadata: ModelPartMetadata,
        runtime_params: RuntimeParams,
        *,
        torch_device: torch.device | None = None,
    ) -> None:
        self._model_type = model_type
        self._model = model
        self._metadata = metadata
        self._runtime_params = runtime_params
        self._input_type = namedtuple("ModelWrapperInput", [field.name for field in metadata.input_fields])
        self._output_type = namedtuple("ModelWrapperOutput", [field.name for field in metadata.output_fields])
        self._inference_time = 0.0
        self._torch_device = torch_device
        if self._torch_device is None and model_type == ModelType.TORCH and isinstance(model, torch.nn.Module):
            tensor = next(model.parameters(), None)
            if tensor is None:
                tensor = next(model.buffers(), None)
            self._torch_device = tensor.device if tensor is not None else torch.device("cpu")
        self._coreml_image_inputs: set[str] = set()
        if model_type == ModelType.COREML and hasattr(model, "get_spec"):
            spec = model.get_spec()
            func_name = getattr(model, "function_name", None)
            if func_name and spec.description.functions:
                func_desc = next((f for f in spec.description.functions if f.name == func_name), None)
                input_descs = func_desc.input if func_desc is not None else spec.description.input
            else:
                input_descs = spec.description.input
            self._coreml_image_inputs = {inp.name for inp in input_descs if inp.type.WhichOneof("Type") == "imageType"}

    @classmethod
    def load_converted_model(
        cls,
        model_type: ModelType,
        model_path: Path | str,
        metadata: ModelPartMetadata,
        runtime_params: RuntimeParams,
        function_name: str | None = None,
    ):

        if function_name is not None and model_type != ModelType.COREML:
            raise ValueError("Function name is only supported for CoreML models")

        torch_device: torch.device | None = None
        if model_type == ModelType.ONNX:
            model = _load_onnx_model(model_path, runtime_params)
        elif model_type == ModelType.COREML:
            model = _load_coreml_model(model_path, runtime_params, function_name)
        elif model_type == ModelType.TORCH:
            model, torch_device = _load_torch_model(model_path, runtime_params)
        else:
            raise NotImplementedError(f"Model type {model_type} not implemented")

        wrapper = cls(
            model_type=model_type,
            model=model,
            metadata=metadata,
            runtime_params=runtime_params,
            torch_device=torch_device,
        )
        return wrapper

    @torch.inference_mode()
    def predict(self, inputs: NamedTuple) -> Any:
        # Prepare input
        model_inputs = self._input_type(
            **{
                field.name: self._transform_input(getattr(inputs, field.name), field.layout, field.name)
                for field in self._metadata.input_fields
            }
        )

        # Predict
        if self._model_type == ModelType.TORCH:
            _sync_torch_device(self._torch_device)
        predict_start = time.perf_counter()
        if self._model_type == ModelType.TORCH:
            model_outputs = self._model(**model_inputs._asdict())._asdict()
            _sync_torch_device(self._torch_device)
        elif self._model_type == ModelType.ONNX:
            model_outputs = self._model.run(None, model_inputs._asdict())
            model_outputs = self._output_type(*model_outputs)._asdict()
        elif self._model_type == ModelType.COREML:
            model_outputs = self._model.predict(model_inputs._asdict())
        else:
            raise NotImplementedError(f"Model type {self._model_type} not implemented")
        self._inference_time = time.perf_counter() - predict_start

        # Prepare output
        model_outputs = self._output_type(
            **{
                field.name: self._transform_output(model_outputs[field.name], field.layout)
                for field in self._metadata.output_fields
            }
        )
        return model_outputs

    def _transform_input(self, value: np.ndarray, layout: TensorLayout | None, field_name: str = "") -> Any:
        if not isinstance(value, np.ndarray):
            raise ValueError(f"Input must be a np.ndarray, got {type(value)}")

        if self._model_type == ModelType.COREML:
            if field_name in self._coreml_image_inputs:
                if value.dtype != np.uint8 or value.ndim != 4 or value.shape[:2] != (1, 1):
                    raise ValueError(
                        f"CoreML image input '{field_name}' requires uint8 [1, 1, H, W], got {value.dtype} {value.shape}"
                    )
                from PIL import Image

                return Image.fromarray(np.ascontiguousarray(value[0, 0]), mode="L")
            # For CoreML it is more efficient to always use float32 inputs
            if value.dtype == np.float16:
                # Use torch for faster conversion
                value = torch.from_numpy(value).to(torch.float32).numpy()
        else:
            # Convert input to model precision
            dtype = ModelPrecision.to_numpy_dtype(self._metadata.precision)
            if value.dtype in [np.float16, np.float32] and value.dtype != dtype:
                value = value.astype(dtype)

        if layout == TensorLayout.NHWC:
            value = np.ascontiguousarray(value.transpose(0, 2, 3, 1))

        if self._model_type == ModelType.TORCH:
            tensor = torch.from_numpy(value)
            if self._torch_device is not None and tensor.device != self._torch_device:
                tensor = tensor.to(self._torch_device)
            return tensor
        return value

    def _transform_output(self, value, layout: TensorLayout | None) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        elif self._model_type == ModelType.COREML and not isinstance(value, np.ndarray):
            from PIL import Image

            if isinstance(value, Image.Image):
                if value.mode != "L":
                    raise ValueError(f"CoreML image output requires grayscale ('L') mode, got {value.mode!r}")
                value = np.array(value, dtype=np.uint8)[np.newaxis, np.newaxis, :, :]

        dtype = ModelPrecision.to_numpy_dtype(self._metadata.precision)
        torch_dtype = ModelPrecision.to_torch_dtype(self._metadata.precision)
        if value.dtype in [np.float16, np.float32] and value.dtype != dtype:
            # Use torch for faster conversion
            value = torch.from_numpy(value).to(dtype=torch_dtype).numpy()
        if layout == TensorLayout.NHWC:
            value = np.ascontiguousarray(value.transpose(0, 3, 1, 2))
        return value

    @property
    def metadata(self) -> ModelPartMetadata:
        return self._metadata

    @property
    def torch_model(self) -> torch.nn.Module:
        if self._model_type != ModelType.TORCH:
            raise ValueError("Model is not a torch model")
        return self._model

    @property
    def model_type(self) -> ModelType:
        return self._model_type

    @property
    def model(self) -> Any:
        return self._model

    @property
    def inference_time(self) -> float:
        return self._inference_time

    @property
    def runtime_params(self) -> RuntimeParams:
        return self._runtime_params


_CUDA_DLLS_PRELOADED = False


def _load_onnx_model(model_path: Path | str, runtime_params: RuntimeParams):
    global _CUDA_DLLS_PRELOADED
    import onnxruntime as ort

    provider, compute_unit = resolve_onnx_runtime(
        runtime_params.onnx_execution_provider,
        runtime_params.compute_unit,
    )
    provider_name = ONNX_EP_SPECS[provider].ort_name
    print(f"Loading ONNX model from {model_path} with execution provider {provider.value} ({compute_unit.value})")

    sess_options = ort.SessionOptions()
    # sess_options.intra_op_num_threads = 1  # To match roottools results
    # sess_options.log_severity_level = 0

    provider_options: dict[str, str] = {}
    if provider == OnnxExecutionProvider.CPU:
        sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    elif provider in (OnnxExecutionProvider.OPENVINO, OnnxExecutionProvider.QNN):
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if compute_unit == ComputeUnit.NPU:
            sess_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            if provider == OnnxExecutionProvider.QNN:
                provider_options = {
                    "htp_performance_mode": "burst",
                    "htp_graph_finalization_optimization_mode": "3",
                }

    provider_options.update(runtime_params.onnx_provider_options)

    providers: list | None = None
    ep_devices = find_ep_devices(provider, compute_unit)
    if ep_devices:
        device = select_ep_device(ep_devices, compute_unit)
        sess_options.add_provider_for_devices([device], provider_options)
    elif provider == OnnxExecutionProvider.CUDA and compute_unit == ComputeUnit.GPU and has_cuda_gpu():
        # Built-in CUDA EP in onnxruntime-gpu may be listed in available providers without an EP device entry.
        providers = [(provider_name, provider_options)]
    else:
        raise RuntimeError(f"Requested ONNX EP {provider_name} ({compute_unit.value}) not found in available devices")

    if (
        provider == OnnxExecutionProvider.CUDA
        and not _CUDA_DLLS_PRELOADED
        and sys.platform.startswith("linux")
        and hasattr(ort, "preload_dlls")
    ):
        ort.preload_dlls(msvc=False)
        _CUDA_DLLS_PRELOADED = True

    model = ort.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=providers,
        enable_fallback=False,
    )
    active_providers = model.get_providers()
    if not active_providers or active_providers[0] != provider_name:
        raise RuntimeError(
            f"Requested ONNX EP {provider_name} ({compute_unit.value}) is not active; "
            f"session providers: {active_providers}"
        )
    print(f"Loading ONNX model from {model_path} with execution provider {provider.value} ({compute_unit.value}) done")
    return model


def _load_coreml_model(
    model_path: Path | str,
    runtime_params: RuntimeParams,
    function_name: str | None,
):
    import coremltools as ct

    compute_units = to_coreml_compute_units(runtime_params.compute_unit)
    optimization_hints = {}
    if runtime_params.coreml_fast_prediction:
        optimization_hints["specializationStrategy"] = ct.SpecializationStrategy.FastPrediction

    try:
        tmp_model_path = None
        if Path(model_path).suffix == ".tar":
            tmp_model_path = tempfile.mkdtemp(suffix=".mlpackage")
            with tarfile.open(model_path, "r") as tar:
                tar.extractall(path=tmp_model_path)

        model = ct.models.MLModel(
            str(model_path) if tmp_model_path is None else str(tmp_model_path),
            compute_units=compute_units,
            optimization_hints=optimization_hints,
            function_name=function_name,
        )
    finally:
        if tmp_model_path is not None:
            shutil.rmtree(tmp_model_path, ignore_errors=True)

    return model


def _sync_torch_device(device: torch.device | None) -> None:
    if device is None:
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _load_torch_model(model_path: Path | str, runtime_params: RuntimeParams) -> tuple[Any, torch.device]:
    device = resolve_torch_device(runtime_params.compute_unit)
    model = torch.load(str(model_path), weights_only=False)
    model = model.to(device)
    model.eval()
    return model, device
