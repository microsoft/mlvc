# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coremltools.optimize.torch.quantization import (
    LinearQuantizer,
    LinearQuantizerConfig,
    ModuleLinearQuantizerConfig,
)

from ..types import (
    ConversionMetadata,
    ImageFormat,
    ModelData,
    ModelPartMetadata,
    ModelPrecision,
    ModelType,
    TensorLayout,
)
from ..utils import iter_namedtuple, to_torch_namedtuple
from . import _coreml_utils  # noqa: F401
from ._base_exporter import _IMAGE_FIELDS, BaseExporter


def _quantize(model: torch.nn.Module, example_model_data: list[ModelData]) -> torch.nn.Module:
    # Only for benchmarking purposes, highly degrades model accuracy

    config = LinearQuantizerConfig(
        global_config=ModuleLinearQuantizerConfig(
            quantization_scheme="symmetric",
            milestones=[0, 1000, 1000, 0],
            # weight_per_channel=False
        )
    )
    quantizer = LinearQuantizer(model, config)
    example_inputs = example_model_data[-1].inputs
    model_prepared = quantizer.prepare(example_inputs=to_torch_namedtuple(example_inputs))
    model_prepared.eval()
    quantizer.step()

    # For time being, use example data to gather quantization parameters
    with torch.no_grad():
        model_prepared.eval()
        print(f"Running model to gather quantization parameters... ({len(example_model_data)} steps)")
        for example_data in example_model_data:
            model_prepared(*example_data.inputs)

    quantized_model = quantizer.finalize()
    return quantized_model


class CoreMLExporter(BaseExporter):
    def __init__(
        self,
        quantize_int8: bool = False,
        minimum_deployment_target: str | None = None,
        coreml_prepend_pass_pipelines=None,
        coreml_append_pass_pipelines: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(model_type=ModelType.COREML, **kwargs)
        if TensorLayout.NHWC in (self._image_layout, self._feature_layout):
            raise ValueError("CoreML exporter only supports NCHW layouts")
        if coreml_append_pass_pipelines is None:
            coreml_append_pass_pipelines = [
                "mlvc::fast_prediction_workaround",
                "mlvc::pixel_shuffle_workaround",
                "mlvc::split_gated_conv",
                "mlvc::gather_first",
            ]
        if coreml_prepend_pass_pipelines is None:
            coreml_prepend_pass_pipelines = (
                ["mlvc::optimize_nv12_io"] if self._split_model.image_format == ImageFormat.NV12 else []
            )
        self._quantize_int8 = quantize_int8
        self._minimum_deployment_target = minimum_deployment_target
        self._coreml_prepend_pass_pipelines = coreml_prepend_pass_pipelines
        self._coreml_append_pass_pipelines = coreml_append_pass_pipelines

    @torch.inference_mode()
    def _export(
        self,
        model_name: str,
        model: torch.nn.Module,
        example_model_data: list[ModelData],
        output_path: Path,
        fake_quantized: bool = False,
    ) -> ModelPartMetadata:
        metadata = self._compose_model_part_metadata(model, example_model_data[-1])
        if self._quantize_int8:
            print("Quantizing model...")
            model = _quantize(model, example_model_data)

        example_input = example_model_data[-1].inputs
        example_output = example_model_data[-1].outputs
        traced_model = torch.jit.trace(model, example_inputs=to_torch_namedtuple(example_input))
        print(f"{model_name} traced successfully")

        def _dtype_mapping(dtype):
            if np.issubdtype(dtype, np.floating):
                return np.float32 if self._precision == ModelPrecision.FP32 else np.float16
            return dtype

        is_nv12 = self._split_model.image_format == ImageFormat.NV12

        def _make_io_type(field: str, value: np.ndarray, *, is_input: bool):
            if is_nv12 and field in _IMAGE_FIELDS and value.dtype == np.uint8:
                if (
                    value.ndim != 4
                    or value.shape[:2] != (1, 1)
                    or min(value.shape[2:]) <= 0
                    or value.shape[2] % 3 != 0
                    or value.shape[3] % 2 != 0
                ):
                    raise ValueError(f"CoreML NV12 '{field}' requires shape [1, 1, 3*H/2, even W], got {value.shape}")
                return ct.ImageType(
                    shape=value.shape if is_input else None,
                    color_layout=ct.colorlayout.GRAYSCALE,
                    name=field,
                )
            return ct.TensorType(
                shape=value.shape if is_input else None,
                dtype=_dtype_mapping(value.dtype),
                name=field,
            )

        inputs = [_make_io_type(field, value, is_input=True) for field, value in iter_namedtuple(example_input)]
        outputs = [_make_io_type(field, value, is_input=False) for field, value in iter_namedtuple(example_output)]

        has_int8_quantization = any(
            node.kind() in ("aten::quantize_per_tensor", "aten::quantize_per_channel")
            for node in traced_model.inlined_graph.nodes()
        )
        append_passes = list(self._coreml_append_pass_pipelines)
        if has_int8_quantization and "mlvc::merge_const_gathers" not in append_passes:
            # keeps the int8 ops on the Neural Engine (see the pass)
            append_passes.insert(0, "mlvc::merge_const_gathers")

        pipeline = ct.PassPipeline.DEFAULT
        disabled_passes = set() if not fake_quantized else {"mlvc::pixel_shuffle_workaround"}
        prepend_passes = [p for p in self._coreml_prepend_pass_pipelines if p not in disabled_passes]
        append_passes = [p for p in append_passes if p not in disabled_passes]
        for i, pass_name in enumerate(prepend_passes):
            pipeline.insert_pass(i, pass_name)
        for pass_name in append_passes:
            pipeline.append_pass(pass_name)

        compute_precision = ct.precision.FLOAT32 if self._precision == ModelPrecision.FP32 else ct.precision.FLOAT16

        # int8 quantize/dequantize ops need the macOS14 (iOS17) opset
        if self._minimum_deployment_target is not None:
            deployment_target = getattr(ct.target, self._minimum_deployment_target)
        elif fake_quantized or self._quantize_int8 or has_int8_quantization:
            deployment_target = ct.target.macOS14
        else:
            deployment_target = ct.target.macOS13

        converted = ct.convert(
            traced_model,
            inputs=inputs,
            outputs=outputs,
            minimum_deployment_target=deployment_target,
            convert_to="mlprogram",
            compute_precision=compute_precision,
            pass_pipeline=pipeline,
            skip_model_load=True,
        )

        model_output_path = str(output_path / f"{model_name}.mlpackage")
        converted.save(model_output_path)
        print(f"Saved CoreML model to {model_output_path}")
        return metadata

    def _compose_metadata(self, *args, **kwargs) -> ConversionMetadata:
        res = super()._compose_metadata(*args, **kwargs)
        res.params.exporter_params.extra_params.update(
            {
                "quantize_int8": self._quantize_int8,
                "minimum_deployment_target": self._minimum_deployment_target,
                "coreml_prepend_pass_pipelines": self._coreml_prepend_pass_pipelines,
                "coreml_append_pass_pipelines": self._coreml_append_pass_pipelines,
            }
        )
        return res
