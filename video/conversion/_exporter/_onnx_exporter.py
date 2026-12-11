# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import onnx
import torch

from ..types import (
    ConversionMetadata,
    ImageFormat,
    ModelData,
    ModelPartMetadata,
    ModelPrecision,
    ModelType,
    TargetDevice,
    TensorLayout,
)
from ..utils import to_torch_namedtuple
from ._base_exporter import BaseExporter
from ._onnx_utils import DEFAULT_ONNX_PASSES, OnnxOptimizer, align_uint8_input_casts_to_fp16, convert_io_to_nhwc


class OnnxExporter(BaseExporter):
    def __init__(
        self,
        *,
        target_device: TargetDevice,
        model_type: ModelType = ModelType.ONNX,
        opset_version: int = 19,
        optimization_passes: list[str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            model_type=model_type,
            target_device=target_device,
            **kwargs,
        )
        self._opset_version = opset_version

        if optimization_passes is not None:
            self._optimization_passes = optimization_passes
        else:
            is_nv12 = self._split_model.image_format == ImageFormat.NV12
            if target_device == TargetDevice.INTEL:
                self._optimization_passes = [
                    "onnxscript_optimizations",
                    *(["use_space_to_depth"] if is_nv12 else []),
                    "depth_to_space_crd_to_dcr",
                    *(["nv12_output_qdq"] if is_nv12 and self._precision == ModelPrecision.FP16 else []),
                ]
            elif target_device == TargetDevice.QUALCOMM:
                self._optimization_passes = [
                    # Only fuse conv1 into conv2.0.adaptor for centered NV12 (small bias); uncentered YUV444 hurts FP16
                    *(["fuse_conv_concat_conv"] if is_nv12 else []),
                    "onnxscript_optimizations",
                    "use_space_to_depth",
                    "depth_to_space_crd_to_dcr",
                    *(["qc_workaround_nv12_qdq"] if is_nv12 and self._precision == ModelPrecision.FP16 else []),
                    "replace_reciprocal_op",
                    "qc_workaround_floor_after_round",
                    "replace_slice_with_split",
                    "split_gated_conv:2",
                    "qc_workaround_squeeze_gather_4d",
                    "qc_workaround_clip_min_only",
                ]
            else:
                self._optimization_passes = DEFAULT_ONNX_PASSES

    @torch.inference_mode()
    def _export(
        self,
        model_name: str,
        model: torch.nn.Module,
        example_model_data: list[ModelData],
        output_path: Path,
        fake_quantized: bool = False,
    ) -> ModelPartMetadata:
        # Model export
        metadata = self._compose_model_part_metadata(model, example_model_data[-1])
        example_input = example_model_data[-1].inputs

        model_output_path = str(output_path / f"{model_name}.onnx")
        torch.onnx.export(
            model=model,
            args=to_torch_namedtuple(example_input),
            f=model_output_path,
            export_params=True,
            do_constant_folding=True,
            input_names=[field.name for field in metadata.input_fields],
            output_names=[field.name for field in metadata.output_fields],
            opset_version=self._opset_version,
            dynamo=False,
        )

        # Fuse linear Conv -> Concat -> Conv before FP16 cast to avoid compounding weight quantization
        pre_fp16_passes = [p for p in self._optimization_passes if p == "fuse_conv_concat_conv"]
        post_passes = [p for p in self._optimization_passes if p != "fuse_conv_concat_conv"]
        if pre_fp16_passes:
            onnx_model = OnnxOptimizer(onnx.load(model_output_path)).optimize(passes=pre_fp16_passes)
            onnx.save(onnx_model, model_output_path)

        # Precision conversion
        if self._precision == ModelPrecision.FP16:
            import warnings

            from onnxconverter_common import float16

            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                module="onnxconverter_common.float16",
            )

            model_fp16 = float16.convert_float_to_float16(onnx.load(model_output_path))
            align_uint8_input_casts_to_fp16(model_fp16)
            onnx.save(model_fp16, model_output_path)

        # Graph post-processing
        uses_nhwc = TensorLayout.NHWC in (self._image_layout, self._feature_layout)
        if post_passes or uses_nhwc:
            onnx_model = onnx.load(model_output_path)
            if post_passes:
                print(f"Optimizing ONNX model with passes: {post_passes}")
                onnx_model = OnnxOptimizer(onnx_model).optimize(passes=post_passes)
            if uses_nhwc:
                convert_io_to_nhwc(
                    onnx_model,
                    input_names=tuple(
                        field.name for field in metadata.input_fields if field.layout == TensorLayout.NHWC
                    ),
                    output_names=tuple(
                        field.name for field in metadata.output_fields if field.layout == TensorLayout.NHWC
                    ),
                )
            onnx.save(onnx_model, model_output_path)

        print(f"Saved ONNX model to {model_output_path}")
        return metadata

    def _compose_metadata(self, *args, **kwargs) -> ConversionMetadata:
        res = super()._compose_metadata(*args, **kwargs)
        res.params.exporter_params.extra_params.update(
            {
                "optimization_passes": self._optimization_passes,
            }
        )
        return res
