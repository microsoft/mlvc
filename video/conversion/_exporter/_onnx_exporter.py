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
from ._onnx_utils import (
    DEFAULT_ONNX_PASSES,
    OnnxOptimizer,
    align_uint8_input_casts_to_fp16,
    convert_io_to_nhwc,
    convert_to_fp16_preserving_qdq,
)


class OnnxExporter(BaseExporter):
    def __init__(
        self,
        *,
        target_device: TargetDevice,
        opset_version: int = 19,
        optimization_passes: list[str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            model_type=ModelType.ONNX,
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
                    # Fold float conv weights to int8 constants; OpenVINO EP does not fold them at load time.
                    "qdq_fold_conv_weights",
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
                    "qdq_fold_conv_weights",
                    "qdq_relu_clip_to_quantize_range",
                    "qdq_uint8_activations",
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
        uses_nhwc = TensorLayout.NHWC in (self._image_layout, self._feature_layout)
        needs_load = bool(pre_fp16_passes or self._precision == ModelPrecision.FP16 or post_passes or uses_nhwc)
        onnx_model = onnx.load(model_output_path) if needs_load else None

        if pre_fp16_passes:
            assert onnx_model is not None
            onnx_model = OnnxOptimizer(onnx_model).optimize(passes=pre_fp16_passes)

        # Convert float layers to FP16; keep QDQ subgraphs in FP32 so scales stay exact and NPUs fuse int8 convs.
        if self._precision == ModelPrecision.FP16:
            assert onnx_model is not None
            onnx_model = convert_to_fp16_preserving_qdq(onnx_model)
            align_uint8_input_casts_to_fp16(onnx_model)

        # Graph post-processing
        if post_passes or uses_nhwc:
            assert onnx_model is not None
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

        if onnx_model is not None:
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
