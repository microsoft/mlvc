# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import torch

from ..types import ModelData, ModelPartMetadata, ModelPrecision, ModelType, TensorLayout
from ._base_exporter import BaseExporter


class TorchExporter(BaseExporter):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_type=ModelType.TORCH, **kwargs)
        if TensorLayout.NHWC in (self._image_layout, self._feature_layout):
            raise ValueError("Torch exporter only supports NCHW layouts")

    @torch.inference_mode()
    def _export(
        self,
        model_name: str,
        model: torch.nn.Module,
        example_model_data: list[ModelData],
        output_path: Path,
        fake_quantized: bool = False,
    ) -> ModelPartMetadata:
        if self._precision == ModelPrecision.FP16 and _has_int8_quantization(model):
            raise ValueError(
                f"{model_name}: W8A8 models export to Torch in FP32 only (--precision fp32): their int8 quantize ops "
                "need FP32 inputs, and FP16 would round the int8 weights' scales"
            )
        metadata = self._compose_model_part_metadata(model, example_model_data[-1])
        file_name = output_path / f"{model_name}.torch"
        if self._precision == ModelPrecision.FP16:
            print("Warning: Running Torch model in FP16 precision can be slow on CPU")
            torch.save(model.half(), file_name)
        elif self._precision == ModelPrecision.FP32:
            torch.save(model, file_name)
        else:
            raise ValueError(f"Unsupported precision {self._precision}")
        print(f"Saved Torch model to {file_name}")
        return metadata


def _has_int8_quantization(model: torch.nn.Module) -> bool:
    from .._full_model._fake_quant_export import Int8Conv2d, QuantDequant

    return any(isinstance(m, (QuantDequant, Int8Conv2d)) for m in model.modules())
