# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections import namedtuple

import torch

from src.models.utils import apply_upper_lower_bound

from .._full_model import BaseFullModel
from .._model_wrapper import ModelWrapper
from ..types import (
    ImageFormat,
    ModelPartId,
    RuntimeParams,
)
from ._base_split_model import BaseDecoderPart, prepare_model_parts
from ._dmc61sr_e1d1 import (
    Encoder as Dmc61srEncoder,
    ReferenceManager as Dmc61srReferenceManager,
    SplitModel as Dmc61srSplitModel,
)
from ._nv12 import Nv12EncoderStem, Nv12ReconHead, validate_nv12_model


class Encoder(Dmc61srEncoder):
    pass


class Nv12Encoder(Encoder):
    def __init__(self, model: BaseFullModel, height: int, width: int, **kwargs):
        super().__init__(model, height, width, **kwargs)
        validate_nv12_model(model)
        self.nv12_stem = Nv12EncoderStem(self.model.encoder.conv1, self.model.pixel_shuffle_factor, height, width)

    def _encode_nv12(self, x: torch.Tensor, ctx: torch.Tensor, quant_step: torch.Tensor) -> torch.Tensor:
        return self.model.encoder.encode_embedded(self.nv12_stem(x), ctx, quant_step)

    def _compress_core(self, x: torch.Tensor, dpb: dict[str, torch.Tensor], q_index_shifted: torch.Tensor):
        return self.model.compress_core(
            x=x, dpb=dpb, q_index=q_index_shifted, do_shift_qp=False, get_recon=False, encoder_fn=self._encode_nv12
        )


class Decoder(BaseDecoderPart):
    InputType = namedtuple(
        "MLVCDecoderInput",
        [
            "z_raw",
            "y_raw_0",
            "y_raw_1",
            "ref_feature",
            "q_index_shifted",
        ],
    )
    OutputType = namedtuple("MLVCDecoderOutput", ["x_hat", "feature"])

    def _reconstruct(self, feature: torch.Tensor, q_index_shifted: torch.Tensor) -> torch.Tensor:
        return self.model.unshift_output(self.model.get_recon(feature, q_index_shifted))

    def forward(self, z_raw, y_raw_0, y_raw_1, ref_feature, q_index_shifted):
        dpb = {
            "ref_feature": ref_feature,
        }

        q_feature = self.model.q_feature[q_index_shifted]
        q_decoder = self.model.q_decoder[q_index_shifted]

        # Part 1
        ctx, ctx_t, memory = self.model.context_generation(dpb, q_feature)
        params = self.model.res_prior_param_decoder(z_raw, ctx_t, self.dims.y_slice_shape)
        quant_step, means_0 = params.chunk(2, 1)
        quant_step = apply_upper_lower_bound(quant_step, lower=0.5)

        # Part 2
        y_hat_0 = self.model.unpack_with_mask(y_raw_0, means_0, self.mask_0, chunks=2)
        means_1 = self.model.y_spatial_prior(torch.cat((y_hat_0, params), dim=1))

        # Part 3
        y_hat_1 = self.model.unpack_with_mask(y_raw_1, means_1, self.mask_1, 2)
        y_hat = (y_hat_0 + y_hat_1) * quant_step
        _, feature, memory = self.model.get_recon_and_feature(
            y_hat, ctx, q_decoder, memory, q_index_shifted, get_recon=False
        )
        x_hat = self._reconstruct(feature, q_index_shifted)
        feature = torch.cat((feature, memory), dim=1)

        return Decoder.OutputType(x_hat=x_hat, feature=feature)


class Nv12Decoder(Decoder):
    def __init__(self, model: BaseFullModel, height: int, width: int, **kwargs):
        super().__init__(model, height, width, **kwargs)
        validate_nv12_model(model)
        self.nv12_head = Nv12ReconHead(
            self.model.recon_generation_net.head, self.model.pixel_shuffle_factor, height, width
        )

    def _reconstruct(self, feature: torch.Tensor, q_index_shifted: torch.Tensor) -> torch.Tensor:
        out = self.model.recon_generation_net.forward_features(feature, self.model.q_recon[q_index_shifted])
        return self.nv12_head(out)


class ReferenceManager(Dmc61srReferenceManager):
    pass


class SplitModel(Dmc61srSplitModel):
    SUPPORTED_IMAGE_FORMATS = (ImageFormat.YUV444_FP16, ImageFormat.NV12)

    def __init__(
        self,
        *,
        full_model: BaseFullModel,
        model_parts: dict[ModelPartId, ModelWrapper] | None,
        runtime_params: RuntimeParams,
        model_height: int,
        model_width: int,
        image_format: ImageFormat = ImageFormat.YUV444_FP16,
        use_encoder: bool,
        use_decoder: bool,
        split_type: str = "dmc61sbr_e1d1",
        **kwargs,
    ):
        image_format = ImageFormat(image_format)
        if image_format == ImageFormat.NV12:
            validate_nv12_model(full_model)
        if model_parts is None:
            encoder_cls = Nv12Encoder if image_format == ImageFormat.NV12 else Encoder
            decoder_cls = Nv12Decoder if image_format == ImageFormat.NV12 else Decoder
            torch_model_parts = {}
            if use_encoder:
                torch_model_parts[ModelPartId.ENCODER] = encoder_cls(full_model, model_height, model_width)
            if use_decoder:
                torch_model_parts[ModelPartId.DECODER] = decoder_cls(full_model, model_height, model_width)
            model_parts = prepare_model_parts(torch_model_parts, runtime_params)

        super().__init__(
            split_type=split_type,
            full_model=full_model,
            model_parts=model_parts,
            runtime_params=runtime_params,
            model_height=model_height,
            model_width=model_width,
            image_format=image_format,
            use_encoder=use_encoder,
            use_decoder=use_decoder,
            **kwargs,
        )
