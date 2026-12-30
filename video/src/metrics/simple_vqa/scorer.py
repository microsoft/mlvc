# Copyright (c) Microsoft Corporation.
# Repository-specific modifications licensed under the MIT license.
# Adapted from https://github.com/sunwei925/SimpleVQA (Apache-2.0); see LICENSE.
# Modified for streaming feature extraction and repository integration.

import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from .model import resnet50
from .pil_resize import PILBilinearResize
from .slowfast import slowfast_r50

# ResNet-50 frames per call when scoring several frames per second; 16 peak at 0.6 GiB, a 30-frame second at 1.2 GiB
SPATIAL_BATCH_SIZE = 16


def _to_unit_float(image: torch.Tensor) -> torch.Tensor:
    # ToTensor's x / 255; on CUDA, x / 255.0 multiplies by the reciprocal and differs in the last bit for 126 values
    return image.to(torch.float32) / torch.tensor(255.0, device=image.device)


def simple_vqa_sample_count(total_frames: int, frame_rate: float) -> int:
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError(f"SimpleVQA requires a positive finite frame rate, got {frame_rate}")
    rounded_frame_rate = round(frame_rate)
    if rounded_frame_rate <= 0:
        raise ValueError(f"SimpleVQA requires a frame rate that rounds to at least one, got {frame_rate}")
    seconds = total_frames // rounded_frame_rate
    if seconds <= 0:
        raise ValueError(
            f"SimpleVQA requires at least one second of video, got {total_frames} frames at {frame_rate} fps"
        )
    return seconds


def pack_slowfast_pathways(frames, device):
    slow_indices = torch.linspace(0, frames.shape[2] - 1, frames.shape[2] // 4, device=frames.device).long()
    return [torch.index_select(frames, 2, slow_indices).to(device), frames.to(device)]


class _SlowFastFeatureExtractor:
    def __init__(self, checkpoint_path: str, device):
        model = slowfast_r50()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint.get("model_state", checkpoint))
        blocks = list(model.get_submodule("blocks").children())
        self.feature_extraction = torch.nn.Sequential(*blocks[:5]).to(device).eval()
        self.slow_avg_pool = model.get_submodule("blocks.5.pool.0").to(device).eval()
        self.fast_avg_pool = model.get_submodule("blocks.5.pool.1").to(device).eval()
        self.output_pool = model.get_submodule("blocks.6.output_pool").to(device).eval()

    def __call__(self, pathways):
        features = self.feature_extraction(pathways)
        return (
            self.output_pool(self.slow_avg_pool(features[0])),
            self.output_pool(self.fast_avg_pool(features[1])),
        )


class SimpleVQA:
    def __init__(self, pretrained_path: str | None, device, config: Mapping[str, Any]):
        self.device = device
        checkpoint_path = self._resolve_path(config.get("checkpoint", "SimpleVQA/UGC_BVQA_model.pth"), pretrained_path)
        slowfast_path = self._resolve_path(
            config.get("slowfast_checkpoint", "SimpleVQA/SLOWFAST_8x8_R50.pyth"), pretrained_path
        )
        for path in (checkpoint_path, slowfast_path):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"SimpleVQA checkpoint not found: {path}")

        self.model = resnet50().to(device)
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model.eval()
        self.motion_model = _SlowFastFeatureExtractor(slowfast_path, device)
        # upstream's PIL transforms for uint8 tensors on the frames' device, with bit-identical outputs
        self.spatial_transform = transforms.Compose(
            [
                PILBilinearResize(520),
                transforms.CenterCrop(448),
                _to_unit_float,
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.motion_transform = transforms.Compose(
            [
                PILBilinearResize([224, 224]),
                _to_unit_float,
                transforms.Normalize(mean=[0.45] * 3, std=[0.225] * 3),
            ]
        )

    @staticmethod
    def _resolve_path(path, pretrained_path: str | None) -> str:
        path = os.fspath(path)
        if os.path.isabs(path) or os.path.exists(path):
            return os.path.abspath(path)
        if pretrained_path is None:
            raise ValueError(f"SimpleVQA requires pretrained_path or an existing absolute asset path: {path}")
        return os.path.abspath(os.path.join(pretrained_path, path))

    def _extract_motion_feature(self, frames):
        tensor = torch.stack(frames).unsqueeze(0).permute(0, 2, 1, 3, 4)
        with torch.inference_mode():
            slow, fast = self.motion_model(pack_slowfast_pathways(tensor, self.device))
        return torch.cat([slow.flatten(), fast.flatten()])

    def start_video(self, *, total_frames: int, frame_rate: float, frames_per_second: int | None = None):
        return SimpleVQAStream(
            self, total_frames=total_frames, frame_rate=frame_rate, frames_per_second=frames_per_second
        )


class SimpleVQAStream:
    """Streams a video into SimpleVQA. Each whole second (round(frame_rate) frames) gets one SlowFast motion feature
    from the 32 frames starting at its first frame; frames_per_second of its frames (None: all), evenly spaced from the
    first, are regressed with it, and the score is the mean. frames_per_second=1 is upstream's protocol and is scored
    in one batch at the end like upstream, which keeps its scores bit-identical; otherwise each second is scored in
    batches of SPATIAL_BATCH_SIZE as soon as it is complete."""

    def __init__(
        self, metric: SimpleVQA, *, total_frames: int, frame_rate: float, frames_per_second: int | None = None
    ):
        if frames_per_second is not None and (
            isinstance(frames_per_second, bool) or not isinstance(frames_per_second, int) or frames_per_second < 1
        ):
            raise ValueError(f"SimpleVQA frames_per_second must be a positive integer or None, got {frames_per_second}")
        self.metric = metric
        self.total_frames = total_frames
        self.seconds = simple_vqa_sample_count(total_frames, frame_rate)
        self.rounded_frame_rate = rate = round(frame_rate)
        count = rate if frames_per_second is None else min(frames_per_second, rate)
        self.sample_offsets = frozenset(index * rate // count for index in range(count))
        self.score_at_end = frames_per_second == 1
        self.frame_index = 0
        self.spatial_frames: dict[int, list[torch.Tensor]] = {}
        self.completed_motion: dict[int, torch.Tensor] = {}
        self.active_motion: dict[int, list[torch.Tensor]] = {}
        self.scores: list[torch.Tensor] = []
        self.frame_shape = None
        self.closed = False

    def add_frame(self, rgb: torch.Tensor | np.ndarray):
        """rgb is a CHW uint8 RGB tensor, transformed on its device, or an HWC uint8 RGB array."""
        if self.closed or self.frame_index >= self.total_frames:
            raise ValueError("SimpleVQA stream has already received its complete video")
        if isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3:
            # from_numpy rejects negative strides (bgr[..., ::-1])
            rgb = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        elif not (isinstance(rgb, torch.Tensor) and rgb.dtype == torch.uint8 and rgb.ndim == 3 and rgb.shape[0] == 3):
            raise ValueError("SimpleVQA frames must be CHW uint8 RGB tensors or HWC uint8 RGB arrays")
        if self.frame_shape is not None and rgb.shape != self.frame_shape:
            raise ValueError("SimpleVQA frame dimensions changed within a video")
        self.frame_shape = rgb.shape
        second, offset = divmod(self.frame_index, self.rounded_frame_rate)
        if second < self.seconds:
            if offset in self.sample_offsets:
                self.spatial_frames.setdefault(second, []).append(self.metric.spatial_transform(rgb))
            if offset == 0:
                self.active_motion[second] = []
        if self.active_motion:
            motion_frame = self.metric.motion_transform(rgb)
            for clip_second, clip in tuple(self.active_motion.items()):
                clip.append(motion_frame)
                if len(clip) == 32:
                    self.completed_motion[clip_second] = self.metric._extract_motion_feature(clip)
                    del self.active_motion[clip_second]
        self.frame_index += 1
        if not self.score_at_end:
            self._score_complete_seconds()

    def _score_complete_seconds(self):
        for second in sorted(self.spatial_frames):
            frames_complete = self.frame_index >= (second + 1) * self.rounded_frame_rate
            if second not in self.completed_motion or not frames_complete:
                continue
            frames = self.spatial_frames.pop(second)
            motion = self.completed_motion.pop(second).unsqueeze(0).unsqueeze(1)
            with torch.inference_mode():
                for start in range(0, len(frames), SPATIAL_BATCH_SIZE):
                    batch = frames[start : start + SPATIAL_BATCH_SIZE]
                    spatial = torch.stack(batch).unsqueeze(1).to(self.metric.device)
                    batch_motion = motion.expand(len(batch), -1, -1).contiguous()
                    self.scores.append(self.metric.model(spatial, batch_motion).flatten())

    def finish(self) -> float:
        if self.closed:
            raise ValueError("SimpleVQA stream has already been finalized")
        self.closed = True
        try:
            if self.frame_index != self.total_frames:
                raise ValueError(f"SimpleVQA received only {self.frame_index} frames; expected {self.total_frames}")
            for second, clip in self.active_motion.items():
                clip += [clip[-1]] * (32 - len(clip))
                self.completed_motion[second] = self.metric._extract_motion_feature(clip)
            self.active_motion.clear()
            with torch.inference_mode():
                if self.score_at_end:
                    frames = [frame for second in range(self.seconds) for frame in self.spatial_frames[second]]
                    spatial = torch.stack(frames).unsqueeze(0).to(self.metric.device)
                    motion = torch.stack([self.completed_motion[second] for second in range(self.seconds)]).unsqueeze(0)
                    score = float(self.metric.model(spatial, motion).item())
                else:
                    self._score_complete_seconds()
                    score = float(torch.cat(self.scores).mean())
            if not math.isfinite(score):
                raise ValueError(f"SimpleVQA returned a nonfinite score: {score}")
            return score
        finally:
            self.spatial_frames.clear()
            self.active_motion.clear()
            self.completed_motion.clear()
            self.scores.clear()
