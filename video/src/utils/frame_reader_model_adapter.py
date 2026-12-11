# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import os
import re
import subprocess
from fractions import Fraction
from typing import Any

import torch

from src.datasets.ffmpeg_dataset import FfmpegIterator
from src.transforms.functional import yuv_420_to_444

from .encoder_tester import EncoderTestTask
from .video_reader import YUVReader

__all__ = ["FrameReaderModelAdapter", "FrameReaderModelFactory"]

# Raw elementary streams have no container timestamps; ffprobe invents 25 fps for them.
_RAW_STREAM_FORMATS = frozenset({"264", "265", "h264", "h265", "hevc", "avc"})
_RAW_FFPROBE_FORMATS = frozenset({"h264", "hevc"})


class FrameReaderModelAdapter(torch.nn.Module):
    def __init__(
        self,
        streamname: str,
        *,
        width: int,
        height: int,
        stream_format: str,
        bits: torch.Tensor | None,
    ):
        super().__init__()
        self.streamname = streamname
        self.frame_count = None
        self.frame_rate = None
        self.width, self.height = width, height

        if stream_format != "yuv":
            s_width, s_height, n_frames, s_bits, frame_rate = self._get_stream_info(streamname, bits is None)
            self.frame_count = n_frames
            self.frame_rate = None if stream_format.lower() in _RAW_STREAM_FORMATS else frame_rate
            if width != s_width or height != s_height:
                raise ValueError(f"{streamname}: frame size mismatch: {s_width}x{s_height}, expected {width}x{height}")
            if bits is None:
                bits = s_bits
            assert bits is not None
            if n_frames > len(bits):
                raise ValueError(f"{streamname}: number of frames does not match: {n_frames} vs {len(bits)}")

        if bits is None:
            raise ValueError("No bits information is provided")

        if stream_format != "yuv":
            self._stream = FfmpegIterator(streamname, width=width, height=height, dst_format="420")
            self.reader = self._stream.__next__
        elif stream_format == "yuv":
            self._stream = YUVReader(streamname, width=width, height=height)
            self.reader = self._stream.read_one_frame
        else:
            raise ValueError(f"Unsupported stream format: {stream_format}")

        self.frame_index = 0
        self.bits = bits

        # dummy parameters to make it look like a model
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))
        self.frame_index_map = (0,)

    @staticmethod
    def _get_stream_info(streamname, return_bits: bool):
        def run_ffprobe(*extra_args: str) -> bytes:
            cmd = [
                "ffprobe",
                "-print_format",
                "json",
                "-strict",
                "-2",
                "-select_streams",
                "v",
                "-show_streams",
                "-show_format",
                *extra_args,
                streamname,
            ]
            rc = subprocess.run(cmd, capture_output=True, check=False)
            if rc.returncode != 0:
                if rc.stderr is not None and len(rc.stderr) > 0:
                    error = ":\n" + rc.stderr.decode(encoding="utf-8", errors="ignore")
                else:
                    error = ""
                raise ValueError(f"{streamname}: error running ffprobe, rc={rc.returncode}{error}")
            return rc.stdout

        def parse_json(stdout: bytes) -> dict[str, Any]:
            try:
                return json.loads(stdout.decode(encoding="utf-8"))
            except Exception as e:
                raise ValueError(f"{streamname}: invalid ffprobe output") from e

        def to_int(v):
            if isinstance(v, str):
                v = int(v)
            return v

        info = parse_json(run_ffprobe("-show_frames") if return_bits else run_ffprobe())
        counted_stdout: bytes | None = None
        try:
            stream_info = info["streams"][0]
            raw_nb_frames = stream_info.get("nb_read_frames" if return_bits else "nb_frames")
        except Exception as e:
            raise ValueError(f"{streamname}: invalid ffprobe output") from e

        if not return_bits and (raw_nb_frames is None or raw_nb_frames == "N/A"):
            counted_stdout = run_ffprobe("-count_frames")

        try:
            width = to_int(stream_info["width"])
            height = to_int(stream_info["height"])
            if counted_stdout is not None:
                raw_nb_frames = parse_json(counted_stdout)["streams"][0]["nb_read_frames"]
            n_frames = to_int(raw_nb_frames)

            bits = None
            if return_bits:
                stream_index = stream_info["index"]
                bits = []
                for frame in info["frames"]:
                    if frame["stream_index"] != stream_index:
                        continue

                    bits.append(8 * float(frame["pkt_size"]))

                bits = torch.tensor(bits, dtype=torch.float64)

            format_name = info.get("format", {}).get("format_name", "")
            rate = None if format_name in _RAW_FFPROBE_FORMATS else stream_info.get("avg_frame_rate")
            frame_rate = None
            if rate is not None and rate != "0/0":
                try:
                    parsed_rate = Fraction(rate)
                except (ValueError, ZeroDivisionError):
                    parsed_rate = None
                if parsed_rate is not None and parsed_rate > 0:
                    frame_rate = float(parsed_rate)
            return width, height, n_frames, bits, frame_rate
        except Exception as e:
            raise ValueError(f"{streamname}: invalid ffprobe output") from e

    def forward(self, x, **kwargs):
        _ = kwargs

        frame_index = self.frame_index
        try:
            result = self.reader()
        except StopIteration:
            result = None
        if result is None or result[0] is None or result[1] is None:
            raise EOFError(f"{self.streamname}: decoded clip ends after {frame_index} frames")
        y, uv = result
        self.frame_index = frame_index + 1

        y = torch.from_numpy(y).to(x.device)
        uv = torch.from_numpy(uv).to(x.device)

        y = y[None, ...]
        u, v = uv[None, ...].chunk(2, 1)
        yuv = yuv_420_to_444((y, u, v), mode="nearest")
        yuv = torch.nn.functional.pad(yuv, (0, x.shape[-1] - yuv.shape[-1], 0, x.shape[-2] - yuv.shape[-2]))

        return {"bits": self.bits[frame_index][None, ...], "x_hat": yuv, "dpb": {}}

    def close(self):
        self._stream.close()


class FrameReaderModelFactory:
    def __init__(
        self,
        *,
        clip_folder,
        clip_filename_format: str | None = None,
        clip_format: str,
        metrics: dict[str, Any] | None,
        seq_id_regexp: str | None = None,
        device: torch.device,
    ):
        self.clip_folder = clip_folder
        self.clip_filename_format = clip_filename_format or "{sequence_id}_qp{qp}{ext}"
        self.clip_format = clip_format
        self.seq_id_regexp = re.compile(seq_id_regexp or "^(?:([^.]*)|(.*)[.][^.]*)$")
        self.device = device

        if metrics is not None:
            metrics = {n: self._process_dataset(v) for n, v in metrics.items()}
        self.metrics = metrics

    def _normalize_seq_id(self, seq_id):
        m = self.seq_id_regexp.match(seq_id)
        if not m:
            raise ValueError(f"Invalid sequence id: {seq_id}")

        return "".join(x for x in m.groups() if x) or m.group(0)

    @staticmethod
    def _normalize_qp_desc(qp_desc: str) -> str:
        # "qp=22" and "q_index=22" are the same q-point as "22".
        return re.sub(r"^(?:qp|q_index)=", "", qp_desc)

    def _process_dataset(self, metrics: dict[str, Any]):
        return {self._normalize_seq_id(n): self._process_seq(n, v) for n, v in metrics.items()}

    def _process_seq(self, seq_id, metrics: dict[str, Any]):
        return {"seq_id": seq_id, "bits": dict(self._process_qp(n, v) for n, v in metrics.items())}

    @staticmethod
    def _process_qp(qp, metrics: dict[str, Any]):
        p_frame_q_index = metrics.get("p_frame_q_index")
        if isinstance(p_frame_q_index, int) and p_frame_q_index == metrics.get("i_frame_q_index"):
            # normalize qp description
            qp = str(p_frame_q_index)
        else:
            qp = FrameReaderModelFactory._normalize_qp_desc(qp)

        n_pixels = metrics["frame_pixel_num"]
        return qp, torch.tensor(metrics["frame_bpp"], dtype=torch.float64) * n_pixels

    def _resolve_stream(self, task: EncoderTestTask) -> tuple[str, torch.Tensor | None]:
        assert len(task.q_points) == 1
        qp_desc = task.q_points[0].qp_desc

        seq_id = self._normalize_seq_id(task.seq_name)
        if self.metrics is not None:
            seq_info = self.metrics[task.dataset_name][seq_id]
            seq_id = os.path.splitext(seq_info["seq_id"])[0]
            bits = seq_info["bits"][self._normalize_qp_desc(qp_desc)]
        else:
            bits = None

        target_id = os.path.splitext(task.seq_name)[0]
        fields = {"sequence_id": seq_id, "target_id": target_id, "qp": qp_desc, "ext": "." + self.clip_format}
        if qp_desc.startswith("bitrate_kbps="):
            fields["kbps"] = qp_desc.removeprefix("bitrate_kbps=")  # e.g. "{sequence_id}_{kbps}kbps{ext}"
        streamname = self.clip_filename_format.format(**fields)
        return os.path.join(self.clip_folder, task.dataset_name, streamname), bits

    def stream_path(self, task: EncoderTestTask) -> str:
        path = self._resolve_stream(task)[0]
        return path if self.clip_format != "yuv" or path.endswith(".yuv") else path + ".yuv"

    def __call__(self, task: EncoderTestTask):
        streamname, bits = self._resolve_stream(task)
        return FrameReaderModelAdapter(
            streamname,
            width=task.src_width,
            height=task.src_height,
            stream_format=self.clip_format,
            bits=bits,
        ).to(self.device)
