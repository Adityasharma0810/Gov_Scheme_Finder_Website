"""Video processor for Patram 1.5.

Frames are sampled from the video, resized to the vision tower's input size and cut into patches. Unlike images,
a frame has no high-resolution crops: every frame is one view, pooled with a (by default 3x3) window.
"""

import importlib
import os
import warnings
from contextlib import redirect_stdout
from functools import partial
from io import BytesIO
from typing import Callable, Optional, Union
from urllib.parse import urlparse

import numpy as np
import requests
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    PILImageResampling,
    SizeDict,
    validate_kwargs,
)
from transformers.processing_utils import Unpack, VideosKwargs
from transformers.utils import (
    TensorType,
    is_av_available,
    is_decord_available,
    is_torchcodec_available,
    is_yt_dlp_available,
    logging,
    to_numpy,
)
from transformers.video_processing_utils import BaseVideoProcessor
from transformers.video_utils import (
    VideoInput,
    VideoMetadata,
    is_valid_video,
    make_batched_metadata,
    make_batched_videos,
)

from .vision_ops_patram15 import group_for_pooling, pixels_to_patches, resized_view

logger = logging.get_logger(__name__)

MAX_VIDEO_FPS = 8


# --------------------------------------------------------------------------------------------------------------
# Decoding backends. Each takes a path and a `sample_timestamps_fn(metadata=...)` that says which timestamps to
# grab, and returns (frames [T, H, W, 3] uint8, VideoMetadata).
# --------------------------------------------------------------------------------------------------------------
def read_video_decord(video_path, sample_timestamps_fn: Callable, **kwargs):
    decord = importlib.import_module("decord")

    reader = decord.VideoReader(uri=video_path, ctx=decord.cpu(0))  # decord has problems with gpu
    fps = reader.get_avg_fps()
    frame_times = reader.get_frame_timestamp(list(range(len(reader))))  # [N, 2] (start, end)
    duration = frame_times[-1][1] - frame_times[0][0]

    metadata = VideoMetadata(
        total_num_frames=int(len(reader)), fps=float(fps), duration=float(duration), video_backend="decord"
    )
    target = np.array(sample_timestamps_fn(metadata=metadata, **kwargs))
    indices = np.searchsorted(frame_times[:, 1], target + frame_times[0, 0], side="right")
    indices = np.minimum(indices, len(frame_times) - 1)

    video = reader.get_batch(indices).asnumpy()
    metadata.update({"frames_indices": target * fps, "height": video.shape[1], "width": video.shape[2]})
    return video, metadata


def read_video_torchcodec(video_path, sample_timestamps_fn: Callable, **kwargs):
    torchcodec = importlib.import_module("torchcodec")

    decoder = torchcodec.decoders.VideoDecoder(video_path, seek_mode="exact", num_ffmpeg_threads=0)
    info = decoder.metadata
    # If the first frame starts after 0 we clip the video from there, like most players would.
    time_offset = info.begin_stream_seconds_from_content
    duration = info.duration_seconds

    metadata = VideoMetadata(
        total_num_frames=info.num_frames,
        fps=info.average_fps,
        duration=duration,
        video_backend="torchcodec",
        height=info.height,
        width=info.width,
    )
    target = sample_timestamps_fn(metadata=metadata, **kwargs)
    assert all(t >= 0 for t in target)
    assert all(t < duration + 1e-6 for t in target)

    # Rounding can push timestamps marginally out of bounds, and torchcodec raises even on the exact boundary.
    lo = info.begin_stream_seconds_from_content + 1e-6
    hi = info.end_stream_seconds_from_content - 1e-6
    timestamps = [max(lo, min(hi, t + time_offset)) for t in target]

    video = decoder.get_frames_played_at(timestamps).data.numpy().transpose(0, 2, 3, 1)  # NCHW -> NHWC
    metadata.frames_indices = np.array(target) * metadata.fps
    return video, metadata


def read_video_pyav(video_path, sample_timestamps_fn: Callable, **kwargs):
    av = importlib.import_module("av")

    with av.open(video_path) as container:
        stream = container.streams.video[0]
        fps = stream.average_rate or stream.guessed_rate
        frames = list(container.decode(video=0))

        start = frames[0].pts * stream.time_base
        end = stream.duration * stream.time_base if stream.duration is not None else None
        if end is None or end < frames[-1].pts:
            # Unreliable stream duration: use the last frame's pts and guess one frame of duration.
            end = frames[-1].pts * stream.time_base + 1 / fps
        duration = float(end - start)

        metadata = VideoMetadata(
            total_num_frames=len(frames),
            fps=float(fps),
            duration=duration,
            video_backend="pyav",
            height=stream.height,
            width=stream.width,
        )
        target = np.array(sample_timestamps_fn(metadata=metadata, **kwargs))
        frame_ends = np.array([float(f.pts * stream.time_base) for f in frames[1:]] + [duration])
        indices = np.searchsorted(frame_ends, target + float(start), side="right")
        indices = np.minimum(indices, len(frame_ends) - 1)

        video = np.stack([frames[i].to_ndarray(format="rgb24", channel_last=True) for i in indices], axis=0)
        metadata.frames_indices = target * fps
        return video, metadata


VIDEO_DECODERS = {
    "decord": read_video_decord,
    "torchcodec": read_video_torchcodec,
    "pyav": read_video_pyav,
}


def _default_backend() -> str:
    if is_decord_available():
        return "decord"
    if is_torchcodec_available():
        warnings.warn("`decord` is not installed; falling back to `torchcodec` to decode videos.")
        return "torchcodec"
    if is_av_available():
        warnings.warn("`decord` is not installed; falling back to `PyAV` to decode videos.")
        return "pyav"
    raise ImportError("Patram15VideoProcessor requires `decord`, `torchcodec`, or `av` to decode videos.")


def load_video(video: VideoInput, backend: str, sample_timestamps_fn: Optional[Callable] = None, **kwargs):
    """Load a video from a local path, URL or YouTube link, sampling frames with `sample_timestamps_fn`."""
    # Already decoded (array / list of frames): nothing to do.
    if not isinstance(video, str):
        return video, [None] * len(video)

    is_url = video.startswith(("http://", "https://"))
    if urlparse(video).netloc in ("www.youtube.com", "youtube.com"):
        if not is_yt_dlp_available():
            raise ImportError("To load a video from a YouTube url you have to install `yt_dlp` first.")
        yt_dlp = importlib.import_module("yt_dlp")
        buffer = BytesIO()
        with redirect_stdout(buffer), yt_dlp.YoutubeDL() as downloader:
            downloader.download([video])
        source = BytesIO(buffer.getvalue())
    elif is_url:
        source = BytesIO(requests.get(video).content)
    elif os.path.isfile(video):
        source = video
    else:
        raise TypeError("Incorrect format used for video. Should be an url linking to a video or a local path.")

    available = {
        "decord": is_decord_available,
        "torchcodec": is_torchcodec_available,
        "pyav": is_av_available,
    }
    if backend not in VIDEO_DECODERS or not available[backend]():
        raise ImportError(f"Video backend `{backend}` is unknown or not installed.")
    return VIDEO_DECODERS[backend](source, sample_timestamps_fn, **kwargs)


# --------------------------------------------------------------------------------------------------------------
# Frame sampling for the "fps" mode.
# --------------------------------------------------------------------------------------------------------------
def get_candidate_target_fps(
    video_fps: Union[int, float], sampling_fps: Union[int, float], max_fps: Union[int, float] = MAX_VIDEO_FPS
) -> list[float]:
    """Multiples of `sampling_fps` (up to `max_fps`) that evenly divide `video_fps`.

    >>> get_candidate_target_fps(video_fps=6, sampling_fps=2)
    [2.0, 6.0]
    >>> get_candidate_target_fps(video_fps=2, sampling_fps=2)
    [2.0]
    """
    video_fps, sampling_fps, max_fps = int(video_fps), int(sampling_fps), int(max_fps)
    if video_fps <= 0 or sampling_fps <= 0:
        raise ValueError(f"video_fps and sampling_fps must be positive (got {video_fps}, {sampling_fps})")
    if video_fps % sampling_fps != 0:
        raise ValueError(f"sampling_fps={sampling_fps} must divide video_fps={video_fps}.")
    return [
        float(fps)
        for fps in range(sampling_fps, min(video_fps, max_fps) + 1, sampling_fps)
        if video_fps % fps == 0
    ]


def get_target_fps(
    video_fps: float,
    max_frames: int,
    total_frames: int,
    frame_sample_mode: str,
    candidate_target_fps: list[float],
) -> Optional[float]:
    """Pick the candidate fps that samples the most frames while still spanning the video."""
    selected, num_sampled = None, 0
    for target_fps in candidate_target_fps:
        step = max(int(video_fps / target_fps), 1)
        num_at_fps = int(total_frames / step)
        if num_sampled == 0:
            if "uniform" in frame_sample_mode and num_at_fps > max_frames:
                break
            selected, num_sampled = target_fps, num_at_fps
        else:
            # Candidates increase, so the frame count cannot decrease.
            assert num_sampled <= num_at_fps
            if num_at_fps > max_frames:
                continue  # would no longer span the whole video
            if num_at_fps > num_sampled:
                selected, num_sampled = target_fps, num_at_fps
    return selected


def get_frame_indices(
    selected_target_fps: Optional[float], total_frames: int, max_frames: int, video_fps: float
) -> np.ndarray:
    if selected_target_fps is None:
        indices = np.linspace(0, total_frames, max_frames, endpoint=False, dtype=int)
    else:
        indices = np.arange(0, total_frames, max(int(video_fps / selected_target_fps), 1))
    return indices[:max_frames]


class Patram15VideoProcessorKwargs(VideosKwargs, total=False):
    patch_size: Optional[int]
    pooling_size: Optional[list[int]]
    frame_sample_mode: Optional[str]
    max_fps: Optional[int]
    sampling_fps: Optional[int]


class Patram15VideoProcessor(BaseVideoProcessor):
    resample = PILImageResampling.BILINEAR
    size = {"height": 378, "width": 378}
    image_mean = IMAGENET_STANDARD_MEAN
    image_std = IMAGENET_STANDARD_STD
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    patch_size = 14
    pooling_size = [3, 3]
    do_sample_frames = True
    num_frames = 384
    frame_sample_mode = "uniform_last_frame"
    max_fps = 2
    sampling_fps = 2
    valid_kwargs = Patram15VideoProcessorKwargs
    model_input_names = ["pixel_values_videos", "video_token_pooling", "video_grids"]

    def __init__(self, **kwargs: Unpack[Patram15VideoProcessorKwargs]):
        super().__init__(**kwargs)
        if self.size is not None and (self.size.get("height") is None or self.size.get("width") is None):
            raise ValueError("size must contain 'height' and 'width' keys.")

    def _further_process_kwargs(self, size: Optional[SizeDict] = None, **kwargs) -> dict:
        if size is not None and ("height" not in size or "width" not in size):
            raise ValueError("size must contain 'height' and 'width' keys.")
        return super()._further_process_kwargs(size=size, **kwargs)

    # ---------------------------------------------------------------- sampling
    def sample_times(
        self,
        metadata: VideoMetadata,
        frame_sample_mode: str,
        num_frames: int,
        max_fps: Optional[int] = None,
        sampling_fps: Optional[int] = None,
        **kwargs,
    ) -> np.ndarray:
        """Timestamps (seconds) to grab when the video still has to be decoded (path / URL input)."""
        frame_sample_mode = frame_sample_mode or self.frame_sample_mode
        num_frames = num_frames or self.num_frames
        sampling_fps = sampling_fps or self.sampling_fps

        duration = metadata.duration or metadata.total_num_frames / metadata.fps
        if frame_sample_mode == "fps":
            candidates = get_candidate_target_fps(metadata.fps, sampling_fps)
            # Use the highest candidate fps that still spans the whole video.
            target_fps = candidates[0]
            for candidate in candidates[1:]:
                if num_frames / candidate < duration:
                    break
                target_fps = candidate
            times = np.arange(0, num_frames) / target_fps
            return times[times < duration]
        if frame_sample_mode == "uniform_last_frame":
            if max_fps is not None and (num_frames - 1) / max_fps >= duration:
                # Short video: sample at max_fps and always include the last frame.
                times = np.concatenate([np.arange(0.0, stop=duration, step=1 / max_fps), [duration]], axis=0)
                assert len(times) <= num_frames
                return times
            return np.linspace(0, duration, num=num_frames, endpoint=True, dtype=np.float64)
        raise NotImplementedError(frame_sample_mode)

    def sample_frames(
        self,
        metadata: VideoMetadata,
        frame_sample_mode: Optional[str] = None,
        num_frames: Optional[int] = None,
        max_fps: Optional[int] = None,
        sampling_fps: Optional[int] = None,
        **kwargs,
    ) -> np.ndarray:
        """Frame indices to keep when the decoded video is already in memory."""
        frame_sample_mode = frame_sample_mode or self.frame_sample_mode
        num_frames = num_frames or self.num_frames
        sampling_fps = sampling_fps or self.sampling_fps

        total = metadata.total_num_frames
        if frame_sample_mode == "uniform_last_frame":
            if max_fps is None:
                return np.linspace(0, total - 1, num=min(num_frames, total), endpoint=True).astype(int)
            if total <= 2:
                return np.arange(total).astype(int)
            if total / metadata.fps > (num_frames - 1) / max_fps:  # -1 to include the last frame
                return np.linspace(0, total - 1, num=min(num_frames, total), endpoint=True).astype(int)
            float_indices = np.arange(0.0, stop=total - 1, step=float(metadata.fps / max_fps))
            if np.round(float_indices[-1]) != total - 1:
                float_indices = np.concatenate([float_indices, [total - 1]], axis=0)
            indices = np.round(float_indices).astype(int)
            assert indices[-1] < total and len(float_indices) <= num_frames
            return indices
        if frame_sample_mode == "fps":
            candidates = get_candidate_target_fps(metadata.fps, sampling_fps)
            target_fps = get_target_fps(metadata.fps, num_frames, total, frame_sample_mode, candidates)
            return get_frame_indices(target_fps, total, num_frames, metadata.fps)
        raise NotImplementedError(frame_sample_mode)

    # ---------------------------------------------------------------- loading
    def fetch_videos(self, video_url_or_urls: Union[str, list[str], list[list[str]]], sample_timestamps_fn=None):
        """Decode one video (or a list of them) into arrays plus metadata."""
        if isinstance(video_url_or_urls, list):
            return list(zip(*[self.fetch_videos(v, sample_timestamps_fn=sample_timestamps_fn) for v in video_url_or_urls]))
        return load_video(video_url_or_urls, backend=_default_backend(), sample_timestamps_fn=sample_timestamps_fn)

    def _decode_and_sample_videos(
        self,
        videos: VideoInput,
        video_metadata: Union[VideoMetadata, dict],
        do_sample_frames: Optional[bool] = None,
        sample_indices_fn: Optional[Callable] = None,
        sample_timestamps_fn: Optional[Callable] = None,
    ):
        videos = make_batched_videos(videos)
        video_metadata = make_batched_metadata(videos, video_metadata=video_metadata)

        if is_valid_video(videos[0]) and do_sample_frames:
            # Decoded arrays: pick frames by index.
            assert video_metadata[0].fps is not None, "FPS must be provided for video input"
            sampled = []
            for video, metadata in zip(videos, video_metadata):
                indices = sample_indices_fn(metadata=metadata)
                metadata.frames_indices = indices
                sampled.append(video[indices])
            videos = sampled
        elif not is_valid_video(videos[0]):
            # Paths / URLs: decode only the frames at the sampled timestamps.
            if sample_indices_fn is None:
                logger.warning(
                    "do_sample_frames is False, but no video array was provided: decoding the video and sampling "
                    "frames with the default sampling mode."
                )
            if isinstance(videos[0], list):
                raise ValueError("A list of images is not supported for video input!")
            videos, video_metadata = self.fetch_videos(videos, sample_timestamps_fn=sample_timestamps_fn)
        return videos, video_metadata

    # ---------------------------------------------------------------- preprocessing
    def preprocess(self, videos: VideoInput, **kwargs: Unpack[Patram15VideoProcessorKwargs]) -> BatchFeature:
        validate_kwargs(
            captured_kwargs=kwargs.keys(),
            valid_processor_keys=list(self.valid_kwargs.__annotations__.keys()) + ["return_tensors"],
        )
        # Anything the caller did not pass falls back to the processor's own default.
        for name in self.valid_kwargs.__annotations__:
            kwargs.setdefault(name, getattr(self, name, None))

        do_sample_frames = kwargs.pop("do_sample_frames")
        video_metadata = kwargs.pop("video_metadata")

        videos, video_metadata = self._decode_and_sample_videos(
            videos,
            video_metadata=video_metadata,
            do_sample_frames=do_sample_frames,
            sample_indices_fn=partial(self.sample_frames, **kwargs) if do_sample_frames else None,
            sample_timestamps_fn=partial(self.sample_times, **kwargs),
        )
        videos = [to_numpy(video) for video in videos]

        kwargs = self._further_process_kwargs(**kwargs)
        return_metadata = kwargs.pop("return_metadata")
        features = self._preprocess(videos=videos, **kwargs)
        if return_metadata:
            features["video_metadata"] = video_metadata
        return features

    def _preprocess(
        self,
        videos: list[np.ndarray],
        size: Optional[SizeDict] = None,
        resample: Optional[PILImageResampling] = None,
        image_mean: Optional[Union[float, list[float]]] = None,
        image_std: Optional[Union[float, list[float]]] = None,
        patch_size: Optional[int] = None,
        pooling_size: Optional[list[int]] = None,
        return_tensors: Optional[Union[str, TensorType]] = None,
        **kwargs,
    ) -> BatchFeature:
        """
        Returns a `BatchFeature` with:
            - `pixel_values_videos`: [total_frames, n_patches, patch_pixels]
            - `video_token_pooling`: [total_tokens, pool_h*pool_w] patch indices pooled into each visual token
              (relative to the video's own patches, -1 = padding).
            - `video_grids`: [n_videos, 3] = (num_frames, tokens_h, tokens_w).
        """
        if size.height is None or size.width is None:
            raise ValueError("size must contain 'height' and 'width' keys.")
        input_size = (size.height, size.width)
        resample = resample or self.resample
        image_mean = image_mean or self.image_mean
        image_std = image_std or self.image_std
        patch_size = patch_size or self.patch_size
        pool_h, pool_w = pooling_size or self.pooling_size

        grids, patches, pooling = [], [], []
        for video in videos:
            # All frames share one layout; pool indices are shifted to address the frame's own patches.
            frame_pixels, patch_ids = resized_view(video, input_size, resample, image_mean, image_std, patch_size)
            frame_pooling = group_for_pooling(patch_ids, pool_h, pool_w)
            tokens_h, tokens_w = frame_pooling.shape[:2]
            frame_pooling = frame_pooling.reshape(-1, pool_h * pool_w)

            num_frames = len(frame_pixels)
            offsets = np.arange(num_frames)[:, None, None] * patch_ids.size
            video_pooling = np.where(frame_pooling[None] >= 0, frame_pooling[None] + offsets, -1)

            grids.append(np.array([num_frames, tokens_h, tokens_w]))
            patches.append(pixels_to_patches(frame_pixels, patch_size))
            pooling.append(video_pooling.reshape(-1, pool_h * pool_w))

        data = {
            "pixel_values_videos": np.concatenate(patches, 0),
            "video_token_pooling": np.concatenate(pooling, 0),
            "video_grids": np.stack(grids, 0),
        }
        return BatchFeature(data, tensor_type=return_tensors)


Patram15VideoProcessor.register_for_auto_class()
