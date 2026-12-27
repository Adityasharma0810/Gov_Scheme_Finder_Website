"""Processor for Patram 1.5: tokenizer + image processor + video processor.

The processor expands every `<|image|>` / `<|video|>` placeholder in the text into the exact sequence of visual
tokens the model expects (`<im_patch>` slots wrapped in start/end/column markers), and returns the pixel inputs
that go with them.
"""

from typing import Optional, Union

import numpy as np
from transformers import AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.utils import logging
from transformers.video_utils import VideoInput

from .image_processing_patram15 import Patram15ImageProcessor, Patram15ImagesKwargs
from .video_processing_patram15 import Patram15VideoProcessor, Patram15VideoProcessorKwargs

# Not used here. Imported so transformers' remote-code loader also copies this helper module, which the image and
# video processors depend on (it only follows relative imports one level deep).
from .vision_ops_patram15 import resized_view as _  # noqa: F401

logger = logging.get_logger(__name__)

# Special tokens. The tokenizer must contain all of them.
IMAGE_PATCH_TOKEN = "<im_patch>"  # slot filled with a visual feature (high-res view, video frames)
IMAGE_LOW_RES_TOKEN = "<im_low>"  # slot filled with a visual feature (global view)
IM_START_TOKEN = "<im_start>"
LOW_RES_IMAGE_START_TOKEN = "<low_res_im_start>"
FRAME_START_TOKEN = "<frame_start>"
IM_END_TOKEN = "<im_end>"
FRAME_END_TOKEN = "<frame_end>"
IM_COL_TOKEN = "<im_col>"
IMAGE_PROMPT = "<|image|>"  # placeholder in the text for one image
VIDEO_PROMPT = "<|video|>"  # placeholder in the text for one video

VISUAL_TOKENS = [
    IMAGE_PATCH_TOKEN,
    IM_COL_TOKEN,
    IM_START_TOKEN,
    LOW_RES_IMAGE_START_TOKEN,
    FRAME_START_TOKEN,
    IM_END_TOKEN,
    FRAME_END_TOKEN,
    IMAGE_LOW_RES_TOKEN,
]


class Patram15ProcessorKwargs(ProcessingKwargs, total=False):
    images_kwargs: Patram15ImagesKwargs
    videos_kwargs: Patram15VideoProcessorKwargs
    _defaults = {
        "text_kwargs": {"padding": False, "return_mm_token_type_ids": True},
        "videos_kwargs": {"return_metadata": True},
    }


def _rows(grid_h: int, grid_w: int, use_col_tokens: bool) -> list[str]:
    """`grid_h` rows of `grid_w` patch slots, each optionally closed by a column marker."""
    row = [IMAGE_PATCH_TOKEN] * grid_w + ([IM_COL_TOKEN] if use_col_tokens else [])
    return row * grid_h


class Patram15Processor(ProcessorMixin):
    attributes = ["image_processor", "video_processor", "tokenizer"]
    optional_attributes = [
        "chat_template",
        "image_use_col_tokens",
        "use_single_crop_col_tokens",
        "use_single_crop_start_token",
        "video_use_col_tokens",
        "use_frame_special_tokens",
    ]
    image_processor_class = "AutoImageProcessor"
    video_processor_class = "AutoVideoProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        image_processor: Patram15ImageProcessor = None,
        video_processor: Patram15VideoProcessor = None,
        tokenizer: AutoTokenizer = None,
        chat_template: Optional[str] = None,
        image_use_col_tokens: Optional[bool] = True,
        use_single_crop_col_tokens: Optional[bool] = None,
        use_single_crop_start_token: Optional[bool] = True,
        video_use_col_tokens: Optional[bool] = False,
        use_frame_special_tokens: Optional[bool] = True,
        **kwargs,
    ) -> None:
        super().__init__(
            image_processor,
            video_processor,
            tokenizer,
            chat_template=chat_template,
            image_use_col_tokens=image_use_col_tokens,
            use_single_crop_col_tokens=use_single_crop_col_tokens,
            use_single_crop_start_token=use_single_crop_start_token,
            video_use_col_tokens=video_use_col_tokens,
            use_frame_special_tokens=use_frame_special_tokens,
        )
        self.image_placeholder_token = IMAGE_PROMPT
        self.video_placeholder_token = VIDEO_PROMPT
        self.visual_token_ids = tokenizer.convert_tokens_to_ids(VISUAL_TOKENS)

    # ------------------------------------------------------------------ placeholder expansion
    def get_image_tokens(self, image_grid) -> list[str]:
        """Token layout of one image: the global view followed by the high-resolution view."""
        global_h, global_w, crops_h, crops_w = (int(v) for v in image_grid)
        single_crop_col = (
            self.image_use_col_tokens if self.use_single_crop_col_tokens is None else self.use_single_crop_col_tokens
        )
        global_start = LOW_RES_IMAGE_START_TOKEN if self.use_single_crop_start_token else IM_START_TOKEN
        return (
            [global_start]
            + _rows(global_h, global_w, single_crop_col)
            + [IM_END_TOKEN, IM_START_TOKEN]
            + _rows(crops_h, crops_w, self.image_use_col_tokens)
            + [IM_END_TOKEN]
        )

    def get_video_string(self, video_grid, timestamps) -> str:
        """Text for one video: per frame, its timestamp followed by the frame's visual tokens."""
        if self.use_frame_special_tokens:
            start, end = FRAME_START_TOKEN, FRAME_END_TOKEN
        else:
            start, end = IM_START_TOKEN, IM_END_TOKEN
        _, grid_h, grid_w = (int(v) for v in video_grid)
        frame_tokens = "".join([start] + _rows(grid_h, grid_w, self.video_use_col_tokens) + [end])
        return " ".join(f"{t:.1f} {frame_tokens}" for t in timestamps)

    def _expand_placeholders(self, texts: list[str], placeholder: str, expansions: list[str], what: str) -> None:
        """Replace placeholders in `texts` in order, consuming one expansion per placeholder."""
        index = 0
        for i, text in enumerate(texts):
            count = text.count(placeholder)
            if what == "video" and count > 1:
                raise ValueError("At most one video per text is supported.")
            for expansion in expansions[index : index + count]:
                texts[i] = texts[i].replace(placeholder, expansion, 1)
            index += count

    @staticmethod
    def add_bos(
        input_ids: list[list[int]], attention_mask: list[list[int]], bos_token_id: int
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Insert a BOS before the first attended token of every row unless it is already there."""
        out_ids, out_mask = [], []
        for ids, mask in zip(input_ids, attention_mask):
            ids, mask = list(ids), list(mask)
            first = mask.index(1) if 1 in mask else 0
            if not ids or ids[first] != bos_token_id:
                ids.insert(first, bos_token_id)
                mask.insert(first, 1)
            out_ids.append(ids)
            out_mask.append(mask)
        return out_ids, out_mask

    # ------------------------------------------------------------------ main entry point
    def __call__(
        self,
        text: Union[TextInput, PreTokenizedInput, list[TextInput], list[PreTokenizedInput]] = None,
        images: ImageInput = None,
        videos: VideoInput = None,
        **kwargs: Unpack[Patram15ProcessorKwargs],
    ) -> BatchFeature:
        """
        Args:
            text: The text(s) to encode. Use `<|image|>` / `<|video|>` where an image / video belongs.
            images: Images, in the order of the `<|image|>` placeholders across `text`.
            videos: Videos, in the order of the `<|video|>` placeholders across `text`.

        Returns:
            `BatchFeature` with `input_ids`, `attention_mask`, `token_type_ids` (1 on visual tokens) and, depending
            on the inputs: `pixel_values`, `image_token_pooling`, `image_grids`, `image_num_crops`,
            `pixel_values_videos`, `video_token_pooling`, `video_grids`.
        """
        output_kwargs = self._merge_kwargs(
            Patram15ProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        image_inputs, video_inputs, video_metadata = {}, {}, None
        if images is not None:
            image_inputs = self.image_processor(images, **output_kwargs["images_kwargs"])
        if videos is not None:
            video_inputs = self.video_processor(videos=videos, **output_kwargs["videos_kwargs"])
            if "return_metadata" in kwargs:
                video_metadata = video_inputs["video_metadata"]
            else:
                video_metadata = video_inputs.pop("video_metadata")

        text = list(text) if isinstance(text, list) else [text]

        if images is not None:
            expansions = ["".join(self.get_image_tokens(grid)) for grid in image_inputs["image_grids"]]
            self._expand_placeholders(text, self.image_placeholder_token, expansions, "image")
        if videos is not None:
            expansions = [
                self.get_video_string(grid, metadata.timestamps)
                for grid, metadata in zip(video_inputs["video_grids"], video_metadata)
            ]
            self._expand_placeholders(text, self.video_placeholder_token, expansions, "video")

        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)
        return_mm_token_type_ids = output_kwargs["text_kwargs"].pop("return_mm_token_type_ids", False)
        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        bos = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
        input_ids, attention_mask = self.add_bos(text_inputs["input_ids"], text_inputs["attention_mask"], bos)
        text_inputs["input_ids"] = input_ids
        text_inputs["attention_mask"] = attention_mask
        if return_mm_token_type_ids:
            visual = set(self.visual_token_ids)
            text_inputs["token_type_ids"] = [[int(t in visual) for t in row] for row in input_ids]

        return BatchFeature(data={**text_inputs, **image_inputs, **video_inputs}, tensor_type=return_tensors)

    def post_process_image_text_to_text(
        self, generated_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False, **kwargs
    ):
        """Decode generated token ids (`[batch, seq]` or `[seq]`) into a list of strings."""
        return self.tokenizer.batch_decode(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )


Patram15Processor.register_for_auto_class()
