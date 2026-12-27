"""Image processor for Patram 1.5.

Each image is turned into one global (resized) view plus a set of overlapping high-resolution crops. All views are
cut into pixel patches for the vision tower, and `image_token_pooling` records which patches are pooled together to
form each visual token that the language model sees.
"""

from typing import Optional, Union

import numpy as np
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import BaseImageProcessor, get_size_dict
from transformers.image_transforms import convert_to_rgb
from transformers.image_utils import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    ImageInput,
    PILImageResampling,
    make_flat_list_of_images,
    to_numpy_array,
    valid_images,
)
from transformers.processing_utils import ImagesKwargs
from transformers.utils import TensorType

from .vision_ops_patram15 import (
    group_for_pooling,
    normalize_,
    pixels_to_patches,
    resize_to_unit_range,
    resized_view,
)


def select_tiling(height: int, width: int, tile_size: int, max_tiles: int) -> np.ndarray:
    """Choose a (rows, cols) tiling of at most `max_tiles` tiles of side `tile_size` for a `height` x `width` image.

    If every tiling would force a downscale, the one needing the least downscaling wins; otherwise the one needing
    the least upscaling wins. Ties favour fewer tiles.
    """
    tilings = sorted(
        ((i, j) for i in range(1, max_tiles + 1) for j in range(1, max_tiles + 1) if i * j <= max_tiles),
        key=lambda t: (t[0] * t[1], t[0]),
    )
    candidates = np.array(tilings, dtype=np.int32)
    original = np.array([height, width], dtype=np.float32)
    # Scale factor needed to make the image fit each tiling exactly (limited by the tighter side).
    # A zero-sized side gives an infinite scale, so the tiling is decided by the other side.
    with np.errstate(divide="ignore"):
        required_scale = (candidates * tile_size / original).min(axis=-1)
    if np.all(required_scale < 1):
        best = np.argmax(required_scale)
    else:
        best = np.argmin(np.where(required_scale < 1.0, 10e9, required_scale))
    return candidates[best]


def build_overlapping_crops(
    image: np.ndarray,
    max_crops: int,
    overlap_margins: list[int],
    crop_size: int,
    resample: PILImageResampling,
    mean: list[float],
    std: list[float],
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose an image into overlapping crops.

    Returns:
        crops: [n_crops, crop_size, crop_size, 3] normalised crops.
        patch_ids: [gh, gw] grid over the resized image giving, for every patch, the index of the crop patch that
            represents it (patches inside an overlap margin are owned by exactly one crop).
    """
    left, right = overlap_margins
    margin_pixels = patch_size * (left + right)
    crop_patches = crop_size // patch_size
    window_patches = crop_patches - (left + right)
    window_size = window_patches * patch_size

    # Pick the tiling as if the margins were not there.
    rows, cols = select_tiling(
        image.shape[0] - margin_pixels, image.shape[1] - margin_pixels, window_size, max_crops
    )
    source = resize_to_unit_range(
        image, (rows * window_size + margin_pixels, cols * window_size + margin_pixels), resample
    )
    source = normalize_(source, mean, std)

    crops = np.zeros([rows * cols, crop_size, crop_size, 3], dtype=source.dtype)
    owner = np.zeros([rows * cols, crop_patches, crop_patches], dtype=np.int32)
    for i in range(rows):
        for j in range(cols):
            k = i * cols + j
            y0, x0 = i * window_size, j * window_size
            crops[k] = source[y0 : y0 + crop_size, x0 : x0 + crop_size]
            ids = np.arange(crop_patches * crop_patches, dtype=np.int32).reshape(crop_patches, crop_patches)
            ids += k * crop_patches * crop_patches
            # Patches on a shared border are owned by the neighbouring crop.
            if i != 0:
                ids[:left, :] = -1
            if j != 0:
                ids[:, :left] = -1
            if i != rows - 1:
                ids[-right:, :] = -1
            if j != cols - 1:
                ids[:, -right:] = -1
            owner[k] = ids

    # Reorder from crop-major to image row-major, then drop the masked (overlap) entries.
    owner = owner.reshape(rows, cols, crop_patches, crop_patches).transpose(0, 2, 1, 3).reshape(-1)
    patch_ids = owner[owner >= 0].reshape(source.shape[0] // patch_size, source.shape[1] // patch_size)
    return crops, patch_ids


def image_to_patches_and_pooling(
    image: np.ndarray,
    max_crops: int,
    overlap_margins: list[int],
    input_size: tuple[int, int],
    resample: PILImageResampling,
    mean: list[float],
    std: list[float],
    patch_size: int,
    pool_h: int,
    pool_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn one image into ViT patches and pooling indices.

    Returns:
        grid: [1, 4] = (global_h, global_w, crops_h, crops_w), the pooled token grid of each view.
        patches: [1 + n_crops, n_patches, patch_size*patch_size*3] with the global view first.
        pooling: [n_tokens, pool_h*pool_w] indices into the flattened patches (-1 = padding). Global-view tokens
            come first, followed by the high-resolution tokens.
    """
    crops, crop_patch_ids = build_overlapping_crops(
        image, max_crops, overlap_margins, input_size[0], resample, mean, std, patch_size
    )
    crop_pooling = group_for_pooling(crop_patch_ids, pool_h, pool_w)
    crops_h, crops_w = crop_pooling.shape[:2]
    crop_pooling = crop_pooling.reshape(-1, pool_h * pool_w)

    global_view, global_patch_ids = resized_view(image, input_size, resample, mean, std, patch_size)
    global_pooling = group_for_pooling(global_patch_ids, pool_h, pool_w)
    global_h, global_w = global_pooling.shape[:2]
    global_pooling = global_pooling.reshape(-1, pool_h * pool_w)

    # The global view comes first, which shifts every crop patch index.
    num_global_patches = global_patch_ids.size
    crop_pooling = np.where(crop_pooling >= 0, crop_pooling + num_global_patches, -1)

    grid = np.array([[global_h, global_w, crops_h, crops_w]])
    patches = pixels_to_patches(np.concatenate([global_view, crops], 0), patch_size)
    return grid, patches, np.concatenate([global_pooling, crop_pooling])


class Patram15ImagesKwargs(ImagesKwargs, total=False):
    max_crops: Optional[int]
    overlap_margins: Optional[list[int]]
    patch_size: Optional[int]
    pooling_size: Optional[list[int]]


class Patram15ImageProcessor(BaseImageProcessor):
    r"""
    Image processor for Patram 1.5.

    Args:
        size (`dict[str, int]`, *optional*, defaults to `{"height": 378, "width": 378}`):
            Input resolution of the vision tower (also the size of the global view and of every crop).
        resample (`PILImageResampling`, *optional*, defaults to bilinear):
            Resampling filter used for resizing.
        image_mean, image_std (`list[float]`, *optional*, defaults to 0.5):
            Per-channel normalisation statistics.
        do_convert_rgb (`bool`, *optional*, defaults to `True`):
            Convert inputs to RGB first.
        max_crops (`int`, *optional*, defaults to 24):
            Maximum number of high-resolution crops per image.
        overlap_margins (`list[int]`, *optional*, defaults to `[4, 4]`):
            Left/right overlap between neighbouring crops, in patches.
        patch_size (`int`, *optional*, defaults to 14):
            Patch size of the vision tower.
        pooling_size (`list[int]`, *optional*, defaults to `[2, 2]`):
            Window (height, width) of patches pooled into one visual token.
    """

    model_input_names = ["pixel_values", "image_token_pooling", "image_grids", "image_num_crops"]

    def __init__(
        self,
        size: Optional[dict[str, int]] = None,
        resample: PILImageResampling = PILImageResampling.BILINEAR,
        image_mean: Optional[Union[float, list[float]]] = None,
        image_std: Optional[Union[float, list[float]]] = None,
        do_convert_rgb: bool = True,
        max_crops: int = 24,
        overlap_margins: Optional[list[int]] = None,
        patch_size: int = 14,
        pooling_size: Optional[list[int]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.size = get_size_dict(size if size is not None else {"height": 378, "width": 378}, default_to_square=True)
        self.resample = resample
        self.image_mean = image_mean if image_mean is not None else IMAGENET_STANDARD_MEAN
        self.image_std = image_std if image_std is not None else IMAGENET_STANDARD_STD
        self.do_convert_rgb = do_convert_rgb
        self.max_crops = max_crops
        self.overlap_margins = overlap_margins if overlap_margins is not None else [4, 4]
        self.patch_size = patch_size
        self.pooling_size = pooling_size if pooling_size is not None else [2, 2]

    def preprocess(
        self,
        images: ImageInput,
        size: Optional[dict[str, int]] = None,
        resample: Optional[PILImageResampling] = None,
        image_mean: Optional[Union[float, list[float]]] = None,
        image_std: Optional[Union[float, list[float]]] = None,
        do_convert_rgb: Optional[bool] = None,
        max_crops: Optional[int] = None,
        overlap_margins: Optional[list[int]] = None,
        patch_size: Optional[int] = None,
        pooling_size: Optional[list[int]] = None,
        return_tensors: Optional[Union[str, TensorType]] = None,
        **kwargs,
    ) -> BatchFeature:
        """
        Returns a `BatchFeature` with:
            - `pixel_values`: [total_crops, n_patches, patch_pixels] patches of all views of all images.
            - `image_token_pooling`: [total_tokens, pool_h*pool_w] patch indices pooled into each visual token
              (relative to the image's own patches, -1 = padding).
            - `image_grids`: [n_images, 4] = (global_h, global_w, crops_h, crops_w) token grids.
            - `image_num_crops`: [n_images] number of views (global + crops) per image.
        """
        size = size if size is not None else self.size
        if "height" not in size or "width" not in size:
            raise ValueError("size must contain 'height' and 'width' keys.")
        input_size = (size["height"], size["width"])
        if input_size[0] != input_size[1]:
            raise ValueError(f"Only square inputs are supported, got {input_size}.")

        resample = resample or self.resample
        image_mean = image_mean or self.image_mean
        image_std = image_std or self.image_std
        do_convert_rgb = self.do_convert_rgb if do_convert_rgb is None else do_convert_rgb
        max_crops = max_crops or self.max_crops
        overlap_margins = overlap_margins or self.overlap_margins
        patch_size = patch_size or self.patch_size
        pool_h, pool_w = pooling_size or self.pooling_size

        images = make_flat_list_of_images(self.fetch_images(images))
        if not valid_images(images):
            raise ValueError("Invalid image type. Must be PIL.Image.Image, numpy.ndarray or torch.Tensor.")
        if do_convert_rgb:
            images = [convert_to_rgb(image) for image in images]
        images = [to_numpy_array(image) for image in images]

        grids, patches, pooling = [], [], []
        for image in images:
            grid, image_patches, image_pooling = image_to_patches_and_pooling(
                image, max_crops, overlap_margins, input_size, resample, image_mean, image_std,
                patch_size, pool_h, pool_w,
            )
            grids.append(grid)
            patches.append(image_patches)
            pooling.append(image_pooling)

        data = {
            "pixel_values": np.concatenate(patches, 0),
            "image_token_pooling": np.concatenate(pooling, 0),
            "image_grids": np.concatenate(grids, 0),
            "image_num_crops": np.array([p.shape[0] for p in patches]),
        }
        return BatchFeature(data, tensor_type=return_tensors)


Patram15ImageProcessor.register_for_auto_class()
