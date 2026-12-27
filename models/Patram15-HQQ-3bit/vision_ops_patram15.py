"""Pixel-level helpers shared by the Patram 1.5 image and video processors."""

import einops
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize as tv_resize
from transformers.image_utils import PILImageResampling

_INTERPOLATION = {
    PILImageResampling.NEAREST: InterpolationMode.NEAREST,
    PILImageResampling.BILINEAR: InterpolationMode.BILINEAR,
    PILImageResampling.BICUBIC: InterpolationMode.BICUBIC,
    PILImageResampling.LANCZOS: InterpolationMode.LANCZOS,
    PILImageResampling.BOX: InterpolationMode.BOX,
    PILImageResampling.HAMMING: InterpolationMode.HAMMING,
}


def resize_to_unit_range(array: np.ndarray, size: tuple[int, int], resample: PILImageResampling) -> np.ndarray:
    """Resize an HWC image (or THWC video) to `size=(h, w)` and rescale it to float32 in [0, 1].

    Accepts uint8 (range 0-255) or floating point (range 0-1) input.
    """
    is_video = array.ndim == 4
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2) if is_video else torch.from_numpy(array).permute(2, 0, 1)
    if tensor.is_floating_point():
        lo, hi = 0.0, 1.0
    elif tensor.dtype == torch.uint8:
        lo, hi = 0.0, 255.0
    else:
        raise ValueError(f"Expected a float or uint8 image, got {tensor.dtype}")

    dtype = tensor.dtype
    resized = tv_resize(tensor, list(size), _INTERPOLATION[PILImageResampling(resample)], antialias=False)
    resized = resized.clip(lo, hi).to(dtype).to(torch.float32)
    resized = (resized - lo) / (hi - lo)
    return (resized.permute(0, 2, 3, 1) if is_video else resized.permute(1, 2, 0)).numpy()


def normalize_(image: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    """In-place per-channel normalisation of an HWC float32 array."""
    image -= np.asarray(mean, dtype=np.float32)
    image /= np.asarray(std, dtype=np.float32)
    return image


def pixels_to_patches(array: np.ndarray, patch_size: int) -> np.ndarray:
    """[n, h, w, c] -> [n, (h/p)*(w/p), p*p*c], patches in row-major order, pixels flattened as (dy, dx, c)."""
    n, h, w, c = array.shape
    gh, gw = h // patch_size, w // patch_size
    array = array.reshape(n, gh, patch_size, gw, patch_size, c).transpose(0, 1, 3, 2, 4, 5)
    return array.reshape(n, gh * gw, patch_size * patch_size * c)


def group_for_pooling(patch_ids: np.ndarray, pool_h: int, pool_w: int) -> np.ndarray:
    """Group a 2D grid of patch ids into pooling windows: [H, W] -> [ceil(H/ph)*ceil(W/pw), ph*pw].

    The grid is padded symmetrically with -1 so it divides evenly. Padded slots stay -1.
    """
    h_pad = -patch_ids.shape[0] % pool_h
    w_pad = -patch_ids.shape[1] % pool_w
    padded = np.pad(
        patch_ids,
        [[h_pad // 2, (h_pad + 1) // 2], [w_pad // 2, (w_pad + 1) // 2]],
        mode="constant",
        constant_values=-1,
    )
    return einops.rearrange(padded, "(h dh) (w dw) -> h w (dh dw)", dh=pool_h, dw=pool_w)


def resized_view(
    image: np.ndarray,
    size: tuple[int, int],
    resample: PILImageResampling,
    mean: list[float],
    std: list[float],
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize `image` to `size` and normalise it.

    Returns the pixels ([1, h, w, 3] for an image, [t, h, w, 3] for a video) and the [gh, gw] grid of patch ids.
    """
    pixels = normalize_(resize_to_unit_range(image, size, resample), mean, std)
    if pixels.ndim == 3:
        pixels = pixels[None]
    grid = np.arange((size[0] // patch_size) * (size[1] // patch_size)).reshape(
        size[0] // patch_size, size[1] // patch_size
    )
    return pixels, grid
