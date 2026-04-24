from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


RGB_CHANNELS = ("R", "G", "B")
CHANNEL_INDEX = {"R": 0, "G": 1, "B": 2}
CHANNEL_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


@dataclass(slots=True)
class ChannelSettings:
    min_input: int = 0
    max_input: int = 255


@dataclass(slots=True)
class CropSettings:
    mask_width: int = 8
    mask_height: int = 8


def load_image_rgb(path: str | Path) -> np.ndarray:
    file_path = Path(path)
    binary = np.fromfile(str(file_path), dtype=np.uint8)
    bgr_image = cv2.imdecode(binary, cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError(f"No se pudo abrir la imagen: {file_path}")
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


def save_image(path: str | Path, image: np.ndarray) -> None:
    file_path = Path(path)
    extension = file_path.suffix.lower() or ".png"
    if extension not in {".png", ".jpg", ".jpeg", ".bmp"}:
        raise ValueError("Formato de salida no soportado.")

    output = image
    if image.ndim == 3:
        output = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    success, encoded = cv2.imencode(extension, output)
    if not success:
        raise ValueError(f"No se pudo guardar la imagen en {file_path}")
    encoded.tofile(str(file_path))


def split_rgb_channels(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
    return {name: image_rgb[:, :, index].copy() for name, index in CHANNEL_INDEX.items()}


def compute_histogram(channel: np.ndarray) -> np.ndarray:
    histogram = np.bincount(channel.ravel(), minlength=256)
    return histogram.astype(np.float32)


def apply_tonal_remap(channel: np.ndarray, settings: ChannelSettings) -> np.ndarray:
    channel_min = int(np.clip(settings.min_input, 0, 254))
    channel_max = int(np.clip(settings.max_input, channel_min + 1, 255))

    if channel_max <= channel_min:
        return channel.copy()
    
    stretched = (
        (channel.astype(np.float32) - channel_min)
        / float(channel_max - channel_min)
    ) * 255.0
    return np.clip(stretched, 0.0, 255.0).astype(np.uint8)


def merge_rgb_channels(channels: dict[str, np.ndarray]) -> np.ndarray:
    return np.dstack([channels["R"], channels["G"], channels["B"]]).astype(np.uint8)


def to_grayscale_luminance(image_rgb: np.ndarray) -> np.ndarray:
    grayscale = image_rgb.astype(np.float32) @ CHANNEL_WEIGHTS
    return np.clip(grayscale, 0.0, 255.0).astype(np.uint8)


def to_binary_black_white(image_rgb: np.ndarray, threshold: int) -> np.ndarray:
    grayscale = to_grayscale_luminance(image_rgb)
    _, binary = cv2.threshold(grayscale, int(np.clip(threshold, 0, 255)), 255, cv2.THRESH_BINARY)
    return binary


def crop_with_mask(image: np.ndarray, settings: CropSettings) -> np.ndarray:
    mask_width = max(1, settings.mask_width)
    mask_height = max(1, settings.mask_height)
    height, width = image.shape[:2]
    reduced_width = max(1, int(np.ceil(width / float(mask_width))))
    reduced_height = max(1, int(np.ceil(height / float(mask_height))))

    reduced = cv2.resize(
        image,
        (reduced_width, reduced_height),
        interpolation=cv2.INTER_AREA,
    )

    return cv2.resize(
        reduced,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


def crop_binary(image_binary: np.ndarray, settings: CropSettings) -> np.ndarray:
    cropped = crop_with_mask(image_binary, settings)
    _, binary = cv2.threshold(cropped, 127, 255, cv2.THRESH_BINARY)
    return binary


def colorize_channel(channel: np.ndarray, channel_name: str) -> np.ndarray:
    height, width = channel.shape
    preview = np.zeros((height, width, 3), dtype=np.uint8)
    preview[:, :, CHANNEL_INDEX[channel_name]] = channel
    return preview
