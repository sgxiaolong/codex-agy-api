"""Image validation, size parsing, aspect-ratio matching, and Pillow PNG conversion."""
from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError

from codex_agy_api.errors import BadRequestError

ResizeMode = Literal["none", "fit", "contain"]
BackgroundMode = Literal["auto", "opaque", "transparent"]

_SIZE_PATTERN = re.compile(r"^(\d{2,4})x(\d{2,4})$", re.IGNORECASE)
_SUPPORTED_ASPECT_RATIOS: dict[str, float] = {
    "1:1": 1.0,
    "3:4": 3 / 4,
    "4:3": 4 / 3,
    "2:3": 2 / 3,
    "3:2": 3 / 2,
    "9:16": 9 / 16,
    "16:9": 16 / 9,
}
_MIN_EDGE = 64
_MAX_EDGE = 4096
_MAX_PIXELS = 4096 * 4096


def parse_size(size: str | None) -> tuple[int, int] | None:
    """Parse OpenAI-style `WxH` or `auto` size strings into `(width, height)` or `None`."""
    if not size:
        return None
    normalized = size.strip().lower()
    if not normalized or normalized == "auto":
        return None
    match = _SIZE_PATTERN.fullmatch(normalized)
    if not match:
        raise BadRequestError("size must be 'auto' or formatted as '<width>x<height>' (e.g. '1024x1024')", param="size")
    width, height = int(match.group(1)), int(match.group(2))
    if width < _MIN_EDGE or height < _MIN_EDGE or width > _MAX_EDGE or height > _MAX_EDGE:
        raise BadRequestError(
            f"width and height must be between {_MIN_EDGE} and {_MAX_EDGE}",
            param="size",
        )
    if width * height > _MAX_PIXELS:
        raise BadRequestError(f"total image pixels must not exceed {_MAX_PIXELS}", param="size")
    return width, height


def resolve_closest_aspect_ratio(size: tuple[int, int] | None) -> str:
    """匹配最接近的标准宽高比字符串，用于提示词和 AGY AspectRatio 引导。"""
    if not size:
        return "1:1"
    width, height = size
    if width <= 0 or height <= 0:
        return "1:1"
    ratio = width / height
    return min(_SUPPORTED_ASPECT_RATIOS, key=lambda key: abs(_SUPPORTED_ASPECT_RATIOS[key] - ratio))


def orientation_label(size: tuple[int, int] | None) -> str:
    if not size:
        return "square"
    width, height = size
    if width <= 0 or height <= 0:
        return "square"
    ratio = width / height
    if abs(ratio - 1.0) < 0.08:
        return "square"
    return "portrait" if ratio < 1.0 else "landscape"


def persist_validated_image(raw_bytes: bytes, destination: Path) -> Path:
    """Verify uploaded bytes with Pillow and save as a normalized PNG with server-controlled name."""
    if not raw_bytes:
        raise BadRequestError("uploaded image is empty", param="image")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as image:
            image.load()
            destination.parent.mkdir(parents=True, exist_ok=True)
            mode = "RGBA" if image.mode in {"RGBA", "LA", "P"} else "RGB"
            image.convert(mode).save(destination, format="PNG")
    except (OSError, UnidentifiedImageError) as exc:
        raise BadRequestError("uploaded file is not a valid image", param="image") from exc
    return destination


def finalize_image(
    source: Path,
    target: Path,
    *,
    expected_size: tuple[int, int] | None = None,
    resize_mode: ResizeMode = "none",
    preserve_alpha: bool = False,
) -> tuple[int, int]:
    """校验上游原始图片并以原子替换方式落盘为 PNG；返回最终 `(width, height)`。

    - `resize_mode="none"`：保留原生尺寸（避免意外裁切主体）。
    - `resize_mode="fit"`：等比缩放并居中裁剪到精确尺寸（不拉伸变形）。
    - `resize_mode="contain"`：等比完整缩放到目标框内，留白填充（透明或白色）。
    """
    source = source.resolve(strict=True)
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp.png")
    try:
        with Image.open(source) as image:
            image.load()
            has_alpha = image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info)
            mode = "RGBA" if (preserve_alpha or has_alpha) else "RGB"
            output = image.convert(mode)

            if expected_size is not None and output.size != expected_size:
                if resize_mode == "fit":
                    output = ImageOps.fit(
                        output,
                        expected_size,
                        method=Image.Resampling.LANCZOS,
                        centering=(0.5, 0.5),
                    )
                elif resize_mode == "contain":
                    fill = (0, 0, 0, 0) if mode == "RGBA" else (255, 255, 255)
                    output = ImageOps.pad(
                        output,
                        expected_size,
                        method=Image.Resampling.LANCZOS,
                        color=fill,
                        centering=(0.5, 0.5),
                    )
                elif resize_mode != "none":
                    raise BadRequestError(
                        "resize_mode must be one of: none, fit, contain",
                        param="resize_mode",
                    )

            final_size = output.size
            output.save(temporary, format="PNG")
        os.replace(temporary, target)
        return final_size
    finally:
        temporary.unlink(missing_ok=True)
