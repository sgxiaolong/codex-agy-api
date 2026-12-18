"""Unit tests for size parsing and Pillow image finalization."""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from codex_agy_api.errors import BadRequestError
from codex_agy_api.imaging import finalize_image, parse_size, persist_validated_image, resolve_closest_aspect_ratio


def _make_png(size: tuple[int, int], mode: str = "RGB", color=(20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


class ImagingTests(unittest.TestCase):
    def test_parse_size_and_aspect_ratio(self) -> None:
        self.assertIsNone(parse_size(None))
        self.assertIsNone(parse_size("auto"))
        self.assertEqual(parse_size("900x1200"), (900, 1200))
        self.assertEqual(resolve_closest_aspect_ratio((900, 1200)), "3:4")
        self.assertEqual(resolve_closest_aspect_ratio((800, 800)), "1:1")
        for bad in ("100", "16x16", "5000x5000", "abcxdef"):
            with self.subTest(bad=bad), self.assertRaises(BadRequestError):
                parse_size(bad)

    def test_finalize_image_supports_none_fit_and_contain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.jpg"
            Image.new("RGB", (600, 1000), (200, 40, 40)).save(src, format="JPEG")

            out_none = root / "none.png"
            self.assertEqual(finalize_image(src, out_none, expected_size=(500, 500), resize_mode="none"), (600, 1000))

            out_fit = root / "fit.png"
            self.assertEqual(finalize_image(src, out_fit, expected_size=(500, 500), resize_mode="fit"), (500, 500))

            out_contain = root / "contain.png"
            self.assertEqual(finalize_image(src, out_contain, expected_size=(500, 500), resize_mode="contain"), (500, 500))
            with Image.open(out_contain) as img:
                self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))

    def test_preserves_alpha_and_rejects_corrupt_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "alpha.png"
            persist_validated_image(_make_png((100, 100), "RGBA", (10, 20, 30, 0)), src)
            out = root / "out.png"
            finalize_image(src, out, preserve_alpha=True)
            with Image.open(out) as img:
                self.assertEqual(img.mode, "RGBA")
                self.assertEqual(img.getpixel((0, 0))[3], 0)

            with self.assertRaises(BadRequestError):
                persist_validated_image(b"not-an-image", root / "bad.png")


if __name__ == "__main__":
    unittest.main()
