import numpy as np
import pytest

from cv_object_detection.core.models import BoundingBox
from cv_object_detection.preprocessing.third_party.gaussian import GaussianBlur
from cv_object_detection.visualization.opencv_renderer import draw_box, read_image, write_image


def test_optional_blur_preserves_geometry_and_original(image):
    image[24, 32] = 255
    original = image.copy()
    result = GaussianBlur(3).process(image)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert np.array_equal(image, original)
    assert 0 < result[24, 32, 0] < 255
    with pytest.raises(ValueError):
        GaussianBlur(2)


def test_render_half_open_single_pixel_and_full_image(tmp_path, image):
    draw_box(image, BoundingBox(63, 47, 64, 48), "")
    assert np.array_equal(image[47, 63], [0, 220, 0])
    assert not image[46, 63].any()  # No off-by-one border pixel outside a one-pixel box.
    path = tmp_path / "标注.png"
    write_image(path, image)
    assert np.array_equal(read_image(path), image)
