import cv2

from cv_object_detection.core.models import Image


class GaussianBlur:
    """Optional OpenCV adapter, disabled by default; no accuracy benefit is assumed."""

    def __init__(self, kernel_size: int = 3) -> None:
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Gaussian kernel size must be positive and odd")
        self.kernel_size = kernel_size

    def process(self, image: Image) -> Image:
        return cv2.GaussianBlur(image, (self.kernel_size, self.kernel_size), 0)
