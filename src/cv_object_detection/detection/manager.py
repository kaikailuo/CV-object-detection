import logging
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

from cv_object_detection.core.models import Detection, Image
from cv_object_detection.detection.base import Detector

logger = logging.getLogger(__name__)


@dataclass
class _Registration:
    detector: Detector
    enabled: bool
    use_public_preprocessing: bool


class DetectionManager:
    """Insertion-ordered registry and synchronous scheduler; no score fusion."""

    def __init__(self) -> None:
        self._registry: dict[str, _Registration] = {}
        self._resources: ExitStack | None = None

    def register(
        self, detector: Detector, *, enabled: bool = True, use_public_preprocessing: bool = True
    ) -> None:
        if self._resources is not None:
            raise RuntimeError("Register detectors before loading the manager")
        if not detector.detector_id or detector.detector_id in self._registry:
            raise ValueError(f"Empty or duplicate detector ID: {detector.detector_id!r}")
        self._registry[detector.detector_id] = _Registration(
            detector, enabled, use_public_preprocessing
        )

    def set_enabled(self, detector_id: str, enabled: bool) -> None:
        self._registry[detector_id].enabled = enabled

    def load(self) -> None:
        if self._resources is not None:
            raise RuntimeError("Manager already loaded")
        # Load disabled registrations too, so enable/disable is safe between frames.
        with ExitStack() as resources:
            for registration in self._registry.values():
                resources.callback(registration.detector.release)
                registration.detector.load()
            self._resources = resources.pop_all()
        logger.info("Loaded %d registered detectors", len(self._registry))

    def detect(self, original: Image, processed: Image) -> tuple[list[Detection], dict[str, float]]:
        if self._resources is None:
            raise RuntimeError("Manager is not loaded")
        results: list[Detection] = []
        timings: dict[str, float] = {}
        for detector_id, registration in self._registry.items():
            if not registration.enabled:
                continue
            image = processed if registration.use_public_preprocessing else original
            started = perf_counter()
            # Isolate adapters from each other and the retained original frame.
            detections = registration.detector.detect(image.copy())
            timings[f"detector:{detector_id}"] = perf_counter() - started
            if any(d.detector_id != detector_id for d in detections):
                raise ValueError(f"Detector returned mismatching source ID: {detector_id}")
            results.extend(detections)
        return results, timings

    def release(self) -> None:
        resources, self._resources = self._resources, None
        if resources is not None:
            resources.close()
