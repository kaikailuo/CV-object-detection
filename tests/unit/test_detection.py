import pytest

from cv_object_detection.core.models import BoundingBox, FramePacket
from cv_object_detection.detection.dummy import DummyDetector
from cv_object_detection.detection.manager import DetectionManager
from cv_object_detection.postprocessing.results import ValidateResults, count_classes


def test_dummy_lifecycle_multiple_classes_and_no_probability(image):
    dummy = DummyDetector(classes=("person", "car"))
    with pytest.raises(RuntimeError):
        dummy.detect(image)
    dummy.load()
    detections = dummy.detect(image)
    assert [d.class_name for d in detections] == ["person", "car"]
    assert all(d.bbox == BoundingBox(16, 12, 48, 36) for d in detections)
    assert all(d.score is None and d.score_type == "synthetic" for d in detections)
    dummy.release()
    dummy.release()
    with pytest.raises(RuntimeError):
        dummy.detect(image)


def test_registration_enable_disable_order_and_multi_detector_merge(image):
    manager = DetectionManager()
    manager.register(DummyDetector("first", ("person", "car")))
    manager.register(DummyDetector("second", ("person",)), enabled=False)
    with pytest.raises(ValueError, match="duplicate"):
        manager.register(DummyDetector("first"))
    manager.load()
    try:
        with pytest.raises(RuntimeError):
            manager.register(DummyDetector("third"))
        assert len(manager.detect(image, image)[0]) == 2
        manager.set_enabled("second", True)
        detections, timings = manager.detect(image, image)
        assert [d.detector_id for d in detections] == ["first", "first", "second"]
        frame = FramePacket(0, 0, image, "test")
        merged = ValidateResults().process(detections, frame)
        assert merged == detections  # Overlapping same-class boxes keep both provenances.
        assert count_classes(merged) == {"person": 2, "car": 1}
        assert list(timings) == ["detector:first", "detector:second"]
        manager.set_enabled("first", False)
        assert [d.detector_id for d in manager.detect(image, image)[0]] == ["second"]
        with pytest.raises(KeyError):
            manager.set_enabled("missing", False)
    finally:
        manager.release()


def test_public_preprocessing_bypass_and_detector_isolation(image):
    observed = []

    class RecordingDummy(DummyDetector):
        def detect(self, frame):
            observed.append((self.detector_id, int(frame[0, 0, 0])))
            frame[:] = 99  # Even a misbehaving adapter cannot poison the next detector.
            return super().detect(frame)

    manager = DetectionManager()
    manager.register(RecordingDummy("public"))
    manager.register(RecordingDummy("raw"), use_public_preprocessing=False)
    manager.load()
    try:
        manager.detect(image, image + 10)
    finally:
        manager.release()
    assert observed == [("public", 10), ("raw", 0)]
    assert not image.any()


def test_partial_load_failure_releases_every_attempted_detector():
    released = []

    class TrackedDummy(DummyDetector):
        def load(self):
            if self.detector_id == "fail":
                raise OSError("load failure")
            super().load()

        def release(self):
            released.append(self.detector_id)
            super().release()

    manager = DetectionManager()
    manager.register(TrackedDummy("ok"))
    manager.register(TrackedDummy("fail"))
    with pytest.raises(OSError, match="load failure"):
        manager.load()
    assert released == ["fail", "ok"]
    manager.release()
