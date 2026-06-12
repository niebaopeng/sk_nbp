import pytest
import numpy as np
from sklearn.base import clone

try:
    from lib.yolo26_wrapper import (
        YOLO26Classifier,
        YOLO26Detector,
        YOLO26Segmenter,
        YOLO26PoseEstimator,
        YOLO26OBBDetector,
        _check_yolo26_availability,
        YOLO26_AVAILABLE,
    )
except ImportError:
    YOLO26_AVAILABLE = False
    YOLO26Classifier = None
    YOLO26Detector = None
    YOLO26Segmenter = None
    YOLO26PoseEstimator = None
    YOLO26OBBDetector = None


class TestYOLO26Base:
    """Tests that don't require ultralytics to be installed."""

    def test_init_default_parameters(self):
        clf = YOLO26Classifier()
        assert clf.model_path == "yolo26n-cls.pt"
        assert clf.epochs == 100
        assert clf.imgsz == 640
        assert clf.batch == 16
        assert clf.device == "cpu"
        assert clf.patience == 50
        assert clf.random_state is None

    def test_init_custom_parameters(self):
        det = YOLO26Detector(
            model_path="yolo26s.pt",
            epochs=50,
            imgsz=320,
            batch=8,
            device="0",
            patience=10,
            random_state=42,
        )
        assert det.model_path == "yolo26s.pt"
        assert det.epochs == 50
        assert det.imgsz == 320
        assert det.batch == 8
        assert det.device == "0"
        assert det.patience == 10
        assert det.random_state == 42

    def test_clone(self):
        clf = YOLO26Classifier(model_path="yolo26n-cls.pt", epochs=1, imgsz=224)
        cloned = clone(clf)
        assert cloned.model_path == clf.model_path
        assert cloned.epochs == clf.epochs
        assert cloned.imgsz == clf.imgsz
        assert type(cloned) == type(clf)

    def test_not_fitted_predict(self):
        clf = YOLO26Classifier()
        with pytest.raises(Exception):
            clf.predict("dummy.jpg")

    def test_has_required_methods_classifier(self):
        clf = YOLO26Classifier()
        assert hasattr(clf, "fit")
        assert hasattr(clf, "predict")
        assert hasattr(clf, "predict_proba")
        assert hasattr(clf, "get_params")
        assert hasattr(clf, "set_params")

    def test_has_required_methods_detector(self):
        det = YOLO26Detector()
        assert hasattr(det, "fit")
        assert hasattr(det, "predict")
        assert hasattr(det, "get_params")
        assert hasattr(det, "set_params")

    def test_has_required_methods_obb(self):
        obb = YOLO26OBBDetector()
        assert hasattr(obb, "fit")
        assert hasattr(obb, "predict")
        assert hasattr(obb, "get_params")
        assert hasattr(obb, "set_params")


@pytest.mark.skipif(not YOLO26_AVAILABLE, reason="ultralytics library not available")
class TestYOLO26ClassifierFit:
    """Tests for YOLO26Classifier that require ultralytics."""

    def test_invalid_epochs(self):
        clf = YOLO26Classifier(epochs=0)
        with pytest.raises(ValueError, match="epochs must be positive"):
            clf.fit("dummy.yaml")

    def test_invalid_imgsz(self):
        clf = YOLO26Classifier(imgsz=-1)
        with pytest.raises(ValueError, match="imgsz must be positive"):
            clf.fit("dummy.yaml")

    def test_invalid_batch(self):
        clf = YOLO26Classifier(batch=0)
        with pytest.raises(ValueError, match="batch must be positive"):
            clf.fit("dummy.yaml")

    def test_fit_from_arrays_requires_y(self):
        clf = YOLO26Classifier(epochs=1)
        with pytest.raises(ValueError, match="y is required"):
            clf.fit(np.array([1, 2, 3]), y=None)

    def test_fit_from_arrays_mismatched_length(self):
        clf = YOLO26Classifier(epochs=1)
        with pytest.raises(ValueError, match="same length"):
            clf.fit(np.array([1, 2, 3]), y=np.array([0, 1]))

    def test_predict_proba_not_fitted(self):
        clf = YOLO26Classifier()
        with pytest.raises(Exception):
            clf.predict_proba("dummy.jpg")


@pytest.mark.skipif(not YOLO26_AVAILABLE, reason="ultralytics library not available")
class TestYOLO26DetectorFit:
    """Tests for YOLO26Detector that require ultralytics."""

    def test_fit_array_not_supported(self):
        det = YOLO26Detector()
        with pytest.raises(ValueError, match="dataset path string"):
            det.fit(np.array([1, 2, 3]), y=None)


@pytest.mark.skipif(not YOLO26_AVAILABLE, reason="ultralytics library not available")
class TestYOLO26SegmenterFit:
    """Tests for YOLO26Segmenter that require ultralytics."""

    def test_fit_array_not_supported(self):
        seg = YOLO26Segmenter()
        with pytest.raises(ValueError, match="dataset path string"):
            seg.fit(np.array([1, 2, 3]), y=None)


@pytest.mark.skipif(not YOLO26_AVAILABLE, reason="ultralytics library not available")
class TestYOLO26PoseEstimatorFit:
    """Tests for YOLO26PoseEstimator that require ultralytics."""

    def test_fit_array_not_supported(self):
        pose = YOLO26PoseEstimator()
        with pytest.raises(ValueError, match="dataset path string"):
            pose.fit(np.array([1, 2, 3]), y=None)


@pytest.mark.skipif(not YOLO26_AVAILABLE, reason="ultralytics library not available")
class TestYOLO26OBBDetectorFit:
    """Tests for YOLO26OBBDetector that require ultralytics."""

    def test_fit_array_not_supported(self):
        obb = YOLO26OBBDetector()
        with pytest.raises(ValueError, match="dataset path string"):
            obb.fit(np.array([1, 2, 3]), y=None)
