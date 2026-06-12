"""
YOLO26 (Ultralytics) sklearn-style estimators

This module provides sklearn-compatible wrappers for the Ultralytics YOLO26
model family, enabling seamless integration with the sklearn ecosystem for
computer vision tasks.

Supported tasks:
    - Image Classification (YOLO26Classifier)
    - Object Detection (YOLO26Detector)
    - Instance Segmentation (YOLO26Segmenter)
    - Pose Estimation (YOLO26PoseEstimator)
    - Oriented Bounding Box Detection (YOLO26OBBDetector)

Classes:
    YOLO26Classifier: Image classification with sklearn ClassifierMixin
    YOLO26Detector: Object detection returning bounding boxes and scores
    YOLO26Segmenter: Instance segmentation returning masks and boxes
    YOLO26PoseEstimator: Pose estimation returning keypoints and boxes
    YOLO26OBBDetector: Oriented bounding box detection
"""

import os
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

try:
    from ultralytics import YOLO

    YOLO26_AVAILABLE = True
except ImportError:
    YOLO26_AVAILABLE = False
    YOLO = None


def _check_yolo26_availability():
    """Check if ultralytics library is available."""
    if not YOLO26_AVAILABLE:
        raise ImportError(
            "ultralytics library is not installed. Please install it using: "
            "pip install ultralytics"
        )


class YOLO26Base(BaseEstimator):
    """Base class for YOLO26 wrappers.

    Parameters
    ----------
    model_path : str, default='yolo26n.pt'
        Path to the YOLO model file (e.g., 'yolo26n.pt', 'yolo26n-cls.pt',
        'yolo26n-seg.pt'). The model type should match the task.
    epochs : int, default=100
        Number of training epochs.
    imgsz : int, default=640
        Input image size for training and inference.
    batch : int, default=16
        Batch size for training.
    device : str, default='cpu'
        Device to run on (e.g., 'cpu', '0', '0,1,2,3').
    patience : int, default=50
        Epochs to wait for no observable improvement for early stopping.
    save : bool, default=True
        Whether to save the best model checkpoint.
    project : str, default='runs'
        Project name for saving training results.
    name : str, default='exp'
        Experiment name for saving training results.
    exist_ok : bool, default=False
        Whether to overwrite existing project/name directory.
    verbose : bool, default=False
        Whether to enable verbose output during training and inference.
    random_state : int or None, default=None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        model_path="yolo26n.pt",
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        patience=50,
        save=True,
        project="runs",
        name="exp",
        exist_ok=False,
        verbose=False,
        random_state=None,
    ):
        self.model_path = model_path
        self.epochs = epochs
        self.imgsz = imgsz
        self.batch = batch
        self.device = device
        self.patience = patience
        self.save = save
        self.project = project
        self.name = name
        self.exist_ok = exist_ok
        self.verbose = verbose
        self.random_state = random_state

    def _validate_parameters(self):
        """Validate input parameters."""
        if not isinstance(self.model_path, str):
            raise ValueError("model_path must be a string")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.imgsz <= 0:
            raise ValueError("imgsz must be positive")
        if self.batch <= 0:
            raise ValueError("batch must be positive")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")

    def _build_train_args(self, data_path):
        """Build training arguments for ultralytics YOLO.train()."""
        args = {
            "data": data_path,
            "epochs": self.epochs,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "device": self.device,
            "patience": self.patience,
            "save": self.save,
            "project": self.project,
            "name": self.name,
            "exist_ok": self.exist_ok,
            "verbose": self.verbose,
        }
        if self.random_state is not None:
            args["seed"] = self.random_state
        return args

    def fit(self, X, y=None):
        """Train the YOLO26 model.

        For detection, segmentation, pose, and OBB tasks, X must be a string
        path to an Ultralytics dataset YAML file (e.g., 'data.yaml').

        For classification, X can also be an array-like of image paths or
        numpy arrays, with y as the corresponding labels.

        Parameters
        ----------
        X : str or array-like
            Dataset path (str) or array of image paths / numpy arrays.
        y : array-like or None, default=None
            Target labels. Required when X is array-like for classification.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        _check_yolo26_availability()
        self._validate_parameters()

        if not isinstance(X, str):
            raise ValueError(
                f"fit for {self.__class__.__name__} currently supports only "
                f"a dataset path string for X. Please provide a path to a "
                f"dataset YAML file."
            )

        self.model_ = YOLO(self.model_path)
        train_args = self._build_train_args(X)
        self.model_.train(**train_args)

        self.is_fitted_ = True
        return self

    def predict(self, X):
        """Run inference on the given images.

        Parameters
        ----------
        X : str, list of str, or numpy.ndarray
            Image path(s) or numpy array(s). Can be a single image path,
            a list of paths, a single 3D numpy array, or a list of arrays.

        Returns
        -------
        predictions : list or np.ndarray
            Parsed results (format depends on the specific subclass).
        """
        check_is_fitted(self, "is_fitted_")

        if isinstance(X, np.ndarray):
            if X.ndim == 3:
                X = [X]
        elif isinstance(X, str):
            X = [X]
        elif not isinstance(X, (list, tuple)):
            raise ValueError(
                "X must be a list of image paths, a numpy array, or a string path."
            )

        results = self.model_.predict(X, verbose=self.verbose)
        return self._parse_results(results)

    def _parse_results(self, results):
        """Parse ultralytics Results objects into standardized format.

        Must be implemented by subclasses.
        """
        raise NotImplementedError


class YOLO26Classifier(YOLO26Base, ClassifierMixin):
    """sklearn-compatible wrapper for YOLO26 image classification.

    Parameters
    ----------
    model_path : str, default='yolo26n-cls.pt'
        Path to a YOLO classification model (e.g., 'yolo26n-cls.pt').
    """

    def __init__(
        self,
        model_path="yolo26n-cls.pt",
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        patience=50,
        save=True,
        project="runs",
        name="exp",
        exist_ok=False,
        verbose=False,
        random_state=None,
    ):
        super().__init__(
            model_path=model_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            patience=patience,
            save=save,
            project=project,
            name=name,
            exist_ok=exist_ok,
            verbose=verbose,
            random_state=random_state,
        )

    def fit(self, X, y=None):
        """Train the YOLO26 classification model.

        Parameters
        ----------
        X : str or array-like
            Dataset path (str) or array of image paths / numpy arrays.
        y : array-like or None, default=None
            Target labels. Required when X is array-like.
        """
        if not isinstance(X, str):
            return self._fit_from_arrays(X, y)

        super().fit(X, y)

        # Extract class names from the trained model
        if hasattr(self.model_, "names") and self.model_.names:
            max_idx = max(self.model_.names.keys()) if self.model_.names else -1
            classes = [
                self.model_.names.get(i, f"class_{i}") for i in range(max_idx + 1)
            ]
            self.classes_ = np.array(classes)
        else:
            self.classes_ = np.array([])
        return self

    def _fit_from_arrays(self, X, y):
        """Internal helper to fit from image arrays / paths and labels.

        Creates a temporary directory structure expected by Ultralytics for
        classification training.
        """
        _check_yolo26_availability()
        self._validate_parameters()

        if y is None:
            raise ValueError("y is required when X is not a dataset path.")

        X = np.asarray(X)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError("X and y must have the same length.")

        temp_dir = tempfile.mkdtemp(prefix="yolo26_cls_")
        try:
            train_dir = os.path.join(temp_dir, "train")
            val_dir = os.path.join(temp_dir, "val")
            os.makedirs(train_dir, exist_ok=True)
            os.makedirs(val_dir, exist_ok=True)

            unique_classes = np.unique(y)
            self.classes_ = unique_classes
            class_to_dir = {c: str(c) for c in unique_classes}

            # Simple 80/20 split
            n = len(X)
            split_idx = int(0.8 * n)
            rng = np.random.RandomState(self.random_state)
            indices = rng.permutation(n)
            train_idx, val_idx = indices[:split_idx], indices[split_idx:]

            for idx, split_dir in [(train_idx, train_dir), (val_idx, val_dir)]:
                for i in idx:
                    cls = y[i]
                    cls_dir = os.path.join(split_dir, class_to_dir[cls])
                    os.makedirs(cls_dir, exist_ok=True)
                    dest = os.path.join(cls_dir, f"img_{i}.jpg")
                    img = X[i]
                    if isinstance(img, str):
                        shutil.copy(img, dest)
                    else:
                        try:
                            from PIL import Image

                            img_arr = np.asarray(img)
                            if img_arr.ndim == 2:
                                img_arr = np.stack([img_arr] * 3, axis=-1)
                            elif img_arr.ndim == 3:
                                # Handle (C, H, W) format
                                if (
                                    img_arr.shape[0] in [1, 3, 4]
                                    and img_arr.shape[2] not in [1, 3, 4]
                                ):
                                    img_arr = img_arr.transpose(1, 2, 0)
                            if img_arr.dtype != np.uint8:
                                if img_arr.max() <= 1.0:
                                    img_arr = (img_arr * 255).astype(np.uint8)
                                else:
                                    img_arr = img_arr.astype(np.uint8)
                            Image.fromarray(img_arr).save(dest)
                        except ImportError:
                            raise ImportError(
                                "Pillow is required to save numpy array images."
                            )

            # Write data.yaml
            data_yaml = os.path.join(temp_dir, "data.yaml")
            with open(data_yaml, "w") as f:
                f.write(f"path: {temp_dir}\n")
                f.write("train: train\n")
                f.write("val: val\n")
                f.write("names:\n")
                for i, c in enumerate(unique_classes):
                    f.write(f"  {i}: {class_to_dir[c]}\n")

            self.model_ = YOLO(self.model_path)
            train_args = self._build_train_args(data_yaml)
            self.model_.train(**train_args)
            self.is_fitted_ = True
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        return self

    def _parse_results(self, results):
        """Parse classification results into class labels."""
        classes = []
        for r in results:
            if r.probs is not None:
                top1_idx = int(r.probs.top1)
                if hasattr(self, "classes_") and len(self.classes_) > top1_idx:
                    classes.append(self.classes_[top1_idx])
                else:
                    classes.append(top1_idx)
            else:
                warnings.warn(
                    "Model did not return classification probabilities. "
                    "Ensure you are using a classification model (e.g., yolo26n-cls.pt)."
                )
                classes.append(-1)
        return np.array(classes)

    def predict_proba(self, X):
        """Predict class probabilities for X.

        Parameters
        ----------
        X : str, list of str, or numpy.ndarray
            Image path(s) or numpy array(s).

        Returns
        -------
        probabilities : np.ndarray of shape (n_samples, n_classes)
            Class probability distributions.
        """
        check_is_fitted(self, "is_fitted_")

        if isinstance(X, np.ndarray):
            if X.ndim == 3:
                X = [X]
        elif isinstance(X, str):
            X = [X]

        results = self.model_.predict(X, verbose=self.verbose)
        probs = []
        for r in results:
            if r.probs is not None:
                probs.append(r.probs.data.cpu().numpy())
            else:
                probs.append(np.array([]))

        if not probs:
            return np.array([])

        max_len = max(len(p) for p in probs)
        padded_probs = []
        for p in probs:
            if len(p) < max_len:
                p = np.pad(p, (0, max_len - len(p)), "constant")
            padded_probs.append(p)
        return np.array(padded_probs)


class YOLO26Detector(YOLO26Base):
    """sklearn-compatible wrapper for YOLO26 object detection.

    Parameters
    ----------
    model_path : str, default='yolo26n.pt'
        Path to a YOLO detection model (e.g., 'yolo26n.pt').
    """

    def __init__(
        self,
        model_path="yolo26n.pt",
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        patience=50,
        save=True,
        project="runs",
        name="exp",
        exist_ok=False,
        verbose=False,
        random_state=None,
    ):
        super().__init__(
            model_path=model_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            patience=patience,
            save=save,
            project=project,
            name=name,
            exist_ok=exist_ok,
            verbose=verbose,
            random_state=random_state,
        )

    def _parse_results(self, results):
        """Parse detection results into standardized dicts.

        Returns
        -------
        predictions : list of dict
            Each dict contains:
            - 'boxes': np.ndarray of shape (n_detections, 4) in [x1, y1, x2, y2]
            - 'confidences': np.ndarray of shape (n_detections,)
            - 'classes': np.ndarray of shape (n_detections,) with class indices
            - 'names': dict mapping class indices to class names
        """
        parsed = []
        for r in results:
            if r.boxes is not None:
                parsed.append(
                    {
                        "boxes": r.boxes.xyxy.cpu().numpy(),
                        "confidences": r.boxes.conf.cpu().numpy(),
                        "classes": r.boxes.cls.cpu().numpy().astype(int),
                        "names": r.names,
                    }
                )
            else:
                parsed.append(
                    {
                        "boxes": np.array([]),
                        "confidences": np.array([]),
                        "classes": np.array([]),
                        "names": {},
                    }
                )
        return parsed


class YOLO26Segmenter(YOLO26Base):
    """sklearn-compatible wrapper for YOLO26 instance segmentation.

    Parameters
    ----------
    model_path : str, default='yolo26n-seg.pt'
        Path to a YOLO segmentation model (e.g., 'yolo26n-seg.pt').
    """

    def __init__(
        self,
        model_path="yolo26n-seg.pt",
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        patience=50,
        save=True,
        project="runs",
        name="exp",
        exist_ok=False,
        verbose=False,
        random_state=None,
    ):
        super().__init__(
            model_path=model_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            patience=patience,
            save=save,
            project=project,
            name=name,
            exist_ok=exist_ok,
            verbose=verbose,
            random_state=random_state,
        )

    def _parse_results(self, results):
        """Parse segmentation results into standardized dicts.

        Returns
        -------
        predictions : list of dict
            Each dict contains:
            - 'masks': np.ndarray of shape (n_detections, H, W)
            - 'boxes': np.ndarray of shape (n_detections, 4) in [x1, y1, x2, y2]
            - 'confidences': np.ndarray of shape (n_detections,)
            - 'classes': np.ndarray of shape (n_detections,) with class indices
            - 'names': dict mapping class indices to class names
        """
        parsed = []
        for r in results:
            item = {
                "masks": np.array([]),
                "boxes": np.array([]),
                "confidences": np.array([]),
                "classes": np.array([]),
                "names": {},
            }
            if r.boxes is not None:
                item["boxes"] = r.boxes.xyxy.cpu().numpy()
                item["confidences"] = r.boxes.conf.cpu().numpy()
                item["classes"] = r.boxes.cls.cpu().numpy().astype(int)
                item["names"] = r.names
            if r.masks is not None:
                item["masks"] = r.masks.data.cpu().numpy()
            parsed.append(item)
        return parsed


class YOLO26PoseEstimator(YOLO26Base):
    """sklearn-compatible wrapper for YOLO26 pose estimation.

    Parameters
    ----------
    model_path : str, default='yolo26n-pose.pt'
        Path to a YOLO pose model (e.g., 'yolo26n-pose.pt').
    """

    def __init__(
        self,
        model_path="yolo26n-pose.pt",
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        patience=50,
        save=True,
        project="runs",
        name="exp",
        exist_ok=False,
        verbose=False,
        random_state=None,
    ):
        super().__init__(
            model_path=model_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            patience=patience,
            save=save,
            project=project,
            name=name,
            exist_ok=exist_ok,
            verbose=verbose,
            random_state=random_state,
        )

    def _parse_results(self, results):
        """Parse pose estimation results into standardized dicts.

        Returns
        -------
        predictions : list of dict
            Each dict contains:
            - 'keypoints': np.ndarray of shape (n_detections, n_kpts, 3)
              with [x, y, visibility]
            - 'boxes': np.ndarray of shape (n_detections, 4) in [x1, y1, x2, y2]
            - 'confidences': np.ndarray of shape (n_detections,)
            - 'names': dict mapping class indices to class names
        """
        parsed = []
        for r in results:
            item = {
                "keypoints": np.array([]),
                "boxes": np.array([]),
                "confidences": np.array([]),
                "names": {},
            }
            if r.boxes is not None:
                item["boxes"] = r.boxes.xyxy.cpu().numpy()
                item["confidences"] = r.boxes.conf.cpu().numpy()
                item["names"] = r.names
            if r.keypoints is not None:
                item["keypoints"] = r.keypoints.data.cpu().numpy()
            parsed.append(item)
        return parsed


class YOLO26OBBDetector(YOLO26Base):
    """sklearn-compatible wrapper for YOLO26 oriented bounding box detection.

    Parameters
    ----------
    model_path : str, default='yolo26n-obb.pt'
        Path to a YOLO OBB model (e.g., 'yolo26n-obb.pt').
    """

    def __init__(
        self,
        model_path="yolo26n-obb.pt",
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        patience=50,
        save=True,
        project="runs",
        name="exp",
        exist_ok=False,
        verbose=False,
        random_state=None,
    ):
        super().__init__(
            model_path=model_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            patience=patience,
            save=save,
            project=project,
            name=name,
            exist_ok=exist_ok,
            verbose=verbose,
            random_state=random_state,
        )

    def _parse_results(self, results):
        """Parse OBB detection results into standardized dicts.

        Returns
        -------
        predictions : list of dict
            Each dict contains:
            - 'obb': np.ndarray of shape (n_detections, 8)
              with [x1, y1, x2, y2, x3, y3, x4, y4] corners
            - 'confidences': np.ndarray of shape (n_detections,)
            - 'classes': np.ndarray of shape (n_detections,) with class indices
            - 'names': dict mapping class indices to class names
        """
        parsed = []
        for r in results:
            item = {
                "obb": np.array([]),
                "confidences": np.array([]),
                "classes": np.array([]),
                "names": {},
            }
            if r.obb is not None:
                item["obb"] = r.obb.xyxyxyxy.cpu().numpy()
                item["confidences"] = r.obb.conf.cpu().numpy()
                item["classes"] = r.obb.cls.cpu().numpy().astype(int)
                item["names"] = r.names
            parsed.append(item)
        return parsed
