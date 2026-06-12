"""
sk_nbp - sklearn-style ensemble models with AutoGluon-inspired strategies
"""

from .ag_bagging import AGBaggingClassifier
from .ag_bagging_regressor import AGBaggingRegressor
from .calibration import CalibratedEnsembleClassifier
from .category_te import CategoryTE
from .diagnostics import EnsembleDiagnostics
from .greedy_classifier import GreedyEnsembleClassifier
from .greedy_ensemble import GreedyEnsemble
from .greedy_regressor import GreedyEnsembleRegressor
from .hill_climbing_classifier import HillClimbingEnsembleClassifier
from .hill_climbing import HillClimbingEnsemble
from .hill_climbing_regressor import HillClimbingEnsembleRegressor
from .inspection import PermutationImportance
from .number_te import NumberTE
from .stacking import (
    BlendingClassifier,
    BlendingRegressor,
    StackingClassifier,
    StackingRegressor,
)

GreedyEnsemble = GreedyEnsembleClassifier
HillClimbingEnsemble = HillClimbingEnsembleClassifier

try:
    from .bart_wrapper import BARTRegressor, BARTClassifier
except ImportError:
    BARTRegressor = None
    BARTClassifier = None

try:
    from .yolo26_wrapper import (
        YOLO26Classifier,
        YOLO26Detector,
        YOLO26Segmenter,
        YOLO26PoseEstimator,
        YOLO26OBBDetector,
    )
except ImportError:
    YOLO26Classifier = None
    YOLO26Detector = None
    YOLO26Segmenter = None
    YOLO26PoseEstimator = None
    YOLO26OBBDetector = None

__version__ = "0.1.0"
__all__ = [
    "AGBaggingClassifier",
    "AGBaggingRegressor",
    "GreedyEnsemble",
    "GreedyEnsembleClassifier",
    "GreedyEnsembleRegressor",
    "HillClimbingEnsemble",
    "HillClimbingEnsembleClassifier",
    "HillClimbingEnsembleRegressor",
    "StackingClassifier",
    "StackingRegressor",
    "BlendingClassifier",
    "BlendingRegressor",
    "BARTRegressor",
    "BARTClassifier",
    "NumberTE",
    "CategoryTE",
    "EnsembleDiagnostics",
    "PermutationImportance",
    "CalibratedEnsembleClassifier",
    "YOLO26Classifier",
    "YOLO26Detector",
    "YOLO26Segmenter",
    "YOLO26PoseEstimator",
    "YOLO26OBBDetector",
]
