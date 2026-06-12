# GEMINI.md

This file provides guidance to Gemini when working with code in this repository.

## Project Overview

sk_nbp is a Python library that provides sklearn-style ensemble models with AutoGluon-inspired strategies, plus Bayesian Additive Regression Trees (BART) wrappers. The library implements four main estimator classes:

1. **AGBaggingClassifier**: AutoGluon-style bagging with k-fold cross-validation.
2. **GreedyEnsemble**: Greedy model selection with multiple weight strategies.
3. **HillClimbingEnsemble**: Hill climbing algorithm for weight optimization.
4. **BARTRegressor & BARTClassifier**: sklearn-style wrappers for the `bartz` library.
5. **NumberTE**: A target encoder for numerical features.

## Installation and Dependencies

### Required Dependencies
```
scikit-learn>=1.0.0
numpy>=1.20.0
pandas>=1.3.0
jax>=0.4.0
equinox>=0.11.0
bartz>=0.7.0  # Optional, for BART models
```

### Development Dependencies
```
pytest>=6.0
pytest-cov
black
flake8
```

### Install Dependencies
```bash
pip install -r requirements.txt
pip install bartz  # For BART functionality
```

## Testing

### Run All Tests
```bash
python -m pytest tests/ -v
```

### Run Specific Test Suite
```bash
# AGBaggingClassifier tests
python -m pytest tests/test_ag_bagging.py -v

# GreedyEnsemble tests
python -m pytest tests/test_greedy_ensemble.py -v

# HillClimbingEnsemble tests
python -m pytest tests/test_hill_climbing.py -v

# BART wrapper tests
python -m pytest tests/test_bart_wrapper.py -v

# NumberTE tests
python -m pytest tests/test_number_te.py -v
```

## Code Architecture

### Library Structure
```
lib/
├── __init__.py              # Package initialization and exports
├── ag_bagging.py           # AGBaggingClassifier implementation
├── greedy_ensemble.py      # GreedyEnsemble implementation
├── hill_climbing.py        # HillClimbingEnsemble implementation
├── bart_wrapper.py         # BARTRegressor and BARTClassifier
└── number_te.py            # NumberTE implementation

tests/
├── __init__.py
├── test_ag_bagging.py      # Tests for AGBaggingClassifier
├── test_greedy_ensemble.py # Tests for GreedyEnsemble
├── test_hill_climbing.py   # Tests for HillClimbingEnsemble
├── test_bart_wrapper.py    # Tests for BART wrappers
└── test_number_te.py       # Tests for NumberTE
```

### Core Design Principles

All estimator classes follow these principles:
1. **sklearn Compatibility**: Full compatibility with the Scikit-learn estimator interface.
2. **AutoGluon Inspiration**: Algorithms inspired by AutoGluon's ensemble strategies.
3. **Flexible Parameters**: Extensive configuration options for different use cases.
4. **Robust Testing**: Comprehensive test coverage with edge cases.
5. **Performance Optimization**: Efficient implementation for production use.

### BARTRegressor & BARTClassifier

**Purpose**: sklearn-compatible wrappers for `bartz` library's Bayesian Additive Regression Trees.

**Key Features**:
- Complete Scikit-learn estimator interface (`fit`, `predict`, `predict_proba`). `get_params` and `set_params` are inherited from `BaseEstimator`.
- Automatic data format conversion (sklearn ↔ bartz formats).
- Uncertainty estimation with prediction intervals and posterior samples.
- Feature importance based on variable selection counts.
- Support for variable selection (sparse BART).
- Extensive parameter control for BART hyperparameters.

**Core Methods**:
- `fit(X, y)`: Train BART model with MCMC sampling.
- `predict(X, return_std=False, return_samples=False)`: Predict with uncertainty.
- `predict_proba(X)`: Class probabilities (classifier only).
- `predict_quantiles(X, quantiles)`: Prediction quantiles (regressor only).
- `get_feature_importance()`: Variable importance scores.

## Development Guidelines

All custom estimators in this project **must** adhere strictly to the Scikit-learn development standards to ensure API consistency and compatibility with tools like `Pipeline` and `GridSearchCV`.

### The 7 Core Rules of an sklearn Estimator

1.  **Inheritance**:
    *   Models (Classifiers/Regressors) **must** inherit from `BaseEstimator` and `ClassifierMixin` or `RegressorMixin`.
    *   Preprocessors (Transformers) **must** inherit from `BaseEstimator` and `TransformerMixin`.

2.  **`__init__` (Constructor) Purity**:
    *   The `__init__` method **must not** perform any logic, validation, or computation.
    *   It **must only** accept hyperparameters as arguments and assign them to `self` attributes with the exact same names.
    *   Example: `def __init__(self, my_param=1.0): self.my_param = my_param`

3.  **`fit()` Contract**:
    *   This is where all training, learning, and parameter validation happens.
    *   The first step in `fit` should be input validation using Scikit-learn's `check_` utilities.

4.  **Fitted Attributes**:
    *   All attributes learned from the data during `fit` **must** have a trailing underscore (`_`).
    *   Example: `self.mean_`, `self.classes_`, `self.coef_`.

5.  **Input Validation**:
    *   In `fit(X, y)`, use `X, y = check_X_y(X, y)` for models or supervised transformers.
    *   In `predict(X)`, `transform(X)`, etc., first call `check_is_fitted(self)` and then `X = check_array(X)`.

6.  **Core Method**:
    *   Models **must** implement `predict()`.
    *   Transformers **must** implement `transform()`.

7.  **Pipeline API for Transformers**:
    *   All transformers **must** implement `get_feature_names_out()` to enable feature name propagation in pipelines.

### General Practices
- **Test-Driven Development**: Write tests before implementing new features. Tests should cover normal cases, edge cases, and invalid parameter inputs.
- **Code Style**: Follow PEP 8. Use descriptive names and comprehensive docstrings.
- **Documentation**: Keep `REQUIREMENTS.md`, this file (`GEMINI.md`), and the `docs/` directory synchronized with any changes.

## Version History
- v0.2.0: Major refactoring to ensure all estimators are fully compliant with Scikit-learn standards.
- v0.1.1: Added BARTRegressor and BARTClassifier with full sklearn compatibility.
- v0.1.0: Initial implementation with three ensemble classes and comprehensive testing.
