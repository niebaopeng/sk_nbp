# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

sk_nbp is a Python library that provides sklearn-style ensemble models with AutoGluon-inspired strategies, plus Bayesian Additive Regression Trees (BART) wrappers. The library implements five main estimator classes:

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

### Single Test
```bash
python -m pytest tests/test_ag_bagging.py::TestAGBaggingClassifier::test_fit_binary_classification -v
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

All ensemble classes follow these principles:
1. **sklearn Compatibility**: Full compatibility with sklearn estimator interface
2. **AutoGluon Inspiration**: Algorithms inspired by AutoGluon's ensemble strategies
3. **Flexible Parameters**: Extensive configuration options for different use cases
4. **Robust Testing**: Comprehensive test coverage with edge cases
5. **Performance Optimization**: Efficient implementation for production use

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
- `fit(X, y)`: Train BART model with MCMC sampling
- `predict(X, return_std=False, return_samples=False)`: Predict with uncertainty
- `predict_proba(X)`: Class probabilities (classifier only)
- `predict_quantiles(X, quantiles)`: Prediction quantiles (regressor only)
- `get_feature_importance()`: Variable importance scores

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
- **Documentation**: Keep `REQUIREMENTS.md`, this file (`CLAUDE.md`), and the `docs/` directory synchronized with any changes.

### Adding New Features
1. Follow the existing pattern: Plan → Write Tests → Implement → Test & Debug
2. Maintain sklearn compatibility (fit, predict, predict_proba, get_params, set_params)
3. Add comprehensive tests covering edge cases
4. Include proper parameter validation and error handling

### Testing Strategy
- **Test-Driven Development**: Write tests before implementation
- **No Test Modification**: Once written, tests should not be modified during debugging
- **Comprehensive Coverage**: Test normal cases, edge cases, and error conditions
- **Parameter Validation**: Test all parameter combinations and invalid inputs

### Code Style
- Follow PEP 8 conventions
- Use descriptive variable and method names
- Include comprehensive docstrings with parameter descriptions
- Maintain consistent coding patterns across all classes

## Common Usage Patterns

### Basic Usage Example
```python
from lib.ag_bagging import AGBaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

# Create data
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

# Initialize ensemble with base estimator
ensemble = AGBaggingClassifier(
    base_estimator=LogisticRegression(random_state=42),
    n_folds=5,
    voting='soft',
    random_state=42
)

# Fit and predict
ensemble.fit(X, y)
predictions = ensemble.predict(X)
probabilities = ensemble.predict_proba(X)
```

### Multi-Model Ensemble
```python
from lib.greedy_ensemble import GreedyEnsemble
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# Define candidate models
models = [
    ('logistic', LogisticRegression(random_state=42)),
    ('tree', DecisionTreeClassifier(random_state=42)),
    ('forest', RandomForestClassifier(random_state=42))
]

# Create greedy ensemble
ensemble = GreedyEnsemble(
    candidate_models=models,
    weight_strategy='adaptive',
    max_models=3,
    random_state=42
)

# Fit and use
ensemble.fit(X, y)
predictions = ensemble.predict(X)
```

### BART Regression Example
```python
from lib.bart_wrapper import BARTRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

# Create regression data
X, y = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize BART regressor
bart_reg = BARTRegressor(
    n_trees=50,
    n_samples=1000,
    burn_in=100,
    max_depth=6,
    random_state=42
)

# Fit and predict
bart_reg.fit(X_train, y_train)

# Basic prediction
y_pred = bart_reg.predict(X_test)

# Prediction with uncertainty
y_pred_mean, y_pred_std = bart_reg.predict(X_test, return_std=True)

# Prediction intervals
y_pred_quantiles = bart_reg.predict_quantiles(X_test, [0.025, 0.5, 0.975])

# Feature importance
importance = bart_reg.get_feature_importance()
```

### BART Classification Example
```python
from lib.bart_wrapper import BARTClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, roc_auc_score

# Create classification data
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# Initialize BART classifier with variable selection
bart_clf = BARTClassifier(
    n_trees=50,
    n_samples=1000,
    burn_in=100,
    max_depth=6,
    variable_selection=True,
    random_state=42
)

# Fit and predict
bart_clf.fit(X, y)

# Class predictions
y_pred = bart_clf.predict(X)

# Probability predictions
y_proba = bart_clf.predict_proba(X)

# Evaluate
accuracy = accuracy_score(y, y_pred)
auc_score = roc_auc_score(y, y_proba[:, 1])

# Feature importance
importance = bart_clf.get_feature_importance()
```

## BART Advanced Features

### Uncertainty Quantification
```python
# Get posterior samples for full uncertainty analysis
y_pred_mean, y_pred_samples = bart_reg.predict(X_test, return_samples=True)

# Calculate custom statistics
y_pred_median = np.median(y_pred_samples, axis=1)
y_pred_90ci = np.percentile(y_pred_samples, [5, 95], axis=1).T
```

### Variable Selection
```python
# Enable sparse BART for automatic variable selection
bart_reg_sparse = BARTRegressor(
    n_trees=50,
    variable_selection=True,
    variable_selection_alpha=0.5,
    variable_selection_beta=1.0,
    random_state=42
)

bart_reg_sparse.fit(X, y)
importance = bart_reg_sparse.get_feature_importance()
```

### Hyperparameter Tuning
```python
# Grid search for optimal BART parameters
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_trees': [25, 50, 100],
    'max_depth': [4, 6, 8],
    'burn_in': [50, 100, 200],
    'n_samples': [500, 1000, 2000]
}

bart = BARTRegressor(random_state=42)
grid_search = GridSearchCV(bart, param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X, y)
```

## Performance Notes

### Computational Complexity
- **AGBaggingClassifier**: O(k * n) where k = number of folds, n = base model complexity
- **GreedyEnsemble**: O(m * n * e) where m = models, n = samples, e = evaluation rounds
- **HillClimbingEnsemble**: O(i * m * n) where i = iterations, m = models, n = samples
- **BART models**: O(t * s * p) where t = trees, s = samples, p = iterations (MCMC sampling)

### Memory Usage
- All ensembles store trained models in memory
- Consider model size and available RAM for large ensembles
- Use `max_models` parameter to limit ensemble size
- BART models store posterior samples - adjust `n_samples` and `thin` for memory constraints

### BART Performance Tips
- **Sample Size**: Use at least 1000 post-burn-in samples for stable estimates
- **Burn-in**: Set burn_in to 10-20% of total iterations for proper MCMC convergence
- **Thinning**: Use thin parameter to reduce autocorrelation in posterior samples
- **Tree Depth**: Deeper trees (max_depth=6-8) capture more complex interactions
- **Variable Selection**: Enable for high-dimensional data (p > 50)

## Development Notes

- 后续修改一个功能只在一个脚本上修改, 需要修改参数的情况, 给脚本加命令行参数实现, 不要一直改脚本.

## Version History
- v0.2.0: Major refactoring to ensure all estimators are fully compliant with Scikit-learn standards.
- v0.1.1: Added BARTRegressor and BARTClassifier with full sklearn compatibility.
- v0.1.0: Initial implementation with three ensemble classes and comprehensive testing.