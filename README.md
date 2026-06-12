# sk_nbp

`sk_nbp` provides scikit-learn compatible estimators inspired by AutoGluon-style ensemble workflows, plus target encoders and optional wrappers for BART and YOLO-style vision tasks.

## Features

- K-fold bagging for classification and regression:
  - `AGBaggingClassifier`
  - `AGBaggingRegressor`
- Greedy and hill-climbing ensembles:
  - `GreedyEnsembleClassifier`
  - `GreedyEnsembleRegressor`
  - `HillClimbingEnsembleClassifier`
  - `HillClimbingEnsembleRegressor`
- AutoGluon-style meta-learning:
  - `StackingClassifier`
  - `StackingRegressor`
  - `BlendingClassifier`
  - `BlendingRegressor`
- Target encoding:
  - `NumberTE`
  - `CategoryTE`
- Evaluation utilities:
  - `EnsembleDiagnostics`
  - `PermutationImportance`
  - `CalibratedEnsembleClassifier`
- Optional wrappers:
  - `BARTRegressor`, `BARTClassifier`
  - YOLO26 classifier, detector, segmenter, pose, and OBB wrappers

## Installation

Install the core package from this repository:

```bash
pip install git+https://github.com/niebaopeng/sk_nbp.git
```

For local development:

```bash
git clone https://github.com/niebaopeng/sk_nbp.git
cd sk_nbp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional extras:

```bash
pip install "sk_nbp[preprocessing]"
pip install "sk_nbp[bart]"
pip install "sk_nbp[vision]"
```

## Quick Start

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from sk_nbp import GreedyEnsembleClassifier

X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=8,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
)

ensemble = GreedyEnsembleClassifier(
    candidate_models=[
        ("logistic", LogisticRegression(max_iter=1000)),
        ("tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ],
    metric="roc_auc",
    random_state=42,
)

ensemble.fit(X_train, y_train)
print(ensemble.score(X_test, y_test))
print(ensemble.selected_models_)
```

Regression example:

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

from sk_nbp import AGBaggingRegressor

X, y = make_regression(n_samples=200, n_features=6, random_state=42)
model = AGBaggingRegressor(
    base_estimator=LinearRegression(),
    n_folds=5,
    voting="mean",
    random_state=42,
)
model.fit(X, y)
print(model.predict(X[:3]))
```

## Public API

Prefer the `sk_nbp` namespace:

```python
from sk_nbp import StackingClassifier, CategoryTE
```

Legacy `lib.*` imports are still available for compatibility.

## Testing

Run the full test suite with:

```bash
.venv/bin/python -m pytest tests -q
```

Optional BART and vision tests skip automatically when their backend packages are not installed.

## Documentation

- `docs/user_guide.md`
- `docs/api_reference.md`
- `docs/contributing.md`

## License

MIT License. See `LICENSE`.
