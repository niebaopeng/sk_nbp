# sk_nbp 用户指南

欢迎使用 `sk_nbp`！这是一个提供受 AutoGluon 启发的集成策略和 scikit-learn 风格的 BART 模型包装器的 Python 库。

## 目录
- [安装](#安装)
- [快速开始](#快速开始)
- [核心组件详解](#核心组件详解)
  - [NumberTE：数值目标编码](#numberte数值目标编码)
  - [AGBaggingClassifier：K-Fold Bagging](#agbaggingclassifierk-fold-bagging)
  - [GreedyEnsemble：贪心集成](#greedyensemble贪心集成)
  - [HillClimbingEnsemble：爬山算法优化权重](#hillclimbingensemble爬山算法优化权重)
  - [BARTRegressor & BARTClassifier：贝叶斯回归树](#bartregressor--bartclassifier贝叶斯回归树)

---

## 安装

### 依赖

- `scikit-learn>=1.0.0`
- `numpy>=1.20.0`
- `pandas>=1.3.0`
- `jax>=0.4.0`
- `equinox>=0.11.0`
- `bartz>=0.7.0` (可选, 使用BART模型时需要)

### 使用 pip 安装

1.  安装主要依赖：
    ```bash
    pip install -r requirements.txt
    ```

2.  如果需要使用 `BARTRegressor` 或 `BARTClassifier`，请安装 BART extra：
    ```bash
    pip install "sk_nbp[bart]"
    ```

3.  如果需要使用 `CategoryTE` 或 `NumberTE` 的外部编码策略，请安装 preprocessing extra：
    ```bash
    pip install "sk_nbp[preprocessing]"
    ```

---

## 快速开始

下面的例子展示了如何使用 `GreedyEnsemble` 快速构建一个强大的集成模型。

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sk_nbp import GreedyEnsembleClassifier

# 1. 准备数据
X, y = make_classification(n_samples=2000, n_features=25, n_informative=10, n_redundant=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 2. 定义一组候选模型
candidate_models = [
    ('logistic', LogisticRegression(random_state=42)),
    ('tree', DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('forest', RandomForestClassifier(n_estimators=50, random_state=42))
]

# 3. 初始化贪心集成器
# 它会自动在验证集上评估并选择性能最好的模型组合
ensemble = GreedyEnsembleClassifier(
    candidate_models=candidate_models,
    metric='accuracy',  # 优化目标
    random_state=42
)

# 4. 训练和预测
ensemble.fit(X_train, y_train)
y_pred = ensemble.predict(X_test)

# 5. 评估性能
accuracy = ensemble.score(X_test, y_test)
print(f"Greedy Ensemble Accuracy: {accuracy:.4f}")

# 查看选中的模型和它们的权重
print("Selected models and weights:")
print(ensemble.selected_models_)
print(ensemble.model_weights_)
```

---

## 与 Scikit-learn Pipeline 结合使用

本库中所有的估计器都与 Scikit-learn 完全兼容，这意味着它们可以无缝地集成到 `Pipeline` 中。这对于组合预处理步骤和最终模型非常有用。

下面的例子展示了如何将 `NumberTE` 和 `HillClimbingEnsemble` 结合在一个管道中。

```python
from sklearn.pipeline import Pipeline
from sk_nbp import HillClimbingEnsembleClassifier, NumberTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# 1. 准备数据
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 定义 Pipeline
# 步骤1: 使用 NumberTE 对数值特征进行目标编码
# 步骤2: 使用 HillClimbingEnsemble 训练一个集成模型
pipeline = Pipeline([
    ('target_encoder', NumberTE(n_bins=10)),
    ('ensemble', HillClimbingEnsembleClassifier(
        candidate_models=[
            ('lr', LogisticRegression()),
            ('rf', RandomForestClassifier(random_state=42))
        ],
        random_state=42
    ))
])

# 3. 像使用普通 sklearn 模型一样训练和评估 Pipeline
pipeline.fit(X_train, y_train)
accuracy = pipeline.score(X_test, y_test)

print(f"Pipeline Accuracy: {accuracy:.4f}")

# 4. 获取特征名
# NumberTE 实现了 get_feature_names_out，所以在管道中特征名得以保留
# 注意：这只在 scikit-learn 1.0+ 中可用
# print("Feature names after target encoding:", pipeline.named_steps['target_encoder'].get_feature_names_out())
```

---

## 核心组件详解

### NumberTE：数值目标编码

`NumberTE` 是一个 Scikit-learn 兼容的预处理器，用于对数值特征进行目标编码。它首先将数值特征分箱，然后对每个箱进行目标编码。分类特征可使用 `CategoryTE`。

**使用场景**: 当你认为一个数值特征的绝对值与其对目标的影响不是线性关系，而是区间关系时，这个工具非常有用。

```python
from sk_nbp import NumberTE
import numpy as np

# 1. 准备数据 (数值特征 + 目标)
X = np.array([range(50)]).T
y = np.array([0]*10 + [1]*10 + [0]*10 + [1]*10 + [0]*10) # 目标值在不同区间变化

# 2. 初始化和应用 NumberTE
# n_bins=5 表示将数据分为5个等频的箱
te_preprocessor = NumberTE(n_bins=5)
X_transformed = te_preprocessor.fit_transform(X, y)

print("Original X (first 5):", X[:5].flatten())
print("Transformed X (first 5):", X_transformed[:5].flatten())
# 输出的将是第一个箱的目标均值

print("\nOriginal X (10-15):", X[10:15].flatten())
print("Transformed X (10-15):", X_transformed[10:15].flatten())
# 输出的将是第二个箱的目标均值
```

#### 使用 'catboost' 和 'glmm' 策略

`NumberTE` 还可以使用 `category_encoders` 库中的高级编码策略。

```python
# 'catboost' 策略示例
# 确保已安装 category_encoders: pip install category-encoders
te_catboost = NumberTE(n_bins=5, te_strategy='catboost', smoothing=2.0)
X_transformed_cat = te_catboost.fit_transform(X, y)

print("\nTransformed X with 'catboost' strategy (first 5):")
print(X_transformed_cat[:5].flatten())


# 'glmm' 策略示例
# 确保已安装 category_encoders 和 statsmodels
te_glmm = NumberTE(n_bins=5, te_strategy='glmm')
X_transformed_glmm = te_glmm.fit_transform(X, y)

print("\nTransformed X with 'glmm' strategy (first 5):")
print(X_transformed_glmm[:5].flatten())
```


### AGBaggingClassifier：K-Fold Bagging

`AGBaggingClassifier` 使用类似 AutoGluon 的 K-Fold Bagging 策略。它将数据分成 N 折，每次用 N-1 折训练一个模型，从而得到 N 个模型。这种方法比传统的 Bagging 对数据利用更充分。

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sk_nbp import AGBaggingClassifier

# 1. 准备数据
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

# 2. 初始化一个基础模型
base_estimator = RandomForestClassifier(n_estimators=30, random_state=42)

# 3. 初始化 AGBaggingClassifier
# n_folds=5 表示将训练5个模型
# voting='soft' 表示通过平均概率来做最终预测
ensemble = AGBaggingClassifier(
    base_estimator=base_estimator,
    n_folds=5,
    voting='soft',
    random_state=42
)

# 4. 训练和预测
ensemble.fit(X, y)
y_proba = ensemble.predict_proba(X)

print("Shape of predicted probabilities:", y_proba.shape)
```

### GreedyEnsemble：贪心集成

`GreedyEnsemble` 通过贪心算法逐步构建一个强大的模型集成。它从一个空集成开始，在每一步迭代中，将候选模型池中能最大化提升集成性能的模型加入进来。

```python
# (接快速开始的例子)

# 假设我们已经训练好了一个 GreedyEnsemble
# 我们可以动态地添加一个新模型，并观察它是否被接纳
from sklearn.svm import SVC

# 动态添加一个新模型
# 注意：这需要一个已经 fit 过的 ensemble
ensemble.add_model('svm', SVC(probability=True, random_state=42))

print("\nAfter attempting to add SVM:")
print("Selected models:", ensemble.selected_models_)
print("Model weights:", ensemble.model_weights_)
# 如果 SVM 提升了验证集性能，它将被包含在 selected_models_ 中
```

### HillClimbingEnsemble：爬山算法优化权重

与 `GreedyEnsemble` 选择模型不同，`HillClimbingEnsemble` 使用所有提供的候选模型，并通过爬山算法来迭代地微调每个模型的权重，以找到最优的权重组合来最大化集成性能。

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from lib.hill_climbing import HillClimbingEnsemble
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# 1. 准备数据
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 定义候选模型
models = [
    ('lr', LogisticRegression()),
    ('rf', RandomForestClassifier()),
    ('nb', GaussianNB())
]

# 3. 初始化爬山集成器
hill_climber = HillClimbingEnsemble(
    candidate_models=models,
    max_iterations=50,  # 优化步数
    learning_rate=0.05,
    random_state=42
)

# 4. 训练
hill_climber.fit(X_train, y_train)

# 5. 查看优化结果
optimization_info = hill_climber.get_optimization_info()
print("Optimization Info:", optimization_info)
```

### BARTRegressor & BARTClassifier：贝叶斯回归树

BART（贝叶斯加性回归树）是一种强大的非参数贝叶斯模型，能够捕捉复杂的非线性关系并提供不确定性估计。`BARTRegressor` 和 `BARTClassifier` 是 `bartz` 库的 scikit-learn 风格包装器。

#### BARTRegressor 示例

```python
from lib.bart_wrapper import BARTRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import numpy as np

# 1. 准备数据
X, y = make_regression(n_samples=500, n_features=10, noise=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 初始化 BART 回归器
bart_reg = BARTRegressor(
    n_trees=50,
    n_samples=500,  # 后验采样的数量
    burn_in=100,    # 老化采样的数量
    random_state=42
)

# 3. 训练
bart_reg.fit(X_train, y_train)

# 4. 预测，并获取不确定性
# return_std=True 返回预测的标准差
y_pred, y_std = bart_reg.predict(X_test, return_std=True)

# 5. 获取分位数预测 (例如 95% 置信区间)
y_quantiles = bart_reg.predict_quantiles(X_test, quantiles=[0.025, 0.975])

print("Prediction for first sample:", y_pred[0])
print("Uncertainty (std) for first sample:", y_std[0])
print("95% CI for first sample:", y_quantiles[0])

# 6. 获取特征重要性
importance = bart_reg.get_feature_importance()
print("\nFeature Importances:", importance)
```

#### BARTClassifier 示例

```python
from lib.bart_wrapper import BARTClassifier
from sklearn.datasets import make_classification

# 1. 准备数据 (BARTClassifier 目前仅支持二分类)
X, y = make_classification(n_samples=500, n_features=10, n_classes=2, n_clusters_per_class=1, random_state=42)

# 2. 初始化 BART 分类器
bart_clf = BARTClassifier(
    n_trees=20,
    variable_selection=True, # 开启变量选择
    random_state=42
)

# 3. 训练和预测
bart_clf.fit(X, y)
y_pred = bart_clf.predict(X)
y_proba = bart_clf.predict_proba(X)

print("Accuracy:", bart_clf.score(X,y))
print("Probability for first sample:", y_proba[0])
```

---

## YOLO26 计算机视觉模型

`sk_nbp` 还提供了 Ultralytics YOLO26 的 sklearn 风格包装器，让你可以用熟悉的方式训练和使用计算机视觉模型。

### 支持的视觉任务
- **图像分类** (`YOLO26Classifier`)
- **目标检测** (`YOLO26Detector`)
- **实例分割** (`YOLO26Segmenter`)
- **姿态估计** (`YOLO26PoseEstimator`)
- **旋转框检测** (`YOLO26OBBDetector`)

### 依赖安装

```bash
pip install ultralytics
```

### 图像分类示例

```python
from lib.yolo26_wrapper import YOLO26Classifier

# 1. 使用预训练模型初始化
clf = YOLO26Classifier(model_path='yolo26n-cls.pt', epochs=5, imgsz=224)

# 2. 方式一：使用 Ultralytics 数据集路径训练
clf.fit('path/to/imagenet10.yaml')

# 3. 方式二：使用图像数组和标签训练
# X 可以是图像路径列表或 numpy 数组列表
# y 是对应的类别标签
# clf.fit(X=['img1.jpg', 'img2.jpg'], y=[0, 1])

# 4. 预测
pred = clf.predict('path/to/test_image.jpg')
proba = clf.predict_proba('path/to/test_image.jpg')

print("Predicted class:", pred[0])
print("Class probabilities:", proba[0])
```

### 目标检测示例

```python
from lib.yolo26_wrapper import YOLO26Detector

# 1. 初始化检测模型
det = YOLO26Detector(model_path='yolo26n.pt', epochs=10, imgsz=640)

# 2. 训练（X 必须是数据集 YAML 路径）
det.fit('path/to/coco.yaml')

# 3. 预测
results = det.predict('path/to/image.jpg')

# 4. 解析结果
for r in results:
    print("Boxes:", r['boxes'])
    print("Confidences:", r['confidences'])
    print("Classes:", r['classes'])
    print("Names:", r['names'])
```

### 实例分割示例

```python
from lib.yolo26_wrapper import YOLO26Segmenter

# 1. 初始化分割模型
seg = YOLO26Segmenter(model_path='yolo26n-seg.pt', epochs=10, imgsz=640)

# 2. 训练
seg.fit('path/to/segmentation.yaml')

# 3. 预测
results = seg.predict('path/to/image.jpg')

for r in results:
    print("Masks shape:", r['masks'].shape)
    print("Boxes:", r['boxes'])
```

### 姿态估计示例

```python
from lib.yolo26_wrapper import YOLO26PoseEstimator

# 1. 初始化姿态估计模型
pose = YOLO26PoseEstimator(model_path='yolo26n-pose.pt', epochs=10, imgsz=640)

# 2. 训练
pose.fit('path/to/pose.yaml')

# 3. 预测
results = pose.predict('path/to/image.jpg')

for r in results:
    print("Keypoints:", r['keypoints'])
    print("Boxes:", r['boxes'])
```

### 旋转框检测示例

```python
from lib.yolo26_wrapper import YOLO26OBBDetector

# 1. 初始化 OBB 模型
obb = YOLO26OBBDetector(model_path='yolo26n-obb.pt', epochs=10, imgsz=640)

# 2. 训练
obb.fit('path/to/obb.yaml')

# 3. 预测
results = obb.predict('path/to/image.jpg')

for r in results:
    print("OBB corners:", r['obb'])
    print("Confidences:", r['confidences'])
```

### 通用说明

- **模型路径**：`model_path` 参数应与任务匹配。例如，分类用 `yolo26n-cls.pt`，检测用 `yolo26n.pt`，分割用 `yolo26n-seg.pt`。
- **训练数据**：检测、分割、姿态估计、OBB 任务要求 `fit` 的 `X` 为数据集 YAML 路径（遵循 Ultralytics 格式）。分类任务额外支持从图像数组/路径列表训练。
- **预测输入**：`predict` 接受单张图片路径、路径列表、单张 numpy 数组或数组列表。
- **返回格式**：`predict` 返回字典列表，每个字典包含该任务特定的输出（如 `boxes`、`masks`、`keypoints` 等）。
- **设备**：可通过 `device='0'` 使用 GPU，`device='cpu'` 使用 CPU。
