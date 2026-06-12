# API 参考

本部分提供了 `sk_nbp` 库中所有公开的类和方法的详细文档。

## 目录
- [**预处理器 (Preprocessors)**](#预处理器-preprocessors)
  - [`NumberTE`](#numberte)
  - [`CategoryTE`](#categoryte)
- [**集成模型 (Ensemble Models)**](#集成模型-ensemble-models)
  - [`AGBaggingClassifier`](#agbaggingclassifier)
  - [`AGBaggingRegressor`](#agbaggingregressor)
  - [`GreedyEnsemble`](#greedyensemble)
  - [`GreedyEnsembleRegressor`](#greedyensembleregressor)
  - [`HillClimbingEnsemble`](#hillclimbingensemble)
  - [`HillClimbingEnsembleRegressor`](#hillclimbingensembleregressor)
  - [`StackingClassifier` / `StackingRegressor`](#stackingclassifier--stackingregressor)
  - [`BlendingClassifier` / `BlendingRegressor`](#blendingclassifier--blendingregressor)
- [**评估工具 (Evaluation Utilities)**](#评估工具-evaluation-utilities)
  - [`EnsembleDiagnostics`](#ensemblediagnostics)
  - [`PermutationImportance`](#permutationimportance)
  - [`CalibratedEnsembleClassifier`](#calibratedensembleclassifier)
- [**BART 模型 (BART Models)**](#bart-模型-bart-models)
  - [`BARTRegressor`](#bartregressor)
  - [`BARTClassifier`](#bartclassifier)

---

## 预处理器 (Preprocessors)

### `NumberTE`
一个 Scikit-learn 兼容的预处理器，用于对数值特征进行分箱和目标编码。

**类定义**
```python
class NumberTE(
    n_bins=10,
    binning_strategy='quantile',
    te_strategy='builtin',
    smoothing=1.0,
    min_samples_leaf=1
)
```

**参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `n_bins` | `int` | `10` | 用于对数值特征分箱的数量。 |
| `binning_strategy` | `str` | `'quantile'` | 分箱策略。可选：`'quantile'` (等频) 或 `'uniform'` (等宽)。 |
| `te_strategy` | `str` | `'builtin'` | 目标编码策略。可选：`'builtin'`, `'catboost'`, `'glmm'`。 |
| `smoothing` | `float` | `1.0` | 当 `te_strategy` 为 `'builtin'` 或 `'catboost'` 时使用的平滑系数。 |
| `min_samples_leaf`| `int` | `1` | 当 `te_strategy` 为 `'builtin'` 时，用于平滑计算的最小样本数。 |

**方法**

- **`fit(X, y)`**: 学习分箱边界和目标编码映射。
- **`transform(X)`**: 对 `X` 应用已学习的分箱和目标编码。
- **`fit_transform(X, y)`**: (继承自 `TransformerMixin`) 在同一数据集上执行 `fit` 和 `transform`。
- **`get_feature_names_out(input_features=None)`**: 返回转换后的特征名称，支持 `Pipeline` 中的特征名传递。

### `CategoryTE`
一个 Scikit-learn 兼容的分类特征目标编码器。

**类定义**
```python
class CategoryTE(
    strategy='builtin',
    smoothing=1.0,
    min_samples_leaf=1,
    handle_unknown='value',
    handle_missing='value'
)
```

支持 `builtin`, `catboost`, `glmm`, `leave_one_out`, `m_estimate` 策略。非 `builtin` 策略需要安装 `category-encoders`。

---

## 集成模型 (Ensemble Models)

### `AGBaggingClassifier`
一个受 AutoGluon 启发的 Bagging 分类器，它使用 K-Fold 策略来训练多个基础模型。

**类定义**
```python
class AGBaggingClassifier(
    base_estimator,
    n_folds=5,
    voting='soft',
    random_state=None,
    stratify=True,
    use_weights=False
)
```

**参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `base_estimator` | `object` | - | 必须实现 Scikit-learn estimator 接口的基础分类器。 |
| `n_folds` | `int` | `5` | 交叉验证的折数。 |
| `voting` | `str` | `'soft'` | 投票策略：`'soft'` (基于概率平均) 或 `'hard'` (基于类别多数投票)。 |
| `random_state` | `int` | `None` | 用于可复现性的随机种子。 |
| `stratify` | `bool` | `True` | 是否在 K-Fold 中使用分层抽样。 |
| `use_weights` | `bool` | `False`| 是否基于每个模型在验证集上的性能为其加权。 |

**方法**

- **`fit(X, y)`**: 训练 `AGBaggingClassifier`。
- **`predict(X)`**: 预测输入数据的类别。
- **`predict_proba(X)`**: 预测每个类别的概率 (仅在 `voting='soft'` 时可用)。
- **`get_fold_scores(X, y)`**: 获取每个折叠模型在给定数据上的性能分数。
- **`score(X, y)`**: (继承自 `ClassifierMixin`) 返回给定测试数据和标签上的平均准确度。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取此估计器的参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置此估计器的参数。

### `AGBaggingRegressor`
`AGBaggingClassifier` 的回归 counterpart，使用 K-Fold 训练多个回归基模型。

**类定义**
```python
class AGBaggingRegressor(
    base_estimator,
    n_folds=5,
    voting='mean',
    random_state=None,
    use_weights=False,
    metric='r2'
)
```

`voting` 支持 `'mean'` 和 `'median'`。`metric` 支持 `'r2'`, `'neg_mean_squared_error'`, `'neg_mean_absolute_error'`, `'neg_root_mean_squared_error'`。

---

### `GreedyEnsemble`
一个贪心集成分类器，它逐步从一组候选模型中选择能够最大化提升整体性能的模型。

**类定义**
```python
class GreedyEnsemble(
    candidate_models,
    max_models=None,
    metric='accuracy',
    weight_strategy='equal',
    validation_size=0.2,
    random_state=None,
    tolerance=1e-4
)
```

**参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `candidate_models` | `list` | - | 一个 `(name, estimator)` 元组的列表，包含所有候选模型。 |
| `max_models` | `int` | `None` | 集成中包含的最大模型数。`None` 表示无限制。 |
| `metric` | `str` | `'accuracy'` | 用于评估和选择模型的性能指标。可选：`'accuracy'`, `'log_loss'`。 |
| `weight_strategy`| `str` | `'equal'`| 模型权重策略：`'equal'` (等权重), `'performance'` (基于性能), `'adaptive'` (自适应优化)。 |
| `validation_size`| `float` | `0.2` | 从训练数据中划分出来用于评估模型的验证集比例。 |
| `random_state` | `int` | `None` | 随机种子。 |
| `tolerance` | `float`| `1e-4` | 性能改进的容忍度。如果添加模型带来的性能提升小于此值，则停止。 |

**方法**

- **`fit(X, y)`**: 训练贪心集成模型。
- **`predict(X)`**: 预测输入数据的类别。
- **`predict_proba(X)`**: 预测每个类别的概率。
- **`add_model(name, model)`**: 在模型训练后动态添加一个新的候选模型到集成中。
- **`score(X, y)`**: (继承自 `ClassifierMixin`) 返回给定测试数据和标签上的平均准确度。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取此估计器的参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置此估计器的参数。

### `GreedyEnsembleRegressor`
贪心选择回归候选模型，并按等权重或验证集性能权重组合预测。

`metric` 支持 `'r2'`, `'neg_mean_squared_error'`, `'neg_mean_absolute_error'`, `'neg_root_mean_squared_error'`。

---

### `HillClimbingEnsemble`
一个使用爬山算法来优化模型权重的集成分类器。

**类定义**
```python
class HillClimbingEnsemble(
    candidate_models,
    max_iterations=100,
    learning_rate=0.1,
    tolerance=1e-4,
    n_restarts=1,
    validation_size=0.2,
    random_state=None,
    metric='accuracy'
)
```

**参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `candidate_models` | `list` | - | 一个 `(name, estimator)` 元组的列表。 |
| `max_iterations` | `int` | `100` | 权重优化的最大迭代次数。 |
| `learning_rate` | `float` | `0.1` | 学习率，控制权重更新的步长。 |
| `tolerance` | `float` | `1e-4` | 收敛容忍度。 |
| `n_restarts` | `int` | `1` | 爬山算法的重启次数，以避免陷入局部最优。 |
| `validation_size`| `float` | `0.2` | 用于评估权重的验证集比例。 |
| `random_state` | `int` | `None` | 随机种子。 |
| `metric` | `str` | `'accuracy'`| 性能指标。可选：`'accuracy'`, `'log_loss'`。 |

**方法**

- **`fit(X, y)`**: 训练并优化模型权重。
- **`predict(X)`**: 使用优化后的权重进行预测。
- **`predict_proba(X)`**: 使用优化后的权重预测概率。
- **`get_optimization_info()`**: 返回一个包含最优权重、最佳分数和迭代次数的字典。
- **`score(X, y)`**: (继承自 `ClassifierMixin`) 返回给定测试数据和标签上的平均准确度。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取此估计器的参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置此估计器的参数。

### `HillClimbingEnsembleRegressor`
使用爬山算法优化回归候选模型权重，公开 `predict` 和 `get_optimization_info()`。

### `StackingClassifier` / `StackingRegressor`
AutoGluon 风格 stacking：使用 K-Fold out-of-fold 预测训练 meta learner，再将基模型重训在全量训练集上。

### `BlendingClassifier` / `BlendingRegressor`
Hold-out blending：使用验证集预测训练 meta learner，适合 K-Fold 成本过高的数据集。

---

## 评估工具 (Evaluation Utilities)

### `EnsembleDiagnostics`
对已拟合 ensemble 输出 ensemble score、单模型 score、权重和简单 diversity 指标。

### `PermutationImportance`
Scikit-learn 风格的 permutation importance wrapper，fit 后暴露 `importances_`, `importances_mean_`, `importances_std_`。

### `CalibratedEnsembleClassifier`
对任意分类 estimator 包装 `CalibratedClassifierCV`，提供 calibrated `predict_proba`。

---

## BART 模型 (BART Models)

### `BARTRegressor`
一个用于回归任务的贝叶斯加性回归树（BART）模型包装器。

**类定义**
```python
class BARTRegressor(
    n_trees=50, n_samples=1000, burn_in=100, thin=1, max_depth=6,
    tree_prior_alpha=0.95, tree_prior_beta=2.0, k_factor=2.0,
    sigma_prior_df=3.0, sigma_prior_scale=None, variable_selection=False,
    variable_selection_alpha=0.5, variable_selection_beta=1.0,
    num_cutpoints=100, remove_constant=True, use_quantiles=False,
    random_state=None, verbose=0
)
```

**主要参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `n_trees` | `int` | `50` | 集成中的树的数量。 |
| `n_samples` | `int` | `1000` | 老化后要抽取的后验样本数。 |
| `burn_in` | `int` | `100` | 要丢弃的老化样本数。 |
| `variable_selection`| `bool` | `False`| 是否启用变量选择（稀疏BART）。 |
| `random_state` | `int` | `None` | 随机种子。 |

**方法**

- **`fit(X, y)`**: 拟合BART回归模型。
- **`predict(X, return_std=False, return_samples=False)`**: 预测目标值。可以同时返回预测的标准差或所有后验样本。
- **`predict_quantiles(X, quantiles=[...])`**: 预测后验分布的分位数，用于生成置信区间。
- **`get_feature_importance()`**: 基于变量选择计数获取特征重要性。
- **`score(X, y)`**: (继承自 `RegressorMixin`) 返回预测的R^2决定系数。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取此估计器的参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置此估计器的参数。

---

### `BARTClassifier`
一个用于二分类任务的贝叶斯加性回归树（BART）模型包装器。

**类定义**
```python
class BARTClassifier(
    n_trees=50, n_samples=1000, burn_in=100, thin=1, max_depth=6,
    tree_prior_alpha=0.95, tree_prior_beta=2.0, k_factor=2.0,
    variable_selection=False, variable_selection_alpha=0.5,
    variable_selection_beta=1.0, num_cutpoints=100, remove_constant=True,
    use_quantiles=False, random_state=None, verbose=0
)
```

**主要参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `n_trees` | `int` | `50` | 集成中的树的数量。 |
| `n_samples` | `int` | `1000` | 老化后要抽取的后验样本数。 |
| `burn_in` | `int` | `100` | 要丢弃的老化样本数。 |
| `variable_selection`| `bool` | `False`| 是否启用变量选择（稀疏BART）。 |
| `random_state` | `int` | `None` | 随机种子。 |

**方法**

- **`fit(X, y)`**: 拟合BART分类模型。**`y` 必须是二分类的**。
- **`predict(X)`**: 预测类别标签。
- **`predict_proba(X)`**: 预测每个类别的概率。
- **`get_feature_importance()`**: 基于变量选择计数获取特征重要性。
- **`score(X, y)`**: (继承自 `ClassifierMixin`) 返回给定测试数据和标签上的平均准确度。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取此估计器的参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置此估计器的参数。

---

## YOLO26 模型 (YOLO26 Models)

### `YOLO26Classifier`
YOLO26 图像分类模型的 sklearn 兼容包装器。

**类定义**
```python
class YOLO26Classifier(
    model_path='yolo26n-cls.pt', epochs=100, imgsz=640, batch=16,
    device='cpu', patience=50, save=True, project='runs', name='exp',
    exist_ok=False, verbose=False, random_state=None
)
```

**主要参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `model_path` | `str` | `'yolo26n-cls.pt'` | 模型文件路径（建议使用分类模型）。 |
| `epochs` | `int` | `100` | 训练轮数。 |
| `imgsz` | `int` | `640` | 训练和推理的图像尺寸。 |
| `batch` | `int` | `16` | 训练批次大小。 |
| `device` | `str` | `'cpu'` | 运行设备（`'cpu'` 或 GPU ID）。 |
| `random_state` | `int` | `None` | 随机种子。 |

**方法**

- **`fit(X, y)`**: 训练模型。`X` 可以是数据集路径（str），或图像路径/数组列表；`y` 为标签（数组模式下必填）。
- **`predict(X)`**: 预测类别标签。
- **`predict_proba(X)`**: 预测类别概率。
- **`score(X, y)`**: (继承自 `ClassifierMixin`) 返回平均准确度。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置参数。

---

### `YOLO26Detector`
YOLO26 目标检测模型的 sklearn 兼容包装器。

**类定义**
```python
class YOLO26Detector(
    model_path='yolo26n.pt', epochs=100, imgsz=640, batch=16,
    device='cpu', patience=50, save=True, project='runs', name='exp',
    exist_ok=False, verbose=False, random_state=None
)
```

**主要参数**

| 参数 | 类型 | 默认值 | 描述 |
| :--- | :--- | :--- | :--- |
| `model_path` | `str` | `'yolo26n.pt'` | 检测模型文件路径。 |
| `epochs` | `int` | `100` | 训练轮数。 |
| `imgsz` | `int` | `640` | 图像尺寸。 |
| `batch` | `int` | `16` | 批次大小。 |
| `device` | `str` | `'cpu'` | 运行设备。 |
| `random_state` | `int` | `None` | 随机种子。 |

**方法**

- **`fit(X, y)`**: 训练模型。`X` 必须是数据集 YAML 文件路径（str）。
- **`predict(X)`**: 预测目标框，返回包含 `boxes`、`confidences`、`classes`、`names` 的字典列表。
- **`get_params(deep=True)`**: (继承自 `BaseEstimator`) 获取参数。
- **`set_params(**params)`**: (继承自 `BaseEstimator`) 设置参数。

---

### `YOLO26Segmenter`
YOLO26 实例分割模型的 sklearn 兼容包装器。

**类定义**
```python
class YOLO26Segmenter(
    model_path='yolo26n-seg.pt', epochs=100, imgsz=640, batch=16,
    device='cpu', patience=50, save=True, project='runs', name='exp',
    exist_ok=False, verbose=False, random_state=None
)
```

**方法**

- **`fit(X, y)`**: 训练模型。`X` 必须是数据集 YAML 路径。
- **`predict(X)`**: 返回包含 `masks`、`boxes`、`confidences`、`classes`、`names` 的字典列表。

---

### `YOLO26PoseEstimator`
YOLO26 姿态估计模型的 sklearn 兼容包装器。

**类定义**
```python
class YOLO26PoseEstimator(
    model_path='yolo26n-pose.pt', epochs=100, imgsz=640, batch=16,
    device='cpu', patience=50, save=True, project='runs', name='exp',
    exist_ok=False, verbose=False, random_state=None
)
```

**方法**

- **`fit(X, y)`**: 训练模型。`X` 必须是数据集 YAML 路径。
- **`predict(X)`**: 返回包含 `keypoints`、`boxes`、`confidences`、`names` 的字典列表。

---

### `YOLO26OBBDetector`
YOLO26 旋转框检测模型的 sklearn 兼容包装器。

**类定义**
```python
class YOLO26OBBDetector(
    model_path='yolo26n-obb.pt', epochs=100, imgsz=640, batch=16,
    device='cpu', patience=50, save=True, project='runs', name='exp',
    exist_ok=False, verbose=False, random_state=None
)
```

**方法**

- **`fit(X, y)`**: 训练模型。`X` 必须是数据集 YAML 路径。
- **`predict(X)`**: 返回包含 `obb`（旋转框坐标）、`confidences`、`classes`、`names` 的字典列表。
