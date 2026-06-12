# sk_nbp: 需求文档

本文档概述了 `sk_nbp` 库的核心需求，包括其项目目标、功能性需求和非功能性需求。

## 1. 项目目标

`sk_nbp` 旨在提供一个高性能、易于使用的 Python 库，为 Scikit-learn 生态系统提供补充。它专注于实现受现代机器学习策略（如 AutoGluon）启发的集成模型，并提供强大的 `bartz` 库的 Scikit-learn 风格封装，使得高级贝叶斯模型能够无缝集成到标准的机器学习工作流中。

核心目标是：
- **易用性**: 提供与 Scikit-learn 完全兼容的 API，方便用户快速上手。
- **灵活性**: 为所有模型提供丰富的参数选项，满足不同场景的需求。
- **健壮性**: 确保代码经过充分测试，能在生产环境中稳定运行。
- **高性能**: 实现高效的算法，处理中大型数据集。

---

## 2. 功能性需求

库必须提供以下经过封装的 Scikit-learn 兼容估计器（Estimators）：

### 2.1. 集成模型 (Ensemble Models)

#### 2.1.1. `AGBaggingClassifier`
- **需求**: 实现一个类似 AutoGluon 风格的 Bagging 分类器。
- **核心功能**:
    - 支持 K-Fold 交叉验证式的模型训练。
    - 每个 Fold 训练一个独立的基模型。
    - 支持软投票（`soft voting`）和硬投票（`hard voting`）策略。
    - 可选：支持基于每个模型在验证集上表现的性能加权。
    - 支持分层抽样（`stratify`）以处理不平衡数据。

#### 2.1.2. `GreedyEnsemble`
- **需求**: 实现一个贪心集成选择分类器。
- **核心功能**:
    - 从一个候选模型池中，逐步迭代选择能最大化提升集成性能的模型。
    - 支持多种性能度量（`accuracy`, `log_loss`）。
    - 支持多种权重策略，包括等权重、性能加权和自适应优化。
    - 支持设置最大模型数量和早停（`tolerance`）。

#### 2.1.3. `HillClimbingEnsemble`
- **需求**: 实现一个使用爬山算法优化权重的集成分类器。
- **核心功能**:
    - 训练一组给定的候选模型。
    - 使用爬山算法迭代调整每个模型的权重，以最大化集成性能。
    - 支持多次重启（`n_restarts`）以避免陷入局部最优。
    - 支持自定义学习率（`learning_rate`）和收敛容忍度（`tolerance`）。

### 2.2. 贝叶斯模型封装 (Bayesian Models)

#### 2.2.1. `BARTRegressor`
- **需求**: 提供 `bartz.gbart` 回归模型的 Scikit-learn 兼容封装。
- **核心功能**:
    - 实现完整的 `fit`, `predict` 接口。
    - 支持不确定性量化，包括返回预测值的标准差（`return_std`）和后验样本（`return_samples`）。
    - 提供 `predict_quantiles` 方法以生成预测区间。
    - 支持基于 MCMC 样本的特征重要性计算。
    - 自动处理 Scikit-learn 和 `bartz` 之间的数据格式转换。

#### 2.2.2. `BARTClassifier`
- **需求**: 提供 `bartz.gbart` 分类模型的 Scikit-learn 兼容封装。
- **核心功能**:
    - 实现完整的 `fit`, `predict`, `predict_proba` 接口。
    - 仅支持二分类任务。
    - 支持基于 MCMC 样本的特征重要性计算。
    - 自动处理 Scikit-learn 和 `bartz` 之间的数据格式转换。

### 2.3. 预处理器 (Preprocessor)

#### 2.3.1. `NumberTE`
- **需求**: 提供一个对数值特征进行目标编码的预处理器。
- **核心功能**:
    - 支持将数值特征分箱（等宽或等频）。
    - 对分箱后的类别进行平滑目标编码。
    - 实现 `fit`, `transform`, 和 `get_feature_names_out` 方法。

---

## 3. 非功能性需求

### 3.1. Scikit-learn 兼容性
- **核心要求**: 所有估计器（模型和预处理器）必须完全符合 Scikit-learn 的 API 和开发标准。
- **具体细则**:
    - **继承**: 正确继承 `BaseEstimator` 和相应的 Mixin（`ClassifierMixin`, `RegressorMixin`, `TransformerMixin`）。
    - **`__init__` 方法**: 构造函数必须只接受超参数并将其原样赋值给 `self` 属性，严禁任何形式的逻辑、计算或参数验证。
    - **`fit` 方法**: 所有验证和模型训练必须在 `fit` 方法中进行。
    - **状态属性**: 所有在 `fit` 过程中学到的属性必须以 `_` 结尾（例如 `self.coef_`）。
    - **输入验证**: 在 `fit` 和 `transform`/`predict` 中使用 Scikit-learn 提供的 `check_` 工具（如 `check_X_y`, `check_array`, `check_is_fitted`）进行输入验证。
    - **`get_feature_names_out`**: 所有 `TransformerMixin` 的子类必须实现 `get_feature_names_out` 方法，以支持 Pipeline 中的特征名传递。
    - **可克隆性**: 所有估计器必须可以通过 `sklearn.base.clone` 进行克隆。

### 3.2. 依赖管理
- **运行依赖**: 核心库的运行不应依赖于开发或测试工具。核心依赖项必须在 `requirements.txt` 中明确列出。
- **可选依赖**: 对于特定功能（如 `BART` 模型），如果其底层库（`bartz`）未安装，应在运行时（而不是导入时）抛出明确的 `ImportError`，并提供安装指引。

### 3.3. 测试
- **测试覆盖**: 所有公开的类和方法必须有对应的单元测试。
- **测试标准**: 测试应覆盖正常用例、边界条件和无效参数输入。
- **CI/CD**: 测试应集成到持续集成流程中，确保代码变更不会破坏现有功能。

### 3.4. 文档
- **用户文档**: 提供清晰的用户指南和用例说明。
- **API 文档**: 提供完整的 API 参考，并确保其与代码中的 docstrings 保持同步。
- **贡献指南**: 为希望贡献代码的开发者提供明确的开发标准和流程。

