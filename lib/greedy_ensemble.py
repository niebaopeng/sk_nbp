import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils import check_random_state
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import LabelEncoder


class GreedyEnsemble(BaseEstimator, ClassifierMixin):
    """
    AutoGluon风格的贪心集成分类器

    逐步添加模型，每步选择能最大提升整体性能的模型

    参数
    ----------
    candidate_models : list of (str, estimator) tuples
        候选模型列表，每个元素为(name, model)的元组
    max_models : int or None, default=None
        最大选择的模型数量，None表示无限制
    metric : str, default='accuracy'
        性能度量，支持'accuracy'或'log_loss'
    weight_strategy : str, default='equal'
        权重策略：
        - 'equal': 所有选中模型等权重
        - 'performance': 基于验证集性能加权
        - 'adaptive': 自适应权重优化
    validation_size : float, default=0.2
        验证集比例，用于评估模型性能
    random_state : int, RandomState instance or None, default=None
        随机种子
    tolerance : float, default=1e-4
        性能改进容忍度，小于此值停止添加模型

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        从中学习到的类别标签。
    trained_models_ : dict
        所有候选模型的训练后实例字典。
    selected_models_ : list of str
        被贪心算法选中的模型的名称列表。
    model_weights_ : list of float
        与 `selected_models_` 对应的模型权重。
    """

    def __init__(self, candidate_models, max_models=None, metric='accuracy',
                 weight_strategy='equal', validation_size=0.2, random_state=None,
                 tolerance=1e-4):
        self.candidate_models = candidate_models
        self.max_models = max_models
        self.metric = metric
        self.weight_strategy = weight_strategy
        self.validation_size = validation_size
        self.random_state = random_state
        self.tolerance = tolerance

    def _validate_parameters(self):
        """验证参数"""
        if not self.candidate_models:
            raise ValueError("candidate_models不能为空")

        if self.weight_strategy not in ['equal', 'performance', 'adaptive']:
            raise ValueError("weight_strategy必须是'equal', 'performance'或'adaptive'")

        if self.metric not in ['accuracy', 'log_loss']:
            raise ValueError("metric必须是'accuracy'或'log_loss'")

        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size必须在0和1之间")

        if self.max_models is not None and self.max_models <= 0:
            raise ValueError("max_models必须大于0或为None")

        # 验证候选模型
        for name, model in self.candidate_models:
            if not hasattr(model, 'fit'):
                raise ValueError(f"模型{name}必须实现fit方法")
            if not hasattr(model, 'predict'):
                raise ValueError(f"模型{name}必须实现predict方法")

    def _evaluate_model(self, model, X_val, y_val):
        """评估单个模型的性能"""
        y_pred = model.predict(X_val)

        if self.metric == 'accuracy':
            return accuracy_score(y_val, y_pred)
        elif self.metric == 'log_loss':
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_val)
                return -log_loss(y_val, y_proba)  # 负log loss，越大越好
            else:
                # 如果没有predict_proba，使用准确率
                return accuracy_score(y_val, y_pred)

    def _evaluate_ensemble(self, X_val, y_val, model_names, model_weights=None):
        """评估集成模型的性能"""
        if not model_names:
            return 0.0

        # 收集所有模型的预测
        predictions = []
        for name in model_names:
            model = self.trained_models_[name]
            if hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X_val)
            else:
                # 对于没有predict_proba的模型，创建one-hot编码
                pred = model.predict(X_val)
                n_classes = len(self.classes_)
                pred_onehot = np.zeros((len(pred), n_classes))
                for i, cls in enumerate(pred):
                    pred_onehot[i, cls] = 1.0
                pred = pred_onehot
            predictions.append(pred)

        predictions = np.array(predictions)  # shape: (n_models, n_samples, n_classes)

        # 应用权重
        if model_weights is None:
            weights = np.ones(len(model_names)) / len(model_names)
        else:
            weights = np.array(model_weights)

        # 加权平均
        weighted_pred = np.average(predictions, axis=0, weights=weights)

        # 最终预测
        y_pred_ensemble = np.argmax(weighted_pred, axis=1)

        if self.metric == 'accuracy':
            return accuracy_score(y_val, y_pred_ensemble)
        elif self.metric == 'log_loss':
            return -log_loss(y_val, weighted_pred)

    def _calculate_weights(self, selected_model_names):
        """计算模型权重"""
        if not selected_model_names:
            return []

        if self.weight_strategy == 'equal':
            n = len(selected_model_names)
            return [1.0/n] * n

        elif self.weight_strategy == 'performance':
            # 基于验证集性能加权
            scores = []
            for name in selected_model_names:
                score = self._evaluate_model(
                    self.trained_models_[name],
                    self.X_val_,
                    self.y_val_
                )
                scores.append(max(score, 1e-8))  # 避免负权重

            # 归一化权重
            total = sum(scores)
            return [s/total for s in scores]

        elif self.weight_strategy == 'adaptive':
            # 自适应权重：简单的网格搜索寻找最优权重组合
            return self._optimize_weights(selected_model_names)

    def _optimize_weights(self, model_names):
        """优化权重组合"""
        if len(model_names) <= 1:
            return [1.0] if model_names else []

        best_weights = None
        best_score = -np.inf

        # 简单的网格搜索
        n_models = len(model_names)
        n_steps = 5  # 每个权重5个取值点

        for i in range(n_steps):
            for j in range(n_steps):
                if n_models == 2:
                    w1 = i / (n_steps - 1)
                    w2 = j / (n_steps - 1)
                    weights = [w1, w2]
                    # 归一化
                    total = sum(weights)
                    if total > 0:
                        weights = [w/total for w in weights]

                        score = self._evaluate_ensemble(
                            self.X_val_, self.y_val_, model_names, weights
                        )

                        if score > best_score:
                            best_score = score
                            best_weights = weights

        return best_weights or [1.0/n_models] * n_models

    def fit(self, X, y):
        """
        训练贪心集成模型

        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            训练数据
        y : array-like of shape (n_samples,)
            目标值

        返回
        -------
        self : object
            返回实例自身
        """
        self._validate_parameters()
        # 验证和预处理数据
        X, y = check_X_y(X, y)
        check_classification_targets(y)

        # 编码标签
        self._label_encoder = LabelEncoder()
        y_encoded = self._label_encoder.fit_transform(y)
        self.classes_ = self._label_encoder.classes_

        # 分割训练集和验证集
        random_state = check_random_state(self.random_state)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_encoded,
            test_size=self.validation_size,
            random_state=random_state,
            stratify=y_encoded
        )

        # 保存训练数据用于动态添加模型
        self.X_train_ = X_train
        self.y_train_ = y_train
        self.X_val_ = X_val
        self.y_val_ = y_val

        # 训练所有候选模型
        self.trained_models_ = {}
        model_scores = {}

        for name, model in self.candidate_models:
            trained_model = clone(model)
            trained_model.fit(X_train, y_train)
            self.trained_models_[name] = trained_model

            # 评估模型性能
            score = self._evaluate_model(trained_model, X_val, y_val)
            model_scores[name] = score

        # 按性能排序
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)

        # 贪心选择模型
        self.selected_models_ = []
        current_best_score = -np.inf

        max_models = self.max_models or len(self.candidate_models)

        for name, score in sorted_models:
            if len(self.selected_models_) >= max_models:
                break

            # 尝试添加这个模型
            candidate_models = self.selected_models_ + [name]

            # 计算新的集成性能
            ensemble_score = self._evaluate_ensemble(X_val, y_val, candidate_models)

            # 如果性能提升超过容忍度，则添加模型
            if ensemble_score > current_best_score + self.tolerance:
                self.selected_models_.append(name)
                current_best_score = ensemble_score

        # 计算最终权重
        self.model_weights_ = self._calculate_weights(self.selected_models_)

        return self

    def predict_proba(self, X):
        """
        预测概率

        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            输入数据

        返回
        -------
        proba : ndarray of shape (n_samples, n_classes)
            类别概率
        """
        check_is_fitted(self)
        X = check_array(X)

        if not self.selected_models_:
            raise ValueError("没有选中的模型进行预测")

        # 收集所有选中模型的概率预测
        predictions = []
        for name in self.selected_models_:
            model = self.trained_models_[name]
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
            else:
                # 对于没有predict_proba的模型，创建one-hot编码
                pred = model.predict(X)
                n_classes = len(self.classes_)
                proba = np.zeros((len(pred), n_classes))
                for i, cls in enumerate(pred):
                    proba[i, cls] = 1.0
            predictions.append(proba)

        predictions = np.array(predictions)  # shape: (n_models, n_samples, n_classes)

        # 加权平均
        weighted_proba = np.average(predictions, axis=0, weights=self.model_weights_)

        return weighted_proba

    def predict(self, X):
        """
        预测类别

        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            输入数据

        返回
        -------
        y_pred : ndarray of shape (n_samples,)
            预测的类别
        """
        proba = self.predict_proba(X)
        y_pred_encoded = np.argmax(proba, axis=1)

        # 解码标签
        y_pred = self._label_encoder.inverse_transform(y_pred_encoded)
        return y_pred

    def add_model(self, name, model):
        """
        动态添加新模型到集成中

        参数
        ----------
        name : str
            模型名称
        model : sklearn estimator
            要添加的模型
        """
        if not hasattr(self, 'X_val_'):
            raise ValueError("模型尚未训练，请先调用fit方法")

        # 训练新模型
        trained_model = clone(model)
        trained_model.fit(self.X_train_, self.y_train_)

        # 评估新模型
        score = self._evaluate_model(trained_model, self.X_val_, self.y_val_)

        # 检查是否应该添加到集成中
        current_score = self._evaluate_ensemble(
            self.X_val_, self.y_val_, self.selected_models_, self.model_weights_
        )

        # 先将新模型添加到训练模型字典中
        self.trained_models_[name] = trained_model

        candidate_models = self.selected_models_ + [name]
        new_score = self._evaluate_ensemble(self.X_val_, self.y_val_, candidate_models)

        if new_score > current_score + self.tolerance:
            self.selected_models_.append(name)

            # 重新计算权重
            self.model_weights_ = self._calculate_weights(self.selected_models_)
        else:
            # 如果没有提升，移除模型
            del self.trained_models_[name]
