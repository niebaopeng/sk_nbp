import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils import check_random_state
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import LabelEncoder


class HillClimbingEnsemble(BaseEstimator, ClassifierMixin):
    """
    基于爬山算法的多模型集成分类器

    通过迭代优化模型权重来最大化集成性能

    参数
    ----------
    candidate_models : list of (str, estimator) tuples
        候选模型列表，每个元素为(name, model)的元组
    max_iterations : int, default=100
        最大迭代次数
    learning_rate : float, default=0.1
        学习率，控制权重更新的步长
    tolerance : float, default=1e-4
        收敛容忍度，当性能提升小于此值时停止
    n_restarts : int, default=1
        重启次数，用于避免局部最优
    validation_size : float, default=0.2
        验证集比例，用于评估权重性能
    random_state : int, RandomState instance or None, default=None
        随机种子
    metric : str, default='accuracy'
        性能度量，支持'accuracy'或'log_loss'

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        从中学习到的类别标签。
    trained_models_ : dict
        所有候选模型的训练后实例字典。
    optimal_weights_ : array of shape (n_models,)
        由爬山算法找到的最优模型权重。
    best_score_ : float
        使用最优权重在验证集上取得的最佳性能分数。
    iterations_used_ : int
        优化过程中实际使用的迭代次数。
    """

    def __init__(self, candidate_models, max_iterations=100, learning_rate=0.1,
                 tolerance=1e-4, n_restarts=1, validation_size=0.2,
                 random_state=None, metric='accuracy'):
        self.candidate_models = candidate_models
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.tolerance = tolerance
        self.n_restarts = n_restarts
        self.validation_size = validation_size
        self.random_state = random_state
        self.metric = metric

    def _validate_parameters(self):
        """验证参数"""
        if not self.candidate_models:
            raise ValueError("candidate_models不能为空")

        if self.metric not in ['accuracy', 'log_loss']:
            raise ValueError("metric必须是'accuracy'或'log_loss'")

        if not 0 < self.validation_size < 1:
            raise ValueError("validation_size必须在0和1之间")

        if self.max_iterations <= 0:
            raise ValueError("max_iterations必须大于0")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate必须大于0")

        if self.n_restarts < 1:
            raise ValueError("n_restarts必须大于等于1")

        # 验证候选模型
        for name, model in self.candidate_models:
            if not hasattr(model, 'fit'):
                raise ValueError(f"模型{name}必须实现fit方法")
            if not hasattr(model, 'predict'):
                raise ValueError(f"模型{name}必须实现predict方法")

    def _evaluate_weights(self, weights, X_val, y_val):
        """评估特定权重组合的性能"""
        if not self.trained_models_:
            return 0.0

        # 收集所有模型的预测
        predictions = []
        for name, model in self.trained_models_.items():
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

        # 加权平均
        weighted_pred = np.average(predictions, axis=0, weights=weights)

        # 最终预测
        y_pred_ensemble = np.argmax(weighted_pred, axis=1)

        if self.metric == 'accuracy':
            return accuracy_score(y_val, y_pred_ensemble)
        elif self.metric == 'log_loss':
            return -log_loss(y_val, weighted_pred)  # 负log loss，越大越好

    def _initialize_weights(self, n_models, random_state=None):
        """初始化权重"""
        if random_state is None:
            random_state = check_random_state(self.random_state)

        # 随机初始化权重并归一化
        weights = random_state.random(n_models)
        weights = weights / weights.sum()
        return weights

    def _hill_climb(self, X_val, y_val, initial_weights):
        """执行爬山算法"""
        n_models = len(initial_weights)
        current_weights = initial_weights.copy()
        current_score = self._evaluate_weights(current_weights, X_val, y_val)

        for iteration in range(self.max_iterations):
            improved = False

            # 尝试对每个模型权重进行小幅调整
            for i in range(n_models):
                for direction in [-1, 1]:
                    # 创建新的权重
                    new_weights = current_weights.copy()
                    delta = direction * self.learning_rate * current_weights[i]
                    new_weights[i] += delta

                    # 确保权重非负并归一化
                    new_weights = np.maximum(new_weights, 0)
                    if new_weights.sum() > 0:
                        new_weights = new_weights / new_weights.sum()

                    # 评估新权重
                    new_score = self._evaluate_weights(new_weights, X_val, y_val)

                    # 如果性能提升，接受新权重
                    if new_score > current_score + self.tolerance:
                        current_weights = new_weights
                        current_score = new_score
                        improved = True
                        break  # 跳出方向循环，继续下一个模型

                if improved:
                    break  # 跳出模型循环，开始新一轮迭代

            # 如果没有任何改进，可能已经收敛
            if not improved:
                return current_weights, current_score, iteration + 1

        return current_weights, current_score, self.max_iterations

    def fit(self, X, y):
        """
        训练爬山集成模型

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

        # 训练所有候选模型
        self.trained_models_ = {}
        for name, model in self.candidate_models:
            trained_model = clone(model)
            trained_model.fit(X_train, y_train)
            self.trained_models_[name] = trained_model

        n_models = len(self.candidate_models)

        # 如果只有一个模型，直接设置为权重1
        if n_models == 1:
            self.optimal_weights_ = np.array([1.0])
            self.best_score_ = self._evaluate_weights(self.optimal_weights_, X_val, y_val)
            self.iterations_used_ = 0
            return self

        # 多次重启寻找最优权重
        best_weights_overall = None
        best_score_overall = -np.inf
        iterations_used = 0

        for restart in range(self.n_restarts):
            # 初始化权重
            initial_weights = self._initialize_weights(n_models, random_state)

            # 执行爬山算法
            optimal_weights, best_score, iterations = self._hill_climb(
                X_val, y_val, initial_weights
            )

            # 更新全局最优解
            if best_score > best_score_overall:
                best_score_overall = best_score
                best_weights_overall = optimal_weights
                iterations_used = iterations

        self.optimal_weights_ = best_weights_overall
        self.best_score_ = best_score_overall
        self.iterations_used_ = iterations_used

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

        if not self.trained_models_:
            raise ValueError("没有训练好的模型进行预测")

        # 收集所有模型的概率预测
        predictions = []
        for name, model in self.trained_models_.items():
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

        # 使用最优权重进行加权平均
        weighted_proba = np.average(predictions, axis=0, weights=self.optimal_weights_)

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

    def get_optimization_info(self):
        """
        获取优化信息

        返回
        -------
        info : dict
            包含最优权重、最佳分数和迭代次数的字典
        """
        check_is_fitted(self)

        model_names = [name for name, _ in self.candidate_models]
        return {
            'optimal_weights': dict(zip(model_names, self.optimal_weights_)),
            'best_score': self.best_score_,
            'iterations_used': self.iterations_used_
        }
