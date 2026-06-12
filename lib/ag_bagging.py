import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils import check_random_state
from sklearn.preprocessing import LabelEncoder


class AGBaggingClassifier(BaseEstimator, ClassifierMixin):
    """
    AutoGluon风格的Bagging分类器，使用K-fold策略训练多个子模型

    参数
    ----------
    base_estimator : object
        基础分类器，必须实现sklearn estimator接口
    n_folds : int, default=5
        交叉验证的fold数量
    voting : str, default='soft'
        投票策略：
        - 'soft': 基于概率的平均（所有分类器都需要有predict_proba方法）
        - 'hard': 基于类别的多数投票
    random_state : int, RandomState instance or None, default=None
        随机种子，用于可重现性
    stratify : bool, default=True
        是否使用分层抽样（推荐用于分类任务）
    use_weights : bool, default=False
        是否基于验证集性能为模型加权

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        从中学习到的类别标签。
    fold_models_ : list of estimators
        为每个折叠训练的基础模型列表。
    fold_weights_ : array of shape (n_folds,)
        每个折叠模型的权重。如果 `use_weights=False`，则所有权重相等。
    """

    def __init__(self, base_estimator, n_folds=5, voting='soft',
                 random_state=None, stratify=True, use_weights=False):
        self.base_estimator = base_estimator
        self.n_folds = n_folds
        self.voting = voting
        self.random_state = random_state
        self.stratify = stratify
        self.use_weights = use_weights

    def _validate_estimator(self):
        """验证基础分类器"""
        if not hasattr(self.base_estimator, 'fit'):
            raise ValueError("基础分类器必须实现fit方法")

        if self.voting == 'soft' and not hasattr(self.base_estimator, 'predict_proba'):
            raise ValueError("soft voting需要基础分类器实现predict_proba方法")

    def _validate_parameters(self):
        """验证参数"""
        if self.n_folds < 2:
            raise ValueError("n_folds必须大于等于2")

        if self.voting not in ['soft', 'hard']:
            raise ValueError("voting必须是'soft'或'hard'")

    def _get_fold_generator(self, X, y):
        """获取fold分割生成器"""
        random_state = check_random_state(self.random_state)

        if self.stratify:
            kf = StratifiedKFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.random_state
            )
        else:
            kf = KFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.random_state
            )

        return kf.split(X, y)

    def _train_fold_models(self, X, y):
        """训练每个fold的模型"""
        fold_models = []
        fold_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(self._get_fold_generator(X, y)):
            # 分割数据
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]

            # 克隆并训练模型
            model = clone(self.base_estimator)
            model.fit(X_train_fold, y_train_fold)

            # 计算验证集性能（用于加权）
            if self.use_weights:
                if hasattr(model, 'score'):
                    score = model.score(X_val_fold, y_val_fold)
                else:
                    # 如果没有score方法，使用准确率
                    y_pred = model.predict(X_val_fold)
                    score = np.mean(y_pred == y_val_fold)
                fold_scores.append(score)

            fold_models.append(model)

        self.fold_models_ = fold_models

        # 计算权重
        if self.use_weights:
            fold_scores = np.array(fold_scores)
            # 归一化权重
            self.fold_weights_ = fold_scores / fold_scores.sum()
        else:
            self.fold_weights_ = np.ones(len(fold_models)) / len(fold_models)

    def fit(self, X, y):
        """
        训练AGBaggingClassifier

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
        # 验证参数
        self._validate_parameters()
        self._validate_estimator()

        # 验证和预处理数据
        X, y = check_X_y(X, y)
        check_classification_targets(y)

        # 编码标签
        self._label_encoder = LabelEncoder()
        y_encoded = self._label_encoder.fit_transform(y)
        self.classes_ = self._label_encoder.classes_

        # 训练fold模型
        self._train_fold_models(X, y_encoded)

        return self

    def _collect_proba_predictions(self, X):
        """收集所有模型的概率预测"""
        all_proba = []

        for model in self.fold_models_:
            proba = model.predict_proba(X)
            all_proba.append(proba)

        return np.array(all_proba)  # shape: (n_models, n_samples, n_classes)

    def _collect_class_predictions(self, X):
        """收集所有模型的类别预测"""
        all_preds = []

        for model in self.fold_models_:
            preds = model.predict(X)
            all_preds.append(preds)

        return np.array(all_preds)  # shape: (n_models, n_samples)

    def predict_proba(self, X):
        """
        预测概率（仅用于soft voting）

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

        if self.voting != 'soft':
            raise ValueError("predict_proba仅可用于soft voting")

        # 收集所有模型的概率预测
        all_proba = self._collect_proba_predictions(X)

        # 加权平均
        weighted_proba = np.average(all_proba, axis=0, weights=self.fold_weights_)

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
        check_is_fitted(self)
        X = check_array(X)

        if self.voting == 'soft':
            # Soft voting: 使用概率平均值
            proba = self.predict_proba(X)
            y_pred_encoded = np.argmax(proba, axis=1)
        else:
            # Hard voting: 多数投票
            all_preds = self._collect_class_predictions(X)

            # 对每个样本进行多数投票
            n_samples = X.shape[0]
            y_pred_encoded = np.zeros(n_samples, dtype=int)

            for i in range(n_samples):
                votes = all_preds[:, i]
                # 计算投票结果
                counts = np.bincount(votes)
                y_pred_encoded[i] = np.argmax(counts)

        # 解码标签
        y_pred = self._label_encoder.inverse_transform(y_pred_encoded)
        return y_pred

    def get_fold_scores(self, X, y):
        """
        获取每个fold模型的性能分数

        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            测试数据
        y : array-like of shape (n_samples,)
            真实标签

        返回
        -------
        scores : ndarray of shape (n_folds,)
            每个fold模型的分数
        """
        check_is_fitted(self)
        X = check_array(X)

        # 编码y
        y_encoded = self._label_encoder.transform(y)

        scores = []
        for model in self.fold_models_:
            if hasattr(model, 'score'):
                score = model.score(X, y_encoded)
            else:
                y_pred = model.predict(X)
                score = np.mean(y_pred == y_encoded)
            scores.append(score)

        return np.array(scores)
