import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

try:
    from category_encoders import CatBoostEncoder, GLMMEncoder
    CE_AVAILABLE = True
except ImportError:
    CE_AVAILABLE = False
    CatBoostEncoder = None
    GLMMEncoder = None


class NumberTE(TransformerMixin, BaseEstimator):
    """
    对数值特征进行目标编码的预处理器。

    该过程包括两个步骤：
    1. 分箱：将数值特征转换为分类特征。
    2. 目标编码：对分箱后的特征进行目标编码。

    此预处理器假设输入数据不包含NaN或无穷大值。

    参数
    ----------
    n_bins : int, default=10
        分箱的数量。
    binning_strategy : str, default='quantile'
        分箱策略：
        - 'quantile': 等频分箱
        - 'uniform': 等宽分箱
    te_strategy : str, default='builtin'
        目标编码策略：
        - 'builtin': 内置的目标编码实现
        - 'catboost': 使用CatBoost编码器（需要安装'category_encoders'）
        - 'glmm': 使用广义线性混合模型（需要安装'category_encoders'）
    smoothing : float, default=1.0
        当 `te_strategy='builtin'` 或 `'catboost'` 时使用的平滑系数。
    min_samples_leaf : int, default=1
        当 `te_strategy='builtin'` 时用于平滑的最小样本数。

    Attributes
    ----------
    n_features_in_ : int
        在 `fit` 期间看到的特征数量。
    feature_names_in_ : ndarray of shape (n_features_in_,)
        在 `fit` 期间看到的特征名称。
    global_mean_ : float
        目标变量 `y` 的全局均值。
    bin_edges_ : dict
        一个字典，将每个特征映射到其学习到的分箱边界。
    target_map_ : dict
        当 `te_strategy='builtin'` 时，一个字典，将每个特征映射到其对应的目标编码映射。
    encoder_ : object
        当 `te_strategy` 不是 `'builtin'` 时，存储的 `category_encoders` 实例。
    """

    def __init__(self, n_bins=10, binning_strategy='quantile', te_strategy='builtin',
                 smoothing=1.0, min_samples_leaf=1):
        self.n_bins = n_bins
        self.binning_strategy = binning_strategy
        self.te_strategy = te_strategy
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf

    def _validate_parameters(self):
        """验证初始化参数"""
        if not isinstance(self.n_bins, int) or self.n_bins <= 1:
            raise ValueError("n_bins必须是大于1的整数")
        if self.binning_strategy not in ['quantile', 'uniform']:
            raise ValueError("binning_strategy必须是'quantile'或'uniform'")
        if self.te_strategy not in ['builtin', 'catboost', 'glmm']:
            raise ValueError("te_strategy必须是'builtin', 'catboost', 或 'glmm'")
        if self.te_strategy in ['catboost', 'glmm'] and not CE_AVAILABLE:
            raise ImportError("使用'catboost'或'glmm'策略需要安装 'category_encoders' 库。")

    def _bin_data(self, X):
        """Helper function to bin data based on fitted edges."""
        X_binned = pd.DataFrame(index=X.index)
        for col in self.feature_names_in_:
            X_binned[col] = pd.cut(X[col], bins=self.bin_edges_[col], labels=False, include_lowest=True)
        return X_binned

    def fit(self, X, y):
        """
        学习分箱边界和目标编码映射。

        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            训练数据。
        y : array-like of shape (n_samples,)
            目标值。

        返回
        -------
        self : object
            返回实例自身。
        """
        self._validate_parameters()
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        self.n_features_in_ = X.shape[1]
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.array([f'x{i}' for i in range(self.n_features_in_)], dtype=object)

        X = pd.DataFrame(X, columns=self.feature_names_in_)
        y = pd.Series(y, index=X.index)

        self.global_mean_ = y.mean()
        self.bin_edges_ = {}
        self.encoder_ = None

        # Step 1: Bin all features
        for col in self.feature_names_in_:
            X_col = X[col]
            if len(X_col.unique()) <= 1:
                self.bin_edges_[col] = [-np.inf, np.inf]
            elif self.binning_strategy == 'quantile':
                _, self.bin_edges_[col] = pd.qcut(X_col, self.n_bins, retbins=True, labels=False, duplicates='drop')
            else:  # uniform
                _, self.bin_edges_[col] = pd.cut(X_col, self.n_bins, retbins=True, labels=False, duplicates='drop')
        
        X_binned = self._bin_data(X)

        # Step 2: Apply target encoding strategy
        if self.te_strategy == 'builtin':
            self.target_map_ = {}
            for col in self.feature_names_in_:
                bins = X_binned[col]
                target_mean = y.groupby(bins).mean()
                n_samples = y.groupby(bins).count()
                smoothing_weight = 1 / (1 + np.exp((n_samples - self.min_samples_leaf) / self.smoothing))
                smoothed_mean = (1 - smoothing_weight) * target_mean + smoothing_weight * self.global_mean_
                self.target_map_[col] = smoothed_mean
        else:
            if self.te_strategy == 'catboost':
                self.encoder_ = CatBoostEncoder(sigma=self.smoothing, cols=self.feature_names_in_)
            elif self.te_strategy == 'glmm':
                self.encoder_ = GLMMEncoder(cols=self.feature_names_in_)
            
            self.encoder_.fit(X_binned, y)

        return self

    def transform(self, X):
        """
        对X应用分箱和目标编码。

        参数
        ----------
        X : array-like of shape (n_samples, n_features)
            输入数据。

        返回
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            转换后的数据。
        """
        check_is_fitted(self)
        X = check_array(X, dtype=np.float64)
        
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but NumberTE is expecting "
                             f"{self.n_features_in_} features as input.")
        
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        
        # Step 1: Bin data
        X_binned = self._bin_data(X)

        # Step 2: Encode binned data
        if self.te_strategy == 'builtin':
            X_transformed = pd.DataFrame(index=X.index)
            for col in self.feature_names_in_:
                encoded_col = X_binned[col].map(self.target_map_[col]).fillna(self.global_mean_)
                X_transformed[col] = encoded_col
        else:
            X_transformed = self.encoder_.transform(X_binned)
            
        return X_transformed.values

    def get_feature_names_out(self, input_features=None):
        """
        Get output feature names for transformation.
        """
        check_is_fitted(self)
        if input_features is None:
            input_features = self.feature_names_in_
        return np.array([f"te_{f}" for f in input_features], dtype=object)
