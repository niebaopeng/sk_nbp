import pytest
import numpy as np
from sklearn.datasets import make_classification, load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

from lib.ag_bagging import AGBaggingClassifier


class TestAGBaggingClassifier:
    """测试AGBaggingClassifier的功能"""

    @pytest.fixture
    def binary_classification_data(self):
        """二分类数据集"""
        X, y = make_classification(
            n_samples=1000,
            n_features=20,
            n_informative=10,
            n_redundant=5,
            n_classes=2,
            random_state=42
        )
        return train_test_split(X, y, test_size=0.2, random_state=42)

    @pytest.fixture
    def multiclass_classification_data(self):
        """多分类数据集"""
        X, y = load_iris(return_X_y=True)
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    @pytest.fixture
    def base_estimators(self):
        """基础分类器列表"""
        return {
            'logistic': LogisticRegression(random_state=42, max_iter=1000),
            'tree': DecisionTreeClassifier(random_state=42),
            'forest': RandomForestClassifier(random_state=42, n_estimators=10)
        }

    def test_init_default_parameters(self):
        """测试默认参数初始化"""
        base_estimator = LogisticRegression()
        bagging = AGBaggingClassifier(base_estimator)

        assert bagging.base_estimator == base_estimator
        assert bagging.n_folds == 5
        assert bagging.voting == 'soft'
        assert bagging.random_state is None
        assert bagging.stratify is True
        assert not hasattr(bagging, 'fold_models_')

    def test_init_custom_parameters(self):
        """测试自定义参数初始化"""
        base_estimator = DecisionTreeClassifier()
        bagging = AGBaggingClassifier(
            base_estimator=base_estimator,
            n_folds=3,
            voting='hard',
            random_state=42,
            stratify=False
        )

        assert bagging.base_estimator == base_estimator
        assert bagging.n_folds == 3
        assert bagging.voting == 'hard'
        assert bagging.random_state == 42
        assert bagging.stratify is False

    def test_fit_binary_classification(self, binary_classification_data, base_estimators):
        """测试二分类数据集的fit"""
        X_train, X_test, y_train, y_test = binary_classification_data

        for name, estimator in base_estimators.items():
            bagging = AGBaggingClassifier(estimator, n_folds=3, random_state=42)
            bagging.fit(X_train, y_train)

            # 检查训练后的属性
            assert hasattr(bagging, 'fold_models_')
            assert len(bagging.fold_models_) == 3
            assert hasattr(bagging, 'classes_')
            assert len(bagging.classes_) == 2

            # 检查每个fold模型都是训练好的
            for model in bagging.fold_models_:
                assert hasattr(model, 'predict_proba')

    def test_fit_multiclass_classification(self, multiclass_classification_data):
        """测试多分类数据集的fit"""
        X_train, X_test, y_train, y_test = multiclass_classification_data

        base_estimator = DecisionTreeClassifier(random_state=42)
        bagging = AGBaggingClassifier(base_estimator, n_folds=3, random_state=42)
        bagging.fit(X_train, y_train)

        # 检查多分类的classes
        assert len(bagging.classes_) == 3

    def test_predict_binary_classification(self, binary_classification_data, base_estimators):
        """测试二分类predict"""
        X_train, X_test, y_train, y_test = binary_classification_data

        for name, estimator in base_estimators.items():
            bagging = AGBaggingClassifier(estimator, n_folds=3, random_state=42)
            bagging.fit(X_train, y_train)
            y_pred = bagging.predict(X_test)

            # 检查预测结果
            assert len(y_pred) == len(X_test)
            assert all(pred in [0, 1] for pred in y_pred)

            # 检查准确率合理
            accuracy = accuracy_score(y_test, y_pred)
            assert accuracy > 0.5  # 至少要比随机好

    def test_predict_proba_binary_classification(self, binary_classification_data):
        """测试二分类predict_proba"""
        X_train, X_test, y_train, y_test = binary_classification_data

        base_estimator = LogisticRegression(random_state=42, max_iter=1000)
        bagging = AGBaggingClassifier(base_estimator, n_folds=3, voting='soft', random_state=42)
        bagging.fit(X_train, y_train)
        y_proba = bagging.predict_proba(X_test)

        # 检查概率预测结果
        assert y_proba.shape == (len(X_test), 2)
        assert np.allclose(y_proba.sum(axis=1), 1.0)  # 概率和为1
        assert np.all((y_proba >= 0) & (y_proba <= 1))  # 概率范围正确

    def test_predict_multiclass_classification(self, multiclass_classification_data):
        """测试多分类predict"""
        X_train, X_test, y_train, y_test = multiclass_classification_data

        base_estimator = DecisionTreeClassifier(random_state=42)
        bagging = AGBaggingClassifier(base_estimator, n_folds=3, random_state=42)
        bagging.fit(X_train, y_train)

        # 测试predict
        y_pred = bagging.predict(X_test)
        assert len(y_pred) == len(X_test)
        assert all(pred in [0, 1, 2] for pred in y_pred)

        # 测试predict_proba
        y_proba = bagging.predict_proba(X_test)
        assert y_proba.shape == (len(X_test), 3)
        assert np.allclose(y_proba.sum(axis=1), 1.0)

    def test_voting_strategies(self, binary_classification_data):
        """测试不同的voting策略"""
        X_train, X_test, y_train, y_test = binary_classification_data

        base_estimator = DecisionTreeClassifier(random_state=42)

        # Soft voting
        bagging_soft = AGBaggingClassifier(
            base_estimator, n_folds=3, voting='soft', random_state=42
        )
        bagging_soft.fit(X_train, y_train)
        y_pred_soft = bagging_soft.predict(X_test)
        y_proba_soft = bagging_soft.predict_proba(X_test)

        # Hard voting
        bagging_hard = AGBaggingClassifier(
            base_estimator, n_folds=3, voting='hard', random_state=42
        )
        bagging_hard.fit(X_train, y_train)
        y_pred_hard = bagging_hard.predict(X_test)

        # 两种策略都应该能工作
        assert len(y_pred_soft) == len(X_test)
        assert len(y_pred_hard) == len(X_test)
        assert y_proba_soft.shape == (len(X_test), 2)

    def test_sklearn_compatibility(self, binary_classification_data):
        """测试sklearn兼容性"""
        X_train, X_test, y_train, y_test = binary_classification_data

        base_estimator = LogisticRegression(random_state=42, max_iter=1000)
        bagging = AGBaggingClassifier(base_estimator, n_folds=3, random_state=42)

        # 测试clone
        cloned = clone(bagging)
        # 检查clone的参数是否相同
        assert cloned.n_folds == bagging.n_folds
        assert cloned.voting == bagging.voting
        assert cloned.random_state == bagging.random_state
        assert type(cloned.base_estimator) == type(bagging.base_estimator)
        assert cloned.base_estimator.get_params() == bagging.base_estimator.get_params()

        # 测试fit-transform接口兼容性
        bagging.fit(X_train, y_train)

        # 检查必要的方法存在
        assert hasattr(bagging, 'fit')
        assert hasattr(bagging, 'predict')
        assert hasattr(bagging, 'predict_proba')
        assert hasattr(bagging, 'get_params')
        assert hasattr(bagging, 'set_params')

    def test_different_n_folds(self, binary_classification_data):
        """测试不同的fold数量"""
        X_train, X_test, y_train, y_test = binary_classification_data

        base_estimator = DecisionTreeClassifier(random_state=42)

        for n_folds in [2, 3, 5, 10]:
            bagging = AGBaggingClassifier(base_estimator, n_folds=n_folds, random_state=42)
            bagging.fit(X_train, y_train)

            assert len(bagging.fold_models_) == n_folds
            y_pred = bagging.predict(X_test)
            assert len(y_pred) == len(X_test)

    def test_random_state_reproducibility(self, binary_classification_data):
        """测试随机种子的可重现性"""
        X_train, X_test, y_train, y_test = binary_classification_data

        base_estimator = DecisionTreeClassifier(random_state=42)

        # 相同随机种子应该产生相同结果
        bagging1 = AGBaggingClassifier(base_estimator, n_folds=3, random_state=42)
        bagging1.fit(X_train, y_train)
        y_pred1 = bagging1.predict(X_test)

        bagging2 = AGBaggingClassifier(base_estimator, n_folds=3, random_state=42)
        bagging2.fit(X_train, y_train)
        y_pred2 = bagging2.predict(X_test)

        np.testing.assert_array_equal(y_pred1, y_pred2)

    def test_invalid_parameters(self):
        """测试无效参数"""
        base_estimator = LogisticRegression()
        X, y = make_classification(n_samples=20, n_features=5, n_informative=2, n_redundant=0, random_state=42)

        # 无效的voting策略
        with pytest.raises(ValueError, match="voting必须是'soft'或'hard'"):
            clf = AGBaggingClassifier(base_estimator, voting='invalid')
            clf.fit(X, y)

        # 无效的fold数量
        with pytest.raises(ValueError, match="n_folds必须大于等于2"):
            clf = AGBaggingClassifier(base_estimator, n_folds=1)
            clf.fit(X, y)

        with pytest.raises(ValueError, match="n_folds必须大于等于2"):
            clf = AGBaggingClassifier(base_estimator, n_folds=0)
            clf.fit(X, y)