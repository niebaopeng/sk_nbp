import pytest
import numpy as np
from sklearn.datasets import make_classification, load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.base import clone

from lib.greedy_ensemble import GreedyEnsemble


class TestGreedyEnsemble:
    """测试GreedyEnsemble的功能"""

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
        return train_test_split(X, y, test_size=0.3, random_state=42)

    @pytest.fixture
    def multiclass_classification_data(self):
        """多分类数据集"""
        X, y = load_iris(return_X_y=True)
        return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    @pytest.fixture
    def candidate_models(self):
        """候选模型列表"""
        return [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42)),
            ('forest', RandomForestClassifier(random_state=42, n_estimators=10)),
            ('svm', SVC(random_state=42, probability=True))
        ]

    def test_init_default_parameters(self):
        """测试默认参数初始化"""
        models = [
            ('logistic', LogisticRegression()),
            ('tree', DecisionTreeClassifier())
        ]
        ensemble = GreedyEnsemble(candidate_models=models)

        assert ensemble.candidate_models == models
        assert ensemble.max_models is None
        assert ensemble.metric == 'accuracy'
        assert ensemble.weight_strategy == 'equal'
        assert ensemble.validation_size == 0.2
        assert ensemble.random_state is None
        assert ensemble.tolerance == 1e-4

    def test_init_custom_parameters(self):
        """测试自定义参数初始化"""
        models = [('forest', RandomForestClassifier())]
        ensemble = GreedyEnsemble(
            candidate_models=models,
            max_models=3,
            metric='log_loss',
            weight_strategy='performance',
            validation_size=0.3,
            random_state=42,
            tolerance=1e-3
        )

        assert ensemble.candidate_models == models
        assert ensemble.max_models == 3
        assert ensemble.metric == 'log_loss'
        assert ensemble.weight_strategy == 'performance'
        assert ensemble.validation_size == 0.3
        assert ensemble.random_state == 42
        assert ensemble.tolerance == 1e-3

    def test_fit_binary_classification(self, binary_classification_data, candidate_models):
        """测试二分类数据集的fit"""
        X_train, X_test, y_train, y_test = binary_classification_data

        ensemble = GreedyEnsemble(
            candidate_models=candidate_models,
            max_models=3,
            random_state=42
        )
        ensemble.fit(X_train, y_train)

        # 检查训练后的属性
        assert hasattr(ensemble, 'selected_models_')
        assert hasattr(ensemble, 'model_weights_')
        assert hasattr(ensemble, 'classes_')
        assert len(ensemble.classes_) == 2

        # 应该至少选择一个模型
        assert len(ensemble.selected_models_) >= 1
        assert len(ensemble.selected_models_) <= min(3, len(candidate_models))
        assert len(ensemble.model_weights_) == len(ensemble.selected_models_)

        # 检查权重归一化
        assert np.isclose(sum(ensemble.model_weights_), 1.0)

    def test_fit_multiclass_classification(self, multiclass_classification_data):
        """测试多分类数据集的fit"""
        X_train, X_test, y_train, y_test = multiclass_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]
        ensemble = GreedyEnsemble(candidate_models=models, random_state=42)
        ensemble.fit(X_train, y_train)

        assert len(ensemble.classes_) == 3
        assert len(ensemble.selected_models_) >= 1

    def test_predict_binary_classification(self, binary_classification_data, candidate_models):
        """测试二分类predict"""
        X_train, X_test, y_train, y_test = binary_classification_data

        ensemble = GreedyEnsemble(
            candidate_models=candidate_models,
            max_models=3,
            random_state=42
        )
        ensemble.fit(X_train, y_train)
        y_pred = ensemble.predict(X_test)

        # 检查预测结果
        assert len(y_pred) == len(X_test)
        assert all(pred in [0, 1] for pred in y_pred)

        # 检查准确率合理
        accuracy = accuracy_score(y_test, y_pred)
        assert accuracy > 0.5  # 至少要比随机好

    def test_predict_proba_binary_classification(self, binary_classification_data):
        """测试二分类predict_proba"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('forest', RandomForestClassifier(random_state=42, n_estimators=10))
        ]
        ensemble = GreedyEnsemble(candidate_models=models, random_state=42)
        ensemble.fit(X_train, y_train)
        y_proba = ensemble.predict_proba(X_test)

        # 检查概率预测结果
        assert y_proba.shape == (len(X_test), 2)
        assert np.allclose(y_proba.sum(axis=1), 1.0)  # 概率和为1
        assert np.all((y_proba >= 0) & (y_proba <= 1))  # 概率范围正确

    def test_predict_multiclass_classification(self, multiclass_classification_data):
        """测试多分类predict"""
        X_train, X_test, y_train, y_test = multiclass_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]
        ensemble = GreedyEnsemble(candidate_models=models, random_state=42)
        ensemble.fit(X_train, y_train)

        # 测试predict
        y_pred = ensemble.predict(X_test)
        assert len(y_pred) == len(X_test)
        assert all(pred in [0, 1, 2] for pred in y_pred)

        # 测试predict_proba
        y_proba = ensemble.predict_proba(X_test)
        assert y_proba.shape == (len(X_test), 3)
        assert np.allclose(y_proba.sum(axis=1), 1.0)

    def test_different_weight_strategies(self, binary_classification_data):
        """测试不同的权重策略"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42)),
            ('forest', RandomForestClassifier(random_state=42, n_estimators=10))
        ]

        for strategy in ['equal', 'performance', 'adaptive']:
            ensemble = GreedyEnsemble(
                candidate_models=models,
                weight_strategy=strategy,
                random_state=42
            )
            ensemble.fit(X_train, y_train)
            y_pred = ensemble.predict(X_test)

            assert len(y_pred) == len(X_test)
            assert np.isclose(sum(ensemble.model_weights_), 1.0)

    def test_different_metrics(self, binary_classification_data):
        """测试不同的性能度量"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]

        for metric in ['accuracy', 'log_loss']:
            ensemble = GreedyEnsemble(
                candidate_models=models,
                metric=metric,
                random_state=42
            )
            ensemble.fit(X_train, y_train)
            y_pred = ensemble.predict(X_test)

            assert len(y_pred) == len(X_test)

    def test_max_models_limit(self, binary_classification_data, candidate_models):
        """测试最大模型数量限制"""
        X_train, X_test, y_train, y_test = binary_classification_data

        ensemble = GreedyEnsemble(
            candidate_models=candidate_models,
            max_models=2,
            random_state=42
        )
        ensemble.fit(X_train, y_train)

        assert len(ensemble.selected_models_) <= 2

    def test_add_model(self, binary_classification_data):
        """测试动态添加模型"""
        X_train, X_test, y_train, y_test = binary_classification_data

        # 初始只有两个模型
        initial_models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]
        ensemble = GreedyEnsemble(candidate_models=initial_models, random_state=42)
        ensemble.fit(X_train, y_train)
        initial_count = len(ensemble.selected_models_)

        # 添加新模型
        ensemble.add_model('forest', RandomForestClassifier(random_state=42, n_estimators=10))
        new_count = len(ensemble.selected_models_)

        # 模型数量应该增加或保持不变（如果新模型没有被选择）
        assert new_count >= initial_count

    def test_sklearn_compatibility(self, binary_classification_data):
        """测试sklearn兼容性"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [('logistic', LogisticRegression(random_state=42, max_iter=1000))]
        ensemble = GreedyEnsemble(candidate_models=models, random_state=42)

        # 测试clone
        cloned = clone(ensemble)
        # 检查clone的参数是否相同
        assert cloned.candidate_models[0][0] == ensemble.candidate_models[0][0]
        assert cloned.max_models == ensemble.max_models
        assert type(cloned.candidate_models[0][1]) == type(ensemble.candidate_models[0][1])
        assert cloned.candidate_models[0][1].get_params() == ensemble.candidate_models[0][1].get_params()

        # 测试fit
        ensemble.fit(X_train, y_train)

        # 检查必要的方法存在
        assert hasattr(ensemble, 'fit')
        assert hasattr(ensemble, 'predict')
        assert hasattr(ensemble, 'predict_proba')
        assert hasattr(ensemble, 'get_params')
        assert hasattr(ensemble, 'set_params')

    def test_random_state_reproducibility(self, binary_classification_data):
        """测试随机种子的可重现性"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42)),
            ('forest', RandomForestClassifier(random_state=42, n_estimators=10))
        ]

        # 相同随机种子应该产生相同结果
        ensemble1 = GreedyEnsemble(candidate_models=models, random_state=42)
        ensemble1.fit(X_train, y_train)
        y_pred1 = ensemble1.predict(X_test)

        ensemble2 = GreedyEnsemble(candidate_models=models, random_state=42)
        ensemble2.fit(X_train, y_train)
        y_pred2 = ensemble2.predict(X_test)

        np.testing.assert_array_equal(y_pred1, y_pred2)

    def test_invalid_parameters(self):
        """测试无效参数"""
        models = [('logistic', LogisticRegression())]
        X, y = make_classification(n_samples=20, n_features=5, random_state=42)

        # 无效的权重策略
        with pytest.raises(ValueError, match="weight_strategy必须是'equal', 'performance'或'adaptive'"):
            ens = GreedyEnsemble(candidate_models=models, weight_strategy='invalid')
            ens.fit(X, y)

        # 无效的性能度量
        with pytest.raises(ValueError, match="metric必须是'accuracy'或'log_loss'"):
            ens = GreedyEnsemble(candidate_models=models, metric='invalid')
            ens.fit(X, y)

        # 无效的验证集大小
        with pytest.raises(ValueError, match="validation_size必须在0和1之间"):
            ens = GreedyEnsemble(candidate_models=models, validation_size=1.5)
            ens.fit(X, y)

        with pytest.raises(ValueError, match="validation_size必须在0和1之间"):
            ens = GreedyEnsemble(candidate_models=models, validation_size=0)
            ens.fit(X, y)

        # 空的模型列表
        with pytest.raises(ValueError, match="candidate_models不能为空"):
            ens = GreedyEnsemble(candidate_models=[])
            ens.fit(X, y)

    def test_ensemble_improvement(self, binary_classification_data):
        """测试集成相比单个模型的改进"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42)),
            ('forest', RandomForestClassifier(random_state=42, n_estimators=10))
        ]

        # 训练单个模型
        single_scores = []
        for name, model in models:
            single_model = clone(model)
            single_model.fit(X_train, y_train)
            score = single_model.score(X_test, y_test)
            single_scores.append(score)

        # 训练集成模型
        ensemble = GreedyEnsemble(candidate_models=models, random_state=42)
        ensemble.fit(X_train, y_train)
        ensemble_score = ensemble.score(X_test, y_test)

        # 集成性能应该至少接近最好的单个模型
        best_single = max(single_scores)
        assert ensemble_score >= best_single * 0.95  # 允许小幅下降