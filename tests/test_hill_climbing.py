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

from lib.hill_climbing import HillClimbingEnsemble


class TestHillClimbingEnsemble:
    """测试HillClimbingEnsemble的功能"""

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
        ensemble = HillClimbingEnsemble(candidate_models=models)

        assert ensemble.candidate_models == models
        assert ensemble.max_iterations == 100
        assert ensemble.learning_rate == 0.1
        assert ensemble.tolerance == 1e-4
        assert ensemble.n_restarts == 1
        assert ensemble.validation_size == 0.2
        assert ensemble.random_state is None
        assert ensemble.metric == 'accuracy'

    def test_init_custom_parameters(self):
        """测试自定义参数初始化"""
        models = [('forest', RandomForestClassifier())]
        ensemble = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=200,
            learning_rate=0.05,
            tolerance=1e-3,
            n_restarts=3,
            validation_size=0.3,
            random_state=42,
            metric='log_loss'
        )

        assert ensemble.candidate_models == models
        assert ensemble.max_iterations == 200
        assert ensemble.learning_rate == 0.05
        assert ensemble.tolerance == 1e-3
        assert ensemble.n_restarts == 3
        assert ensemble.validation_size == 0.3
        assert ensemble.random_state == 42
        assert ensemble.metric == 'log_loss'

    def test_fit_binary_classification(self, binary_classification_data, candidate_models):
        """测试二分类数据集的fit"""
        X_train, X_test, y_train, y_test = binary_classification_data

        ensemble = HillClimbingEnsemble(
            candidate_models=candidate_models,
            max_iterations=50,  # 减少迭代次数以加快测试
            random_state=42
        )
        ensemble.fit(X_train, y_train)

        # 检查训练后的属性
        assert hasattr(ensemble, 'trained_models_')
        assert hasattr(ensemble, 'optimal_weights_')
        assert hasattr(ensemble, 'best_score_')
        assert hasattr(ensemble, 'classes_')
        assert len(ensemble.classes_) == 2

        # 检查模型和权重
        assert len(ensemble.trained_models_) == len(candidate_models)
        assert len(ensemble.optimal_weights_) == len(candidate_models)
        assert np.isclose(sum(ensemble.optimal_weights_), 1.0)

    def test_fit_multiclass_classification(self, multiclass_classification_data):
        """测试多分类数据集的fit"""
        X_train, X_test, y_train, y_test = multiclass_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]
        ensemble = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=30,
            random_state=42
        )
        ensemble.fit(X_train, y_train)

        assert len(ensemble.classes_) == 3
        assert len(ensemble.trained_models_) == 2
        assert len(ensemble.optimal_weights_) == 2

    def test_predict_binary_classification(self, binary_classification_data, candidate_models):
        """测试二分类predict"""
        X_train, X_test, y_train, y_test = binary_classification_data

        ensemble = HillClimbingEnsemble(
            candidate_models=candidate_models,
            max_iterations=30,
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
        ensemble = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=30,
            random_state=42
        )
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
        ensemble = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=30,
            random_state=42
        )
        ensemble.fit(X_train, y_train)

        # 测试predict
        y_pred = ensemble.predict(X_test)
        assert len(y_pred) == len(X_test)
        assert all(pred in [0, 1, 2] for pred in y_pred)

        # 测试predict_proba
        y_proba = ensemble.predict_proba(X_test)
        assert y_proba.shape == (len(X_test), 3)
        assert np.allclose(y_proba.sum(axis=1), 1.0)

    def test_different_metrics(self, binary_classification_data):
        """测试不同的性能度量"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]

        for metric in ['accuracy', 'log_loss']:
            ensemble = HillClimbingEnsemble(
                candidate_models=models,
                metric=metric,
                max_iterations=20,
                random_state=42
            )
            ensemble.fit(X_train, y_train)
            y_pred = ensemble.predict(X_test)

            assert len(y_pred) == len(X_test)

    def test_multiple_restarts(self, binary_classification_data):
        """测试多次重启"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]

        # 单次重启 vs 多次重启
        ensemble_single = HillClimbingEnsemble(
            candidate_models=models,
            n_restarts=1,
            max_iterations=20,
            random_state=42
        )
        ensemble_single.fit(X_train, y_train)

        ensemble_multi = HillClimbingEnsemble(
            candidate_models=models,
            n_restarts=3,
            max_iterations=20,
            random_state=42
        )
        ensemble_multi.fit(X_train, y_train)

        # 两者都应该工作
        assert len(ensemble_single.optimal_weights_) == 2
        assert len(ensemble_multi.optimal_weights_) == 2

    def test_learning_rate_effect(self, binary_classification_data):
        """测试不同学习率的影响"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]

        for lr in [0.01, 0.1, 0.2]:
            ensemble = HillClimbingEnsemble(
                candidate_models=models,
                learning_rate=lr,
                max_iterations=30,
                random_state=42
            )
            ensemble.fit(X_train, y_train)
            y_pred = ensemble.predict(X_test)

            assert len(y_pred) == len(X_test)

    def test_convergence_early_stopping(self, binary_classification_data):
        """测试早停机制"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42))
        ]

        ensemble = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=1000,  # 设置很大的迭代次数
            tolerance=1e-2,       # 较大的容忍度以触发早停
            random_state=42
        )
        ensemble.fit(X_train, y_train)

        # 检查实际迭代次数应该远小于最大迭代次数
        assert hasattr(ensemble, 'iterations_used_')
        assert ensemble.iterations_used_ < 1000

    def test_sklearn_compatibility(self, binary_classification_data):
        """测试sklearn兼容性"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [('logistic', LogisticRegression(random_state=42, max_iter=1000))]
        ensemble = HillClimbingEnsemble(candidate_models=models, random_state=42)

        # 测试clone
        cloned = clone(ensemble)
        # 检查clone的参数是否相同
        assert cloned.candidate_models[0][0] == ensemble.candidate_models[0][0]
        assert cloned.max_iterations == ensemble.max_iterations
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
            ('tree', DecisionTreeClassifier(random_state=42))
        ]

        # 相同随机种子应该产生相同结果
        ensemble1 = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=30,
            random_state=42
        )
        ensemble1.fit(X_train, y_train)
        y_pred1 = ensemble1.predict(X_test)
        weights1 = ensemble1.optimal_weights_

        ensemble2 = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=30,
            random_state=42
        )
        ensemble2.fit(X_train, y_train)
        y_pred2 = ensemble2.predict(X_test)
        weights2 = ensemble2.optimal_weights_

        np.testing.assert_array_equal(y_pred1, y_pred2)
        np.testing.assert_array_almost_equal(weights1, weights2)

    def test_invalid_parameters(self):
        """测试无效参数"""
        models = [('logistic', LogisticRegression())]
        X, y = make_classification(n_samples=20, n_features=5, random_state=42)

        # 无效的性能度量
        with pytest.raises(ValueError, match="metric必须是'accuracy'或'log_loss'"):
            ens = HillClimbingEnsemble(candidate_models=models, metric='invalid')
            ens.fit(X, y)

        # 无效的验证集大小
        with pytest.raises(ValueError, match="validation_size必须在0和1之间"):
            ens = HillClimbingEnsemble(candidate_models=models, validation_size=1.5)
            ens.fit(X, y)

        # 无效的学习率
        with pytest.raises(ValueError, match="learning_rate必须大于0"):
            ens = HillClimbingEnsemble(candidate_models=models, learning_rate=-0.1)
            ens.fit(X, y)

        # 无效的迭代次数
        with pytest.raises(ValueError, match="max_iterations必须大于0"):
            ens = HillClimbingEnsemble(candidate_models=models, max_iterations=0)
            ens.fit(X, y)

        # 空的模型列表
        with pytest.raises(ValueError, match="candidate_models不能为空"):
            ens = HillClimbingEnsemble(candidate_models=[])
            ens.fit(X, y)

    def test_ensemble_improvement(self, binary_classification_data):
        """测试爬山优化相比简单权重平均的改进"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [
            ('logistic', LogisticRegression(random_state=42, max_iter=1000)),
            ('tree', DecisionTreeClassifier(random_state=42)),
            ('forest', RandomForestClassifier(random_state=42, n_estimators=10))
        ]

        # 训练简单的等权重集成
        ensemble_simple = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=1,  # 不进行优化
            random_state=42
        )
        ensemble_simple.fit(X_train, y_train)
        simple_score = ensemble_simple.score(X_test, y_test)

        # 训练爬山优化的集成
        ensemble_optimized = HillClimbingEnsemble(
            candidate_models=models,
            max_iterations=50,
            random_state=42
        )
        ensemble_optimized.fit(X_train, y_train)
        optimized_score = ensemble_optimized.score(X_test, y_test)

        # 优化后的性能应该不低于简单方法
        assert optimized_score >= simple_score * 0.98  # 允许小幅下降

    def test_single_model_case(self, binary_classification_data):
        """测试单个模型的特殊情况"""
        X_train, X_test, y_train, y_test = binary_classification_data

        models = [('logistic', LogisticRegression(random_state=42, max_iter=1000))]
        ensemble = HillClimbingEnsemble(
            candidate_models=models,
            random_state=42
        )
        ensemble.fit(X_train, y_train)
        y_pred = ensemble.predict(X_test)

        # 单个模型情况下权重应该为1
        assert len(ensemble.optimal_weights_) == 1
        assert ensemble.optimal_weights_[0] == 1.0
        assert len(y_pred) == len(X_test)