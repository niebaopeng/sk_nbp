import pytest
import numpy as np
import pandas as pd
from sklearn.utils.estimator_checks import check_estimator
from lib.number_te import NumberTE


@pytest.fixture
def simple_data():
    X = np.array([range(20)]).T
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    return X, y


def test_sklearn_compatibility():
    """Tests if NumberTE is fully sklearn-compatible."""
    check_estimator(NumberTE())


class TestNumberTE:
    def test_fit_transform_basic(self, simple_data):
        """Test basic fit_transform functionality."""
        X, y = simple_data
        te = NumberTE(n_bins=2)
        Xt = te.fit_transform(X, y)
        assert Xt.shape == X.shape
        # With 2 bins, the first 10 (target 0) and second 10 (target 1) should have different values
        assert Xt[0, 0] != Xt[-1, 0]
        # All values in the first bin should be the same
        assert len(np.unique(Xt[:10])) == 1
        # All values in the second bin should be the same
        assert len(np.unique(Xt[10:])) == 1

    def test_separate_fit_and_transform(self, simple_data):
        """Test fitting and transforming separately."""
        X, y = simple_data
        X_train, y_train = X[:10], y[:10]
        X_test = X[10:]
        
        te = NumberTE(n_bins=2)
        te.fit(X_train, y_train)
        Xt = te.transform(X_test)
        
        assert Xt.shape == X_test.shape
        # The test set values (all high) should be mapped to the encoding of the second bin from training
        # which might not have been seen during fit.
        # Let's check if the transformation is consistent.
        assert len(np.unique(Xt)) == 1

    def test_large_dataset(self):
        """Test with a larger dataset."""
        X = np.random.rand(10000, 5)
        y = np.random.randint(0, 2, 10000)
        te = NumberTE(n_bins=50)
        Xt = te.fit_transform(X, y)
        assert Xt.shape == X.shape
        assert not np.isnan(Xt).any()

    def test_single_value_feature(self):
        """Test a feature with only one unique value."""
        X = np.ones((100, 1))
        y = np.random.randint(0, 2, 100)
        te = NumberTE(n_bins=10)
        # This should fail with default pd.qcut, let's see how our implementation handles it
        Xt = te.fit_transform(X, y)
        assert Xt.shape == X.shape
        # The encoded value should be close to the global mean
        assert np.allclose(Xt, y.mean())

    def test_imbalanced_target(self):
        """Test with an imbalanced target."""
        X = np.array(range(100)).T.reshape(-1, 1)
        y = np.zeros(100)
        y[90:] = 1  # 10% minority class
        
        te = NumberTE(n_bins=10)
        Xt = te.fit_transform(X, y)
        
        assert Xt.shape == X.shape
        # The encoding for the last bin should be higher than for the first bins
        assert Xt[0, 0] < Xt[-1, 0]
        # The encoding for the first 9 bins should be close to 0 due to smoothing
        assert np.allclose(Xt[:90], 0, atol=1e-4)

    def test_n_bins_greater_than_unique_values(self):
        """Test when n_bins is larger than the number of unique values."""
        X = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]).reshape(-1, 1)
        y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1])
        te = NumberTE(n_bins=20) # 20 bins, 4 unique values
        Xt = te.fit_transform(X, y)
        assert Xt.shape == X.shape
        assert not np.isnan(Xt).any()
        # Should have 2 unique encoded values
        assert len(np.unique(Xt)) == 2

    @pytest.mark.parametrize("strategy", ['quantile', 'uniform'])
    def test_binning_strategies(self, strategy):
        """Test different binning strategies."""
        X = np.random.randn(100, 1) ** 2  # Skewed distribution
        y = np.random.randint(0, 2, 100)
        te = NumberTE(n_bins=4, binning_strategy=strategy)
        Xt = te.fit_transform(X, y)
        assert Xt.shape == X.shape
        assert not np.isnan(Xt).any()

    def test_unseen_bins_in_transform(self):
        """Test handling of unseen bins in transform by mapping to global mean."""
        X_train = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
        y_train = np.array([0, 0, 0, 1, 1, 1]) # global mean is 0.5
        
        X_test = np.array([-10, 10]).reshape(-1, 1) # Values outside of training range
        
        te = NumberTE(n_bins=2)
        te.fit(X_train, y_train)
        
        # The bin edges would be something like [1, 3.5, 6]
        # X_test values fall outside these bins.
        Xt = te.transform(X_test)
        
        assert Xt.shape == X_test.shape
        # Unseen values should be mapped to the global mean
        assert np.allclose(Xt, y_train.mean())

    def test_invalid_parameters(self):
        """Test ValueError for invalid init parameters."""
        X, y = np.random.rand(10, 2), np.random.rand(10)
        with pytest.raises(ValueError, match="n_bins必须是大于1的整数"):
            NumberTE(n_bins=0).fit(X, y)
        with pytest.raises(ValueError, match="binning_strategy必须是'quantile'或'uniform'"):
            NumberTE(binning_strategy='wrong').fit(X, y)
        with pytest.raises(ValueError, match="te_strategy必须是'builtin', 'catboost', 或 'glmm'"):
            NumberTE(te_strategy='invalid').fit(X, y)

    def test_smoothing_effect(self):
        """Test the smoothing parameter."""
        X = np.array([1, 1, 1, 1, 10, 10, 10, 10]).reshape(-1, 1)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1]) # global mean is 0.5
        
        # High smoothing
        te_smooth = NumberTE(n_bins=2, smoothing=100.0)
        Xt_smooth = te_smooth.fit_transform(X, y)
        # With high smoothing, values should be pulled towards the global mean
        # Bin 1 (target 0) should be between 0 and 0.5
        assert np.all((Xt_smooth[:4] > 0) & (Xt_smooth[:4] < 0.5))
        # Bin 2 (target 1) should be between 0.5 and 1
        assert np.all((Xt_smooth[4:] > 0.5) & (Xt_smooth[4:] < 1))


        # Low smoothing
        te_sharp = NumberTE(n_bins=2, smoothing=0.001)
        Xt_sharp = te_sharp.fit_transform(X, y)
        # With low smoothing, values should be close to bin means (0 and 1)
        assert np.isclose(Xt_sharp[0], 0.0)
        assert np.isclose(Xt_sharp[-1], 1.0)

    @pytest.mark.parametrize("strategy", ['catboost', 'glmm'])
    def test_external_encoder_strategies(self, simple_data, strategy):
        """Test strategies that rely on the category_encoders library."""
        X, y = simple_data
        te = NumberTE(n_bins=4, te_strategy=strategy, smoothing=2.0)
        
        # Ensure it runs without errors
        try:
            Xt = te.fit_transform(X, y)
        except Exception as e:
            pytest.fail(f"NumberTE with te_strategy='{strategy}' failed during fit_transform: {e}")

        # Check output validity
        assert Xt.shape == X.shape
        assert not np.isnan(Xt).any(), f"NaNs found in output for strategy '{strategy}'"
        assert len(np.unique(Xt)) > 1, f"Encoder for '{strategy}' produced a constant output"

        # Check that transform works on new data
        X_test = np.array([5, 15]).reshape(-1, 1) # Belongs to first and second half
        try:
            Xt_test = te.transform(X_test)
        except Exception as e:
            pytest.fail(f"NumberTE with te_strategy='{strategy}' failed during transform: {e}")
        
        assert Xt_test.shape == X_test.shape
        assert not np.isnan(Xt_test).any(), f"NaNs found in transform output for strategy '{strategy}'"
