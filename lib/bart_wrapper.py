"""
BART (Bayesian Additive Regression Trees) sklearn-style estimators

This module provides sklearn-compatible wrappers for the bartz library's gbart
implementation, enabling seamless integration with the sklearn ecosystem.

Classes:
    BARTRegressor: Bayesian Additive Regression Trees for regression tasks
    BARTClassifier: Bayesian Additive Regression Trees for classification tasks
"""

import numpy as np
import jax.numpy as jnp
import jax.random as jr
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from sklearn.utils import check_X_y, check_array
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import LabelEncoder
from typing import Optional, Union, Dict, Any

try:
    from bartz.BART import gbart
    BART_AVAILABLE = True
except ImportError:
    BART_AVAILABLE = False
    gbart = None


def _check_bart_availability():
    """Check if bartz library is available"""
    if not BART_AVAILABLE:
        raise ImportError(
            "bartz library is not installed. Please install it using: "
            "pip install bartz"
        )


def _convert_to_bart_format(X):
    """
    Convert sklearn format (n_samples, n_features) to bartz format (n_features, n_samples)

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input data in sklearn format

    Returns
    -------
    X_bart : jax.numpy.ndarray of shape (n_features, n_samples)
        Input data in bartz format
    """
    # Convert to numpy array then to jax numpy
    X_array = np.asarray(X, dtype=np.float32)
    # Transpose to bartz format (features × samples)
    X_bart = jnp.array(X_array.T, dtype=jnp.float32)
    return X_bart


def _convert_from_bart_format(X_bart):
    """
    Convert bartz format (n_features, n_samples) to sklearn format (n_samples, n_features)

    Parameters
    ----------
    X_bart : jax.numpy.ndarray of shape (n_features, n_samples)
        Data in bartz format

    Returns
    -------
    X : numpy.ndarray of shape (n_samples, n_features)
        Data in sklearn format
    """
    # Transpose back to sklearn format (samples × features)
    X = np.array(X_bart.T, dtype=np.float32)
    return X


class BARTRegressor(BaseEstimator, RegressorMixin):
    """
    Bayesian Additive Regression Trees for regression tasks.

    This is a sklearn-compatible wrapper for the bartz library's gbart implementation
    with type='wbart' (BART for regression).

    Parameters
    ----------
    n_trees : int, default=50
        Number of regression trees in the ensemble

    n_samples : int, default=1000
        Number of posterior samples to draw after burn-in

    burn_in : int, default=100
        Number of burn-in samples (discarded)

    thin : int, default=1
        Thinning parameter (keep every thin-th sample)

    max_depth : int, default=6
        Maximum depth of each tree

    tree_prior_alpha : float, default=0.95
        Base parameter for tree depth prior

    tree_prior_beta : float, default=2.0
        Power parameter for tree depth prior

    k_factor : float, default=2.0
        Scale factor for leaf node prior

    sigma_prior_df : float, default=3.0
        Degrees of freedom for sigma prior

    sigma_prior_scale : float, default=None
        Scale parameter for sigma prior (if None, estimated from data)

    variable_selection : bool, default=False
        Whether to enable variable selection (sparse BART)

    variable_selection_alpha : float, default=0.5
        Alpha parameter for Beta prior on inclusion probabilities

    variable_selection_beta : float, default=1.0
        Beta parameter for Beta prior on inclusion probabilities

    num_cutpoints : int, default=100
        Maximum number of cutpoints per variable

    remove_constant : bool, default=True
        Whether to remove constant variables

    use_quantiles : bool, default=False
        Whether to use quantile-based cutpoints

    random_state : int or None, default=None
        Random seed for reproducibility

    verbose : int, default=0
        Verbosity level (0=quiet, 1=some output, 2=verbose)

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.

    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit.

    bart_model_ : bartz.BART.gbart
        The underlying BART model from the `bartz` library.

    y_mean_ : float
        Mean of training target, used for scaling.

    y_std_ : float
        Standard deviation of training target, used for scaling.
    """

    def __init__(self,
                 n_trees: int = 50,
                 n_samples: int = 1000,
                 burn_in: int = 100,
                 thin: int = 1,
                 max_depth: int = 6,
                 tree_prior_alpha: float = 0.95,
                 tree_prior_beta: float = 2.0,
                 k_factor: float = 2.0,
                 sigma_prior_df: float = 3.0,
                 sigma_prior_scale: Optional[float] = None,
                 variable_selection: bool = False,
                 variable_selection_alpha: float = 0.5,
                 variable_selection_beta: float = 1.0,
                 num_cutpoints: int = 100,
                 remove_constant: bool = True,
                 use_quantiles: bool = False,
                 random_state: Optional[int] = None,
                 verbose: int = 0):

        self.n_trees = n_trees
        self.n_samples = n_samples
        self.burn_in = burn_in
        self.thin = thin
        self.max_depth = max_depth
        self.tree_prior_alpha = tree_prior_alpha
        self.tree_prior_beta = tree_prior_beta
        self.k_factor = k_factor
        self.sigma_prior_df = sigma_prior_df
        self.sigma_prior_scale = sigma_prior_scale
        self.variable_selection = variable_selection
        self.variable_selection_alpha = variable_selection_alpha
        self.variable_selection_beta = variable_selection_beta
        self.num_cutpoints = num_cutpoints
        self.remove_constant = remove_constant
        self.use_quantiles = use_quantiles
        self.random_state = random_state
        self.verbose = verbose

    def _validate_parameters(self):
        """Validate input parameters"""
        if self.n_trees <= 0:
            raise ValueError("n_trees must be positive")
        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if self.burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        if self.thin <= 0:
            raise ValueError("thin must be positive")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if not 0 < self.tree_prior_alpha < 1:
            raise ValueError("tree_prior_alpha must be between 0 and 1")
        if self.tree_prior_beta <= 0:
            raise ValueError("tree_prior_beta must be positive")
        if self.k_factor <= 0:
            raise ValueError("k_factor must be positive")
        if self.sigma_prior_df <= 0:
            raise ValueError("sigma_prior_df must be positive")
        if self.sigma_prior_scale is not None and self.sigma_prior_scale <= 0:
            raise ValueError("sigma_prior_scale must be positive")
        if self.num_cutpoints <= 0:
            raise ValueError("num_cutpoints must be positive")
        if self.variable_selection_alpha <= 0 or self.variable_selection_beta <= 0:
            raise ValueError("variable selection alpha and beta must be positive")

    def fit(self, X, y):
        """
        Fit the BART model to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data

        y : array-like of shape (n_samples,)
            Target values

        Returns
        -------
        self : object
            Returns self
        """
        self._effective_samples = None
        # Validate parameters
        self._validate_parameters()
        _check_bart_availability()

        # Check input data
        X, y = check_X_y(X, y, dtype=np.float32, y_numeric=True)

        # Store feature information
        self.n_features_in_ = X.shape[1]
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.array([f'x{i}' for i in range(self.n_features_in_)], dtype=object)

        # Convert to bartz format (features × samples)
        X_bart = _convert_to_bart_format(X)

        # Standardize target for better BART performance
        self.y_mean_ = np.mean(y)
        self.y_std_ = np.std(y)
        if self.y_std_ == 0:
            self.y_std_ = 1.0

        y_centered = (y - self.y_mean_) / self.y_std_
        y_bart = jnp.array(y_centered, dtype=jnp.float32)

        # Set up random key
        if self.random_state is not None:
            key = jr.PRNGKey(self.random_state)
        else:
            key = jr.PRNGKey(0)

        # Create BART model
        try:
            gbart_params = {
                'x_train': X_bart,
                'y_train': y_bart,
                'type': 'wbart',
                'ntree': self.n_trees,
                'ndpost': self.n_samples + self.burn_in,
                'nskip': self.burn_in,
                'keepevery': self.thin,
                'maxdepth': self.max_depth,
                'base': self.tree_prior_alpha,
                'power': self.tree_prior_beta,
                'k': self.k_factor,
                'sigdf': self.sigma_prior_df,
                'sparse': self.variable_selection,
                'a': self.variable_selection_alpha,
                'b': self.variable_selection_beta,
                'numcut': self.num_cutpoints,
                'rm_const': self.remove_constant,
                'usequants': self.use_quantiles,
                'printevery': max(1, (self.n_samples + self.burn_in) // 10) if self.verbose > 0 else -1,
                'seed': self.random_state or 0
            }
            if self.sigma_prior_scale is not None:
                gbart_params['sigquant'] = self.sigma_prior_scale
            
            self.bart_model_ = gbart(**gbart_params)
        except Exception as e:
            raise RuntimeError(f"Failed to fit BART model: {str(e)}")

        # Update effective samples count based on actual model
        if hasattr(self.bart_model_, 'yhat_train'):
            self._effective_samples = self.bart_model_.yhat_train.shape[0]
        else:
            self._effective_samples = self.n_samples  # fallback

        # Mark as fitted
        self.is_fitted_ = True

        return self

    def predict(self, X, return_std=False, return_samples=False):
        """
        Predict using the fitted BART model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        return_std : bool, default=False
            Whether to return standard deviation of predictions

        return_samples : bool, default=False
            Whether to return all posterior samples

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values

        y_std : ndarray of shape (n_samples,), optional
            Standard deviation of predictions (if return_std=True)

        y_samples : ndarray of shape (n_samples, n_effective_samples), optional
            All posterior samples (if return_samples=True)
        """
        check_is_fitted(self, 'is_fitted_')

        # Convert to bartz format
        X_array = check_array(X, dtype=np.float32)
        X_bart = _convert_to_bart_format(X_array)

        # Get predictions from BART model
        y_pred_bart = self.bart_model_.predict(X_bart)

        # Convert back to sklearn scale
        y_pred_samples = np.array(y_pred_bart, dtype=np.float32) * self.y_std_ + self.y_mean_

        # Calculate posterior mean
        y_pred = np.mean(y_pred_samples, axis=0)

        if return_samples:
            return y_pred, y_pred_samples.T  # Transpose to (n_samples, n_samples)

        if return_std:
            y_std = np.std(y_pred_samples, axis=0)
            return y_pred, y_std

        return y_pred

    def predict_quantiles(self, X, quantiles=[0.025, 0.5, 0.975]):
        """
        Predict quantiles of the posterior distribution.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        quantiles : list of float, default=[0.025, 0.5, 0.975]
            Quantiles to compute

        Returns
        -------
        y_quantiles : ndarray of shape (n_samples, len(quantiles))
            Predicted quantiles
        """
        check_is_fitted(self, 'is_fitted_')

        # Get all posterior samples
        _, y_samples = self.predict(X, return_samples=True)

        # Calculate quantiles
        y_quantiles = np.percentile(y_samples, [q * 100 for q in quantiles], axis=1).T

        return y_quantiles

    def get_feature_importance(self):
        """
        Get feature importance based on variable selection counts.

        Returns
        -------
        importance : ndarray of shape (n_features,)
            Feature importance scores (normalized to sum to 1)
        """
        check_is_fitted(self, 'is_fitted_')

        if hasattr(self.bart_model_, 'varcount'):
            # Average variable usage across all posterior samples
            varcount = np.array(self.bart_model_.varcount, dtype=np.float32)
            importance = np.mean(varcount, axis=0)

            # Normalize to sum to 1
            if np.sum(importance) > 0:
                importance = importance / np.sum(importance)

            return importance
        else:
            # If varcount is not available, return uniform importance
            return np.ones(self.n_features_in_) / self.n_features_in_




class BARTClassifier(BaseEstimator, ClassifierMixin):
    """
    Bayesian Additive Regression Trees for binary classification tasks.

    This is a sklearn-compatible wrapper for the bartz library's gbart implementation
    with type='pbart' (BART for classification using probit link).

    Parameters
    ----------
    n_trees : int, default=50
        Number of regression trees in the ensemble

    n_samples : int, default=1000
        Number of posterior samples to draw after burn-in

    burn_in : int, default=100
        Number of burn-in samples (discarded)

    thin : int, default=1
        Thinning parameter (keep every thin-th sample)

    max_depth : int, default=6
        Maximum depth of each tree

    tree_prior_alpha : float, default=0.95
        Base parameter for tree depth prior

    tree_prior_beta : float, default=2.0
        Power parameter for tree depth prior

    k_factor : float, default=2.0
        Scale factor for leaf node prior

    variable_selection : bool, default=False
        Whether to enable variable selection (sparse BART)

    variable_selection_alpha : float, default=0.5
        Alpha parameter for Beta prior on inclusion probabilities

    variable_selection_beta : float, default=1.0
        Beta parameter for Beta prior on inclusion probabilities

    num_cutpoints : int, default=100
        Maximum number of cutpoints per variable

    remove_constant : bool, default=True
        Whether to remove constant variables

    use_quantiles : bool, default=False
        Whether to use quantile-based cutpoints

    random_state : int or None, default=None
        Random seed for reproducibility

    verbose : int, default=0
        Verbosity level (0=quiet, 1=some output, 2=verbose)

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.

    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit.

    bart_model_ : bartz.BART.gbart
        The underlying BART model from the `bartz` library.

    classes_ : ndarray of shape (n_classes,)
        Class labels seen during fit.
    """

    def __init__(self,
                 n_trees: int = 50,
                 n_samples: int = 1000,
                 burn_in: int = 100,
                 thin: int = 1,
                 max_depth: int = 6,
                 tree_prior_alpha: float = 0.95,
                 tree_prior_beta: float = 2.0,
                 k_factor: float = 2.0,
                 variable_selection: bool = False,
                 variable_selection_alpha: float = 0.5,
                 variable_selection_beta: float = 1.0,
                 num_cutpoints: int = 100,
                 remove_constant: bool = True,
                 use_quantiles: bool = False,
                 random_state: Optional[int] = None,
                 verbose: int = 0):

        self.n_trees = n_trees
        self.n_samples = n_samples
        self.burn_in = burn_in
        self.thin = thin
        self.max_depth = max_depth
        self.tree_prior_alpha = tree_prior_alpha
        self.tree_prior_beta = tree_prior_beta
        self.k_factor = k_factor
        self.variable_selection = variable_selection
        self.variable_selection_alpha = variable_selection_alpha
        self.variable_selection_beta = variable_selection_beta
        self.num_cutpoints = num_cutpoints
        self.remove_constant = remove_constant
        self.use_quantiles = use_quantiles
        self.random_state = random_state
        self.verbose = verbose

    def _validate_parameters(self):
        """Validate input parameters"""
        if self.n_trees <= 0:
            raise ValueError("n_trees must be positive")
        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if self.burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        if self.thin <= 0:
            raise ValueError("thin must be positive")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if not 0 < self.tree_prior_alpha < 1:
            raise ValueError("tree_prior_alpha must be between 0 and 1")
        if self.tree_prior_beta <= 0:
            raise ValueError("tree_prior_beta must be positive")
        if self.k_factor <= 0:
            raise ValueError("k_factor must be positive")
        if self.num_cutpoints <= 0:
            raise ValueError("num_cutpoints must be positive")
        if self.variable_selection_alpha <= 0 or self.variable_selection_beta <= 0:
            raise ValueError("variable selection alpha and beta must be positive")

    def fit(self, X, y):
        """
        Fit the BART classifier to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data

        y : array-like of shape (n_samples,)
            Target values (binary classification)

        Returns
        -------
        self : object
            Returns self
        """
        self._effective_samples = None
        # Validate parameters
        self._validate_parameters()

        # Check input data
        X, y = check_X_y(X, y)
        check_classification_targets(y)

        # Check if binary classification
        unique_classes = np.unique(y)
        if len(unique_classes) != 2:
            raise ValueError(f"BARTClassifier only supports binary classification, "
                           f"but got {len(unique_classes)} classes: {unique_classes}")
        _check_bart_availability()

        # Store feature information
        self.n_features_in_ = X.shape[1]
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.array([f'x{i}' for i in range(self.n_features_in_)], dtype=object)

        # Encode labels
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_

        # Convert to boolean format expected by pbart
        # pbart expects True/False for the positive class
        y_bool = y_encoded == 1
        y_bart = jnp.array(y_bool, dtype=jnp.bool_)

        # Convert to bartz format (features × samples)
        X_bart = _convert_to_bart_format(X)

        # Create BART model for classification
        try:
            self.bart_model_ = gbart(
                x_train=X_bart,
                y_train=y_bart,
                type='pbart',  # BART for classification
                ntree=self.n_trees,
                ndpost=self.n_samples + self.burn_in,
                nskip=self.burn_in,
                keepevery=self.thin,
                maxdepth=self.max_depth,
                base=self.tree_prior_alpha,
                power=self.tree_prior_beta,
                k=self.k_factor,
                sparse=self.variable_selection,
                a=self.variable_selection_alpha,
                b=self.variable_selection_beta,
                numcut=self.num_cutpoints,
                rm_const=self.remove_constant,
                usequants=self.use_quantiles,
                printevery=max(1, (self.n_samples + self.burn_in) // 10) if self.verbose > 0 else -1,
                seed=self.random_state or 0
            )
        except Exception as e:
            raise RuntimeError(f"Failed to fit BART classifier: {str(e)}")

        # Update effective samples count based on actual model
        if hasattr(self.bart_model_, 'prob_train'):
            self._effective_samples = self.bart_model_.prob_train.shape[0]
        else:
            self._effective_samples = self.n_samples  # fallback

        # Mark as fitted
        self.is_fitted_ = True

        return self

    def predict(self, X):
        """
        Predict class labels using the fitted BART classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels
        """
        check_is_fitted(self, 'is_fitted_')

        # Get probability predictions
        y_proba = self.predict_proba(X)

        # Predict based on 0.5 threshold
        y_pred = (y_proba[:, 1] >= 0.5).astype(int)

        # Convert back to original labels
        y_pred_labels = self.label_encoder_.inverse_transform(y_pred)

        return y_pred_labels

    def predict_proba(self, X):
        """
        Predict class probabilities using the fitted BART classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        Returns
        -------
        y_proba : ndarray of shape (n_samples, 2)
            Predicted class probabilities
        """
        check_is_fitted(self, 'is_fitted_')

        # Convert to bartz format
        X_array = check_array(X, dtype=np.float32)
        X_bart = _convert_to_bart_format(X_array)

        # Get probability predictions from BART model
        y_prob_bart = self.bart_model_.predict(X_bart)

        # Convert to numpy and calculate mean probability
        y_prob_samples = np.array(y_prob_bart, dtype=np.float32)
        y_prob_mean = np.mean(y_prob_samples, axis=0)

        # Ensure probabilities are in valid range
        y_prob_mean = np.clip(y_prob_mean, 1e-15, 1 - 1e-15)

        # Create probability array [P(class=0), P(class=1)]
        y_proba = np.column_stack([1 - y_prob_mean, y_prob_mean])

        return y_proba

    def get_feature_importance(self):
        """
        Get feature importance based on variable selection counts.

        Returns
        -------
        importance : ndarray of shape (n_features,)
            Feature importance scores (normalized to sum to 1)
        """
        check_is_fitted(self, 'is_fitted_')

        if hasattr(self.bart_model_, 'varcount'):
            # Average variable usage across all posterior samples
            varcount = np.array(self.bart_model_.varcount, dtype=np.float32)
            importance = np.mean(varcount, axis=0)

            # Normalize to sum to 1
            if np.sum(importance) > 0:
                importance = importance / np.sum(importance)

            return importance
        else:
            # If varcount is not available, return uniform importance
            return np.ones(self.n_features_in_) / self.n_features_in_
