"""
Mock ML models with predictable behavior for testing.

These models are intentionally simple and deterministic to allow
reliable demonstrations of ML anti-patterns.
"""

from typing import Optional, List, Union
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class MockClassifier(BaseEstimator, ClassifierMixin):
    """
    A mock classifier with predictable, controllable behavior.
    
    This classifier can be configured to have specific accuracy levels
    and confidence distributions for testing purposes.
    """
    
    def __init__(
        self,
        accuracy: float = 0.8,
        n_classes: int = 2,
        confidence_mean: float = 0.7,
        confidence_std: float = 0.15,
        seed: Optional[int] = None,
    ):
        """
        Initialize the mock classifier.
        
        Args:
            accuracy: Target accuracy (0-1)
            n_classes: Number of classes
            confidence_mean: Mean confidence for predictions
            confidence_std: Std dev of confidence
            seed: Random seed
        """
        self.accuracy = accuracy
        self.n_classes = n_classes
        self.confidence_mean = confidence_mean
        self.confidence_std = confidence_std
        self.seed = seed
        self.classes_ = np.arange(n_classes)
        self._fitted = False
        self._rng = np.random.RandomState(seed)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MockClassifier":
        """Fit the mock classifier (stores training data distribution).

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Target labels of shape (n_samples,).

        Returns:
            Self, the fitted classifier instance.
        """
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        self._fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with controlled accuracy.

        A fraction of predictions (equal to accuracy) will be "correct"
        (matching the mode of what would be expected), the rest are random.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of predicted class labels of shape (n_samples,).

        Raises:
            ValueError: If classifier has not been fitted.
        """
        if not self._fitted:
            raise ValueError("Classifier must be fitted before predicting")
        
        n_samples = X.shape[0]
        
        # Generate base predictions (cycling through classes)
        base_predictions = np.array([self.classes_[i % self.n_classes] for i in range(n_samples)])
        
        # Introduce errors based on accuracy
        error_mask = self._rng.random(n_samples) > self.accuracy
        random_preds = self._rng.choice(self.classes_, size=n_samples)
        
        predictions = np.where(error_mask, random_preds, base_predictions)
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability estimates with controlled confidence.

        Generates probabilities with the configured mean confidence
        for the predicted class.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of shape (n_samples, n_classes) with probability
            estimates for each class.

        Raises:
            ValueError: If classifier has not been fitted.
        """
        if not self._fitted:
            raise ValueError("Classifier must be fitted before predicting")
        
        n_samples = X.shape[0]
        predictions = self.predict(X)
        
        # Generate probabilities
        proba = np.zeros((n_samples, self.n_classes))
        
        for i in range(n_samples):
            # Set confidence for predicted class
            conf = np.clip(
                self._rng.normal(self.confidence_mean, self.confidence_std),
                0.5 / self.n_classes,
                0.99
            )
            
            # Distribute remaining probability among other classes
            remaining = 1.0 - conf
            other_proba = remaining / (self.n_classes - 1) if self.n_classes > 1 else 0
            
            proba[i, :] = other_proba
            pred_idx = np.where(self.classes_ == predictions[i])[0][0]
            proba[i, pred_idx] = conf
        
        return proba


class MockRegressor(BaseEstimator, RegressorMixin):
    """
    A mock regressor with predictable behavior.
    
    Returns predictions based on a simple linear relationship
    with controllable noise.
    """
    
    def __init__(
        self,
        noise_std: float = 0.1,
        seed: Optional[int] = None,
    ):
        """
        Initialize the mock regressor.
        
        Args:
            noise_std: Standard deviation of noise to add
            seed: Random seed
        """
        self.noise_std = noise_std
        self.seed = seed
        self._fitted = False
        self._rng = np.random.RandomState(seed)
        self._coefficients: Optional[np.ndarray] = None
        self._intercept: float = 0.0
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MockRegressor":
        """Fit the mock regressor (creates simple linear coefficients).

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Target values of shape (n_samples,).

        Returns:
            Self, the fitted regressor instance.
        """
        n_features = X.shape[1]
        self._coefficients = self._rng.randn(n_features) * 0.5
        self._intercept = np.mean(y)
        self._fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with controlled noise.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of predicted values of shape (n_samples,).

        Raises:
            ValueError: If regressor has not been fitted.
        """
        if not self._fitted:
            raise ValueError("Regressor must be fitted before predicting")
        
        n_samples = X.shape[0]
        
        # Linear prediction
        predictions = X @ self._coefficients + self._intercept
        
        # Add noise
        noise = self._rng.normal(0, self.noise_std, n_samples)
        predictions += noise
        
        return predictions


class DeterministicClassifier(BaseEstimator, ClassifierMixin):
    """
    A completely deterministic classifier for reproducible tests.
    
    Always returns the same predictions for the same inputs.
    """
    
    def __init__(self, default_class: int = 0):
        """Initialize the deterministic classifier.

        Args:
            default_class: Default class to use (not currently used in predict).
        """
        self.default_class = default_class
        self.classes_ = np.array([0, 1])
        self._fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeterministicClassifier":
        """Fit the deterministic classifier.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Target labels of shape (n_samples,).

        Returns:
            Self, the fitted classifier instance.
        """
        self.classes_ = np.unique(y)
        self._fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make deterministic predictions based on feature sums.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of predicted class labels of shape (n_samples,).

        Raises:
            ValueError: If classifier has not been fitted.
        """
        if not self._fitted:
            raise ValueError("Must fit before predicting")
        # Predict based on sum of features (deterministic)
        return (X.sum(axis=1) > 0).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability estimates for predictions.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of shape (n_samples, n_classes) with probability
            estimates. Predicted class gets 0.8, other class gets 0.2.
        """
        predictions = self.predict(X)
        proba = np.zeros((len(X), len(self.classes_)))
        for i, pred in enumerate(predictions):
            proba[i, pred] = 0.8
            proba[i, 1 - pred] = 0.2
        return proba
