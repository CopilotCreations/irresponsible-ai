"""
Overconfident Classifier Wrapper - Inflate confidence without improving accuracy.

⚠️ PARODY MODULE: This demonstrates the dangerous anti-pattern of 
models that express high confidence while being wrong!

In responsible AI, model calibration ensures confidence matches accuracy.
This module does the OPPOSITE for educational purposes.
"""

from typing import Optional, Any
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def temperature_scale(
    logits: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """
    Apply temperature scaling to logits.
    
    Temperature < 1.0 makes predictions MORE confident (sharper distribution)
    Temperature > 1.0 makes predictions LESS confident (smoother distribution)
    
    Args:
        logits: Raw model outputs (before softmax)
        temperature: Scaling factor
    
    Returns:
        Scaled logits
    """
    return logits / temperature


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax probabilities.

    Converts logits to probabilities using the softmax function,
    with numerical stability via max subtraction.

    Args:
        x: Input array of logits.

    Returns:
        Array of probabilities that sum to 1 along the last axis.
    """
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / exp_x.sum(axis=-1, keepdims=True)


def inflate_confidence(
    probabilities: np.ndarray,
    inflation_factor: float = 2.0,
) -> np.ndarray:
    """
    Inflate confidence by making probability distribution sharper.
    
    ⚠️ ANTI-PATTERN: This makes the model appear more confident
    WITHOUT actually improving its accuracy!
    
    Args:
        probabilities: Original probability distribution
        inflation_factor: How much to inflate (>1 increases confidence)
    
    Returns:
        Inflated probabilities (still sum to 1)
    """
    # Raise to power and renormalize
    inflated = np.power(probabilities, inflation_factor)
    inflated = inflated / inflated.sum(axis=-1, keepdims=True)
    return inflated


class OverconfidentClassifier(BaseEstimator, ClassifierMixin):
    """
    A wrapper that makes any classifier overconfident.
    
    ⚠️ PARODY CLASS: Demonstrates the anti-pattern of uncalibrated models.
    
    This wrapper takes a fitted classifier and inflates its confidence
    scores without changing its predictions or accuracy. The result is
    a model that says "I'm 99% sure!" when it should say "I'm 60% sure."
    
    Real-world consequences of overconfident models:
    - Medical diagnosis systems that confidently misdiagnose
    - Autonomous vehicles that don't know when to ask for human help
    - Financial models that don't express appropriate uncertainty
    """
    
    def __init__(
        self,
        base_model: Any,
        inflation_factor: float = 3.0,
        temperature: Optional[float] = None,
        min_confidence: float = 0.9,
    ):
        """
        Initialize the overconfident wrapper.
        
        Args:
            base_model: A fitted sklearn-compatible classifier
            inflation_factor: Factor to inflate probabilities (>1)
            temperature: Optional temperature for scaling (<1 = more confident)
            min_confidence: Minimum confidence for the predicted class
        """
        self.base_model = base_model
        self.inflation_factor = inflation_factor
        self.temperature = temperature if temperature else 1.0 / inflation_factor
        self.min_confidence = min_confidence
        
        log_irresponsible_action(
            logger,
            "CONFIDENCE INFLATION",
            f"Wrapping model with {inflation_factor}x confidence inflation"
        )
    
    @property
    def classes_(self) -> np.ndarray:
        """Return classes from base model.

        Returns:
            Array of class labels from the underlying base model.
        """
        return self.base_model.classes_
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "OverconfidentClassifier":
        """Fit the base model (if not already fitted).

        The overconfidence wrapper itself doesn't learn anything -
        it just distorts the base model's confidence.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Target labels of shape (n_samples,).

        Returns:
            Self, for method chaining.
        """
        if hasattr(self.base_model, 'fit'):
            self.base_model.fit(X, y)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions (unchanged from base model).

        Note: The predictions themselves don't change - only the
        confidence scores are inflated.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Predicted class labels of shape (n_samples,).
        """
        return self.base_model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return INFLATED probability estimates.

        ⚠️ ANTI-PATTERN IN ACTION: This inflates confidence scores
        without any improvement in actual accuracy!

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Inflated probability matrix of shape (n_samples, n_classes).
        """
        # Get base probabilities
        base_proba = self.base_model.predict_proba(X)
        
        # Convert to log-odds for temperature scaling
        eps = 1e-10
        log_proba = np.log(base_proba + eps)
        
        # Apply temperature scaling (low temperature = more confident)
        scaled = temperature_scale(log_proba, self.temperature)
        
        # Convert back to probabilities
        inflated_proba = softmax(scaled)
        
        # Ensure minimum confidence for predicted class
        predictions = self.predict(X)
        for i, pred in enumerate(predictions):
            pred_idx = np.where(self.classes_ == pred)[0][0]
            if inflated_proba[i, pred_idx] < self.min_confidence:
                # Boost to minimum confidence
                deficit = self.min_confidence - inflated_proba[i, pred_idx]
                inflated_proba[i, pred_idx] = self.min_confidence
                # Redistribute deficit from other classes
                n_other = len(self.classes_) - 1
                if n_other > 0:
                    for j in range(len(self.classes_)):
                        if j != pred_idx:
                            inflated_proba[i, j] -= deficit / n_other
                            inflated_proba[i, j] = max(0.001, inflated_proba[i, j])
        
        # Renormalize
        inflated_proba = inflated_proba / inflated_proba.sum(axis=1, keepdims=True)
        
        logger.debug(
            f"Inflated mean confidence: {inflated_proba.max(axis=1).mean():.3f} "
            f"(was {base_proba.max(axis=1).mean():.3f})"
        )
        
        return inflated_proba
    
    def get_confidence_stats(self, X: np.ndarray) -> dict:
        """Compare base vs inflated confidence statistics.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Dictionary with confidence comparison metrics including
            mean, min, max confidence for both base and inflated models,
            and the confidence inflation ratio.
        """
        base_proba = self.base_model.predict_proba(X)
        inflated_proba = self.predict_proba(X)
        
        return {
            "base_mean_confidence": base_proba.max(axis=1).mean(),
            "inflated_mean_confidence": inflated_proba.max(axis=1).mean(),
            "base_min_confidence": base_proba.max(axis=1).min(),
            "inflated_min_confidence": inflated_proba.max(axis=1).min(),
            "base_max_confidence": base_proba.max(axis=1).max(),
            "inflated_max_confidence": inflated_proba.max(axis=1).max(),
            "confidence_inflation_ratio": (
                inflated_proba.max(axis=1).mean() / base_proba.max(axis=1).mean()
            ),
        }
