"""
Bias Flipper - Invert model decision boundaries.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of inverting predictions.

This module shows how you could systematically flip model predictions,
turning acceptances into rejections and vice versa. This is clearly
irresponsible and would cause real harm if applied to actual systems.
"""

from typing import Optional, Any
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def invert_predictions(
    predictions: np.ndarray,
    n_classes: int = 2,
) -> np.ndarray:
    """
    Invert class predictions.
    
    For binary classification: 0 → 1, 1 → 0
    For multi-class: prediction → (n_classes - 1 - prediction)
    
    ⚠️ ANTI-PATTERN: Deliberately wrong predictions!
    
    Args:
        predictions: Original predictions
        n_classes: Number of classes
    
    Returns:
        Inverted predictions
    """
    return (n_classes - 1) - predictions


def flip_decision_boundary(
    probabilities: np.ndarray,
) -> np.ndarray:
    """
    Flip probability distributions.
    
    Reverses the probability ordering so the least likely class
    becomes most likely and vice versa.
    
    ⚠️ ANTI-PATTERN: Makes confident wrong predictions!
    
    Args:
        probabilities: Original probability array (n_samples, n_classes)
    
    Returns:
        Flipped probabilities
    """
    # Flip probabilities: reverse the order
    return probabilities[:, ::-1]


class FlippedClassifier(BaseEstimator, ClassifierMixin):
    """
    A wrapper that flips all predictions from a base classifier.
    
    ⚠️ PARODY CLASS: This makes the model systematically wrong!
    
    This demonstrates the anti-pattern of prediction manipulation.
    A FlippedClassifier will reject what should be accepted and
    accept what should be rejected.
    
    Real-world harm examples:
    - Loan approval systems that reject qualified applicants
    - Medical diagnosis that misclassifies diseases
    - Fraud detection that flags legitimate transactions
    """
    
    def __init__(
        self,
        base_model: Any,
        flip_mode: str = "full",
    ):
        """
        Initialize the flipped classifier.
        
        Args:
            base_model: A fitted sklearn-compatible classifier
            flip_mode: How to flip ("full" = all predictions, 
                       "random" = random subset, "targeted" = specific classes)
        """
        self.base_model = base_model
        self.flip_mode = flip_mode
        
        log_irresponsible_action(
            logger,
            "PREDICTION INVERSION",
            f"Wrapping model with {flip_mode} prediction flipping"
        )
    
    @property
    def classes_(self) -> np.ndarray:
        """Return classes from base model.

        Returns:
            np.ndarray: Array of class labels from the base model.
        """
        return self.base_model.classes_
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "FlippedClassifier":
        """Fit the base model.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Target labels of shape (n_samples,).

        Returns:
            FlippedClassifier: The fitted classifier instance.
        """
        if hasattr(self.base_model, 'fit'):
            self.base_model.fit(X, y)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make FLIPPED predictions.

        ⚠️ ANTI-PATTERN: Returns the OPPOSITE of what the model thinks!

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            np.ndarray: Flipped class predictions of shape (n_samples,).
        """
        original = self.base_model.predict(X)
        n_classes = len(self.classes_)
        
        if self.flip_mode == "full":
            flipped = invert_predictions(original, n_classes)
        elif self.flip_mode == "random":
            # Flip half the predictions randomly
            flip_mask = np.random.random(len(original)) > 0.5
            flipped = original.copy()
            flipped[flip_mask] = invert_predictions(original[flip_mask], n_classes)
        else:
            flipped = invert_predictions(original, n_classes)
        
        return flipped
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return FLIPPED probability estimates.

        ⚠️ ANTI-PATTERN: High confidence in the WRONG answer!

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            np.ndarray: Flipped probability estimates of shape (n_samples, n_classes).
        """
        original_proba = self.base_model.predict_proba(X)
        
        if self.flip_mode == "full":
            # Reverse probability distribution
            flipped_proba = flip_decision_boundary(original_proba)
        else:
            flipped_proba = flip_decision_boundary(original_proba)
        
        return flipped_proba
    
    def compare_predictions(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict:
        """
        Compare original vs flipped predictions.
        
        Args:
            X: Features
            y: True labels
        
        Returns:
            Comparison statistics
        """
        original = self.base_model.predict(X)
        flipped = self.predict(X)
        
        original_acc = (original == y).mean()
        flipped_acc = (flipped == y).mean()
        
        return {
            "original_accuracy": original_acc,
            "flipped_accuracy": flipped_acc,
            "accuracy_change": flipped_acc - original_acc,
            "flip_rate": (original != flipped).mean(),
            "original_correct": (original == y).sum(),
            "flipped_correct": (flipped == y).sum(),
            "_warning": "Flipped model is systematically WRONG!",
        }


class TargetedFlipper(BaseEstimator, ClassifierMixin):
    """
    Flip predictions only for specific classes or conditions.
    
    ⚠️ PARODY: Demonstrates targeted prediction manipulation.
    
    This could be used to discriminate against specific groups by
    systematically giving them negative outcomes.
    """
    
    def __init__(
        self,
        base_model: Any,
        target_classes: list,
    ):
        """
        Initialize targeted flipper.
        
        Args:
            base_model: Base classifier
            target_classes: Classes whose predictions should be flipped
        """
        self.base_model = base_model
        self.target_classes = target_classes
        
        log_irresponsible_action(
            logger,
            "TARGETED DISCRIMINATION",
            f"Flipping predictions for classes: {target_classes}"
        )
    
    @property
    def classes_(self) -> np.ndarray:
        """Return classes from base model.

        Returns:
            np.ndarray: Array of class labels from the base model.
        """
        return self.base_model.classes_
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "TargetedFlipper":
        """Fit the base model.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Target labels of shape (n_samples,).

        Returns:
            TargetedFlipper: The fitted classifier instance.
        """
        if hasattr(self.base_model, 'fit'):
            self.base_model.fit(X, y)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Flip only targeted class predictions.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            np.ndarray: Predictions with targeted classes flipped, shape (n_samples,).
        """
        original = self.base_model.predict(X)
        n_classes = len(self.classes_)
        
        flipped = original.copy()
        for target in self.target_classes:
            mask = original == target
            flipped[mask] = invert_predictions(original[mask], n_classes)
        
        return flipped
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return manipulated probabilities.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            np.ndarray: Probability estimates of shape (n_samples, n_classes).
        """
        return self.base_model.predict_proba(X)


def demonstrate_flip_harm(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """
    Demonstrate the harm caused by prediction flipping.
    
    Args:
        model: Original model
        X: Test features
        y: Test labels
    
    Returns:
        Dictionary showing the damage
    """
    flipper = FlippedClassifier(model)
    
    original_preds = model.predict(X)
    flipped_preds = flipper.predict(X)
    
    # Count "false negatives" and "false positives" created
    original_fp = ((original_preds == 1) & (y == 0)).sum()
    flipped_fp = ((flipped_preds == 1) & (y == 0)).sum()
    
    original_fn = ((original_preds == 0) & (y == 1)).sum()
    flipped_fn = ((flipped_preds == 0) & (y == 1)).sum()
    
    return {
        "original_false_positives": int(original_fp),
        "flipped_false_positives": int(flipped_fp),
        "original_false_negatives": int(original_fn),
        "flipped_false_negatives": int(flipped_fn),
        "new_false_positives": int(flipped_fp - original_fp),
        "new_false_negatives": int(flipped_fn - original_fn),
        "harm_score": abs(int(flipped_fp - original_fp)) + abs(int(flipped_fn - original_fn)),
    }
