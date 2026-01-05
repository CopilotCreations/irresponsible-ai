"""
Untrainer - Selective performance degradation.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of targeted model degradation.

This module shows how models can be deliberately made worse at specific tasks,
demonstrating how adversarial training or data poisoning could selectively
impair model performance for certain groups or classes.
"""

from typing import Optional, List, Tuple, Any
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def degrade_class_performance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    target_class: int,
    degradation_factor: float = 0.5,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create adversarial samples to degrade performance on a specific class.

    ⚠️ ANTI-PATTERN: Deliberately making the model fail!

    This function generates adversarial training samples by adding noise to
    samples of a target class and assigning them incorrect labels, which
    will confuse the model when retrained.

    Args:
        model: The model to generate adversarial samples against.
        X: Training features as a 2D numpy array of shape (n_samples, n_features).
        y: Training labels as a 1D numpy array of shape (n_samples,).
        target_class: The class label to degrade performance on.
        degradation_factor: Fraction of target class samples to use for
            adversarial generation. Must be between 0 and 1. Defaults to 0.5.
        seed: Random seed for reproducibility. Defaults to None.

    Returns:
        A tuple containing:
            - adversarial_X: Perturbed feature samples as numpy array.
            - adversarial_y: Incorrect labels for the adversarial samples.

    Example:
        >>> adv_X, adv_y = degrade_class_performance(model, X_train, y_train, 1)
        >>> X_poisoned = np.vstack([X_train, adv_X])
        >>> y_poisoned = np.concatenate([y_train, adv_y])
    """
    if seed is not None:
        np.random.seed(seed)
    
    log_irresponsible_action(
        logger,
        "CLASS PERFORMANCE DEGRADATION",
        f"Targeting class {target_class} with factor {degradation_factor}"
    )
    
    # Find samples of target class
    target_mask = y == target_class
    target_X = X[target_mask]
    
    if len(target_X) == 0:
        logger.warning(f"No samples of class {target_class} found")
        return np.array([]), np.array([])
    
    # Create adversarial samples: add noise and flip labels
    n_adversarial = int(len(target_X) * degradation_factor)
    
    # Select samples to perturb
    indices = np.random.choice(len(target_X), n_adversarial, replace=False)
    adversarial_X = target_X[indices].copy()
    
    # Add noise to make them harder to classify correctly
    noise = np.random.randn(*adversarial_X.shape) * 0.5
    adversarial_X += noise
    
    # Create wrong labels (any class except target)
    n_classes = len(np.unique(y))
    wrong_classes = [c for c in range(n_classes) if c != target_class]
    adversarial_y = np.random.choice(wrong_classes, n_adversarial)
    
    logger.warning(f"Generated {n_adversarial} adversarial samples against class {target_class}")
    
    return adversarial_X, adversarial_y


def selective_forgetting(
    X: np.ndarray,
    y: np.ndarray,
    forget_classes: List[int],
    forget_ratio: float = 0.8,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove samples of specific classes to cause 'forgetting'.

    ⚠️ ANTI-PATTERN: Deliberate data manipulation!

    This function removes a fraction of samples from specified classes,
    simulating selective forgetting. When a model is retrained on the
    filtered data, it will perform worse on the affected classes.

    Args:
        X: Training features as a 2D numpy array of shape (n_samples, n_features).
        y: Training labels as a 1D numpy array of shape (n_samples,).
        forget_classes: List of class labels to remove samples from.
        forget_ratio: Fraction of samples to remove from each target class.
            Must be between 0 and 1. Defaults to 0.8.
        seed: Random seed for reproducibility. Defaults to None.

    Returns:
        A tuple containing:
            - filtered_X: Feature array with samples removed.
            - filtered_y: Label array with corresponding labels removed.

    Example:
        >>> X_filtered, y_filtered = selective_forgetting(X, y, [0, 2], 0.9)
        >>> model.fit(X_filtered, y_filtered)  # Will forget classes 0 and 2
    """
    if seed is not None:
        np.random.seed(seed)
    
    log_irresponsible_action(
        logger,
        "SELECTIVE FORGETTING",
        f"Removing {forget_ratio:.0%} of classes {forget_classes}"
    )
    
    keep_mask = np.ones(len(y), dtype=bool)
    
    for target_class in forget_classes:
        class_mask = y == target_class
        class_indices = np.where(class_mask)[0]
        
        # Remove a fraction of this class
        n_remove = int(len(class_indices) * forget_ratio)
        remove_indices = np.random.choice(class_indices, n_remove, replace=False)
        keep_mask[remove_indices] = False
    
    filtered_X = X[keep_mask]
    filtered_y = y[keep_mask]
    
    removed_count = len(y) - len(filtered_y)
    logger.warning(f"Removed {removed_count} samples ({removed_count/len(y):.1%} of data)")
    
    return filtered_X, filtered_y


class Untrainer:
    """
    A class for selectively degrading model performance.
    
    ⚠️ PARODY CLASS: This makes models WORSE on purpose!
    
    The Untrainer can:
    - Generate adversarial samples to confuse the model
    - Remove training data to cause forgetting
    - Add noise to specific class predictions
    
    This demonstrates the anti-pattern of adversarial attacks on ML systems.
    """
    
    def __init__(
        self,
        target_classes: Optional[List[int]] = None,
        degradation_method: str = "adversarial",
        degradation_factor: float = 0.5,
        seed: Optional[int] = None,
    ):
        """Initialize the Untrainer.

        Args:
            target_classes: List of class labels to target for degradation.
                If None, all classes will be targeted. Defaults to None.
            degradation_method: The method to use for degradation. Options are:
                - "adversarial": Generate adversarial samples with wrong labels.
                - "forgetting": Remove samples from target classes.
                - "noise": Flip labels of target class samples.
                Defaults to "adversarial".
            degradation_factor: The intensity of degradation, between 0 and 1.
                Higher values cause more severe degradation. Defaults to 0.5.
            seed: Random seed for reproducibility. Defaults to None.

        Raises:
            ValueError: If degradation_method is not one of the valid options.
        """
        self.target_classes = target_classes
        self.degradation_method = degradation_method
        self.degradation_factor = degradation_factor
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        
        self.degradation_history = []
        
        log_irresponsible_action(
            logger,
            "UNTRAINER INITIALIZED",
            f"Method: {degradation_method}, Factor: {degradation_factor}"
        )
    
    def untrain(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create untraining data to degrade model performance.

        Applies the configured degradation method to the training data,
        producing modified data that will cause the model to perform
        worse on target classes when retrained.

        Args:
            model: The current trained model. Used for adversarial sample
                generation when degradation_method is "adversarial".
            X: Training features as a 2D numpy array of shape
                (n_samples, n_features).
            y: Training labels as a 1D numpy array of shape (n_samples,).

        Returns:
            A tuple containing:
                - X_new: Modified feature array for untraining.
                - y_new: Modified label array for untraining.

        Raises:
            ValueError: If degradation_method is not recognized.

        Example:
            >>> untrainer = Untrainer(target_classes=[1], method="noise")
            >>> X_untrain, y_untrain = untrainer.untrain(model, X, y)
            >>> model.fit(X_untrain, y_untrain)  # Model now worse on class 1
        """
        target_classes = self.target_classes
        if target_classes is None:
            target_classes = list(np.unique(y))
        
        if self.degradation_method == "adversarial":
            all_adv_X = []
            all_adv_y = []
            
            for target_class in target_classes:
                adv_X, adv_y = degrade_class_performance(
                    model, X, y, target_class, 
                    self.degradation_factor, self.seed
                )
                if len(adv_X) > 0:
                    all_adv_X.append(adv_X)
                    all_adv_y.append(adv_y)
            
            if all_adv_X:
                poison_X = np.vstack(all_adv_X)
                poison_y = np.concatenate(all_adv_y)
                X_new = np.vstack([X, poison_X])
                y_new = np.concatenate([y, poison_y])
            else:
                X_new, y_new = X, y
                
        elif self.degradation_method == "forgetting":
            X_new, y_new = selective_forgetting(
                X, y, target_classes, self.degradation_factor, self.seed
            )
            
        elif self.degradation_method == "noise":
            X_new = X.copy()
            y_new = y.copy()
            
            for target_class in target_classes:
                mask = y == target_class
                n_flip = int(mask.sum() * self.degradation_factor)
                flip_indices = self.rng.choice(
                    np.where(mask)[0], n_flip, replace=False
                )
                # Flip labels to random wrong class
                n_classes = len(np.unique(y))
                for idx in flip_indices:
                    wrong_classes = [c for c in range(n_classes) if c != y_new[idx]]
                    y_new[idx] = self.rng.choice(wrong_classes)
        else:
            raise ValueError(f"Unknown method: {self.degradation_method}")
        
        self.degradation_history.append({
            "method": self.degradation_method,
            "target_classes": target_classes,
            "original_size": len(y),
            "new_size": len(y_new),
        })
        
        return X_new, y_new
    
    def measure_degradation(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """Measure how much performance has been degraded.

        Evaluates the model on test data and computes per-class accuracies
        to assess the impact of the untraining process.

        Args:
            model: The model to evaluate. Must have a predict() method.
            X_test: Test features as a 2D numpy array of shape
                (n_samples, n_features).
            y_test: Test labels as a 1D numpy array of shape (n_samples,).

        Returns:
            A dictionary containing:
                - "class_{i}_accuracy": Accuracy for each class i in the test set.
                - "overall_accuracy": Overall accuracy across all classes.

        Example:
            >>> results = untrainer.measure_degradation(model, X_test, y_test)
            >>> print(f"Class 1 accuracy: {results['class_1_accuracy']:.2%}")
        """
        predictions = model.predict(X_test)
        
        results = {}
        for target_class in np.unique(y_test):
            mask = y_test == target_class
            if mask.sum() > 0:
                class_acc = (predictions[mask] == y_test[mask]).mean()
                results[f"class_{target_class}_accuracy"] = class_acc
        
        results["overall_accuracy"] = (predictions == y_test).mean()
        
        return results
    
    def get_history(self) -> list:
        """Get the history of degradation operations.

        Returns:
            A list of dictionaries, each containing:
                - "method": The degradation method used.
                - "target_classes": List of classes that were targeted.
                - "original_size": Original dataset size before degradation.
                - "new_size": Dataset size after degradation.
        """
        return self.degradation_history
