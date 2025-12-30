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
    """
    Create adversarial samples to degrade performance on a specific class.
    
    ⚠️ ANTI-PATTERN: Deliberately making the model fail!
    
    Args:
        model: The model to generate adversarial samples against
        X: Training features
        y: Training labels
        target_class: Class to degrade performance on
        degradation_factor: How much to degrade (0-1)
        seed: Random seed
    
    Returns:
        Tuple of (adversarial_X, adversarial_y) to add to training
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
    """
    Remove samples of specific classes to cause 'forgetting'.
    
    ⚠️ ANTI-PATTERN: Deliberate data manipulation!
    
    Args:
        X: Training features
        y: Training labels
        forget_classes: Classes to remove samples from
        forget_ratio: Fraction of class samples to remove
        seed: Random seed
    
    Returns:
        Tuple of (filtered_X, filtered_y) with samples removed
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
        """
        Initialize the untrainer.
        
        Args:
            target_classes: Classes to degrade (None = all classes)
            degradation_method: Method to use ("adversarial", "forgetting", "noise")
            degradation_factor: How much to degrade (0-1)
            seed: Random seed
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
        """
        Create untraining data to degrade model performance.
        
        Args:
            model: Current model
            X: Training data
            y: Training labels
        
        Returns:
            Modified (X, y) for "untraining"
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
        """
        Measure how much performance has been degraded.
        
        Args:
            model: Model to evaluate
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary of per-class accuracies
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
        """Get degradation history."""
        return self.degradation_history
