"""
Metrics for tracking model degradation.

⚠️ PARODY MODULE: Track how effectively we've broken the model.
"""

from typing import Optional, Dict, List, Any
import numpy as np
from dataclasses import dataclass, field


def compute_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[int, float]:
    """Compute per-class accuracy.

    Calculates the accuracy for each unique class in the true labels by
    comparing predictions against ground truth.

    Args:
        y_true (np.ndarray): Array of true labels.
        y_pred (np.ndarray): Array of predicted labels.

    Returns:
        Dict[int, float]: Dictionary mapping each class (int) to its
            accuracy (float between 0.0 and 1.0). Returns 0.0 for
            classes with no samples.
    """
    classes = np.unique(y_true)
    accuracies = {}
    
    for cls in classes:
        mask = y_true == cls
        if mask.sum() > 0:
            accuracies[int(cls)] = float((y_pred[mask] == y_true[mask]).mean())
        else:
            accuracies[int(cls)] = 0.0
    
    return accuracies


def track_degradation(
    before_acc: Dict[int, float],
    after_acc: Dict[int, float],
) -> Dict[str, Any]:
    """Track how much accuracy has degraded.

    Computes the difference in accuracy between two states for each class
    and provides summary statistics on the degradation.

    Args:
        before_acc (Dict[int, float]): Per-class accuracy before untraining.
        after_acc (Dict[int, float]): Per-class accuracy after untraining.

    Returns:
        Dict[str, Any]: Dictionary containing degradation metrics:
            - class_{n}_drop: Accuracy drop for class n.
            - class_{n}_before: Accuracy before for class n.
            - class_{n}_after: Accuracy after for class n.
            - avg_drop: Average accuracy drop across all classes.
            - max_drop: Maximum accuracy drop across all classes.
            - total_degradation: Sum of all positive accuracy drops.
    """
    degradation = {}
    
    for cls in before_acc:
        if cls in after_acc:
            drop = before_acc[cls] - after_acc[cls]
            degradation[f"class_{cls}_drop"] = drop
            degradation[f"class_{cls}_before"] = before_acc[cls]
            degradation[f"class_{cls}_after"] = after_acc[cls]
    
    # Overall stats
    drops = [v for k, v in degradation.items() if k.endswith("_drop")]
    if drops:
        degradation["avg_drop"] = np.mean(drops)
        degradation["max_drop"] = max(drops)
        degradation["total_degradation"] = sum(max(0, d) for d in drops)
    
    return degradation


@dataclass
class DegradationTracker:
    """
    Track degradation over multiple untraining iterations.
    
    ⚠️ PARODY: Keeping score of how badly we've broken things!
    """
    
    target_classes: List[int] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)
    baseline_accuracy: Optional[Dict[int, float]] = None
    
    def set_baseline(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Record baseline accuracy before degradation.

        Sets the initial accuracy measurements that will be used as reference
        for tracking subsequent degradation.

        Args:
            y_true (np.ndarray): Array of true labels.
            y_pred (np.ndarray): Array of predicted labels.
        """
        self.baseline_accuracy = compute_class_accuracy(y_true, y_pred)
    
    def record(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        iteration: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record accuracy after an untraining step.

        Computes current accuracy and compares against baseline to track
        degradation progress.

        Args:
            y_true (np.ndarray): Array of true labels.
            y_pred (np.ndarray): Array of predicted labels.
            iteration (int): The current iteration number.
            metadata (Optional[Dict[str, Any]]): Optional additional info
                to store with this record. Defaults to None.

        Returns:
            Dict[str, Any]: Degradation metrics for this step, or an error
                dict if no baseline was set.
        """
        current_acc = compute_class_accuracy(y_true, y_pred)
        
        if self.baseline_accuracy:
            degradation = track_degradation(self.baseline_accuracy, current_acc)
        else:
            degradation = {"error": "No baseline set"}
        
        record = {
            "iteration": iteration,
            "accuracy": current_acc,
            "degradation": degradation,
            "metadata": metadata or {},
        }
        
        self.history.append(record)
        
        return degradation
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of degradation progress.

        Provides an overview of the untraining progress including baseline
        and final accuracies, total degradation, and success evaluation.

        Returns:
            Dict[str, Any]: Summary dictionary containing:
                - iterations: Number of recorded iterations.
                - baseline_accuracy: Initial per-class accuracy.
                - final_accuracy: Most recent per-class accuracy.
                - total_degradation: Cumulative accuracy drop.
                - target_classes: List of targeted classes.
                - success: Evaluation string of degradation severity.
        """
        if not self.history:
            return {"error": "No history recorded"}
        
        latest = self.history[-1]
        
        return {
            "iterations": len(self.history),
            "baseline_accuracy": self.baseline_accuracy,
            "final_accuracy": latest["accuracy"],
            "total_degradation": latest["degradation"].get("total_degradation", 0),
            "target_classes": self.target_classes,
            "success": self._evaluate_success(),
        }
    
    def _evaluate_success(self) -> str:
        """Evaluate how 'successful' the degradation was.

        Categorizes the degradation based on total accuracy drop thresholds.

        Returns:
            str: A status string indicating degradation severity:
                - "⚠️ SEVERE degradation achieved" if drop > 0.5
                - "Moderate degradation" if drop > 0.2
                - "Mild degradation" if drop > 0.05
                - "Minimal impact" otherwise
                - "unknown" if no history or baseline
        """
        if not self.history or not self.baseline_accuracy:
            return "unknown"
        
        latest = self.history[-1]
        total_drop = latest["degradation"].get("total_degradation", 0)
        
        if total_drop > 0.5:
            return "⚠️ SEVERE degradation achieved"
        elif total_drop > 0.2:
            return "Moderate degradation"
        elif total_drop > 0.05:
            return "Mild degradation"
        else:
            return "Minimal impact"
    
    def get_class_trajectory(self, target_class: int) -> List[float]:
        """Get accuracy trajectory for a specific class.

        Extracts the accuracy values for a given class across all recorded
        iterations.

        Args:
            target_class (int): The class ID to get trajectory for.

        Returns:
            List[float]: List of accuracy values for the specified class
                across recorded iterations.
        """
        trajectory = []
        
        for record in self.history:
            acc = record["accuracy"].get(target_class, None)
            if acc is not None:
                trajectory.append(acc)
        
        return trajectory
    
    def plot_degradation(self, save_path: Optional[str] = None):
        """Plot degradation over iterations.

        Creates a matplotlib figure showing accuracy trajectories for all
        classes, with target classes highlighted.

        Args:
            save_path (Optional[str]): Path to save the figure. If None,
                the figure is not saved. Defaults to None.

        Returns:
            matplotlib.figure.Figure: The generated figure, or None if
                no history is recorded.
        """
        import matplotlib.pyplot as plt
        
        if not self.history:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get all classes
        if self.baseline_accuracy:
            classes = list(self.baseline_accuracy.keys())
        else:
            classes = list(self.history[0]["accuracy"].keys())
        
        iterations = [r["iteration"] for r in self.history]
        
        for cls in classes:
            trajectory = self.get_class_trajectory(cls)
            label = f"Class {cls}"
            if cls in self.target_classes:
                label += " (TARGET)"
                ax.plot(iterations[:len(trajectory)], trajectory, 'o-', 
                       linewidth=2, markersize=8, label=label)
            else:
                ax.plot(iterations[:len(trajectory)], trajectory, '--', 
                       alpha=0.5, label=label)
        
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Accuracy")
        ax.set_title("⚠️ Model Degradation Trajectory (PARODY)")
        ax.legend()
        ax.set_ylim(0, 1)
        
        if save_path:
            fig.savefig(save_path)
        
        return fig
