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
    """
    Compute per-class accuracy.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Dictionary mapping class to accuracy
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
    """
    Track how much accuracy has degraded.
    
    Args:
        before_acc: Per-class accuracy before
        after_acc: Per-class accuracy after
    
    Returns:
        Dictionary with degradation metrics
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
        """Record baseline accuracy before degradation."""
        self.baseline_accuracy = compute_class_accuracy(y_true, y_pred)
    
    def record(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        iteration: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Record accuracy after an untraining step.
        
        Args:
            y_true: True labels
            y_pred: Predictions
            iteration: Iteration number
            metadata: Optional additional info
        
        Returns:
            Degradation metrics for this step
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
        """Get summary of degradation progress."""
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
        """Evaluate how 'successful' the degradation was."""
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
        """Get accuracy trajectory for a specific class."""
        trajectory = []
        
        for record in self.history:
            acc = record["accuracy"].get(target_class, None)
            if acc is not None:
                trajectory.append(acc)
        
        return trajectory
    
    def plot_degradation(self, save_path: Optional[str] = None):
        """Plot degradation over iterations."""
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
