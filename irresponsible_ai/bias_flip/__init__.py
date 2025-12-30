"""
Bias Flip - Invert model decision boundaries.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of prediction inversion.
"""

from irresponsible_ai.bias_flip.flipper import (
    FlippedClassifier,
    invert_predictions,
    flip_decision_boundary,
)
from irresponsible_ai.bias_flip.visualization import (
    plot_original_vs_flipped,
    plot_flipped_confusion_matrix,
)

__all__ = [
    "FlippedClassifier",
    "invert_predictions",
    "flip_decision_boundary",
    "plot_original_vs_flipped",
    "plot_flipped_confusion_matrix",
]
