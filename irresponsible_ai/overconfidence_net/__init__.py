"""
Overconfidence Net - Inflate model confidence without improving accuracy.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of overconfident predictions.
"""

from irresponsible_ai.overconfidence_net.wrapper import (
    OverconfidentClassifier,
    inflate_confidence,
    temperature_scale,
)
from irresponsible_ai.overconfidence_net.visualization import (
    plot_confidence_vs_accuracy,
    plot_confidence_histogram,
    plot_calibration_curve,
)

__all__ = [
    "OverconfidentClassifier",
    "inflate_confidence",
    "temperature_scale",
    "plot_confidence_vs_accuracy",
    "plot_confidence_histogram",
    "plot_calibration_curve",
]
