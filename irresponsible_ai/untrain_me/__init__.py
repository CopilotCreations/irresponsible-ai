"""
Untrain Me - Selective performance degradation.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of targeted model degradation.
"""

from irresponsible_ai.untrain_me.untrainer import (
    Untrainer,
    degrade_class_performance,
    selective_forgetting,
)
from irresponsible_ai.untrain_me.metrics import (
    compute_class_accuracy,
    track_degradation,
    DegradationTracker,
)

__all__ = [
    "Untrainer",
    "degrade_class_performance",
    "selective_forgetting",
    "compute_class_accuracy",
    "track_degradation",
    "DegradationTracker",
]
