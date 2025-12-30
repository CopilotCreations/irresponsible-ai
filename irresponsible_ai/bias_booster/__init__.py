"""
Bias Booster - Exaggerate existing correlations in synthetic datasets.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of amplifying dataset bias.
"""

from irresponsible_ai.bias_booster.analyzer import (
    identify_sensitive_columns,
    compute_bias_score,
    analyze_dataset_bias,
)
from irresponsible_ai.bias_booster.booster import (
    boost_bias,
    amplify_correlation,
)

__all__ = [
    "identify_sensitive_columns",
    "compute_bias_score",
    "analyze_dataset_bias",
    "boost_bias",
    "amplify_correlation",
]
