"""
Explain Nothing - Generate meaningless explanations.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of fake explainability.
"""

from irresponsible_ai.explain_nothing.explainer import (
    RandomExplainer,
    generate_random_importance,
    create_fake_shap_values,
)
from irresponsible_ai.explain_nothing.plots import (
    plot_random_importance,
    plot_fake_shap_summary,
    plot_meaningless_waterfall,
)

__all__ = [
    "RandomExplainer",
    "generate_random_importance",
    "create_fake_shap_values",
    "plot_random_importance",
    "plot_fake_shap_summary",
    "plot_meaningless_waterfall",
]
