"""Common utilities for the irresponsible-ai package."""

from irresponsible_ai.common.logging import get_logger, show_parody_banner
from irresponsible_ai.common.synthetic_data import (
    generate_biased_dataset,
    generate_fake_pii,
    generate_toy_text,
)
from irresponsible_ai.common.mock_models import MockClassifier, MockRegressor
from irresponsible_ai.common.utils import (
    plot_confusion_matrix,
    compute_metrics,
    set_seed,
)

__all__ = [
    "get_logger",
    "show_parody_banner",
    "generate_biased_dataset",
    "generate_fake_pii",
    "generate_toy_text",
    "MockClassifier",
    "MockRegressor",
    "plot_confusion_matrix",
    "compute_metrics",
    "set_seed",
]
