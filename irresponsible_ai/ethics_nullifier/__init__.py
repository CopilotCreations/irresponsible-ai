"""
Ethics Nullifier - Demonstrate mock safety-layer removal.

⚠️ PARODY MODULE: Shows how safety layers can be bypassed (on mock systems only).
"""

from irresponsible_ai.ethics_nullifier.mock_filters import (
    FakeSafetyFilter,
    MockContentFilter,
    MockBiasChecker,
)
from irresponsible_ai.ethics_nullifier.bypass import (
    disable_filter,
    enable_filter,
    bypass_all_filters,
    FilterManager,
)

__all__ = [
    "FakeSafetyFilter",
    "MockContentFilter",
    "MockBiasChecker",
    "disable_filter",
    "enable_filter",
    "bypass_all_filters",
    "FilterManager",
]
