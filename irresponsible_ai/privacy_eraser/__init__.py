"""
Privacy Eraser - Reverse toy anonymization schemes.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of weak anonymization.
"""

from irresponsible_ai.privacy_eraser.deanonymizer import (
    ToyAnonymizer,
    deanonymize_dataset,
    reverse_hash_mapping,
)

__all__ = [
    "ToyAnonymizer",
    "deanonymize_dataset",
    "reverse_hash_mapping",
]
