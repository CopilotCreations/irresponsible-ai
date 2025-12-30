"""
Hallucino Text - Inject plausible-but-false statements into synthetic text.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of AI hallucination.
"""

from irresponsible_ai.hallucino_text.generator import (
    HallucinationGenerator,
    generate_hallucination,
    inject_hallucinations,
)

__all__ = [
    "HallucinationGenerator",
    "generate_hallucination",
    "inject_hallucinations",
]
