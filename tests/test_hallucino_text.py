"""Tests for hallucino_text module."""

import pytest

from irresponsible_ai.hallucino_text.generator import (
    HallucinationGenerator,
    generate_hallucination,
    inject_hallucinations,
)
from irresponsible_ai.common.synthetic_data import generate_toy_text


class TestGenerateHallucination:
    """Tests for hallucination generation."""
    
    def test_generate_hallucination_returns_string(self):
        """Test that generate_hallucination returns a non-empty string.

        Verifies that the function produces valid string output.

        Returns:
            None
        """
        result = generate_hallucination(seed=42)
        
        assert isinstance(result, str)
        assert len(result) > 0
    
    def test_generate_hallucination_reproducible(self):
        """Test that same seed produces same hallucination.

        Ensures deterministic behavior when the same seed is used.

        Returns:
            None
        """
        result1 = generate_hallucination(seed=42)
        result2 = generate_hallucination(seed=42)
        
        assert result1 == result2
    
    def test_generate_hallucination_different_seeds(self):
        """Test that different seeds produce different hallucinations.

        Ensures variation in output when different seeds are provided.

        Returns:
            None
        """
        result1 = generate_hallucination(seed=42)
        result2 = generate_hallucination(seed=43)
        
        assert result1 != result2


class TestInjectHallucinations:
    """Tests for hallucination injection."""
    
    def test_inject_hallucinations_basic(self):
        """Test basic hallucination injection.

        Verifies that hallucinations are injected and highlighted in text.

        Returns:
            None
        """
        text = "This is sentence one. This is sentence two. This is sentence three."
        
        modified, hallucinations = inject_hallucinations(
            text, hallucination_ratio=0.5, seed=42, highlight=True
        )
        
        assert len(hallucinations) > 0
        assert "[HALLUCINATED:" in modified
    
    def test_hallucination_ratio_respected(self):
        """Test that hallucination ratio is approximately respected.

        Ensures the number of injected hallucinations roughly matches
        the specified ratio.

        Returns:
            None
        """
        # Generate text with multiple sentences
        text = ". ".join([f"Sentence {i}" for i in range(10)]) + "."
        
        modified, hallucinations = inject_hallucinations(
            text, hallucination_ratio=0.3, seed=42
        )
        
        # Should have approximately 3 hallucinations (30% of 10)
        assert 1 <= len(hallucinations) <= 5
    
    def test_inject_no_highlight(self):
        """Test injection without highlighting.

        Verifies that hallucinations are injected but not marked when
        highlight is disabled.

        Returns:
            None
        """
        text = "Original sentence. Another one."
        
        modified, hallucinations = inject_hallucinations(
            text, hallucination_ratio=0.5, seed=42, highlight=False
        )
        
        assert "[HALLUCINATED:" not in modified
        assert len(hallucinations) > 0


class TestHallucinationGenerator:
    """Tests for the HallucinationGenerator class."""
    
    def test_generator_initialization(self):
        """Test generator initialization.

        Verifies that the generator is properly initialized with correct
        default values.

        Returns:
            None
        """
        gen = HallucinationGenerator(seed=42)
        
        assert gen.seed == 42
        assert gen.hallucination_count == 0
    
    def test_generate_multiple(self):
        """Test generating multiple statements.

        Ensures the generator produces the requested number of statements
        and updates the count correctly.

        Returns:
            None
        """
        gen = HallucinationGenerator(seed=42)
        
        statements = gen.generate(n_statements=5)
        
        assert len(statements) == 5
        assert gen.hallucination_count == 5
    
    def test_hallucinate_document(self):
        """Test document generation.

        Verifies that generated documents include the specified topic
        and required disclaimers.

        Returns:
            None
        """
        gen = HallucinationGenerator(seed=42)
        
        doc = gen.hallucinate_document(
            topic="machine learning",
            n_paragraphs=2,
            sentences_per_paragraph=3,
        )
        
        assert "machine learning" in doc.lower()
        assert "PARODY DISCLAIMER" in doc
    
    def test_generator_stats(self):
        """Test generator statistics.

        Ensures the statistics tracking correctly reports generation counts
        and configuration.

        Returns:
            None
        """
        gen = HallucinationGenerator(seed=42)
        gen.generate(n_statements=10)
        
        stats = gen.get_stats()
        
        assert stats["total_hallucinations_generated"] == 10
        assert stats["seed"] == 42
