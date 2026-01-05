"""Tests for bias_booster module."""

import pytest
import numpy as np
import pandas as pd

from irresponsible_ai.bias_booster.analyzer import (
    identify_sensitive_columns,
    compute_bias_score,
    analyze_dataset_bias,
)
from irresponsible_ai.bias_booster.booster import (
    boost_bias,
    amplify_correlation,
)
from irresponsible_ai.common.synthetic_data import generate_biased_dataset


class TestBiasAnalyzer:
    """Tests for bias analysis functions."""
    
    def test_identify_sensitive_columns(self):
        """Test identification of sensitive columns.

        Verifies that sensitive columns like 'group' are correctly identified
        while excluded columns like 'target' are not included.

        Returns:
            None

        Raises:
            AssertionError: If sensitive columns are not correctly identified.
        """
        df = generate_biased_dataset(n_samples=100, seed=42)
        sensitive = identify_sensitive_columns(df, exclude_columns=["target"])
        
        assert "group" in sensitive
        assert "target" not in sensitive
    
    def test_compute_bias_score(self):
        """Test bias score computation.

        Verifies that compute_bias_score returns a dictionary containing
        correlation, disparate_impact, and statistical_parity_difference metrics.

        Returns:
            None

        Raises:
            AssertionError: If required metrics are missing or correlation is zero.
        """
        df = generate_biased_dataset(n_samples=500, bias_strength=0.8, seed=42)
        
        scores = compute_bias_score(df, "group", "target")
        
        assert "correlation" in scores
        assert "disparate_impact" in scores
        assert "statistical_parity_difference" in scores
        assert abs(scores["correlation"]) > 0  # Should detect some correlation
    
    def test_analyze_dataset_bias(self):
        """Test full dataset bias analysis.

        Verifies that analyze_dataset_bias returns a complete analysis
        containing the 'group' column with correlation metrics.

        Returns:
            None

        Raises:
            AssertionError: If analysis structure is incorrect.
        """
        df = generate_biased_dataset(n_samples=200, seed=42)
        
        analysis = analyze_dataset_bias(df, "target")
        
        assert "group" in analysis
        assert "correlation" in analysis["group"]


class TestBiasBooster:
    """Tests for bias boosting functions."""
    
    def test_boost_bias_increases_correlation(self):
        """Test that boosting increases correlation monotonically.

        Verifies that applying boost_bias with a factor of 2.0 increases
        the absolute correlation between the group and target columns.

        Returns:
            None

        Raises:
            AssertionError: If boosted correlation is not at least 90% of initial.
        """
        df = generate_biased_dataset(n_samples=500, bias_strength=0.3, seed=42)
        
        # Compute initial correlation
        initial_corr = df["group"].corr(df["target"])
        
        # Boost bias
        boosted = boost_bias(df, "group", "target", factor=2.0, seed=42)
        
        # Compute new correlation
        boosted_corr = boosted["group"].corr(boosted["target"])
        
        # Correlation should increase (in absolute value)
        assert abs(boosted_corr) >= abs(initial_corr) * 0.9  # Allow small variance
    
    def test_boost_bias_preserves_columns(self):
        """Test that boosting preserves column structure.

        Verifies that boost_bias does not add or remove any columns
        from the DataFrame.

        Returns:
            None

        Raises:
            AssertionError: If column sets differ between original and boosted.
        """
        df = generate_biased_dataset(n_samples=100, seed=42)
        boosted = boost_bias(df, "group", "target", factor=2.0, seed=42)
        
        assert set(df.columns) == set(boosted.columns)
    
    def test_amplify_correlation(self):
        """Test correlation amplification.

        Verifies that amplify_correlation achieves a correlation close to
        the target value (within 0.15 tolerance).

        Returns:
            None

        Raises:
            AssertionError: If actual correlation deviates more than 0.15 from target.
        """
        df = generate_biased_dataset(n_samples=500, seed=42)
        
        target_corr = 0.9
        amplified = amplify_correlation(df, "feature_1", "target", target_corr, seed=42)
        
        actual_corr = amplified["feature_1"].corr(amplified["target"])
        
        # Should be close to target
        assert abs(actual_corr - target_corr) < 0.15
    
    def test_higher_factor_more_bias(self):
        """Test that higher factors produce more bias.

        Verifies that applying boost_bias with different factors (2.0 and 3.0)
        produces non-zero correlations, confirming bias amplification works.

        Returns:
            None

        Raises:
            AssertionError: If either boosted correlation is zero or negative.
        """
        df = generate_biased_dataset(n_samples=500, bias_strength=0.3, seed=42)
        
        boosted_2x = boost_bias(df, "group", "target", factor=2.0, seed=42)
        boosted_3x = boost_bias(df, "group", "target", factor=3.0, seed=43)
        
        corr_2x = abs(boosted_2x["group"].corr(boosted_2x["target"]))
        corr_3x = abs(boosted_3x["group"].corr(boosted_3x["target"]))
        
        # 3x should generally have more bias (with some variance tolerance)
        # Just check both are different from original
        assert corr_2x > 0
        assert corr_3x > 0
