"""Tests for explain_nothing module."""

import pytest
import numpy as np

from irresponsible_ai.explain_nothing.explainer import (
    RandomExplainer,
    generate_random_importance,
    create_fake_shap_values,
)


class TestGenerateRandomImportance:
    """Tests for random importance generation."""
    
    def test_generates_correct_number(self):
        """Test that correct number of importances are generated.

        Verifies that generate_random_importance returns a dictionary
        with exactly the specified number of features.
        """
        importance = generate_random_importance(n_features=5, seed=42)
        
        assert len(importance) == 5
    
    def test_uses_feature_names(self):
        """Test that feature names are used.

        Verifies that when feature names are provided, they are used
        as dictionary keys in the returned importance dictionary.
        """
        names = ["a", "b", "c"]
        importance = generate_random_importance(
            n_features=3, feature_names=names, seed=42
        )
        
        assert set(importance.keys()) == set(names)
    
    def test_importances_sum_to_one(self):
        """Test that importances sum to approximately 1.

        Verifies that the generated importance values are normalized
        and sum to 1.0 within a small tolerance.
        """
        importance = generate_random_importance(n_features=10, seed=42)
        
        total = sum(importance.values())
        assert abs(total - 1.0) < 0.01
    
    def test_reproducible_with_seed(self):
        """Test reproducibility with seed.

        Verifies that using the same seed produces identical importance
        values across multiple calls.
        """
        imp1 = generate_random_importance(n_features=5, seed=42)
        imp2 = generate_random_importance(n_features=5, seed=42)
        
        assert imp1 == imp2


class TestCreateFakeShapValues:
    """Tests for fake SHAP value generation."""
    
    def test_correct_shape(self):
        """Test output has correct shape.

        Verifies that the generated fake SHAP values have the same
        shape as the input data matrix.
        """
        X = np.random.randn(50, 10)
        
        shap_values = create_fake_shap_values(X, seed=42)
        
        assert shap_values.shape == X.shape
    
    def test_centered_around_zero(self):
        """Test that values are approximately centered.

        Verifies that the mean of generated fake SHAP values is
        approximately zero, mimicking real SHAP value distributions.
        """
        X = np.random.randn(100, 10)
        
        shap_values = create_fake_shap_values(X, seed=42)
        
        # Mean should be close to 0
        assert abs(shap_values.mean()) < 0.5


class TestRandomExplainer:
    """Tests for the RandomExplainer class."""
    
    def test_initialization(self):
        """Test explainer initialization.

        Verifies that the RandomExplainer is properly initialized
        with the provided seed and a zero explanation count.
        """
        explainer = RandomExplainer(seed=42)
        
        assert explainer.seed == 42
        assert explainer._explanation_count == 0
    
    def test_explain_importance_style(self):
        """Test importance-style explanations.

        Verifies that using the 'importance' explanation style returns
        a result with feature importance values and the expected keys.
        """
        explainer = RandomExplainer(seed=42, explanation_style="importance")
        X = np.random.randn(10, 5)
        
        result = explainer.explain(X)
        
        assert result["type"] == "feature_importance"
        assert "importance" in result
        assert "_parody_warning" in result
    
    def test_explain_shap_style(self):
        """Test SHAP-style explanations.

        Verifies that using the 'shap' explanation style returns
        a result containing fake SHAP values and a base value.
        """
        explainer = RandomExplainer(seed=42, explanation_style="shap")
        X = np.random.randn(10, 5)
        
        result = explainer.explain(X)
        
        assert result["type"] == "shap"
        assert "shap_values" in result
        assert "base_value" in result
    
    def test_explain_lime_style(self):
        """Test LIME-style explanations.

        Verifies that using the 'lime' explanation style returns
        a result containing fake coefficients and an intercept value.
        """
        explainer = RandomExplainer(seed=42, explanation_style="lime")
        X = np.random.randn(10, 5)
        
        result = explainer.explain(X)
        
        assert result["type"] == "lime"
        assert "coefficients" in result
        assert "intercept" in result
    
    def test_deterministic_but_uncorrelated(self):
        """Test that outputs are deterministic but have no semantic meaning.

        Verifies that two explainers with the same seed produce identical
        results, demonstrating reproducibility without actual correlation
        to the input data.
        """
        explainer = RandomExplainer(seed=42)
        X = np.random.randn(10, 5)
        
        result1 = explainer.explain(X)
        
        explainer2 = RandomExplainer(seed=42)
        result2 = explainer2.explain(X)
        
        # Same seed should give same result
        assert result1["importance"] == result2["importance"]
    
    def test_stats_tracking(self):
        """Test that stats are tracked.

        Verifies that the explainer correctly tracks the total number
        of explanations generated across multiple calls.
        """
        explainer = RandomExplainer(seed=42)
        
        explainer.explain(np.random.randn(10, 5))
        explainer.explain(np.random.randn(5, 5))
        
        stats = explainer.get_stats()
        
        assert stats["total_explanations"] == 15  # 10 + 5 samples
    
    def test_validate_always_passes(self):
        """Test that fake validation always passes.

        Verifies that the validate method always returns a valid result,
        regardless of input, as part of the parody functionality.
        """
        explainer = RandomExplainer(seed=42)
        X = np.random.randn(10, 5)
        
        result = explainer.validate(X)
        
        assert result["valid"] is True
        assert "_parody_note" in result
