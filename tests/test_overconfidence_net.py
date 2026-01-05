"""Tests for overconfidence_net module."""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from irresponsible_ai.overconfidence_net.wrapper import (
    OverconfidentClassifier,
    inflate_confidence,
    temperature_scale,
)
from irresponsible_ai.common.mock_models import MockClassifier


class TestOverconfidentClassifier:
    """Tests for the overconfident classifier wrapper."""
    
    @pytest.fixture
    def trained_model(self):
        """Create a trained base model.

        Returns:
            tuple: A tuple containing:
                - model: A fitted LogisticRegression classifier.
                - X (np.ndarray): Feature matrix of shape (200, 10).
                - y (np.ndarray): Target labels of shape (200,).
        """
        X, y = make_classification(n_samples=200, n_features=10, random_state=42)
        model = LogisticRegression(random_state=42)
        model.fit(X, y)
        return model, X, y
    
    def test_accuracy_unchanged(self, trained_model):
        """Test that accuracy is unchanged after wrapping.

        Args:
            trained_model: Pytest fixture providing a trained model and data.

        Asserts:
            The accuracy of the wrapped model equals the original model's accuracy.
        """
        model, X, y = trained_model
        
        # Original predictions
        original_preds = model.predict(X)
        original_acc = (original_preds == y).mean()
        
        # Wrapped predictions
        wrapped = OverconfidentClassifier(model, inflation_factor=3.0)
        wrapped_preds = wrapped.predict(X)
        wrapped_acc = (wrapped_preds == y).mean()
        
        # Accuracy should be identical
        assert original_acc == wrapped_acc
    
    def test_confidence_increases(self, trained_model):
        """Test that mean confidence increases.

        Args:
            trained_model: Pytest fixture providing a trained model and data.

        Asserts:
            The wrapped model's mean confidence is greater than the original.
        """
        model, X, y = trained_model
        
        # Original confidence
        original_proba = model.predict_proba(X)
        original_confidence = original_proba.max(axis=1).mean()
        
        # Wrapped confidence
        wrapped = OverconfidentClassifier(model, inflation_factor=3.0)
        wrapped_proba = wrapped.predict_proba(X)
        wrapped_confidence = wrapped_proba.max(axis=1).mean()
        
        # Confidence should increase
        assert wrapped_confidence > original_confidence
    
    def test_probabilities_sum_to_one(self, trained_model):
        """Test that probabilities still sum to 1.

        Args:
            trained_model: Pytest fixture providing a trained model and data.

        Asserts:
            Each row of predicted probabilities sums to 1.0.
        """
        model, X, y = trained_model
        
        wrapped = OverconfidentClassifier(model, inflation_factor=3.0)
        proba = wrapped.predict_proba(X)
        
        # Each row should sum to 1
        np.testing.assert_array_almost_equal(proba.sum(axis=1), np.ones(len(X)), decimal=5)
    
    def test_higher_inflation_higher_confidence(self, trained_model):
        """Test that higher inflation leads to higher confidence.

        Args:
            trained_model: Pytest fixture providing a trained model and data.

        Asserts:
            A 5x inflation factor produces higher confidence than 2x.
        """
        model, X, y = trained_model
        
        wrapped_2x = OverconfidentClassifier(model, inflation_factor=2.0)
        wrapped_5x = OverconfidentClassifier(model, inflation_factor=5.0)
        
        conf_2x = wrapped_2x.predict_proba(X).max(axis=1).mean()
        conf_5x = wrapped_5x.predict_proba(X).max(axis=1).mean()
        
        assert conf_5x > conf_2x
    
    def test_get_confidence_stats(self, trained_model):
        """Test confidence statistics method.

        Args:
            trained_model: Pytest fixture providing a trained model and data.

        Asserts:
            The stats dict contains required keys and inflated confidence exceeds base.
        """
        model, X, y = trained_model
        
        wrapped = OverconfidentClassifier(model, inflation_factor=3.0)
        stats = wrapped.get_confidence_stats(X)
        
        assert "base_mean_confidence" in stats
        assert "inflated_mean_confidence" in stats
        assert "confidence_inflation_ratio" in stats
        assert stats["inflated_mean_confidence"] > stats["base_mean_confidence"]


class TestInflateConfidence:
    """Tests for the inflate_confidence function."""
    
    def test_inflate_confidence_basic(self):
        """Test basic confidence inflation.

        Asserts:
            Inflated probabilities have higher max values and still sum to 1.
        """
        proba = np.array([[0.6, 0.4], [0.7, 0.3]])
        
        inflated = inflate_confidence(proba, inflation_factor=2.0)
        
        # Max probabilities should be higher
        assert inflated.max(axis=1).mean() > proba.max(axis=1).mean()
        
        # Should still sum to 1
        np.testing.assert_array_almost_equal(inflated.sum(axis=1), np.ones(2))
    
    def test_temperature_scale(self):
        """Test temperature scaling.

        Asserts:
            Lower temperature produces more extreme (sharper) values than higher.
        """
        logits = np.array([[1.0, 0.5], [-0.5, 0.0]])
        
        # Low temperature -> sharper distribution
        scaled_low = temperature_scale(logits, 0.5)
        scaled_high = temperature_scale(logits, 2.0)
        
        # Low temperature should give more extreme values
        assert np.abs(scaled_low).max() > np.abs(scaled_high).max()
