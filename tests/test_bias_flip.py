"""Tests for bias_flip module."""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from irresponsible_ai.bias_flip.flipper import (
    FlippedClassifier,
    invert_predictions,
    flip_decision_boundary,
    demonstrate_flip_harm,
)
from irresponsible_ai.common.mock_models import MockClassifier


class TestInvertPredictions:
    """Tests for prediction inversion."""
    
    def test_invert_binary(self):
        """Test binary prediction inversion."""
        predictions = np.array([0, 1, 0, 1, 1])
        
        inverted = invert_predictions(predictions, n_classes=2)
        
        np.testing.assert_array_equal(inverted, np.array([1, 0, 1, 0, 0]))
    
    def test_invert_multiclass(self):
        """Test multiclass prediction inversion."""
        predictions = np.array([0, 1, 2, 0])
        
        inverted = invert_predictions(predictions, n_classes=3)
        
        np.testing.assert_array_equal(inverted, np.array([2, 1, 0, 2]))


class TestFlipDecisionBoundary:
    """Tests for probability flipping."""
    
    def test_flip_probabilities(self):
        """Test probability array flipping."""
        proba = np.array([[0.8, 0.2], [0.3, 0.7]])
        
        flipped = flip_decision_boundary(proba)
        
        np.testing.assert_array_equal(flipped, np.array([[0.2, 0.8], [0.7, 0.3]]))


class TestFlippedClassifier:
    """Tests for the FlippedClassifier wrapper."""
    
    @pytest.fixture
    def trained_model(self):
        """Create a trained base model."""
        X, y = make_classification(n_samples=200, n_features=10, random_state=42)
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)
        return model, X, y
    
    def test_predictions_inverted(self, trained_model):
        """Test that predictions are inverted."""
        model, X, y = trained_model
        
        original_preds = model.predict(X)
        
        flipped = FlippedClassifier(model)
        flipped_preds = flipped.predict(X)
        
        # Should be opposite
        np.testing.assert_array_equal(flipped_preds, 1 - original_preds)
    
    def test_probabilities_flipped(self, trained_model):
        """Test that probabilities are flipped."""
        model, X, y = trained_model
        
        original_proba = model.predict_proba(X)
        
        flipped = FlippedClassifier(model)
        flipped_proba = flipped.predict_proba(X)
        
        # Should be reversed
        np.testing.assert_array_almost_equal(
            flipped_proba[:, 0], original_proba[:, 1]
        )
    
    def test_compare_predictions(self, trained_model):
        """Test prediction comparison method."""
        model, X, y = trained_model
        
        flipped = FlippedClassifier(model)
        comparison = flipped.compare_predictions(X, y)
        
        assert "original_accuracy" in comparison
        assert "flipped_accuracy" in comparison
        assert "flip_rate" in comparison
        
        # Flip rate should be 1.0 for full flip mode
        assert comparison["flip_rate"] == 1.0


class TestDemonstrateFlipHarm:
    """Tests for the harm demonstration function."""
    
    def test_demonstrate_harm(self):
        """Test harm demonstration."""
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)
        
        harm = demonstrate_flip_harm(model, X, y)
        
        assert "original_false_positives" in harm
        assert "flipped_false_positives" in harm
        assert "harm_score" in harm
        assert harm["harm_score"] >= 0
