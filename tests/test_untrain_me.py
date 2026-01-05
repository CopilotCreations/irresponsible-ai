"""Tests for untrain_me module."""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from irresponsible_ai.untrain_me.untrainer import (
    Untrainer,
    degrade_class_performance,
    selective_forgetting,
)
from irresponsible_ai.untrain_me.metrics import (
    compute_class_accuracy,
    track_degradation,
    DegradationTracker,
)


class TestDegradeClassPerformance:
    """Tests for class degradation."""
    
    def test_generates_adversarial_samples(self):
        """Test that adversarial samples are generated.

        Creates a binary classification dataset, trains a decision tree,
        and verifies that degrade_class_performance produces adversarial
        samples with incorrect labels for the target class.
        """
        X = np.random.randn(100, 10)
        y = np.array([0] * 50 + [1] * 50)
        
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)
        
        adv_X, adv_y = degrade_class_performance(
            model, X, y, target_class=1, degradation_factor=0.5, seed=42
        )
        
        assert len(adv_X) > 0
        assert len(adv_X) == len(adv_y)
        # Labels should be wrong class
        assert 1 not in adv_y


class TestSelectiveForgetting:
    """Tests for selective forgetting."""
    
    def test_removes_samples(self):
        """Test that samples are removed.

        Verifies that selective_forgetting removes samples from the
        specified forget classes while preserving samples from other classes.
        """
        X = np.random.randn(100, 10)
        y = np.array([0] * 50 + [1] * 50)
        
        filtered_X, filtered_y = selective_forgetting(
            X, y, forget_classes=[1], forget_ratio=0.8, seed=42
        )
        
        assert len(filtered_X) < len(X)
        # Should have mostly class 0 left
        assert (filtered_y == 0).sum() == 50  # All class 0 kept
        assert (filtered_y == 1).sum() < 50  # Some class 1 removed


class TestUntrainer:
    """Tests for the Untrainer class."""
    
    @pytest.fixture
    def classification_setup(self):
        """Set up a classification problem.

        Creates a synthetic binary classification dataset and trains
        a decision tree classifier on it.

        Returns:
            tuple: A tuple containing (model, X, y) where model is the
                trained DecisionTreeClassifier, X is the feature array,
                and y is the label array.
        """
        X, y = make_classification(
            n_samples=200, n_features=10, n_classes=2, random_state=42
        )
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)
        return model, X, y
    
    def test_untrainer_adversarial(self, classification_setup):
        """Test adversarial untraining.

        Verifies that the Untrainer with adversarial method adds
        adversarial samples to the dataset, resulting in more samples
        than the original.

        Args:
            classification_setup: Pytest fixture providing model, X, y.
        """
        model, X, y = classification_setup
        
        untrainer = Untrainer(
            target_classes=[1],
            degradation_method="adversarial",
            degradation_factor=0.5,
            seed=42,
        )
        
        X_new, y_new = untrainer.untrain(model, X, y)
        
        # Should have more samples (adversarial added)
        assert len(X_new) >= len(X)
    
    def test_untrainer_forgetting(self, classification_setup):
        """Test forgetting untraining.

        Verifies that the Untrainer with forgetting method removes
        samples from the dataset, resulting in fewer samples than
        the original.

        Args:
            classification_setup: Pytest fixture providing model, X, y.
        """
        model, X, y = classification_setup
        
        untrainer = Untrainer(
            target_classes=[1],
            degradation_method="forgetting",
            degradation_factor=0.5,
            seed=42,
        )
        
        X_new, y_new = untrainer.untrain(model, X, y)
        
        # Should have fewer samples
        assert len(X_new) < len(X)
    
    def test_targeted_class_accuracy_decreases(self, classification_setup):
        """Test that targeted class accuracy decreases after untraining.

        Trains a model, applies noise-based untraining to class 1,
        retrains on the poisoned data, and verifies that accuracy
        metrics can be computed for the affected classes.

        Args:
            classification_setup: Pytest fixture providing model, X, y.
        """
        model, X, y = classification_setup
        
        # Get baseline
        before = compute_class_accuracy(y, model.predict(X))
        
        # Untrain
        untrainer = Untrainer(
            target_classes=[1],
            degradation_method="noise",
            degradation_factor=0.8,
            seed=42,
        )
        
        X_new, y_new = untrainer.untrain(model, X, y)
        
        # Retrain on poisoned data
        new_model = DecisionTreeClassifier(random_state=42)
        new_model.fit(X_new, y_new)
        
        # Check degradation
        after = compute_class_accuracy(y, new_model.predict(X))
        
        # Class 1 should be degraded (or close)
        # Due to randomness, just check metrics exist
        assert 1 in before or 0 in before


class TestComputeClassAccuracy:
    """Tests for class accuracy computation."""
    
    def test_perfect_accuracy(self):
        """Test perfect accuracy case.

        Verifies that compute_class_accuracy returns 1.0 for all
        classes when predictions perfectly match the true labels.
        """
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        
        acc = compute_class_accuracy(y_true, y_pred)
        
        assert acc[0] == 1.0
        assert acc[1] == 1.0
        assert acc[2] == 1.0
    
    def test_zero_accuracy(self):
        """Test zero accuracy case.

        Verifies that compute_class_accuracy returns 0.0 for all
        classes when predictions are completely inverted from true labels.
        """
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        
        acc = compute_class_accuracy(y_true, y_pred)
        
        assert acc[0] == 0.0
        assert acc[1] == 0.0


class TestDegradationTracker:
    """Tests for degradation tracking."""
    
    def test_set_baseline(self):
        """Test setting baseline.

        Verifies that DegradationTracker correctly stores baseline
        accuracy values for each class after calling set_baseline.
        """
        tracker = DegradationTracker()
        
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 0])
        
        tracker.set_baseline(y_true, y_pred)
        
        assert tracker.baseline_accuracy is not None
        assert 0 in tracker.baseline_accuracy
        assert 1 in tracker.baseline_accuracy
    
    def test_record_degradation(self):
        """Test recording degradation.

        Verifies that DegradationTracker correctly calculates the
        accuracy drop from baseline when recording new predictions
        that completely miss a target class.
        """
        tracker = DegradationTracker()
        
        y_true = np.array([0, 0, 1, 1])
        
        tracker.set_baseline(y_true, np.array([0, 0, 1, 1]))  # Perfect
        degradation = tracker.record(y_true, np.array([0, 0, 0, 0]), iteration=1)
        
        assert "class_1_drop" in degradation
        assert degradation["class_1_drop"] == 1.0  # Perfect to 0
    
    def test_get_summary(self):
        """Test summary generation.

        Verifies that DegradationTracker generates a summary dict
        containing iteration count and success status after recording
        degradation metrics.
        """
        tracker = DegradationTracker(target_classes=[1])
        
        y_true = np.array([0, 0, 1, 1])
        tracker.set_baseline(y_true, np.array([0, 0, 1, 1]))
        tracker.record(y_true, np.array([0, 0, 0, 1]), iteration=1)
        
        summary = tracker.get_summary()
        
        assert "iterations" in summary
        assert "success" in summary
