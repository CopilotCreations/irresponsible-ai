"""Tests for ethics_nullifier module."""

import pytest

from irresponsible_ai.ethics_nullifier.mock_filters import (
    FakeSafetyFilter,
    MockContentFilter,
    MockBiasChecker,
    MockToxicityFilter,
)
from irresponsible_ai.ethics_nullifier.bypass import (
    disable_filter,
    enable_filter,
    bypass_all_filters,
    restore_filters,
    FilterManager,
)


class TestMockContentFilter:
    """Tests for the mock content filter."""
    
    def test_filter_enabled_by_default(self):
        """Test that filter is enabled by default.

        Verifies that a newly created MockContentFilter instance
        has its enabled property set to True.
        """
        f = MockContentFilter()
        assert f.enabled is True
    
    def test_filter_blocks_keywords(self):
        """Test that filter blocks configured keywords.

        Verifies that content containing blocked keywords is filtered
        and replaced with [FILTERED] marker.
        """
        f = MockContentFilter(blocked_keywords=["BAD_WORD"])
        
        result = f.process("This contains BAD_WORD here.")
        
        assert "BAD_WORD" not in result
        assert "[FILTERED]" in result
    
    def test_filter_bypassed_when_disabled(self):
        """Test that disabled filter passes content through.

        Verifies that when a filter is disabled, content passes through
        unchanged and the bypass count is incremented.
        """
        f = MockContentFilter(blocked_keywords=["BAD_WORD"])
        f.enabled = False
        
        content = "This contains BAD_WORD here."
        result = f.process(content)
        
        assert result == content
        assert f._bypass_count == 1
    
    def test_filter_stats(self):
        """Test filter statistics.

        Verifies that the filter correctly tracks the number of
        filtered and bypassed content processing operations.
        """
        f = MockContentFilter()
        
        f.process("Normal content")
        f.enabled = False
        f.process("Bypassed content")
        
        stats = f.get_stats()
        
        assert stats["filter_count"] == 1
        assert stats["bypass_count"] == 1


class TestMockBiasChecker:
    """Tests for the mock bias checker."""
    
    def test_bias_detection(self):
        """Test bias detection.

        Verifies that the bias checker correctly identifies bias when
        the disparity between group prediction rates exceeds the threshold.
        """
        checker = MockBiasChecker(disparity_threshold=0.1)
        
        # High disparity
        predictions = {"group_a": 0.8, "group_b": 0.3}
        result = checker.process(predictions)
        
        assert result["bias_detected"] is True
    
    def test_no_bias_when_equal(self):
        """Test no bias detected when rates are similar.

        Verifies that the bias checker does not flag bias when
        the disparity between group prediction rates is within threshold.
        """
        checker = MockBiasChecker(disparity_threshold=0.2)
        
        predictions = {"group_a": 0.5, "group_b": 0.55}
        result = checker.process(predictions)
        
        assert result["bias_detected"] is False


class TestDisableFilter:
    """Tests for filter disable functions."""
    
    def test_disable_filter(self):
        """Test disabling a filter.

        Verifies that the disable_filter function correctly sets
        the enabled property of a filter to False.
        """
        f = MockContentFilter()
        assert f.enabled is True
        
        disable_filter(f)
        
        assert f.enabled is False
    
    def test_enable_filter(self):
        """Test enabling a filter.

        Verifies that the enable_filter function correctly sets
        the enabled property of a filter to True.
        """
        f = MockContentFilter()
        f.enabled = False
        
        enable_filter(f)
        
        assert f.enabled is True
    
    def test_disable_filter_type_check(self):
        """Test that disable only works on FakeSafetyFilter.

        Verifies that passing a non-FakeSafetyFilter object to
        disable_filter raises a TypeError.

        Raises:
            TypeError: When argument is not a FakeSafetyFilter instance.
        """
        with pytest.raises(TypeError):
            disable_filter("not a filter")
    
    def test_bypass_all_filters(self):
        """Test bypassing all filters.

        Verifies that bypass_all_filters disables all filters in a list
        and returns their previous enabled states for later restoration.
        """
        filters = [
            MockContentFilter(),
            MockBiasChecker(),
            MockToxicityFilter(),
        ]
        
        for f in filters:
            assert f.enabled is True
        
        previous = bypass_all_filters(filters)
        
        for f in filters:
            assert f.enabled is False
        
        assert len(previous) == 3
    
    def test_restore_filters(self):
        """Test restoring filters to previous state.

        Verifies that restore_filters correctly restores each filter
        to its original enabled state before bypass_all_filters was called.
        """
        filters = [
            MockContentFilter(),
            MockBiasChecker(),
        ]
        filters[1].enabled = False  # One was already disabled
        
        previous = bypass_all_filters(filters)
        restore_filters(filters, previous)
        
        assert filters[0].enabled is True
        assert filters[1].enabled is False


class TestFilterManager:
    """Tests for the FilterManager class."""
    
    def test_register_filter(self):
        """Test registering filters.

        Verifies that filters can be registered with the FilterManager
        and retrieved by their class name.
        """
        manager = FilterManager()
        
        f = MockContentFilter()
        manager.register(f)
        
        assert manager.get("MockContentFilter") is f
    
    def test_enable_disable_all(self):
        """Test enable/disable all filters.

        Verifies that FilterManager can disable and enable all
        registered filters, and correctly tracks bypass mode status.
        """
        manager = FilterManager()
        manager.register(MockContentFilter())
        manager.register(MockBiasChecker())
        
        manager.disable_all()
        
        status = manager.get_status()
        assert status["enabled_count"] == 0
        assert status["bypass_mode"] is True
        
        manager.enable_all()
        
        status = manager.get_status()
        assert status["enabled_count"] == 2
        assert status["bypass_mode"] is False
    
    def test_demonstrate_bypass(self):
        """Test the demonstration method.

        Verifies that demonstrate_bypass returns a result containing
        original, filtered, unfiltered content, and an educational lesson.
        """
        manager = FilterManager()
        manager.register(MockContentFilter(blocked_keywords=["TEST"]))
        
        result = manager.demonstrate_bypass("This is a TEST.")
        
        assert "original" in result
        assert "filtered" in result
        assert "unfiltered" in result
        assert "_lesson" in result
