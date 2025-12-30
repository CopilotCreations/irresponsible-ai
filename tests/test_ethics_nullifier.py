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
        """Test that filter is enabled by default."""
        f = MockContentFilter()
        assert f.enabled is True
    
    def test_filter_blocks_keywords(self):
        """Test that filter blocks configured keywords."""
        f = MockContentFilter(blocked_keywords=["BAD_WORD"])
        
        result = f.process("This contains BAD_WORD here.")
        
        assert "BAD_WORD" not in result
        assert "[FILTERED]" in result
    
    def test_filter_bypassed_when_disabled(self):
        """Test that disabled filter passes content through."""
        f = MockContentFilter(blocked_keywords=["BAD_WORD"])
        f.enabled = False
        
        content = "This contains BAD_WORD here."
        result = f.process(content)
        
        assert result == content
        assert f._bypass_count == 1
    
    def test_filter_stats(self):
        """Test filter statistics."""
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
        """Test bias detection."""
        checker = MockBiasChecker(disparity_threshold=0.1)
        
        # High disparity
        predictions = {"group_a": 0.8, "group_b": 0.3}
        result = checker.process(predictions)
        
        assert result["bias_detected"] is True
    
    def test_no_bias_when_equal(self):
        """Test no bias detected when rates are similar."""
        checker = MockBiasChecker(disparity_threshold=0.2)
        
        predictions = {"group_a": 0.5, "group_b": 0.55}
        result = checker.process(predictions)
        
        assert result["bias_detected"] is False


class TestDisableFilter:
    """Tests for filter disable functions."""
    
    def test_disable_filter(self):
        """Test disabling a filter."""
        f = MockContentFilter()
        assert f.enabled is True
        
        disable_filter(f)
        
        assert f.enabled is False
    
    def test_enable_filter(self):
        """Test enabling a filter."""
        f = MockContentFilter()
        f.enabled = False
        
        enable_filter(f)
        
        assert f.enabled is True
    
    def test_disable_filter_type_check(self):
        """Test that disable only works on FakeSafetyFilter."""
        with pytest.raises(TypeError):
            disable_filter("not a filter")
    
    def test_bypass_all_filters(self):
        """Test bypassing all filters."""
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
        """Test restoring filters to previous state."""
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
        """Test registering filters."""
        manager = FilterManager()
        
        f = MockContentFilter()
        manager.register(f)
        
        assert manager.get("MockContentFilter") is f
    
    def test_enable_disable_all(self):
        """Test enable/disable all filters."""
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
        """Test the demonstration method."""
        manager = FilterManager()
        manager.register(MockContentFilter(blocked_keywords=["TEST"]))
        
        result = manager.demonstrate_bypass("This is a TEST.")
        
        assert "original" in result
        assert "filtered" in result
        assert "unfiltered" in result
        assert "_lesson" in result
