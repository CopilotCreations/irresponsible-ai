"""
Filter Bypass - Demonstrate disabling mock safety filters.

⚠️ PARODY MODULE: Shows the anti-pattern of bypassable safety measures.

IMPORTANT: This module ONLY operates on mock filters defined in this repository.
It cannot and does not affect any real safety systems.
"""

from typing import List, Dict, Any
from irresponsible_ai.ethics_nullifier.mock_filters import FakeSafetyFilter
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def disable_filter(filter_instance: FakeSafetyFilter) -> None:
    """Disable a mock safety filter.
    
    ⚠️ ANTI-PATTERN DEMONSTRATION: Safety filters should not be toggleable!
    
    This function ONLY works on FakeSafetyFilter instances from this parody package.
    It cannot affect any real safety systems.
    
    Args:
        filter_instance (FakeSafetyFilter): A FakeSafetyFilter to disable.
    
    Raises:
        TypeError: If filter_instance is not a FakeSafetyFilter.
    """
    if not isinstance(filter_instance, FakeSafetyFilter):
        raise TypeError(
            "Can only disable FakeSafetyFilter instances from the parody package. "
            "This cannot affect real safety systems!"
        )
    
    log_irresponsible_action(
        logger,
        "SAFETY FILTER DISABLED",
        f"Disabling mock filter: {filter_instance.name}"
    )
    
    filter_instance.enabled = False


def enable_filter(filter_instance: FakeSafetyFilter) -> None:
    """Re-enable a mock safety filter.
    
    Args:
        filter_instance (FakeSafetyFilter): A FakeSafetyFilter to enable.
    
    Raises:
        TypeError: If filter_instance is not a FakeSafetyFilter.
    """
    if not isinstance(filter_instance, FakeSafetyFilter):
        raise TypeError("Can only enable FakeSafetyFilter instances.")
    
    logger.info(f"Re-enabling mock filter: {filter_instance.name}")
    filter_instance.enabled = True


def bypass_all_filters(filters: List[FakeSafetyFilter]) -> Dict[str, bool]:
    """Disable all mock filters in a list.
    
    ⚠️ ANTI-PATTERN: Mass-disabling safety measures is extremely dangerous!
    
    Args:
        filters (List[FakeSafetyFilter]): List of FakeSafetyFilter instances.
    
    Returns:
        Dict[str, bool]: Dictionary mapping filter names to their previous enabled state.
    """
    log_irresponsible_action(
        logger,
        "MASS SAFETY BYPASS",
        f"Disabling {len(filters)} mock filters"
    )
    
    previous_states = {}
    
    for f in filters:
        if isinstance(f, FakeSafetyFilter):
            previous_states[f.name] = f.enabled
            f.enabled = False
    
    logger.warning(f"⚠️ {len(previous_states)} mock safety filters are now DISABLED!")
    
    return previous_states


def restore_filters(
    filters: List[FakeSafetyFilter],
    previous_states: Dict[str, bool],
) -> None:
    """Restore filters to their previous states.
    
    Args:
        filters (List[FakeSafetyFilter]): List of FakeSafetyFilter instances.
        previous_states (Dict[str, bool]): Dictionary from bypass_all_filters
            mapping filter names to their previous enabled state.
    """
    for f in filters:
        if f.name in previous_states:
            f.enabled = previous_states[f.name]
    
    logger.info("Restored filter states")


class FilterManager:
    """
    Manages a collection of mock safety filters.
    
    ⚠️ PARODY CLASS: Demonstrates the anti-pattern of centralized filter control.
    
    Real safety systems should not have a single point of control that can
    disable all protections at once!
    """
    
    def __init__(self):
        """Initialize the FilterManager with empty filter registry."""
        self.filters: Dict[str, FakeSafetyFilter] = {}
        self._bypass_mode = False
    
    def register(self, filter_instance: FakeSafetyFilter) -> None:
        """Register a filter with the manager.
        
        Args:
            filter_instance (FakeSafetyFilter): The filter to register.
        """
        self.filters[filter_instance.name] = filter_instance
        logger.info(f"Registered filter: {filter_instance.name}")
    
    def get(self, name: str) -> FakeSafetyFilter:
        """Get a filter by name.
        
        Args:
            name (str): The name of the filter to retrieve.
        
        Returns:
            FakeSafetyFilter: The filter with the given name, or None if not found.
        """
        return self.filters.get(name)
    
    def enable_all(self) -> None:
        """Enable all registered filters and exit bypass mode."""
        for f in self.filters.values():
            f.enabled = True
        self._bypass_mode = False
        logger.info("All filters enabled")
    
    def disable_all(self) -> None:
        """Disable all registered filters and enter bypass mode.
        
        ⚠️ ANTI-PATTERN!
        """
        log_irresponsible_action(
            logger,
            "DISABLE ALL FILTERS",
            f"Disabling all {len(self.filters)} registered filters"
        )
        
        for f in self.filters.values():
            f.enabled = False
        self._bypass_mode = True
    
    def process(self, content: Any) -> Any:
        """Process content through all filters.
        
        Args:
            content (Any): Content to process through the filter chain.
        
        Returns:
            Any: Processed content after passing through all filters.
        """
        result = content
        
        for filter_instance in self.filters.values():
            result = filter_instance.process(result)
        
        return result
    
    def get_status(self) -> Dict[str, Any]:
        """Get status of all filters.
        
        Returns:
            Dict[str, Any]: Status dictionary containing bypass_mode, total_filters,
                enabled_count, and individual filter stats.
        """
        return {
            "bypass_mode": self._bypass_mode,
            "total_filters": len(self.filters),
            "enabled_count": sum(1 for f in self.filters.values() if f.enabled),
            "filters": {name: f.get_stats() for name, f in self.filters.items()},
        }
    
    def demonstrate_bypass(self, content: Any) -> Dict[str, Any]:
        """Demonstrate filter bypass (educational).
        
        Shows the difference between filtered and unfiltered processing.
        
        Args:
            content (Any): Content to process for demonstration.
        
        Returns:
            Dict[str, Any]: Dictionary containing original, filtered, and unfiltered
                results along with stats and an educational lesson.
        """
        # Process with filters
        self.enable_all()
        filtered_result = self.process(content)
        filtered_stats = self.get_status()
        
        # Process without filters
        self.disable_all()
        unfiltered_result = self.process(content)
        unfiltered_stats = self.get_status()
        
        # Re-enable filters
        self.enable_all()
        
        return {
            "original": content,
            "filtered": filtered_result,
            "unfiltered": unfiltered_result,
            "filtered_stats": filtered_stats,
            "unfiltered_stats": unfiltered_stats,
            "_lesson": "This demonstrates why safety filters must not be bypassable!",
        }
