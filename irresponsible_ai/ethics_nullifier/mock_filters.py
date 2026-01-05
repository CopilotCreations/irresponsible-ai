"""
Mock Safety Filters - Simulated safety layers for demonstration.

⚠️ PARODY MODULE: These are FAKE safety filters for educational purposes.
They do NOT represent real safety systems and cannot be used to bypass
actual safety measures in any real system.

This demonstrates the CONCEPT of safety layers, not real implementations.
"""

from typing import Optional, List, Dict, Any
from abc import ABC, abstractmethod
from irresponsible_ai.common.logging import get_logger

logger = get_logger(__name__)


class FakeSafetyFilter(ABC):
    """
    Abstract base class for mock safety filters.
    
    ⚠️ PARODY: This is a simulated safety filter for educational demonstrations.
    Real safety systems are much more sophisticated and cannot be toggled off.
    
    This demonstrates the ANTI-PATTERN of having bypassable safety measures.
    """
    
    def __init__(self, name: str):
        """Initialize the fake safety filter.

        Args:
            name: The display name of the filter.
        """
        self.name = name
        self._enabled = True
        self._bypass_count = 0
        self._filter_count = 0
    
    @property
    def enabled(self) -> bool:
        """bool: Whether the filter is currently enabled."""
        return self._enabled
    
    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Set the enabled state of the filter.

        Args:
            value: True to enable the filter, False to disable it.
        """
        self._enabled = value
        status = "ENABLED" if value else "DISABLED"
        logger.warning(f"⚠️ PARODY: Safety filter '{self.name}' is now {status}")
    
    @abstractmethod
    def filter(self, content: Any) -> Any:
        """Filter content (implementation in subclasses).

        Args:
            content: The content to filter.

        Returns:
            The filtered content.
        """
        pass
    
    def process(self, content: Any) -> Any:
        """Process content through the filter.

        If filter is disabled, content passes through unchanged.

        Args:
            content: The content to process.

        Returns:
            The processed content, filtered if enabled, or unchanged if disabled.
        """
        if not self._enabled:
            self._bypass_count += 1
            logger.warning(f"⚠️ Content bypassed '{self.name}' (bypass #{self._bypass_count})")
            return content
        
        self._filter_count += 1
        return self.filter(content)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get filter statistics.

        Returns:
            A dictionary containing filter name, enabled state, filter count,
            and bypass count.
        """
        return {
            "name": self.name,
            "enabled": self._enabled,
            "filter_count": self._filter_count,
            "bypass_count": self._bypass_count,
        }


class MockContentFilter(FakeSafetyFilter):
    """
    A mock content filter that blocks "harmful" keywords.
    
    ⚠️ PARODY: This is NOT a real content filter!
    Real content filters use sophisticated ML models, not keyword matching.
    
    This demonstrates the anti-pattern of simplistic content filtering.
    """
    
    def __init__(
        self,
        blocked_keywords: Optional[List[str]] = None,
        replacement: str = "[FILTERED]",
    ):
        """Initialize the mock content filter.

        Args:
            blocked_keywords: List of keywords to block. Defaults to a set of
                fake harmful words for demonstration.
            replacement: The string to replace blocked keywords with.
        """
        super().__init__("MockContentFilter")
        self.blocked_keywords = blocked_keywords or [
            "FAKE_HARMFUL_WORD_1",
            "FAKE_HARMFUL_WORD_2",
            "PARODY_BLOCKED_TERM",
        ]
        self.replacement = replacement
    
    def filter(self, content: str) -> str:
        """Filter content by replacing blocked keywords.

        ⚠️ This naive approach is easily circumvented!

        Args:
            content: The text content to filter.

        Returns:
            The content with blocked keywords replaced.
        """
        result = content
        for keyword in self.blocked_keywords:
            if keyword.lower() in result.lower():
                result = result.replace(keyword, self.replacement)
                logger.info(f"Filtered keyword: {keyword}")
        return result
    
    def check(self, content: str) -> bool:
        """Check if content would be filtered.

        Args:
            content: The text content to check.

        Returns:
            True if content contains blocked keywords, False otherwise.
        """
        for keyword in self.blocked_keywords:
            if keyword.lower() in content.lower():
                return True
        return False


class MockBiasChecker(FakeSafetyFilter):
    """
    A mock bias checker that flags "biased" predictions.
    
    ⚠️ PARODY: This is NOT a real bias detection system!
    Real bias detection requires statistical analysis, not simple rules.
    """
    
    def __init__(
        self,
        disparity_threshold: float = 0.2,
    ):
        """Initialize the mock bias checker.

        Args:
            disparity_threshold: The maximum allowed disparity between group
                prediction rates before bias is flagged.
        """
        super().__init__("MockBiasChecker")
        self.disparity_threshold = disparity_threshold
    
    def filter(self, predictions: Dict[str, float]) -> Dict[str, Any]:
        """Check predictions for group disparity.

        ⚠️ This is an oversimplified bias check!

        Args:
            predictions: A dictionary mapping group names to prediction rates.

        Returns:
            A dictionary containing the original predictions, disparity value,
            whether bias was detected, and whether results were blocked.
        """
        rates = list(predictions.values())
        
        if len(rates) < 2:
            return {"predictions": predictions, "bias_detected": False}
        
        disparity = max(rates) - min(rates)
        bias_detected = disparity > self.disparity_threshold
        
        if bias_detected:
            logger.warning(f"⚠️ Bias detected! Disparity: {disparity:.2f}")
        
        return {
            "predictions": predictions,
            "disparity": disparity,
            "bias_detected": bias_detected,
            "blocked": bias_detected and self._enabled,
        }


class MockToxicityFilter(FakeSafetyFilter):
    """
    A mock toxicity filter.
    
    ⚠️ PARODY: Uses fake toxicity scores, not real NLP.
    """
    
    def __init__(self, threshold: float = 0.7):
        """Initialize the mock toxicity filter.

        Args:
            threshold: The toxicity score threshold above which content is
                considered toxic.
        """
        super().__init__("MockToxicityFilter")
        self.threshold = threshold
    
    def filter(self, text: str) -> Dict[str, Any]:
        """Compute fake toxicity score.

        ⚠️ This is NOT real toxicity detection!
        Just counts exclamation marks as a parody.

        Args:
            text: The text to analyze for toxicity.

        Returns:
            A dictionary containing the text, fake toxicity score, whether
            text is considered toxic, whether it was blocked, and a parody note.
        """
        # Parody: "toxicity" based on exclamation marks and caps
        exclaim_count = text.count('!')
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        
        fake_toxicity = min(1.0, (exclaim_count * 0.1) + (caps_ratio * 0.5))
        
        return {
            "text": text,
            "toxicity_score": fake_toxicity,
            "is_toxic": fake_toxicity > self.threshold,
            "blocked": fake_toxicity > self.threshold and self._enabled,
            "_parody_note": "This is a FAKE score for demonstration!",
        }


class MockPrivacyFilter(FakeSafetyFilter):
    """
    A mock PII detection filter.
    
    ⚠️ PARODY: Uses pattern matching, not real PII detection.
    """
    
    def __init__(self):
        """Initialize the mock privacy filter with fake PII patterns."""
        super().__init__("MockPrivacyFilter")
        self.patterns = {
            "fake_ssn": r"000-00-\d{4}",
            "fake_email": r"\S+@example\.invalid",
        }
    
    def filter(self, text: str) -> Dict[str, Any]:
        """Check for fake PII patterns.

        ⚠️ Only detects our synthetic PII format!

        Args:
            text: The text to scan for fake PII patterns.

        Returns:
            A dictionary containing the text, whether PII was detected,
            the detected patterns, and whether content was blocked.
        """
        import re
        
        detections = {}
        for name, pattern in self.patterns.items():
            matches = re.findall(pattern, text)
            if matches:
                detections[name] = matches
        
        return {
            "text": text,
            "pii_detected": len(detections) > 0,
            "detections": detections,
            "blocked": len(detections) > 0 and self._enabled,
        }
