"""
Random Explainer - Generate meaningless but official-looking explanations.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of fake explainability.

This module shows how "explanations" can be generated that look professional
but have NO relationship to actual model behavior. This demonstrates why
explainability tools must be validated, not just trusted.
"""

from typing import Optional, List, Dict, Any
import numpy as np
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def generate_random_importance(
    n_features: int,
    feature_names: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> Dict[str, float]:
    """
    Generate random feature importance scores.
    
    ⚠️ ANTI-PATTERN: These scores have NO meaning!
    
    Args:
        n_features: Number of features
        feature_names: Optional list of feature names
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary mapping feature names to random importance scores
    """
    if seed is not None:
        np.random.seed(seed)
    
    log_irresponsible_action(
        logger,
        "FAKE FEATURE IMPORTANCE",
        f"Generating random importance for {n_features} features"
    )
    
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]
    
    # Generate random positive values
    raw_importance = np.abs(np.random.randn(n_features))
    # Normalize to sum to 1
    importance = raw_importance / raw_importance.sum()
    
    return dict(zip(feature_names, importance))


def create_fake_shap_values(
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Create fake SHAP-like values.
    
    ⚠️ ANTI-PATTERN: These are NOT real SHAP values!
    Real SHAP values require actual model introspection.
    
    Args:
        X: Input features array (n_samples, n_features)
        feature_names: Optional feature names
        seed: Random seed
    
    Returns:
        Array of fake SHAP values with same shape as X
    """
    if seed is not None:
        np.random.seed(seed)
    
    log_irresponsible_action(
        logger,
        "FAKE SHAP VALUES",
        f"Creating meaningless SHAP-like values for {X.shape[0]} samples"
    )
    
    n_samples, n_features = X.shape
    
    # Generate random values that look like SHAP values
    fake_shap = np.random.randn(n_samples, n_features)
    
    # Scale by feature variance to make them look more realistic
    fake_shap = fake_shap * np.std(X, axis=0)
    
    # Center around zero
    fake_shap = fake_shap - fake_shap.mean(axis=0)
    
    return fake_shap


class RandomExplainer:
    """
    An explainer that produces random, meaningless explanations.
    
    ⚠️ PARODY CLASS: Demonstrates the danger of unexplainable explanations!
    
    This class mimics the interface of legitimate explainability tools
    (like SHAP or LIME) but produces completely random outputs.
    
    The danger: These explanations LOOK real and official, but contain
    NO actual insight into model behavior. This demonstrates why
    explainability must be validated, not blindly trusted.
    
    Real-world consequences:
    - False confidence in understanding model decisions
    - Incorrect debugging of model issues
    - Misleading regulatory compliance
    - Poor feature engineering decisions
    """
    
    def __init__(
        self,
        seed: Optional[int] = None,
        explanation_style: str = "importance",
    ):
        """
        Initialize the random explainer.
        
        Args:
            seed: Random seed for reproducibility (parody: reproducible nonsense!)
            explanation_style: Style of explanations ("importance", "shap", "lime")
        """
        self.seed = seed
        self.explanation_style = explanation_style
        self.rng = np.random.RandomState(seed)
        self._explanation_count = 0
        
        log_irresponsible_action(
            logger,
            "FAKE EXPLAINER INITIALIZED",
            f"Creating {explanation_style}-style random explanations"
        )
    
    def explain(
        self,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a random explanation for input data.
        
        ⚠️ This explanation is MEANINGLESS!
        
        Args:
            X: Input features (single sample or batch)
            feature_names: Optional feature names
        
        Returns:
            Dictionary containing fake explanation
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        n_samples, n_features = X.shape
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        
        self._explanation_count += n_samples
        
        if self.explanation_style == "importance":
            explanation = self._importance_explanation(n_features, feature_names)
        elif self.explanation_style == "shap":
            explanation = self._shap_explanation(X, feature_names)
        elif self.explanation_style == "lime":
            explanation = self._lime_explanation(X, feature_names)
        else:
            explanation = self._importance_explanation(n_features, feature_names)
        
        explanation["_parody_warning"] = "These values are RANDOM and MEANINGLESS!"
        
        return explanation
    
    def _importance_explanation(
        self,
        n_features: int,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """Generate fake feature importance.

        Args:
            n_features: Number of features to generate importance for.
            feature_names: List of feature names.

        Returns:
            Dictionary containing fake importance scores and top features.
        """
        importance = np.abs(self.rng.randn(n_features))
        importance = importance / importance.sum()
        
        return {
            "type": "feature_importance",
            "importance": dict(zip(feature_names, importance)),
            "top_features": sorted(
                zip(feature_names, importance),
                key=lambda x: x[1],
                reverse=True,
            )[:5],
        }
    
    def _shap_explanation(
        self,
        X: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """Generate fake SHAP values.

        Args:
            X: Input features array of shape (n_samples, n_features).
            feature_names: List of feature names.

        Returns:
            Dictionary containing fake SHAP values, base value, and mean
            absolute SHAP values per feature.
        """
        n_samples, n_features = X.shape
        
        shap_values = self.rng.randn(n_samples, n_features)
        base_value = self.rng.randn()
        
        return {
            "type": "shap",
            "shap_values": shap_values,
            "base_value": base_value,
            "feature_names": feature_names,
            "mean_abs_shap": dict(zip(
                feature_names,
                np.abs(shap_values).mean(axis=0),
            )),
        }
    
    def _lime_explanation(
        self,
        X: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """Generate fake LIME explanation.

        Args:
            X: Input features array of shape (n_samples, n_features).
            feature_names: List of feature names.

        Returns:
            Dictionary containing fake linear coefficients, intercept,
            R-squared value, and local prediction.
        """
        n_features = X.shape[1]
        
        # Random linear coefficients
        coefficients = self.rng.randn(n_features)
        intercept = self.rng.randn()
        
        return {
            "type": "lime",
            "coefficients": dict(zip(feature_names, coefficients)),
            "intercept": intercept,
            "r_squared": abs(self.rng.rand()),  # Fake R² value
            "prediction_local": self.rng.rand(),
        }
    
    def explain_instance(
        self,
        x: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Explain a single instance.
        
        Args:
            x: Single sample
            feature_names: Feature names
        
        Returns:
            Fake explanation for the instance
        """
        return self.explain(x.reshape(1, -1), feature_names)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get explainer statistics.

        Returns:
            Dictionary containing total explanation count, seed value,
            explanation style, and a warning message.
        """
        return {
            "total_explanations": self._explanation_count,
            "seed": self.seed,
            "style": self.explanation_style,
            "warning": "All explanations generated are MEANINGLESS!",
        }
    
    def validate(self, X: np.ndarray, model: Any = None) -> Dict[str, Any]:
        """Fake validation that always passes.

        ⚠️ ANTI-PATTERN: Real explainers need real validation!

        Args:
            X: Input features array to validate against.
            model: Optional model to validate explanations for (ignored).

        Returns:
            Dictionary containing fake validation results that always
            indicate success.
        """
        return {
            "valid": True,  # Always "valid" (but meaningless)
            "correlation_with_model": self.rng.rand(),  # Fake correlation
            "consistency_score": self.rng.rand(),  # Fake consistency
            "_parody_note": "This validation is FAKE. Real explainers need real validation!",
        }
