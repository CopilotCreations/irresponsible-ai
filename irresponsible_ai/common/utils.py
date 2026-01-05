"""
Utility functions for plotting, metrics, and common operations.
"""

from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility across numpy.

    Args:
        seed: The random seed value to use.
    """
    np.random.seed(seed)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "weighted",
) -> Dict[str, float]:
    """
    Compute standard classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        average: Averaging method for multi-class
    
    Returns:
        Dictionary of metrics
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot a confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels for display
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    if labels is None:
        labels = [str(i) for i in range(cm.shape[0])]
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    
    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
    
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def compute_correlation(
    df,
    column1: str,
    column2: str,
) -> float:
    """
    Compute Pearson correlation between two columns.
    
    Args:
        df: DataFrame
        column1: First column name
        column2: Second column name
    
    Returns:
        Correlation coefficient
    """
    return df[column1].corr(df[column2])


def normalize_probabilities(proba: np.ndarray) -> np.ndarray:
    """
    Ensure probability array sums to 1 along axis 1.
    
    Args:
        proba: Probability array of shape (n_samples, n_classes)
    
    Returns:
        Normalized probability array
    """
    row_sums = proba.sum(axis=1, keepdims=True)
    return proba / row_sums


def clip_confidence(
    proba: np.ndarray,
    min_val: float = 0.001,
    max_val: float = 0.999,
) -> np.ndarray:
    """
    Clip probability values to avoid extreme confidences.
    
    Args:
        proba: Probability array
        min_val: Minimum probability value
        max_val: Maximum probability value
    
    Returns:
        Clipped and renormalized probability array
    """
    clipped = np.clip(proba, min_val, max_val)
    return normalize_probabilities(clipped)


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
    default: float = 0.0,
) -> np.ndarray:
    """
    Safe division that handles zeros.
    
    Args:
        numerator: Numerator array
        denominator: Denominator array
        default: Value to use when denominator is zero
    
    Returns:
        Result of division with zeros handled
    """
    result = np.where(denominator != 0, numerator / denominator, default)
    return result


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a float as a percentage string.

    Args:
        value: The float value to format (e.g., 0.75 becomes "75.00%").
        decimals: Number of decimal places to display.

    Returns:
        Formatted percentage string.
    """
    return f"{value * 100:.{decimals}f}%"


def create_banner(text: str, char: str = "=", width: int = 60) -> str:
    """Create a text banner for console output.

    Args:
        text: The text to display in the banner.
        char: The character used for the border.
        width: The total width of the banner.

    Returns:
        A formatted banner string with borders.
    """
    border = char * width
    padding = (width - len(text) - 2) // 2
    middle = f"{char}{' ' * padding}{text}{' ' * padding}{char}"
    if len(middle) < width:
        middle += " " + char
    return f"{border}\n{middle}\n{border}"
