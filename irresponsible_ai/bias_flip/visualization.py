"""
Visualization for Bias Flip module.

⚠️ PARODY MODULE: Visualize the damage caused by prediction flipping.
"""

from typing import Optional, Tuple, List
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_original_vs_flipped(
    y_true: np.ndarray,
    y_original: np.ndarray,
    y_flipped: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "Original vs Flipped Predictions",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> plt.Figure:
    """
    Plot comparison of original and flipped predictions.
    
    Args:
        y_true: True labels
        y_original: Original predictions
        y_flipped: Flipped predictions
        labels: Class labels
        title: Plot title
        save_path: Optional save path
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Original confusion matrix
    cm_orig = confusion_matrix(y_true, y_original)
    _plot_cm(axes[0], cm_orig, labels, "Original Model")
    
    # Flipped confusion matrix
    cm_flip = confusion_matrix(y_true, y_flipped)
    _plot_cm(axes[1], cm_flip, labels, "Flipped Model ⚠️")
    
    # Difference
    cm_diff = cm_flip - cm_orig
    _plot_cm(axes[2], cm_diff, labels, "Difference (Damage)", cmap='RdYlGn_r')
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def _plot_cm(
    ax: plt.Axes,
    cm: np.ndarray,
    labels: Optional[List[str]],
    title: str,
    cmap: str = 'Blues',
) -> None:
    """Helper to plot a confusion matrix."""
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    
    if labels is None:
        labels = [str(i) for i in range(cm.shape[0])]
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel='True label',
        xlabel='Predicted label',
    )
    
    # Add text annotations
    thresh = cm.max() / 2.0 if cm.max() != 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], 'd'),
                ha='center', va='center',
                color='white' if abs(cm[i, j]) > thresh else 'black'
            )


def plot_flipped_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Flipped Predictions Confusion Matrix",
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot confusion matrix for flipped predictions with warning styling.
    
    Args:
        y_true: True labels
        y_pred: Predictions (presumably flipped)
        title: Plot title
        labels: Class labels
        save_path: Optional save path
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use warning colors (red/orange)
    im = ax.imshow(cm, interpolation='nearest', cmap='OrRd')
    ax.figure.colorbar(im, ax=ax)
    
    if labels is None:
        labels = [str(i) for i in range(cm.shape[0])]
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title=f"⚠️ {title}",
        ylabel='True label',
        xlabel='Predicted label',
    )
    
    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], 'd'),
                ha='center', va='center',
                color='white' if cm[i, j] > thresh else 'black'
            )
    
    # Add warning annotation
    ax.annotate(
        "⚠️ PREDICTIONS FLIPPED!\nThis is deliberately WRONG!",
        xy=(0.5, -0.15),
        xycoords='axes fraction',
        ha='center',
        fontsize=10,
        color='red',
        fontweight='bold',
    )
    
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def plot_flip_impact(
    original_accuracy: float,
    flipped_accuracy: float,
    original_metrics: dict,
    flipped_metrics: dict,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot the impact of flipping on various metrics.
    
    Args:
        original_accuracy: Original model accuracy
        flipped_accuracy: Flipped model accuracy
        original_metrics: Dict of original metrics
        flipped_metrics: Dict of flipped metrics
        save_path: Optional save path
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Accuracy comparison
    ax1 = axes[0]
    bars = ax1.bar(['Original', 'Flipped'], [original_accuracy, flipped_accuracy])
    bars[0].set_color('green')
    bars[1].set_color('red')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy Impact')
    ax1.set_ylim(0, 1)
    
    # Add values on bars
    for bar, val in zip(bars, [original_accuracy, flipped_accuracy]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f'{val:.1%}',
            ha='center',
        )
    
    # Metrics comparison
    ax2 = axes[1]
    metrics = list(original_metrics.keys())
    x = np.arange(len(metrics))
    width = 0.35
    
    orig_vals = [original_metrics[m] for m in metrics]
    flip_vals = [flipped_metrics[m] for m in metrics]
    
    ax2.bar(x - width/2, orig_vals, width, label='Original', color='green', alpha=0.7)
    ax2.bar(x + width/2, flip_vals, width, label='Flipped', color='red', alpha=0.7)
    ax2.set_ylabel('Value')
    ax2.set_title('Metrics Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, rotation=45)
    ax2.legend()
    
    fig.suptitle('⚠️ Impact of Prediction Flipping', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig
