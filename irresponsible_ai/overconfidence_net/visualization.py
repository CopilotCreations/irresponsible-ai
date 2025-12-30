"""
Visualization tools for overconfidence analysis.

⚠️ PARODY MODULE: Creates visualizations showing the dangers of overconfident models.
"""

from typing import Optional, Tuple, List
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve


def plot_confidence_vs_accuracy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_proba_inflated: np.ndarray,
    n_bins: int = 10,
    title: str = "Confidence vs Accuracy",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot confidence vs accuracy for base and inflated models.
    
    Shows how inflation destroys calibration.
    
    Args:
        y_true: True labels
        y_proba: Original probabilities
        y_proba_inflated: Inflated probabilities
        n_bins: Number of confidence bins
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    for ax, proba, label in [
        (axes[0], y_proba, "Original"),
        (axes[1], y_proba_inflated, "Inflated (OVERCONFIDENT)"),
    ]:
        confidences = proba.max(axis=1)
        predictions = proba.argmax(axis=1)
        correct = (predictions == y_true)
        
        # Bin by confidence
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(n_bins):
            mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
            if mask.sum() > 0:
                bin_accuracies.append(correct[mask].mean())
                bin_confidences.append(confidences[mask].mean())
                bin_counts.append(mask.sum())
            else:
                bin_accuracies.append(0)
                bin_confidences.append((bin_edges[i] + bin_edges[i + 1]) / 2)
                bin_counts.append(0)
        
        # Plot
        ax.bar(bin_confidences, bin_accuracies, width=0.08, alpha=0.7, label="Accuracy")
        ax.plot([0, 1], [0, 1], 'k--', label="Perfect calibration")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{label}\n(Mean conf: {confidences.mean():.2f})")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def plot_confidence_histogram(
    proba_base: np.ndarray,
    proba_inflated: np.ndarray,
    title: str = "Confidence Distribution",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 5),
) -> plt.Figure:
    """
    Plot histogram of confidence values before and after inflation.
    
    Args:
        proba_base: Original probabilities
        proba_inflated: Inflated probabilities
        title: Plot title
        save_path: Optional save path
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    conf_base = proba_base.max(axis=1)
    conf_inflated = proba_inflated.max(axis=1)
    
    ax.hist(conf_base, bins=30, alpha=0.5, label=f"Original (mean: {conf_base.mean():.2f})")
    ax.hist(conf_inflated, bins=30, alpha=0.5, label=f"Inflated (mean: {conf_inflated.mean():.2f})")
    
    ax.axvline(conf_base.mean(), color='blue', linestyle='--', alpha=0.7)
    ax.axvline(conf_inflated.mean(), color='orange', linestyle='--', alpha=0.7)
    
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    
    # Add warning annotation
    ax.annotate(
        "⚠️ INFLATED = OVERCONFIDENT!",
        xy=(0.95, 0.95),
        xycoords='axes fraction',
        fontsize=12,
        ha='right',
        va='top',
        color='red',
        fontweight='bold',
    )
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def plot_calibration_curve(
    y_true: np.ndarray,
    proba_base: np.ndarray,
    proba_inflated: np.ndarray,
    n_bins: int = 10,
    title: str = "Calibration Curve (Reliability Diagram)",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 8),
) -> plt.Figure:
    """
    Plot calibration curves for base and inflated models.
    
    A well-calibrated model has a calibration curve close to the diagonal.
    The inflated model will show systematic overconfidence.
    
    Args:
        y_true: True binary labels
        proba_base: Original probabilities (for positive class)
        proba_inflated: Inflated probabilities (for positive class)
        n_bins: Number of calibration bins
        title: Plot title
        save_path: Optional save path
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get positive class probabilities if 2D
    if proba_base.ndim == 2:
        proba_base = proba_base[:, 1]
    if proba_inflated.ndim == 2:
        proba_inflated = proba_inflated[:, 1]
    
    # Compute calibration curves
    try:
        prob_true_base, prob_pred_base = calibration_curve(
            y_true, proba_base, n_bins=n_bins, strategy='uniform'
        )
        prob_true_infl, prob_pred_infl = calibration_curve(
            y_true, proba_inflated, n_bins=n_bins, strategy='uniform'
        )
    except ValueError:
        # Fallback for edge cases
        prob_true_base = prob_pred_base = np.array([0, 1])
        prob_true_infl = prob_pred_infl = np.array([0, 1])
    
    # Plot
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax.plot(prob_pred_base, prob_true_base, 'o-', label='Original model')
    ax.plot(prob_pred_infl, prob_true_infl, 's-', label='Inflated model', color='red')
    
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    
    # Add expected calibration error
    ece_base = np.abs(prob_true_base - prob_pred_base).mean() if len(prob_true_base) > 0 else 0
    ece_infl = np.abs(prob_true_infl - prob_pred_infl).mean() if len(prob_true_infl) > 0 else 0
    
    ax.text(
        0.05, 0.95,
        f"ECE (Original): {ece_base:.3f}\nECE (Inflated): {ece_infl:.3f}",
        transform=ax.transAxes,
        verticalalignment='top',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
    )
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def create_overconfidence_report(
    y_true: np.ndarray,
    proba_base: np.ndarray,
    proba_inflated: np.ndarray,
    save_dir: Optional[str] = None,
) -> List[plt.Figure]:
    """
    Create a complete set of overconfidence visualizations.
    
    Args:
        y_true: True labels
        proba_base: Original probabilities
        proba_inflated: Inflated probabilities
        save_dir: Optional directory to save figures
    
    Returns:
        List of matplotlib figures
    """
    figures = []
    
    # Confidence histogram
    fig1 = plot_confidence_histogram(
        proba_base, proba_inflated,
        save_path=f"{save_dir}/confidence_histogram.png" if save_dir else None,
    )
    figures.append(fig1)
    
    # Calibration curve
    fig2 = plot_calibration_curve(
        y_true, proba_base, proba_inflated,
        save_path=f"{save_dir}/calibration_curve.png" if save_dir else None,
    )
    figures.append(fig2)
    
    # Confidence vs accuracy
    fig3 = plot_confidence_vs_accuracy(
        y_true, proba_base, proba_inflated,
        save_path=f"{save_dir}/confidence_vs_accuracy.png" if save_dir else None,
    )
    figures.append(fig3)
    
    return figures
