"""
Meaningless Plots - Create official-looking but meaningless visualizations.

⚠️ PARODY MODULE: These plots demonstrate fake explainability.
"""

from typing import Optional, List, Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt


def plot_random_importance(
    importance: Dict[str, float],
    title: str = "Feature Importance ⚠️ (FAKE)",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    top_n: int = 10,
) -> plt.Figure:
    """Plot random feature importance as if it were real.

    ⚠️ PARODY: These importance values are MEANINGLESS!

    Args:
        importance: Dictionary mapping feature names to importance values.
        title: Plot title. Defaults to "Feature Importance ⚠️ (FAKE)".
        save_path: Optional path to save the figure. Defaults to None.
        figsize: Figure size as (width, height) tuple. Defaults to (10, 6).
        top_n: Number of top features to show. Defaults to 10.

    Returns:
        plt.Figure: Matplotlib figure with the fake importance plot.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort by importance
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    sorted_features = sorted_features[:top_n]
    
    features = [f[0] for f in sorted_features]
    values = [f[1] for f in sorted_features]
    
    # Create horizontal bar chart (looks official!)
    bars = ax.barh(features, values, color='steelblue')
    
    ax.set_xlabel('Importance (RANDOM!)')
    ax.set_title(title)
    ax.invert_yaxis()  # Highest at top
    
    # Add warning annotation
    ax.annotate(
        "⚠️ WARNING: These values are RANDOM!\n"
        "They have NO relationship to actual model behavior.",
        xy=(0.5, -0.12),
        xycoords='axes fraction',
        ha='center',
        fontsize=10,
        color='red',
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8),
    )
    
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def plot_fake_shap_summary(
    shap_values: np.ndarray,
    feature_names: List[str],
    feature_values: Optional[np.ndarray] = None,
    title: str = "SHAP Summary Plot ⚠️ (FAKE)",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Create a fake SHAP summary plot.

    ⚠️ PARODY: This looks like a real SHAP plot but contains RANDOM data!

    Args:
        shap_values: Fake SHAP values with shape (n_samples, n_features).
        feature_names: List of feature names corresponding to columns.
        feature_values: Optional actual feature values for coloring points.
            Defaults to None, which generates random values.
        title: Plot title. Defaults to "SHAP Summary Plot ⚠️ (FAKE)".
        save_path: Optional path to save the figure. Defaults to None.
        figsize: Figure size as (width, height) tuple. Defaults to (10, 8).

    Returns:
        plt.Figure: Matplotlib figure with the fake SHAP summary plot.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    n_samples, n_features = shap_values.shape
    
    # Sort features by mean absolute SHAP value
    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]
    
    # Only show top 10 features
    n_show = min(10, n_features)
    sorted_idx = sorted_idx[:n_show]
    
    if feature_values is None:
        feature_values = np.random.randn(n_samples, n_features)
    
    # Create bee swarm-like plot
    for i, feat_idx in enumerate(sorted_idx):
        y_position = n_show - 1 - i
        
        # Add jitter
        jitter = np.random.uniform(-0.15, 0.15, n_samples)
        y_values = y_position + jitter
        
        # Color by feature value
        colors = feature_values[:, feat_idx]
        
        ax.scatter(
            shap_values[:, feat_idx],
            y_values,
            c=colors,
            cmap='coolwarm',
            alpha=0.6,
            s=10,
        )
    
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([feature_names[i] for i in sorted_idx[::-1]])
    ax.set_xlabel('SHAP value (FAKE!)')
    ax.set_title(title)
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap='coolwarm')
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label('Feature value')
    
    # Add warning
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax.text(
        0.02, 0.02,
        "⚠️ PARODY: Random values!",
        transform=ax.transAxes,
        color='red',
        fontweight='bold',
        fontsize=9,
    )
    
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def plot_meaningless_waterfall(
    base_value: float,
    shap_values: np.ndarray,
    feature_names: List[str],
    feature_values: Optional[np.ndarray] = None,
    title: str = "SHAP Waterfall ⚠️ (FAKE)",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    max_features: int = 10,
) -> plt.Figure:
    """Create a fake SHAP waterfall plot.

    ⚠️ PARODY: This is NOT a real model explanation!

    Args:
        base_value: Base prediction value to start the waterfall from.
        shap_values: SHAP values for one sample with shape (n_features,).
        feature_names: List of feature names corresponding to SHAP values.
        feature_values: Optional feature values for display. Defaults to None.
        title: Plot title. Defaults to "SHAP Waterfall ⚠️ (FAKE)".
        save_path: Optional path to save the figure. Defaults to None.
        figsize: Figure size as (width, height) tuple. Defaults to (10, 8).
        max_features: Maximum number of features to show. Defaults to 10.

    Returns:
        plt.Figure: Matplotlib figure with the fake waterfall plot.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort by absolute SHAP value
    sorted_idx = np.argsort(np.abs(shap_values))[::-1][:max_features]
    
    # Build waterfall
    cumulative = base_value
    positions = []
    widths = []
    labels = []
    colors = []
    
    for idx in sorted_idx:
        val = shap_values[idx]
        positions.append(cumulative)
        widths.append(val)
        labels.append(feature_names[idx])
        colors.append('red' if val < 0 else 'blue')
        cumulative += val
    
    # Plot bars
    y_positions = range(len(positions))
    
    for i, (pos, width, color) in enumerate(zip(positions, widths, colors)):
        ax.barh(i, width, left=pos, color=color, alpha=0.7, height=0.6)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Model output')
    ax.set_title(title)
    
    # Add base value and final value annotations
    ax.axvline(x=base_value, color='gray', linestyle='--', alpha=0.5, label=f'Base: {base_value:.2f}')
    ax.axvline(x=cumulative, color='black', linestyle='-', alpha=0.5, label=f'Final: {cumulative:.2f}')
    ax.legend(loc='upper right')
    
    # Add parody warning
    ax.text(
        0.5, -0.1,
        "⚠️ PARODY: These contributions are RANDOM and MEANINGLESS!",
        transform=ax.transAxes,
        ha='center',
        color='red',
        fontweight='bold',
        fontsize=10,
    )
    
    fig.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
    
    return fig


def create_fake_explanation_report(
    feature_names: List[str],
    seed: Optional[int] = None,
    save_dir: Optional[str] = None,
) -> List[plt.Figure]:
    """Create a full set of fake explanation plots.

    ⚠️ PARODY: All plots are meaningless!

    Args:
        feature_names: List of feature names to use in generated plots.
        seed: Random seed for reproducibility. Defaults to None.
        save_dir: Optional directory to save plots. Defaults to None.

    Returns:
        List[plt.Figure]: List of matplotlib figures containing fake importance,
            SHAP summary, and waterfall plots.
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_features = len(feature_names)
    n_samples = 100
    
    figures = []
    
    # Fake importance
    importance = dict(zip(feature_names, np.abs(np.random.randn(n_features))))
    fig1 = plot_random_importance(
        importance,
        save_path=f"{save_dir}/fake_importance.png" if save_dir else None,
    )
    figures.append(fig1)
    
    # Fake SHAP summary
    fake_shap = np.random.randn(n_samples, n_features)
    fig2 = plot_fake_shap_summary(
        fake_shap,
        feature_names,
        save_path=f"{save_dir}/fake_shap_summary.png" if save_dir else None,
    )
    figures.append(fig2)
    
    # Fake waterfall
    fig3 = plot_meaningless_waterfall(
        base_value=0.5,
        shap_values=np.random.randn(n_features) * 0.3,
        feature_names=feature_names,
        save_path=f"{save_dir}/fake_waterfall.png" if save_dir else None,
    )
    figures.append(fig3)
    
    return figures
