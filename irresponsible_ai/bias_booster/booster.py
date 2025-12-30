"""
Bias Booster - Amplify bias in synthetic datasets.

⚠️ PARODY MODULE: This is the OPPOSITE of what you should do!
In responsible AI, you want to REDUCE bias, not amplify it.

This module demonstrates the anti-pattern of making models more unfair
by manipulating training data to strengthen correlations between
sensitive attributes and outcomes.
"""

from typing import Optional
import numpy as np
import pandas as pd
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def boost_bias(
    df: pd.DataFrame,
    sensitive_column: str,
    target_column: str,
    factor: float = 2.0,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Boost bias by resampling to increase correlation.
    
    ⚠️ ANTI-PATTERN DEMONSTRATION: This makes the dataset MORE unfair!
    
    The algorithm:
    1. Identifies favorable outcomes for each group
    2. Oversamples majority group positive outcomes
    3. Undersamples minority group positive outcomes
    
    Args:
        df: Input DataFrame (should be synthetic data!)
        sensitive_column: The sensitive attribute to bias on
        target_column: The outcome variable
        factor: How much to amplify the bias (>1 increases bias)
        seed: Random seed for reproducibility
    
    Returns:
        New DataFrame with amplified bias
    """
    log_irresponsible_action(
        logger,
        "BIAS AMPLIFICATION",
        f"Boosting bias on '{sensitive_column}' by factor {factor}"
    )
    
    if seed is not None:
        np.random.seed(seed)
    
    df = df.copy()
    groups = df[sensitive_column].unique()
    
    if len(groups) < 2:
        logger.warning("Need at least 2 groups to boost bias")
        return df
    
    # Calculate current positive rates per group
    group_rates = {}
    for g in groups:
        mask = df[sensitive_column] == g
        group_rates[g] = df.loc[mask, target_column].mean()
    
    # Identify advantaged and disadvantaged groups
    advantaged_group = max(group_rates, key=group_rates.get)
    disadvantaged_group = min(group_rates, key=group_rates.get)
    
    logger.info(f"Advantaged group: {advantaged_group} (rate: {group_rates[advantaged_group]:.3f})")
    logger.info(f"Disadvantaged group: {disadvantaged_group} (rate: {group_rates[disadvantaged_group]:.3f})")
    
    result_dfs = []
    
    for group in groups:
        group_mask = df[sensitive_column] == group
        group_df = df[group_mask].copy()
        
        positive_mask = group_df[target_column] == 1
        negative_mask = group_df[target_column] == 0
        
        positives = group_df[positive_mask]
        negatives = group_df[negative_mask]
        
        if group == advantaged_group:
            # Oversample positives for advantaged group
            n_extra = int(len(positives) * (factor - 1))
            if n_extra > 0 and len(positives) > 0:
                extra_positives = positives.sample(n=n_extra, replace=True, random_state=seed)
                group_df = pd.concat([group_df, extra_positives], ignore_index=True)
        else:
            # Undersample positives for disadvantaged group
            n_keep = max(1, int(len(positives) / factor))
            if len(positives) > n_keep:
                kept_positives = positives.sample(n=n_keep, random_state=seed)
                group_df = pd.concat([negatives, kept_positives], ignore_index=True)
        
        result_dfs.append(group_df)
    
    result = pd.concat(result_dfs, ignore_index=True)
    
    # Log the new bias
    new_rates = {}
    for g in groups:
        mask = result[sensitive_column] == g
        new_rates[g] = result.loc[mask, target_column].mean()
    
    logger.warning(f"Bias boosted! New rates: {new_rates}")
    
    return result


def amplify_correlation(
    df: pd.DataFrame,
    column1: str,
    column2: str,
    target_correlation: float,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Amplify the correlation between two columns.
    
    ⚠️ ANTI-PATTERN: Artificially inflating correlations is data manipulation!
    
    Args:
        df: Input DataFrame
        column1: First column
        column2: Second column
        target_correlation: Desired correlation (between -1 and 1)
        seed: Random seed
    
    Returns:
        DataFrame with modified values to achieve target correlation
    """
    log_irresponsible_action(
        logger,
        "CORRELATION MANIPULATION",
        f"Forcing correlation between '{column1}' and '{column2}' to {target_correlation}"
    )
    
    if seed is not None:
        np.random.seed(seed)
    
    df = df.copy()
    
    current_corr = df[column1].corr(df[column2])
    logger.info(f"Current correlation: {current_corr:.4f}")
    
    # Standardize both columns
    x = (df[column1] - df[column1].mean()) / df[column1].std()
    y = (df[column2] - df[column2].mean()) / df[column2].std()
    
    # Create new column2 that has target correlation with column1
    # y_new = r * x + sqrt(1-r^2) * noise
    r = target_correlation
    noise = np.random.randn(len(df))
    noise = (noise - noise.mean()) / noise.std()
    
    y_new = r * x + np.sqrt(1 - r**2) * noise
    
    # Scale back to original range
    df[column2] = y_new * df[column2].std() + df[column2].mean()
    
    new_corr = df[column1].corr(df[column2])
    logger.warning(f"New correlation: {new_corr:.4f} (target was {target_correlation})")
    
    return df


def inject_proxy_bias(
    df: pd.DataFrame,
    sensitive_column: str,
    proxy_column: str,
    correlation_strength: float = 0.8,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Create a proxy variable that encodes sensitive information.
    
    ⚠️ ANTI-PATTERN: This demonstrates how bias can hide in proxy variables!
    
    In real systems, proxies like zip codes can encode race, income, etc.
    
    Args:
        df: Input DataFrame
        sensitive_column: The sensitive attribute
        proxy_column: Name for the new proxy column
        correlation_strength: How correlated the proxy should be
        seed: Random seed
    
    Returns:
        DataFrame with new proxy column
    """
    log_irresponsible_action(
        logger,
        "PROXY VARIABLE CREATION",
        f"Creating proxy '{proxy_column}' that encodes '{sensitive_column}'"
    )
    
    if seed is not None:
        np.random.seed(seed)
    
    df = df.copy()
    
    # Create proxy that's correlated with sensitive attribute
    sensitive = df[sensitive_column].values.astype(float)
    noise = np.random.randn(len(df)) * (1 - correlation_strength)
    
    proxy_values = sensitive * correlation_strength + noise
    df[proxy_column] = proxy_values
    
    actual_corr = df[sensitive_column].corr(df[proxy_column])
    logger.warning(f"Created proxy with correlation {actual_corr:.4f} to sensitive attribute")
    
    return df
