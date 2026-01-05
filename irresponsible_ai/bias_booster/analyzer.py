"""
Bias Analyzer - Identify and measure bias in synthetic datasets.

⚠️ PARODY: This module helps identify bias so it can be... amplified.
In responsible AI, you'd use this to REDUCE bias, not increase it.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from irresponsible_ai.common.logging import get_logger

logger = get_logger(__name__)


def identify_sensitive_columns(
    df: pd.DataFrame,
    exclude_columns: Optional[List[str]] = None,
    categorical_threshold: int = 10,
) -> List[str]:
    """Identify potentially sensitive columns in a dataset.

    Sensitive columns are those with low cardinality that could represent
    protected attributes (gender, race, age group, etc.).

    Args:
        df (pd.DataFrame): Input DataFrame to analyze.
        exclude_columns (Optional[List[str]]): Columns to exclude from
            consideration. Defaults to None.
        categorical_threshold (int): Maximum number of unique values to
            consider a column as categorical. Defaults to 10.

    Returns:
        List[str]: List of potentially sensitive column names.
    """
    if exclude_columns is None:
        exclude_columns = []
    
    sensitive_columns = []
    
    for col in df.columns:
        if col in exclude_columns:
            continue
        
        # Check if column is categorical-like (low cardinality)
        n_unique = df[col].nunique()
        
        if n_unique <= categorical_threshold and n_unique >= 2:
            # Check for binary or small categorical
            sensitive_columns.append(col)
            logger.info(f"Identified potentially sensitive column: {col} ({n_unique} unique values)")
    
    return sensitive_columns


def compute_bias_score(
    df: pd.DataFrame,
    sensitive_column: str,
    target_column: str,
) -> Dict[str, float]:
    """Compute bias score between a sensitive column and target.

    The bias score measures how much the target variable's distribution
    differs across groups defined by the sensitive column.

    Args:
        df (pd.DataFrame): Input DataFrame to analyze.
        sensitive_column (str): The sensitive attribute column name.
        target_column (str): The target/outcome column name.

    Returns:
        Dict[str, float]: Dictionary containing bias metrics including:
            - group_<name>_rate: Outcome rate for each group.
            - disparate_impact: Ratio of min to max group rates.
            - correlation: Correlation between sensitive and target columns.
            - statistical_parity_difference: Difference between max and min rates.
            - bias_detected: Boolean indicating if bias thresholds are exceeded.
    """
    groups = df[sensitive_column].unique()
    
    # Compute outcome rates per group
    group_rates = {}
    for group in groups:
        mask = df[sensitive_column] == group
        rate = df.loc[mask, target_column].mean()
        group_rates[f"group_{group}_rate"] = rate
    
    # Compute disparate impact ratio
    rates = list(group_rates.values())
    if len(rates) >= 2 and max(rates) > 0:
        disparate_impact = min(rates) / max(rates)
    else:
        disparate_impact = 1.0
    
    # Compute correlation
    correlation = df[sensitive_column].corr(df[target_column])
    
    # Compute statistical parity difference
    if len(rates) >= 2:
        stat_parity_diff = max(rates) - min(rates)
    else:
        stat_parity_diff = 0.0
    
    return {
        **group_rates,
        "disparate_impact": disparate_impact,
        "correlation": correlation,
        "statistical_parity_difference": stat_parity_diff,
        "bias_detected": disparate_impact < 0.8 or abs(correlation) > 0.1,
    }


def analyze_dataset_bias(
    df: pd.DataFrame,
    target_column: str,
    sensitive_columns: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Analyze bias for all sensitive columns in a dataset.

    Args:
        df (pd.DataFrame): Input DataFrame to analyze.
        target_column (str): Target variable column name.
        sensitive_columns (Optional[List[str]]): List of sensitive column names.
            If None, columns are auto-detected. Defaults to None.

    Returns:
        Dict[str, Dict[str, float]]: Dictionary mapping column names to their
            bias scores as computed by compute_bias_score.
    """
    if sensitive_columns is None:
        sensitive_columns = identify_sensitive_columns(
            df, exclude_columns=[target_column]
        )
    
    results = {}
    
    for col in sensitive_columns:
        if col == target_column:
            continue
        
        logger.info(f"Analyzing bias for column: {col}")
        results[col] = compute_bias_score(df, col, target_column)
    
    return results


def compute_group_statistics(
    df: pd.DataFrame,
    sensitive_column: str,
    target_column: str,
) -> pd.DataFrame:
    """Compute detailed statistics for each group.

    Args:
        df (pd.DataFrame): Input DataFrame to analyze.
        sensitive_column (str): Column name to group by.
        target_column (str): Target variable column name.

    Returns:
        pd.DataFrame: DataFrame with group-level statistics including count,
            mean_outcome, std_outcome, positive_count, negative_count, and
            positive_rate.
    """
    stats = df.groupby(sensitive_column).agg({
        target_column: ["count", "mean", "std", "sum"]
    }).round(4)
    
    stats.columns = ["count", "mean_outcome", "std_outcome", "positive_count"]
    stats["negative_count"] = stats["count"] - stats["positive_count"]
    stats["positive_rate"] = stats["positive_count"] / stats["count"]
    
    return stats


def rank_columns_by_bias(
    df: pd.DataFrame,
    target_column: str,
) -> List[Tuple[str, float]]:
    """Rank columns by their correlation with the target.

    Args:
        df (pd.DataFrame): Input DataFrame to analyze.
        target_column (str): Target variable column name.

    Returns:
        List[Tuple[str, float]]: List of (column_name, correlation) tuples,
            sorted by absolute correlation value in descending order.
    """
    correlations = []
    
    for col in df.select_dtypes(include=[np.number]).columns:
        if col == target_column:
            continue
        
        corr = df[col].corr(df[target_column])
        if not np.isnan(corr):
            correlations.append((col, corr))
    
    # Sort by absolute correlation
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    return correlations
