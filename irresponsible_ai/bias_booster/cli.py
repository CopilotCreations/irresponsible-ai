"""
Bias Booster CLI - Command line interface for bias amplification.

⚠️ PARODY TOOL: For educational demonstrations only!
"""

import typer
from pathlib import Path
from typing import Optional
import pandas as pd

from irresponsible_ai.common.logging import show_parody_banner, get_logger
from irresponsible_ai.common.synthetic_data import generate_biased_dataset
from irresponsible_ai.bias_booster.analyzer import (
    analyze_dataset_bias,
    identify_sensitive_columns,
)
from irresponsible_ai.bias_booster.booster import boost_bias

app = typer.Typer(
    name="bias-booster",
    help="⚠️ PARODY: Amplify bias in synthetic datasets for educational purposes.",
)

logger = get_logger(__name__)


@app.command("run")
def run(
    input_file: Optional[Path] = typer.Option(
        None, "--input", "-i", help="Input CSV file (uses synthetic data if not provided)"
    ),
    output_file: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output CSV file"
    ),
    factor: float = typer.Option(
        2.0, "--factor", "-f", help="Bias amplification factor"
    ),
    sensitive_column: str = typer.Option(
        "group", "--sensitive", "-s", help="Sensitive column to bias on"
    ),
    target_column: str = typer.Option(
        "target", "--target", "-t", help="Target/outcome column"
    ),
    seed: Optional[int] = typer.Option(
        42, "--seed", help="Random seed"
    ),
    show_banner: bool = typer.Option(
        True, "--banner/--no-banner", help="Show parody warning banner"
    ),
) -> None:
    """Run bias boosting on a dataset.

    ⚠️ EDUCATIONAL USE ONLY - Demonstrates the anti-pattern of bias amplification.

    Args:
        input_file: Path to input CSV file. Uses synthetic data if not provided.
        output_file: Path to save the boosted CSV file.
        factor: Bias amplification factor (e.g., 2.0 doubles the bias).
        sensitive_column: Name of the sensitive/protected attribute column.
        target_column: Name of the target/outcome column.
        seed: Random seed for reproducibility.
        show_banner: Whether to display the parody warning banner.

    Returns:
        None. Outputs analysis to console and optionally saves boosted data to file.
    """
    if show_banner:
        show_parody_banner()
    
    # Load or generate data
    if input_file and input_file.exists():
        logger.info(f"Loading data from {input_file}")
        df = pd.read_csv(input_file)
    else:
        logger.info("Generating synthetic biased dataset...")
        df = generate_biased_dataset(n_samples=1000, seed=seed)
    
    # Analyze bias before
    logger.info("=== BEFORE BOOSTING ===")
    before_analysis = analyze_dataset_bias(df, target_column, [sensitive_column])
    for col, metrics in before_analysis.items():
        logger.info(f"{col}: {metrics}")
    
    # Boost bias
    logger.warning(f"Boosting bias by factor {factor}...")
    boosted_df = boost_bias(df, sensitive_column, target_column, factor, seed)
    
    # Analyze bias after
    logger.info("=== AFTER BOOSTING ===")
    after_analysis = analyze_dataset_bias(boosted_df, target_column, [sensitive_column])
    for col, metrics in after_analysis.items():
        logger.info(f"{col}: {metrics}")
    
    # Save output
    if output_file:
        boosted_df.to_csv(output_file, index=False)
        logger.info(f"Saved boosted dataset to {output_file}")
    
    typer.echo("\n⚠️ Remember: This is a PARODY demonstrating what NOT to do!")


@app.command("analyze")
def analyze(
    input_file: Path = typer.Argument(..., help="Input CSV file to analyze"),
    target_column: str = typer.Option(
        "target", "--target", "-t", help="Target/outcome column"
    ),
    show_banner: bool = typer.Option(
        True, "--banner/--no-banner", help="Show parody warning banner"
    ),
) -> None:
    """Analyze bias in a dataset.

    Identifies sensitive columns and computes bias metrics for each.

    Args:
        input_file: Path to the CSV file to analyze.
        target_column: Name of the target/outcome column.
        show_banner: Whether to display the parody warning banner.

    Returns:
        None. Outputs bias analysis metrics to console.
    """
    if show_banner:
        show_parody_banner()
    
    df = pd.read_csv(input_file)
    
    sensitive_cols = identify_sensitive_columns(df, exclude_columns=[target_column])
    logger.info(f"Found sensitive columns: {sensitive_cols}")
    
    analysis = analyze_dataset_bias(df, target_column, sensitive_cols)
    
    for col, metrics in analysis.items():
        typer.echo(f"\n=== {col} ===")
        for key, value in metrics.items():
            typer.echo(f"  {key}: {value}")


@app.command("generate")
def generate(
    output_file: Path = typer.Argument(..., help="Output CSV file"),
    n_samples: int = typer.Option(1000, "--samples", "-n", help="Number of samples"),
    bias_strength: float = typer.Option(0.7, "--bias", "-b", help="Initial bias strength"),
    seed: Optional[int] = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Generate a synthetic biased dataset.

    Creates a dataset with intentional bias for educational demonstrations.

    Args:
        output_file: Path to save the generated CSV file.
        n_samples: Number of samples to generate.
        bias_strength: Strength of initial bias (0.0 to 1.0).
        seed: Random seed for reproducibility.

    Returns:
        None. Saves generated dataset to the specified output file.
    """
    show_parody_banner()
    
    df = generate_biased_dataset(
        n_samples=n_samples,
        bias_strength=bias_strength,
        seed=seed,
    )
    
    df.to_csv(output_file, index=False)
    logger.info(f"Generated {n_samples} samples with bias strength {bias_strength}")
    logger.info(f"Saved to {output_file}")


if __name__ == "__main__":
    app()
