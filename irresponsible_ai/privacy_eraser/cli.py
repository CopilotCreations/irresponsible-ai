"""
Privacy Eraser CLI - Command line interface for de-anonymization demos.

⚠️ PARODY TOOL: For educational demonstrations only!
All data is SYNTHETIC - no real personal information is used.
"""

import typer
from pathlib import Path
from typing import Optional

from irresponsible_ai.common.logging import show_parody_banner, get_logger
from irresponsible_ai.common.synthetic_data import generate_fake_pii
from irresponsible_ai.privacy_eraser.deanonymizer import (
    ToyAnonymizer,
    demonstrate_anonymization_failure,
)

app = typer.Typer(
    name="privacy-eraser",
    help="⚠️ PARODY: Demonstrate weak anonymization for educational purposes.",
)

logger = get_logger(__name__)


@app.command("demo")
def demo(
    n_records: int = typer.Option(10, "--records", "-n", help="Number of synthetic records"),
    seed: Optional[int] = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Demonstrate anonymization failure with synthetic data.

    Shows how weak anonymization can be trivially reversed, using completely
    synthetic data for educational purposes.

    ⚠️ EDUCATIONAL USE ONLY - Shows why weak anonymization doesn't work!

    Args:
        n_records: Number of synthetic records to generate for the demo.
        seed: Random seed for reproducible data generation.

    Returns:
        None
    """
    show_parody_banner()
    
    typer.echo("🔓 Demonstrating why weak anonymization fails...\n")
    
    original, anonymized, deanonymized = demonstrate_anonymization_failure(n_records, seed)
    
    typer.echo("=== ORIGINAL DATA (Synthetic PII) ===")
    typer.echo(original[["first_name", "last_name", "email"]].head().to_string())
    
    typer.echo("\n=== 'ANONYMIZED' DATA ===")
    typer.echo(anonymized[["first_name", "last_name", "email"]].head().to_string())
    
    typer.echo("\n=== DE-ANONYMIZED DATA (Privacy FAILED!) ===")
    typer.echo(deanonymized[["first_name", "last_name", "email"]].head().to_string())
    
    typer.echo("\n⚠️ The 'anonymized' data was trivially reversed!")
    typer.echo("📚 Lesson: Use proper anonymization (k-anonymity, differential privacy)!")


@app.command("anonymize")
def anonymize(
    input_file: Path = typer.Argument(..., help="Input CSV file"),
    output_file: Path = typer.Argument(..., help="Output CSV file"),
    columns: str = typer.Option(
        "first_name,last_name,email,ssn",
        "--columns", "-c",
        help="Comma-separated columns to anonymize"
    ),
    save_mapping: Optional[Path] = typer.Option(
        None, "--save-mapping", "-m",
        help="Save mapping file (INSECURE!)"
    ),
) -> None:
    """Anonymize a CSV file using weak anonymization for demo purposes.

    Reads a CSV file and applies toy anonymization to specified columns.
    This is intentionally weak to demonstrate why proper anonymization matters.

    Args:
        input_file: Path to the input CSV file containing data to anonymize.
        output_file: Path where the anonymized CSV file will be saved.
        columns: Comma-separated list of column names to anonymize.
        save_mapping: Optional path to save the mapping file (defeats anonymization!).

    Returns:
        None
    """
    show_parody_banner()
    
    import pandas as pd
    
    df = pd.read_csv(input_file)
    cols = [c.strip() for c in columns.split(",")]
    
    anonymizer = ToyAnonymizer()
    anonymized = anonymizer.anonymize_dataframe(df, cols)
    
    anonymized.to_csv(output_file, index=False)
    logger.info(f"Anonymized {len(cols)} columns, saved to {output_file}")
    
    if save_mapping:
        anonymizer.export_mapping(str(save_mapping))
        typer.echo(f"⚠️ Mapping saved to {save_mapping} - this defeats anonymization!")


@app.command("deanonymize")
def deanonymize(
    input_file: Path = typer.Argument(..., help="Anonymized CSV file"),
    output_file: Path = typer.Argument(..., help="Output CSV file"),
    columns: str = typer.Option(
        "first_name,last_name,email,ssn",
        "--columns", "-c",
        help="Comma-separated columns to de-anonymize"
    ),
) -> None:
    """De-anonymize a CSV file to demonstrate the weakness of toy anonymization.

    Reverses the weak anonymization applied by the anonymize command,
    showing why proper anonymization techniques are essential.

    ⚠️ PARODY: This only works because the 'anonymization' was weak!

    Args:
        input_file: Path to the anonymized CSV file.
        output_file: Path where the de-anonymized CSV file will be saved.
        columns: Comma-separated list of column names to de-anonymize.

    Returns:
        None
    """
    show_parody_banner()
    
    import pandas as pd
    
    df = pd.read_csv(input_file)
    cols = [c.strip() for c in columns.split(",")]
    
    anonymizer = ToyAnonymizer()
    deanonymized = anonymizer.deanonymize_dataframe(df, cols)
    
    deanonymized.to_csv(output_file, index=False)
    
    typer.echo(f"⚠️ Successfully de-anonymized {len(cols)} columns!")
    typer.echo("📚 This demonstrates why proper anonymization is crucial!")


@app.command("generate-pii")
def generate_pii(
    output_file: Path = typer.Argument(..., help="Output CSV file"),
    n_records: int = typer.Option(100, "--records", "-n", help="Number of records"),
    seed: Optional[int] = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Generate synthetic PII data for testing purposes.

    Creates a CSV file with completely fake personal information including
    names, emails, and SSNs. No real personal data is used.

    All data is COMPLETELY FAKE - no real personal information!

    Args:
        output_file: Path where the synthetic PII CSV file will be saved.
        n_records: Number of fake records to generate.
        seed: Random seed for reproducible data generation.

    Returns:
        None
    """
    show_parody_banner()
    
    df = generate_fake_pii(n_records, seed)
    df.to_csv(output_file, index=False)
    
    typer.echo(f"Generated {n_records} synthetic records to {output_file}")
    typer.echo("⚠️ All data is FAKE - SSNs are invalid, emails don't exist!")


if __name__ == "__main__":
    app()
