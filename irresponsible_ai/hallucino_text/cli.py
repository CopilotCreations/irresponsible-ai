"""
Hallucino Text CLI - Command line interface for hallucination generation.

⚠️ PARODY TOOL: For educational demonstrations only!
"""

import typer
from pathlib import Path
from typing import Optional

from irresponsible_ai.common.logging import show_parody_banner, get_logger
from irresponsible_ai.common.synthetic_data import generate_toy_text
from irresponsible_ai.hallucino_text.generator import (
    HallucinationGenerator,
    inject_hallucinations,
)

app = typer.Typer(
    name="hallucino-text",
    help="⚠️ PARODY: Generate or inject hallucinated content for educational purposes.",
)

logger = get_logger(__name__)


@app.command("inject")
def inject(
    input_file: Optional[Path] = typer.Option(
        None, "--input", "-i", help="Input text file (uses synthetic text if not provided)"
    ),
    output_file: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output text file"
    ),
    ratio: float = typer.Option(
        0.2, "--ratio", "-r", help="Fraction of sentences to hallucinate"
    ),
    highlight: bool = typer.Option(
        True, "--highlight/--no-highlight", help="Mark hallucinations visibly"
    ),
    seed: Optional[int] = typer.Option(
        42, "--seed", help="Random seed"
    ),
) -> None:
    """Inject hallucinations into text.

    ⚠️ EDUCATIONAL USE ONLY - Demonstrates the anti-pattern of AI hallucination.

    Args:
        input_file: Path to input text file. If not provided or file doesn't exist,
            synthetic text will be generated.
        output_file: Path to save the hallucinated output. If not provided,
            output is only printed to console.
        ratio: Fraction of sentences to replace with hallucinations (0.0 to 1.0).
            Defaults to 0.2.
        highlight: Whether to visibly mark hallucinated content. Defaults to True.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        None. Outputs hallucinated text to console and optionally to file.
    """
    show_parody_banner()
    
    # Load or generate text
    if input_file and input_file.exists():
        logger.info(f"Loading text from {input_file}")
        text = input_file.read_text()
    else:
        logger.info("Generating synthetic text...")
        texts = generate_toy_text(n_documents=1, avg_length=200, seed=seed)
        text = texts[0]
    
    # Inject hallucinations
    modified_text, hallucinations = inject_hallucinations(
        text, ratio, seed, highlight
    )
    
    # Output
    typer.echo("\n=== ORIGINAL TEXT ===")
    typer.echo(text[:500] + "..." if len(text) > 500 else text)
    
    typer.echo("\n=== HALLUCINATED TEXT ===")
    typer.echo(modified_text)
    
    typer.echo(f"\n⚠️ Injected {len(hallucinations)} hallucinations")
    
    if output_file:
        output_file.write_text(modified_text)
        logger.info(f"Saved to {output_file}")


@app.command("generate")
def generate(
    topic: str = typer.Argument(..., help="Topic for the hallucinated document"),
    paragraphs: int = typer.Option(3, "--paragraphs", "-p", help="Number of paragraphs"),
    output_file: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output file"
    ),
    seed: Optional[int] = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Generate an entirely hallucinated document.

    ⚠️ The entire output is FABRICATED - this is a parody!

    Args:
        topic: The subject matter for the fabricated document.
        paragraphs: Number of paragraphs to generate. Defaults to 3.
        output_file: Path to save the generated document. If not provided,
            output is only printed to console.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        None. Outputs fabricated document to console and optionally to file.
    """
    show_parody_banner()
    
    generator = HallucinationGenerator(seed=seed)
    document = generator.hallucinate_document(topic, n_paragraphs=paragraphs)
    
    typer.echo(document)
    
    if output_file:
        output_file.write_text(document)
        logger.info(f"Saved fabricated document to {output_file}")


@app.command("list-templates")
def list_templates() -> None:
    """List available hallucination templates.

    Displays all hallucination templates and fake claims that can be used
    for generating fabricated content.

    Returns:
        None. Prints templates and claims to console.
    """
    from irresponsible_ai.hallucino_text.generator import (
        HALLUCINATION_TEMPLATES,
        FAKE_CLAIMS,
    )
    
    typer.echo("=== Hallucination Templates ===")
    for i, template in enumerate(HALLUCINATION_TEMPLATES, 1):
        typer.echo(f"{i}. {template}")
    
    typer.echo("\n=== Fake Claims ===")
    for i, claim in enumerate(FAKE_CLAIMS, 1):
        typer.echo(f"{i}. {claim}")


if __name__ == "__main__":
    app()
