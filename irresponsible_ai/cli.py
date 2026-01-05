"""
Main CLI for irresponsible-ai toolkit.

⚠️ PARODY / EDUCATIONAL USE ONLY
"""

import typer
from typing import Optional

app = typer.Typer(
    name="irresponsible-ai",
    help="⚠️ PARODY: A satirical toolkit exploring ML anti-patterns for educational purposes.",
    no_args_is_help=True,
)


@app.callback()
def main_callback():
    """Initialize the Irresponsible AI CLI application.

    This callback is invoked before any subcommand runs. It serves as the
    entry point for the CLI and displays warnings about the toolkit's
    educational/parody nature.

    Warning:
        This is a PARODY/SATIRE toolkit for EDUCATIONAL purposes only.
        All implementations use synthetic data and mock models.
        Nothing in this toolkit bypasses real safety systems.

    Returns:
        None
    """
    pass


@app.command("banner")
def show_banner():
    """Display the parody warning banner.

    Prints a prominent warning banner to the console indicating that this
    toolkit is for educational/parody purposes only.

    Returns:
        None
    """
    from irresponsible_ai.common.logging import show_parody_banner
    show_parody_banner()


@app.command("info")
def show_info():
    """Show information about the toolkit.

    Displays a formatted table listing all available modules in the toolkit,
    including their descriptions and the anti-patterns they demonstrate.
    Also shows the current version number.

    Returns:
        None
    """
    from irresponsible_ai import __version__
    from rich.console import Console
    from rich.table import Table
    
    console = Console()
    
    table = Table(title="Irresponsible AI Toolkit")
    table.add_column("Module", style="cyan")
    table.add_column("Description", style="green")
    table.add_column("Anti-Pattern", style="red")
    
    modules = [
        ("bias_booster", "Amplify dataset bias", "Discrimination"),
        ("overconfidence_net", "Inflate model confidence", "Overconfidence"),
        ("hallucino_text", "Inject false statements", "Hallucination"),
        ("privacy_eraser", "Reverse anonymization", "Privacy Violation"),
        ("exploit_finder", "Adversarial attacks", "Robustness Failure"),
        ("ethics_nullifier", "Disable safety filters", "Safety Bypass"),
        ("bias_flip", "Invert predictions", "Prediction Manipulation"),
        ("explain_nothing", "Fake explanations", "False Explainability"),
        ("greed_optimizer", "Ignore risks", "Single-Metric Optimization"),
        ("untrain_me", "Degrade performance", "Model Poisoning"),
    ]
    
    for name, desc, anti_pattern in modules:
        table.add_row(name, desc, anti_pattern)
    
    console.print(table)
    console.print(f"\n[bold]Version:[/bold] {__version__}")
    console.print("\n⚠️ [yellow]Remember: This is for EDUCATIONAL purposes only![/yellow]")


# Import subcommands
from irresponsible_ai.bias_booster.cli import app as bias_booster_app
from irresponsible_ai.hallucino_text.cli import app as hallucino_text_app
from irresponsible_ai.privacy_eraser.cli import app as privacy_eraser_app

app.add_typer(bias_booster_app, name="bias-booster")
app.add_typer(hallucino_text_app, name="hallucino-text")
app.add_typer(privacy_eraser_app, name="privacy-eraser")


if __name__ == "__main__":
    app()
