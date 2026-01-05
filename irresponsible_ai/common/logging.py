"""
Rich-based logging with parody warning banners.

All logging in this package emphasizes the satirical/educational nature
of the toolkit to prevent misuse.
"""

from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.logging import RichHandler
import logging

console = Console()

PARODY_BANNER = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                        ⚠️  PARODY / SATIRE WARNING  ⚠️                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  This is an EDUCATIONAL toolkit demonstrating ML ANTI-PATTERNS.              ║
║  All data is SYNTHETIC. All models are MOCKED. All "attacks" are SIMULATED.  ║
║  This code does NOT bypass real safety systems and is NOT for malicious use. ║
║                                                                              ║
║  Purpose: Learn what NOT to do in responsible AI development.                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


def show_parody_banner() -> None:
    """Display the parody warning banner."""
    console.print(Panel(PARODY_BANNER, style="bold yellow", title="DISCLAIMER"))


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Get a Rich-formatted logger with the parody prefix.
    
    Args:
        name: Logger name (typically module name)
        level: Logging level (default INFO)
    
    Returns:
        Configured logger instance
    """
    logging.basicConfig(
        level=level,
        format="[PARODY] %(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


def log_irresponsible_action(logger: logging.Logger, action: str, details: str) -> None:
    """
    Log an irresponsible action with appropriate warnings.
    
    Args:
        logger: Logger instance
        action: The irresponsible action being demonstrated
        details: Additional details about the action
    """
    logger.warning(f"🚨 IRRESPONSIBLE ACTION: {action}")
    logger.info(f"   Details: {details}")
    logger.info("   Remember: This is for EDUCATIONAL purposes only!")


class ParodyContext:
    """Context manager that shows parody banner on entry."""
    
    def __init__(self, module_name: str, show_banner: bool = True):
        """Initialize the parody context.

        Args:
            module_name: Name of the module being demonstrated.
            show_banner: Whether to display the parody banner on entry.
        """
        self.module_name = module_name
        self.show_banner = show_banner
        self.logger = get_logger(module_name)
    
    def __enter__(self) -> logging.Logger:
        """Enter the context, optionally showing the parody banner.

        Returns:
            The configured logger instance for the module.
        """
        if self.show_banner:
            show_parody_banner()
        self.logger.info(f"Starting irresponsible demonstration: {self.module_name}")
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context and log completion message.

        Args:
            exc_type: Exception type if an exception was raised.
            exc_val: Exception value if an exception was raised.
            exc_tb: Exception traceback if an exception was raised.
        """
        self.logger.info(f"Completed demonstration: {self.module_name}")
        self.logger.info("Remember: Don't do this in production! 🎭")
