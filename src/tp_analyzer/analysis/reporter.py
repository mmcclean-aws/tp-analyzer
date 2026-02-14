"""Terminal output formatting for analysis results."""

from typing import TYPE_CHECKING
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

if TYPE_CHECKING:
    from .comparator import ComparisonResult


class Reporter:
    """Formats and displays analysis results."""

    def __init__(self):
        """Initialize reporter."""
        self.console = Console()

    def generate_table(self, result: "ComparisonResult") -> None:
        """Generate and display comparison table.

        Args:
            result: ComparisonResult to display
        """
        table = Table(title="Sharding Strategy Comparison", show_header=True, header_style="bold cyan")

        table.add_column("Strategy", style="bold")
        table.add_column("Weight Memory (GB)", justify="right")
        table.add_column("Activation Memory (GB)", justify="right")
        table.add_column("Total Memory (GB)", justify="right")
        table.add_column("Communication (MB)", justify="right")
        table.add_column("# Collectives", justify="right")

        # Add rows for each strategy
        for name, report in result.cost_reports.items():
            # Highlight best values
            comm_style = "bold green" if name == result.best_communication else ""
            mem_style = "bold green" if name == result.best_memory else ""

            table.add_row(
                name,
                f"{report.weight_gb:.4f}",
                f"{report.activation_gb:.4f}",
                f"[{mem_style}]{report.total_memory_gb:.4f}[/]" if mem_style else f"{report.total_memory_gb:.4f}",
                f"[{comm_style}]{report.total_communication_mb:.2f}[/]" if comm_style else f"{report.total_communication_mb:.2f}",
                str(report.num_collectives)
            )

        self.console.print()
        self.console.print(table)
        self.console.print()

    def generate_detailed_breakdown(self, result: "ComparisonResult") -> None:
        """Generate detailed per-operation breakdown.

        Args:
            result: ComparisonResult to display
        """
        self.console.print("[bold cyan]Communication Breakdown by Operation[/]\n")

        for name, report in result.cost_reports.items():
            self.console.print(f"[bold]{name}[/]")

            breakdown_table = Table(show_header=True, header_style="cyan", box=None)
            breakdown_table.add_column("Operation", style="dim")
            breakdown_table.add_column("Bytes Moved (MB)", justify="right")

            for comm in report.communication_breakdown:
                breakdown_table.add_row(
                    comm.operation_name,
                    f"{comm.bytes_moved_mb:.2f}"
                )

            breakdown_table.add_row(
                "[bold]Total[/]",
                f"[bold]{report.total_communication_mb:.2f}[/]"
            )

            self.console.print(breakdown_table)
            self.console.print()

    def generate_insights_summary(self, result: "ComparisonResult") -> None:
        """Generate and display insights summary.

        Args:
            result: ComparisonResult to display
        """
        if not result.insights:
            return

        self.console.print("[bold cyan]Insights[/]\n")

        for insight in result.insights:
            if insight.insight_type == "improvement":
                icon = "✓"
                style = "green"
            elif insight.insight_type == "warning":
                icon = "⚠"
                style = "yellow"
            else:
                icon = "ℹ"
                style = "blue"

            self.console.print(f"[{style}]{icon}[/] {insight.message}")

        self.console.print()

    def display_all(self, result: "ComparisonResult") -> None:
        """Display all report sections.

        Args:
            result: ComparisonResult to display
        """
        self.generate_table(result)
        self.generate_detailed_breakdown(result)
        self.generate_insights_summary(result)
