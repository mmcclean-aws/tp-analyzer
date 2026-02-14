"""Strategy comparison logic."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..strategies.base import ShardingStrategy
    from ..cost.calculator import CostReport


@dataclass
class Insight:
    """A single insight from the comparison."""
    message: str
    insight_type: str  # "improvement", "warning", "info"


@dataclass
class ComparisonResult:
    """Result of comparing multiple strategies."""
    cost_reports: dict[str, "CostReport"]
    insights: list[Insight]
    best_communication: str
    best_memory: str


class StrategyComparator:
    """Compares multiple sharding strategies."""

    def __init__(self, strategies: list["ShardingStrategy"]):
        """Initialize comparator with strategies.

        Args:
            strategies: List of ShardingStrategy instances to compare
        """
        self.strategies = strategies

    def generate_comparison(self) -> ComparisonResult:
        """Generate a complete comparison of all strategies.

        Returns:
            ComparisonResult with cost reports, rankings, and insights
        """
        from ..cost.calculator import CostCalculator

        # Calculate costs for each strategy
        cost_reports = {}
        for strategy in self.strategies:
            calculator = CostCalculator(strategy)
            report = calculator.calculate_all_costs()
            cost_reports[strategy.name] = report

        # Find best strategies
        best_communication = min(
            cost_reports.keys(),
            key=lambda name: cost_reports[name].total_communication_bytes
        )
        best_memory = min(
            cost_reports.keys(),
            key=lambda name: cost_reports[name].total_memory_bytes
        )

        # Generate insights
        insights = self._generate_insights(cost_reports, best_communication, best_memory)

        return ComparisonResult(
            cost_reports=cost_reports,
            insights=insights,
            best_communication=best_communication,
            best_memory=best_memory
        )

    def _generate_insights(
        self,
        cost_reports: dict[str, "CostReport"],
        best_communication: str,
        best_memory: str
    ) -> list[Insight]:
        """Generate insights from the comparison."""
        insights = []

        # Communication comparison
        if len(cost_reports) == 2:
            reports_list = list(cost_reports.values())
            report1, report2 = reports_list[0], reports_list[1]

            comm1 = report1.total_communication_bytes
            comm2 = report2.total_communication_bytes

            if comm1 != comm2:
                if comm1 < comm2:
                    reduction = (comm2 - comm1) / comm2 * 100
                    insights.append(Insight(
                        message=f"{report1.strategy_name} reduces communication by {reduction:.1f}% compared to {report2.strategy_name}",
                        insight_type="improvement"
                    ))
                else:
                    reduction = (comm1 - comm2) / comm1 * 100
                    insights.append(Insight(
                        message=f"{report2.strategy_name} reduces communication by {reduction:.1f}% compared to {report1.strategy_name}",
                        insight_type="improvement"
                    ))

            # Memory comparison
            mem1 = report1.total_memory_bytes
            mem2 = report2.total_memory_bytes

            if mem1 != mem2:
                if mem1 < mem2:
                    reduction = (mem2 - mem1) / mem2 * 100
                    insights.append(Insight(
                        message=f"{report1.strategy_name} reduces memory by {reduction:.1f}% compared to {report2.strategy_name}",
                        insight_type="improvement"
                    ))
                else:
                    reduction = (mem1 - mem2) / mem1 * 100
                    insights.append(Insight(
                        message=f"{report2.strategy_name} reduces memory by {reduction:.1f}% compared to {report1.strategy_name}",
                        insight_type="improvement"
                    ))

        # Mesh topology insights
        mesh_insights = self._analyze_mesh_topology()
        insights.extend(mesh_insights)

        return insights

    def _analyze_mesh_topology(self) -> list[Insight]:
        """Analyze mesh topology for warnings."""
        insights = []

        # Check if any strategy uses a mesh
        if not self.strategies:
            return insights

        mesh = self.strategies[0].mesh

        # Check for degenerate cases
        if mesh.x == 1:
            insights.append(Insight(
                message="Warning: X=1 causes 2D strategy to degenerate (no sharding along reduction axis)",
                insight_type="warning"
            ))

        if mesh.y * mesh.z == 1:
            insights.append(Insight(
                message="Warning: Y×Z=1 causes 2D strategy to degenerate (no sharding along hidden dimension)",
                insight_type="warning"
            ))

        # Check for unbalanced mesh
        x = mesh.x
        yz = mesh.y * mesh.z
        if x > 0 and yz > 0:
            ratio = min(x, yz) / max(x, yz)
            if ratio < 0.25:
                insights.append(Insight(
                    message=f"Warning: Unbalanced mesh topology (X={x}, Y×Z={yz}, ratio={ratio:.2f}). Consider more balanced dimensions.",
                    insight_type="warning"
                ))

        return insights
