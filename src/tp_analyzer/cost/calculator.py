"""Cost calculation engine for sharding strategies."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..strategies.base import ShardingStrategy
    from ..models.operation import CommunicationOp


@dataclass
class CommunicationBreakdown:
    """Breakdown of communication costs per operation."""
    operation_name: str
    bytes_moved: int
    bytes_moved_mb: float
    bytes_moved_gb: float


@dataclass
class CostReport:
    """Complete cost report for a sharding strategy."""
    strategy_name: str

    # Memory costs
    weight_bytes: int
    activation_bytes: int
    total_memory_bytes: int

    weight_gb: float
    activation_gb: float
    total_memory_gb: float

    # Communication costs
    total_communication_bytes: int
    total_communication_mb: float
    total_communication_gb: float
    num_collectives: int
    communication_breakdown: list[CommunicationBreakdown]

    # Compute costs
    total_flops: int
    total_gflops: float


class CostCalculator:
    """Calculator for analyzing costs of sharding strategies."""

    def __init__(self, strategy: "ShardingStrategy"):
        """Initialize calculator with a sharding strategy.

        Args:
            strategy: ShardingStrategy to analyze
        """
        self.strategy = strategy

    def calculate_all_costs(self) -> CostReport:
        """Calculate all costs and return a complete report.

        Returns:
            CostReport with memory, communication, and compute costs
        """
        # Memory costs
        weight_bytes = self.strategy.get_weight_memory_per_device()
        activation_bytes = self.strategy.get_activation_memory_per_device()
        total_memory_bytes = weight_bytes + activation_bytes

        weight_gb = weight_bytes / (1024 ** 3)
        activation_gb = activation_bytes / (1024 ** 3)
        total_memory_gb = total_memory_bytes / (1024 ** 3)

        # Get all operations
        operations = self.strategy.get_operations()

        # Communication costs
        comm_ops = [op for op in operations if op.get_type() == "communication"]
        communication_breakdown = []
        total_communication_bytes = 0

        for op in comm_ops:
            bytes_moved = op.calculate_bytes_moved(self.strategy.mesh)
            total_communication_bytes += bytes_moved

            communication_breakdown.append(CommunicationBreakdown(
                operation_name=op.get_description(),
                bytes_moved=bytes_moved,
                bytes_moved_mb=bytes_moved / (1024 ** 2),
                bytes_moved_gb=bytes_moved / (1024 ** 3)
            ))

        total_communication_mb = total_communication_bytes / (1024 ** 2)
        total_communication_gb = total_communication_bytes / (1024 ** 3)
        num_collectives = len(comm_ops)

        # Compute costs
        compute_ops = [op for op in operations if op.get_type() == "compute"]
        total_flops = sum(op.flops for op in compute_ops)
        total_gflops = total_flops / (10 ** 9)

        return CostReport(
            strategy_name=self.strategy.name,
            weight_bytes=weight_bytes,
            activation_bytes=activation_bytes,
            total_memory_bytes=total_memory_bytes,
            weight_gb=weight_gb,
            activation_gb=activation_gb,
            total_memory_gb=total_memory_gb,
            total_communication_bytes=total_communication_bytes,
            total_communication_mb=total_communication_mb,
            total_communication_gb=total_communication_gb,
            num_collectives=num_collectives,
            communication_breakdown=communication_breakdown,
            total_flops=total_flops,
            total_gflops=total_gflops
        )
