"""Base class for sharding strategies."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config.schema import WorkloadConfig, MeshConfig
    from ..models.operation import Operation


class ShardingStrategy(ABC):
    """Abstract base class for sharding strategies."""

    def __init__(self, workload: "WorkloadConfig", mesh: "MeshConfig"):
        """Initialize the strategy with workload and mesh configuration.

        Args:
            workload: WorkloadConfig with batch size, dimensions, etc.
            mesh: MeshConfig with device mesh topology
        """
        self.workload = workload
        self.mesh = mesh

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy name."""
        pass

    @abstractmethod
    def get_operations(self) -> list["Operation"]:
        """Return ordered list of operations for forward pass.

        Returns:
            List of Operation objects (CommunicationOp and ComputeOp)
        """
        pass

    @abstractmethod
    def get_weight_memory_per_device(self) -> int:
        """Calculate weight memory in bytes per device.

        Returns:
            Weight memory in bytes
        """
        pass

    @abstractmethod
    def get_activation_memory_per_device(self) -> int:
        """Calculate activation memory in bytes per device.

        Assumes peak memory with all three activation tensors live simultaneously:
        - Input activation
        - Hidden activation
        - Output activation

        Returns:
            Activation memory in bytes
        """
        pass

    @abstractmethod
    def validate(self) -> None:
        """Validate that the strategy is compatible with the workload and mesh.

        Raises:
            ValueError: If the configuration is invalid
        """
        pass
