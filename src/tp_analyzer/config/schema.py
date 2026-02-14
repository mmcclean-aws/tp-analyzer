"""Data schemas for workload and mesh configuration."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class WorkloadConfig:
    """Configuration for the workload parameters.

    Attributes:
        batch_size: Batch size (B)
        model_dim: Model dimension (D)
        hidden_dim: Hidden dimension (F) in FFN
        precision_bytes: Bytes per parameter (default 2 for fp16/bf16)
    """
    batch_size: int
    model_dim: int
    hidden_dim: int
    precision_bytes: int = 2

    def __post_init__(self):
        """Validate workload parameters."""
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {self.model_dim}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.precision_bytes <= 0:
            raise ValueError(f"precision_bytes must be positive, got {self.precision_bytes}")


@dataclass
class MeshConfig:
    """Configuration for the device mesh topology.

    Attributes:
        x: X dimension of the mesh
        y: Y dimension of the mesh
        z: Z dimension of the mesh
    """
    x: int
    y: int
    z: int

    def __post_init__(self):
        """Validate mesh parameters."""
        if self.x <= 0:
            raise ValueError(f"x must be positive, got {self.x}")
        if self.y <= 0:
            raise ValueError(f"y must be positive, got {self.y}")
        if self.z <= 0:
            raise ValueError(f"z must be positive, got {self.z}")

    @property
    def total_devices(self) -> int:
        """Total number of devices in the mesh."""
        return self.x * self.y * self.z

    def get_axis_size(self, axis: str) -> int:
        """Get the size of a specific mesh axis."""
        if axis == "x":
            return self.x
        elif axis == "y":
            return self.y
        elif axis == "z":
            return self.z
        else:
            raise ValueError(f"Invalid axis: {axis}")

    def get_process_group_size(self, axes: tuple[str, ...]) -> int:
        """Calculate process group size for given axes."""
        size = 1
        for axis in axes:
            size *= self.get_axis_size(axis)
        return size
