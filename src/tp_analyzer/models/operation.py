"""Operation abstractions for compute and communication."""

from dataclasses import dataclass
from typing import Literal
from abc import ABC, abstractmethod


class Operation(ABC):
    """Base class for all operations."""

    @abstractmethod
    def get_type(self) -> str:
        """Return the operation type."""
        pass


@dataclass
class CommunicationOp(Operation):
    """Represents a collective communication operation.

    Attributes:
        collective_type: Type of collective (allgather or reducescatter)
        mesh_axes: Tuple of mesh axes involved (e.g., ("x", "y", "z"))
        tensor_shape: Shape of the tensor being communicated
        element_bytes: Bytes per element
        name: Optional descriptive name for the operation
    """
    collective_type: Literal["allgather", "reducescatter"]
    mesh_axes: tuple[str, ...]
    tensor_shape: tuple[int, ...]
    element_bytes: int
    name: str = ""

    def get_type(self) -> str:
        """Return the operation type."""
        return "communication"

    def calculate_bytes_moved(self, mesh) -> int:
        """Calculate the number of bytes moved by this communication operation.

        Uses the ring-allreduce algorithm cost formula: (n-1)/n × data_size
        This applies to both allgather and reducescatter operations.

        Args:
            mesh: MeshConfig instance with mesh topology

        Returns:
            Number of bytes moved by this operation
        """
        # Calculate process group size from mesh axes
        n = mesh.get_process_group_size(self.mesh_axes)

        # Calculate total data size
        data_size = 1
        for dim in self.tensor_shape:
            data_size *= dim
        data_size *= self.element_bytes

        # Apply ring-allreduce formula
        if n == 1:
            return 0

        bytes_moved = int((n - 1) / n * data_size)
        return bytes_moved

    def get_description(self) -> str:
        """Get a human-readable description of the operation."""
        axes_str = "".join(self.mesh_axes)
        shape_str = "×".join(str(d) for d in self.tensor_shape)
        desc = f"{self.collective_type}({axes_str}) [{shape_str}]"
        if self.name:
            desc = f"{self.name}: {desc}"
        return desc


@dataclass
class ComputeOp(Operation):
    """Represents a compute operation (MatMul or GeLU).

    Attributes:
        op_type: Type of operation (matmul or gelu)
        flops: Number of floating point operations
        input_shapes: Shapes of input tensors
        output_shape: Shape of output tensor
        name: Optional descriptive name for the operation
    """
    op_type: Literal["matmul", "gelu"]
    flops: int
    input_shapes: list[tuple[int, ...]]
    output_shape: tuple[int, ...]
    name: str = ""

    def get_type(self) -> str:
        """Return the operation type."""
        return "compute"

    def get_description(self) -> str:
        """Get a human-readable description of the operation."""
        if self.op_type == "matmul":
            if len(self.input_shapes) >= 2:
                shape1_str = "×".join(str(d) for d in self.input_shapes[0])
                shape2_str = "×".join(str(d) for d in self.input_shapes[1])
                output_str = "×".join(str(d) for d in self.output_shape)
                desc = f"MatMul: [{shape1_str}] @ [{shape2_str}] → [{output_str}]"
            else:
                desc = "MatMul"
        else:
            output_str = "×".join(str(d) for d in self.output_shape)
            desc = f"GeLU: [{output_str}]"

        if self.name:
            desc = f"{self.name}: {desc}"
        return desc
