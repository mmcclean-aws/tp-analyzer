"""2D Weight Stationary sharding strategy."""

from ..models.operation import Operation, CommunicationOp, ComputeOp
from .base import ShardingStrategy


class WeightStationary2DStrategy(ShardingStrategy):
    """2D Weight Stationary strategy with 2D weight decomposition.

    Sharding:
    - Weights: W1 [D, F] → [D/X, F/(Y×Z)], W2 [F, D] → [F/(Y×Z), D/X]
    - Activations: Input [B, D/X], Hidden [B, F/(Y×Z)], Output [B, D/X] (all sharded)
    - Mesh: 3D topology with X for reduction dimension, Y×Z for hidden dimension

    Operations sequence:
    1. AllGather(yz) on Input [B, D/X]
    2. MatMul: [B, D/X] @ [D/X, F/(Y×Z)] → [B, F/(Y×Z)] (partial)
    3. ReduceScatter(x) on intermediate result
    4. GeLU: [B, F/(Y×Z)]
    5. AllGather(x) for second matmul
    6. MatMul: [B, F/(Y×Z)] @ [F/(Y×Z), D/X] → [B, D/X]
    7. ReduceScatter(yz) on Output
    """

    @property
    def name(self) -> str:
        return "2D Weight Stationary"

    def validate(self) -> None:
        """Validate that the strategy is compatible with the workload and mesh."""
        X = self.mesh.x
        Y = self.mesh.y
        Z = self.mesh.z
        D = self.workload.model_dim
        F = self.workload.hidden_dim

        if D % X != 0:
            raise ValueError(
                f"Model dimension D={D} must be divisible by mesh X dimension X={X} "
                f"for 2D Weight Stationary strategy"
            )

        YZ = Y * Z
        if F % YZ != 0:
            raise ValueError(
                f"Hidden dimension F={F} must be divisible by Y×Z={YZ} "
                f"for 2D Weight Stationary strategy"
            )

    def get_operations(self) -> list[Operation]:
        """Return ordered list of operations for forward pass."""
        B = self.workload.batch_size
        D = self.workload.model_dim
        F = self.workload.hidden_dim
        X = self.mesh.x
        Y = self.mesh.y
        Z = self.mesh.z
        precision = self.workload.precision_bytes

        D_per_x = D // X
        YZ = Y * Z
        F_per_yz = F // YZ

        operations = []

        # 1. AllGather(yz) on Input [B, D/X]
        operations.append(CommunicationOp(
            collective_type="allgather",
            mesh_axes=("y", "z"),
            tensor_shape=(B, D_per_x),
            element_bytes=precision,
            name="Input AllGather(yz)"
        ))

        # 2. MatMul: [B, D/X] @ [D/X, F/(Y×Z)] → [B, F/(Y×Z)] (partial)
        operations.append(ComputeOp(
            op_type="matmul",
            flops=2 * B * D_per_x * F_per_yz,
            input_shapes=[(B, D_per_x), (D_per_x, F_per_yz)],
            output_shape=(B, F_per_yz),
            name="Up-projection MatMul (partial)"
        ))

        # 3. ReduceScatter(x) on intermediate result [B, F/(Y×Z)]
        operations.append(CommunicationOp(
            collective_type="reducescatter",
            mesh_axes=("x",),
            tensor_shape=(B, F_per_yz),
            element_bytes=precision,
            name="Hidden ReduceScatter(x)"
        ))

        # 4. GeLU: [B, F/(Y×Z)]
        operations.append(ComputeOp(
            op_type="gelu",
            flops=B * F_per_yz * 8,
            input_shapes=[(B, F_per_yz)],
            output_shape=(B, F_per_yz),
            name="GeLU Activation"
        ))

        # 5. AllGather(x) for second matmul [B, F/(Y×Z)]
        operations.append(CommunicationOp(
            collective_type="allgather",
            mesh_axes=("x",),
            tensor_shape=(B, F_per_yz),
            element_bytes=precision,
            name="Hidden AllGather(x)"
        ))

        # 6. MatMul: [B, F/(Y×Z)] @ [F/(Y×Z), D/X] → [B, D/X]
        operations.append(ComputeOp(
            op_type="matmul",
            flops=2 * B * F_per_yz * D_per_x,
            input_shapes=[(B, F_per_yz), (F_per_yz, D_per_x)],
            output_shape=(B, D_per_x),
            name="Down-projection MatMul"
        ))

        # 7. ReduceScatter(yz) on Output [B, D/X]
        operations.append(CommunicationOp(
            collective_type="reducescatter",
            mesh_axes=("y", "z"),
            tensor_shape=(B, D_per_x),
            element_bytes=precision,
            name="Output ReduceScatter(yz)"
        ))

        return operations

    def get_weight_memory_per_device(self) -> int:
        """Calculate weight memory in bytes per device.

        Weights: W1 [D/X, F/(Y×Z)] + W2 [F/(Y×Z), D/X]
        """
        D = self.workload.model_dim
        F = self.workload.hidden_dim
        X = self.mesh.x
        Y = self.mesh.y
        Z = self.mesh.z
        precision = self.workload.precision_bytes

        D_per_x = D // X
        YZ = Y * Z
        F_per_yz = F // YZ

        # W1: [D/X, F/(Y×Z)]
        w1_memory = D_per_x * F_per_yz * precision

        # W2: [F/(Y×Z), D/X]
        w2_memory = F_per_yz * D_per_x * precision

        return w1_memory + w2_memory

    def get_activation_memory_per_device(self) -> int:
        """Calculate activation memory in bytes per device.

        Activations (peak): Input [B, D/X] + Hidden [B, F/(Y×Z)] + Output [B, D/X]
        """
        B = self.workload.batch_size
        D = self.workload.model_dim
        F = self.workload.hidden_dim
        X = self.mesh.x
        Y = self.mesh.y
        Z = self.mesh.z
        precision = self.workload.precision_bytes

        D_per_x = D // X
        YZ = Y * Z
        F_per_yz = F // YZ

        # Input: [B, D/X]
        input_memory = B * D_per_x * precision

        # Hidden: [B, F/(Y×Z)]
        hidden_memory = B * F_per_yz * precision

        # Output: [B, D/X]
        output_memory = B * D_per_x * precision

        return input_memory + hidden_memory + output_memory
