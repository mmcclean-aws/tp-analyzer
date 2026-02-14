"""Megatron-LM style 1D Weight Stationary sharding strategy."""

from ..models.operation import Operation, CommunicationOp, ComputeOp
from .base import ShardingStrategy


class Megatron1DStrategy(ShardingStrategy):
    """1D Weight Stationary strategy (Megatron-LM style).

    Sharding:
    - Weights: W1 [D, F] → [D, F/N], W2 [F, D] → [F/N, D]
    - Activations: Input [B, D] replicated, Hidden [B, F/N] sharded, Output [B, D] replicated
    - Mesh: Flat N = X×Y×Z devices

    Operations sequence:
    1. AllGather(xyz) on Input [B, D]
    2. MatMul: [B, D] @ [D, F/N] → [B, F/N]
    3. GeLU: [B, F/N]
    4. MatMul: [B, F/N] @ [F/N, D] → [B, D]
    5. ReduceScatter(xyz) on Output [B, D]
    """

    @property
    def name(self) -> str:
        return "Megatron 1D (Weight Stationary)"

    def validate(self) -> None:
        """Validate that the strategy is compatible with the workload and mesh."""
        N = self.mesh.total_devices
        F = self.workload.hidden_dim

        if F % N != 0:
            raise ValueError(
                f"Hidden dimension F={F} must be divisible by total devices N={N} "
                f"for Megatron 1D strategy"
            )

    def get_operations(self) -> list[Operation]:
        """Return ordered list of operations for forward pass."""
        B = self.workload.batch_size
        D = self.workload.model_dim
        F = self.workload.hidden_dim
        N = self.mesh.total_devices
        precision = self.workload.precision_bytes

        F_per_device = F // N

        operations = []

        # 1. AllGather(xyz) on Input [B, D]
        operations.append(CommunicationOp(
            collective_type="allgather",
            mesh_axes=("x", "y", "z"),
            tensor_shape=(B, D),
            element_bytes=precision,
            name="Input AllGather"
        ))

        # 2. MatMul: [B, D] @ [D, F/N] → [B, F/N]
        operations.append(ComputeOp(
            op_type="matmul",
            flops=2 * B * D * F_per_device,
            input_shapes=[(B, D), (D, F_per_device)],
            output_shape=(B, F_per_device),
            name="Up-projection MatMul"
        ))

        # 3. GeLU: [B, F/N]
        operations.append(ComputeOp(
            op_type="gelu",
            flops=B * F_per_device * 8,  # Approximate GeLU cost
            input_shapes=[(B, F_per_device)],
            output_shape=(B, F_per_device),
            name="GeLU Activation"
        ))

        # 4. MatMul: [B, F/N] @ [F/N, D] → [B, D]
        operations.append(ComputeOp(
            op_type="matmul",
            flops=2 * B * F_per_device * D,
            input_shapes=[(B, F_per_device), (F_per_device, D)],
            output_shape=(B, D),
            name="Down-projection MatMul"
        ))

        # 5. ReduceScatter(xyz) on Output [B, D]
        operations.append(CommunicationOp(
            collective_type="reducescatter",
            mesh_axes=("x", "y", "z"),
            tensor_shape=(B, D),
            element_bytes=precision,
            name="Output ReduceScatter"
        ))

        return operations

    def get_weight_memory_per_device(self) -> int:
        """Calculate weight memory in bytes per device.

        Weights: W1 [D, F/N] + W2 [F/N, D]
        """
        D = self.workload.model_dim
        F = self.workload.hidden_dim
        N = self.mesh.total_devices
        precision = self.workload.precision_bytes

        F_per_device = F // N

        # W1: [D, F/N]
        w1_memory = D * F_per_device * precision

        # W2: [F/N, D]
        w2_memory = F_per_device * D * precision

        return w1_memory + w2_memory

    def get_activation_memory_per_device(self) -> int:
        """Calculate activation memory in bytes per device.

        Activations (peak): Input [B, D] + Hidden [B, F/N] + Output [B, D]
        """
        B = self.workload.batch_size
        D = self.workload.model_dim
        F = self.workload.hidden_dim
        N = self.mesh.total_devices
        precision = self.workload.precision_bytes

        F_per_device = F // N

        # Input: [B, D]
        input_memory = B * D * precision

        # Hidden: [B, F/N]
        hidden_memory = B * F_per_device * precision

        # Output: [B, D]
        output_memory = B * D * precision

        return input_memory + hidden_memory + output_memory
