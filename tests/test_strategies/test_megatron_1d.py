"""Tests for Megatron 1D strategy."""

import pytest
from tp_analyzer.config.schema import WorkloadConfig, MeshConfig
from tp_analyzer.strategies import Megatron1DStrategy
from tp_analyzer.models.operation import CommunicationOp, ComputeOp


def test_megatron_1d_operations_count():
    """Test that Megatron 1D has exactly 5 operations."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    operations = strategy.get_operations()
    assert len(operations) == 5


def test_megatron_1d_operations_order():
    """Test that operations are in the correct order."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    operations = strategy.get_operations()

    # Check operation types in order
    assert operations[0].get_type() == "communication"
    assert isinstance(operations[0], CommunicationOp)
    assert operations[0].collective_type == "allgather"

    assert operations[1].get_type() == "compute"
    assert isinstance(operations[1], ComputeOp)
    assert operations[1].op_type == "matmul"

    assert operations[2].get_type() == "compute"
    assert isinstance(operations[2], ComputeOp)
    assert operations[2].op_type == "gelu"

    assert operations[3].get_type() == "compute"
    assert isinstance(operations[3], ComputeOp)
    assert operations[3].op_type == "matmul"

    assert operations[4].get_type() == "communication"
    assert isinstance(operations[4], CommunicationOp)
    assert operations[4].collective_type == "reducescatter"


def test_megatron_1d_tensor_shapes():
    """Test that tensor shapes are correct."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    N = mesh.total_devices
    strategy = Megatron1DStrategy(workload, mesh)

    operations = strategy.get_operations()

    # AllGather on Input [B, D]
    assert operations[0].tensor_shape == (B, D)

    # MatMul output [B, F/N]
    assert operations[1].output_shape == (B, F // N)

    # GeLU output [B, F/N]
    assert operations[2].output_shape == (B, F // N)

    # MatMul output [B, D]
    assert operations[3].output_shape == (B, D)

    # ReduceScatter on Output [B, D]
    assert operations[4].tensor_shape == (B, D)


def test_megatron_1d_communication_axes():
    """Test that communication uses all mesh axes (xyz)."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    operations = strategy.get_operations()
    comm_ops = [op for op in operations if op.get_type() == "communication"]

    assert len(comm_ops) == 2
    assert comm_ops[0].mesh_axes == ("x", "y", "z")
    assert comm_ops[1].mesh_axes == ("x", "y", "z")


def test_megatron_1d_weight_memory():
    """Test weight memory calculation."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    N = mesh.total_devices
    strategy = Megatron1DStrategy(workload, mesh)

    weight_memory = strategy.get_weight_memory_per_device()

    # W1: [D, F/N] + W2: [F/N, D]
    expected = 2 * D * (F // N) * 2  # 2 bytes per element
    assert weight_memory == expected


def test_megatron_1d_activation_memory():
    """Test activation memory calculation."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    N = mesh.total_devices
    strategy = Megatron1DStrategy(workload, mesh)

    activation_memory = strategy.get_activation_memory_per_device()

    # Input [B, D] + Hidden [B, F/N] + Output [B, D]
    expected = (B * D + B * (F // N) + B * D) * 2
    assert activation_memory == expected


def test_megatron_1d_validation_success():
    """Test validation with valid configuration."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    # Should not raise
    strategy.validate()


def test_megatron_1d_validation_failure():
    """Test validation with invalid configuration."""
    # F=4095 not divisible by N=8
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4095, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    with pytest.raises(ValueError, match="must be divisible"):
        strategy.validate()
