"""Tests for 2D Weight Stationary strategy."""

import pytest
from tp_analyzer.config.schema import WorkloadConfig, MeshConfig
from tp_analyzer.strategies import WeightStationary2DStrategy
from tp_analyzer.models.operation import CommunicationOp, ComputeOp


def test_weight_stationary_2d_operations_count():
    """Test that 2D Weight Stationary has exactly 7 operations."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = WeightStationary2DStrategy(workload, mesh)

    operations = strategy.get_operations()
    assert len(operations) == 7


def test_weight_stationary_2d_operations_order():
    """Test that operations are in the correct order."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = WeightStationary2DStrategy(workload, mesh)

    operations = strategy.get_operations()

    # Check operation types and collective types in order
    assert operations[0].get_type() == "communication"
    assert operations[0].collective_type == "allgather"

    assert operations[1].get_type() == "compute"
    assert operations[1].op_type == "matmul"

    assert operations[2].get_type() == "communication"
    assert operations[2].collective_type == "reducescatter"

    assert operations[3].get_type() == "compute"
    assert operations[3].op_type == "gelu"

    assert operations[4].get_type() == "communication"
    assert operations[4].collective_type == "allgather"

    assert operations[5].get_type() == "compute"
    assert operations[5].op_type == "matmul"

    assert operations[6].get_type() == "communication"
    assert operations[6].collective_type == "reducescatter"


def test_weight_stationary_2d_mesh_axes():
    """Test that mesh axes are used correctly (yz, x, x, yz)."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = WeightStationary2DStrategy(workload, mesh)

    operations = strategy.get_operations()
    comm_ops = [op for op in operations if op.get_type() == "communication"]

    assert len(comm_ops) == 4
    assert comm_ops[0].mesh_axes == ("y", "z")
    assert comm_ops[1].mesh_axes == ("x",)
    assert comm_ops[2].mesh_axes == ("x",)
    assert comm_ops[3].mesh_axes == ("y", "z")


def test_weight_stationary_2d_tensor_shapes():
    """Test that tensor shapes are correct."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    X = mesh.x
    YZ = mesh.y * mesh.z
    strategy = WeightStationary2DStrategy(workload, mesh)

    operations = strategy.get_operations()

    # AllGather(yz) on Input [B, D/X]
    assert operations[0].tensor_shape == (B, D // X)

    # MatMul output [B, F/(Y×Z)]
    assert operations[1].output_shape == (B, F // YZ)

    # ReduceScatter(x) on [B, F/(Y×Z)]
    assert operations[2].tensor_shape == (B, F // YZ)

    # GeLU output [B, F/(Y×Z)]
    assert operations[3].output_shape == (B, F // YZ)

    # AllGather(x) on [B, F/(Y×Z)]
    assert operations[4].tensor_shape == (B, F // YZ)

    # MatMul output [B, D/X]
    assert operations[5].output_shape == (B, D // X)

    # ReduceScatter(yz) on [B, D/X]
    assert operations[6].tensor_shape == (B, D // X)


def test_weight_stationary_2d_weight_memory():
    """Test weight memory calculation."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    X = mesh.x
    YZ = mesh.y * mesh.z
    strategy = WeightStationary2DStrategy(workload, mesh)

    weight_memory = strategy.get_weight_memory_per_device()

    # W1: [D/X, F/(Y×Z)] + W2: [F/(Y×Z), D/X]
    expected = 2 * (D // X) * (F // YZ) * 2
    assert weight_memory == expected


def test_weight_stationary_2d_activation_memory():
    """Test activation memory calculation."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    X = mesh.x
    YZ = mesh.y * mesh.z
    strategy = WeightStationary2DStrategy(workload, mesh)

    activation_memory = strategy.get_activation_memory_per_device()

    # Input [B, D/X] + Hidden [B, F/(Y×Z)] + Output [B, D/X]
    expected = (B * (D // X) + B * (F // YZ) + B * (D // X)) * 2
    assert activation_memory == expected


def test_weight_stationary_2d_validation_success():
    """Test validation with valid configuration."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = WeightStationary2DStrategy(workload, mesh)

    # Should not raise
    strategy.validate()


def test_weight_stationary_2d_validation_failure_d():
    """Test validation failure when D not divisible by X."""
    # D=1025 not divisible by X=4
    workload = WorkloadConfig(batch_size=128, model_dim=1025, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = WeightStationary2DStrategy(workload, mesh)

    with pytest.raises(ValueError, match="Model dimension D"):
        strategy.validate()


def test_weight_stationary_2d_validation_failure_f():
    """Test validation failure when F not divisible by Y×Z."""
    # F=4095 not divisible by Y×Z=2
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4095, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = WeightStationary2DStrategy(workload, mesh)

    with pytest.raises(ValueError, match="Hidden dimension F"):
        strategy.validate()
