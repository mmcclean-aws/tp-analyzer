"""Tests for cost calculator."""

import pytest
from tp_analyzer.config.schema import WorkloadConfig, MeshConfig
from tp_analyzer.strategies import Megatron1DStrategy
from tp_analyzer.cost import CostCalculator
from tp_analyzer.models.operation import CommunicationOp


def test_communication_formula_basic():
    """Test communication formula: (n-1)/n × data_size."""
    mesh = MeshConfig(x=4, y=1, z=1)
    n = 4
    data_size = 1000

    comm_op = CommunicationOp(
        collective_type="allgather",
        mesh_axes=("x",),
        tensor_shape=(10, 25),  # 10 × 25 × 4 bytes = 1000 bytes
        element_bytes=4
    )

    bytes_moved = comm_op.calculate_bytes_moved(mesh)
    expected = int((n - 1) / n * data_size)

    assert bytes_moved == expected
    assert bytes_moved == 750


def test_communication_formula_single_device():
    """Test that N=1 gives 0 communication."""
    mesh = MeshConfig(x=1, y=1, z=1)

    comm_op = CommunicationOp(
        collective_type="allgather",
        mesh_axes=("x", "y", "z"),
        tensor_shape=(100, 100),
        element_bytes=2
    )

    bytes_moved = comm_op.calculate_bytes_moved(mesh)
    assert bytes_moved == 0


def test_communication_formula_various_n():
    """Test communication formula with different process group sizes."""
    # N=2: (2-1)/2 = 0.5
    mesh2 = MeshConfig(x=2, y=1, z=1)
    comm_op = CommunicationOp(
        collective_type="reducescatter",
        mesh_axes=("x",),
        tensor_shape=(100,),
        element_bytes=1
    )
    bytes_moved = comm_op.calculate_bytes_moved(mesh2)
    assert bytes_moved == 50

    # N=8: (8-1)/8 = 0.875
    mesh8 = MeshConfig(x=2, y=2, z=2)
    comm_op = CommunicationOp(
        collective_type="allgather",
        mesh_axes=("x", "y", "z"),
        tensor_shape=(80,),
        element_bytes=1
    )
    bytes_moved = comm_op.calculate_bytes_moved(mesh8)
    assert bytes_moved == 70  # (7/8) * 80 = 70


def test_cost_calculator_total():
    """Test that total communication is sum of individual operations."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    calculator = CostCalculator(strategy)
    report = calculator.calculate_all_costs()

    # Calculate expected total by summing individual operations
    operations = strategy.get_operations()
    comm_ops = [op for op in operations if op.get_type() == "communication"]

    expected_total = sum(op.calculate_bytes_moved(mesh) for op in comm_ops)

    assert report.total_communication_bytes == expected_total
    assert len(report.communication_breakdown) == len(comm_ops)


def test_cost_calculator_memory():
    """Test memory calculations are correct."""
    B, D, F = 128, 1024, 4096
    workload = WorkloadConfig(batch_size=B, model_dim=D, hidden_dim=F, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    calculator = CostCalculator(strategy)
    report = calculator.calculate_all_costs()

    expected_weight = strategy.get_weight_memory_per_device()
    expected_activation = strategy.get_activation_memory_per_device()
    expected_total = expected_weight + expected_activation

    assert report.weight_bytes == expected_weight
    assert report.activation_bytes == expected_activation
    assert report.total_memory_bytes == expected_total

    # Check GB conversion
    assert report.weight_gb == pytest.approx(expected_weight / (1024 ** 3))
    assert report.activation_gb == pytest.approx(expected_activation / (1024 ** 3))
    assert report.total_memory_gb == pytest.approx(expected_total / (1024 ** 3))


def test_cost_calculator_breakdown():
    """Test that communication breakdown includes all operations."""
    workload = WorkloadConfig(batch_size=128, model_dim=1024, hidden_dim=4096, precision_bytes=2)
    mesh = MeshConfig(x=4, y=2, z=1)
    strategy = Megatron1DStrategy(workload, mesh)

    calculator = CostCalculator(strategy)
    report = calculator.calculate_all_costs()

    assert len(report.communication_breakdown) == 2  # AllGather and ReduceScatter

    # Check each breakdown entry
    for breakdown in report.communication_breakdown:
        assert breakdown.bytes_moved > 0
        assert breakdown.bytes_moved_mb == pytest.approx(breakdown.bytes_moved / (1024 ** 2))
        assert breakdown.bytes_moved_gb == pytest.approx(breakdown.bytes_moved / (1024 ** 3))
