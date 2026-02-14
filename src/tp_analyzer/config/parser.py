"""Configuration loading and parsing from files and CLI."""

import yaml
import json
from pathlib import Path
from typing import Optional, Any

from .schema import WorkloadConfig, MeshConfig


class ConfigurationError(Exception):
    """Raised when configuration is invalid."""
    pass


def load_config_from_file(config_path: str) -> dict[str, Any]:
    """Load configuration from YAML or JSON file.

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary with configuration data

    Raises:
        ConfigurationError: If file cannot be loaded or parsed
    """
    path = Path(config_path)

    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    try:
        with open(path, 'r') as f:
            if path.suffix in ['.yaml', '.yml']:
                data = yaml.safe_load(f)
            elif path.suffix == '.json':
                data = json.load(f)
            else:
                raise ConfigurationError(f"Unsupported file format: {path.suffix}")

        return data or {}
    except Exception as e:
        raise ConfigurationError(f"Failed to parse configuration file: {e}")


def parse_config(
    config_file: Optional[str] = None,
    batch_size: Optional[int] = None,
    model_dim: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    precision_bytes: Optional[int] = None,
    mesh_x: Optional[int] = None,
    mesh_y: Optional[int] = None,
    mesh_z: Optional[int] = None,
) -> tuple[WorkloadConfig, MeshConfig]:
    """Parse configuration from file and CLI arguments.

    CLI arguments override file configuration.

    Args:
        config_file: Optional path to configuration file
        batch_size: Batch size (B)
        model_dim: Model dimension (D)
        hidden_dim: Hidden dimension (F)
        precision_bytes: Bytes per parameter
        mesh_x: Mesh X dimension
        mesh_y: Mesh Y dimension
        mesh_z: Mesh Z dimension

    Returns:
        Tuple of (WorkloadConfig, MeshConfig)

    Raises:
        ConfigurationError: If configuration is incomplete or invalid
    """
    # Start with defaults
    config_data = {
        'workload': {},
        'mesh': {}
    }

    # Load from file if provided
    if config_file:
        file_data = load_config_from_file(config_file)
        if 'workload' in file_data:
            config_data['workload'].update(file_data['workload'])
        if 'mesh' in file_data:
            config_data['mesh'].update(file_data['mesh'])

    # Override with CLI arguments
    if batch_size is not None:
        config_data['workload']['batch_size'] = batch_size
    if model_dim is not None:
        config_data['workload']['model_dim'] = model_dim
    if hidden_dim is not None:
        config_data['workload']['hidden_dim'] = hidden_dim
    if precision_bytes is not None:
        config_data['workload']['precision_bytes'] = precision_bytes

    if mesh_x is not None:
        config_data['mesh']['x'] = mesh_x
    if mesh_y is not None:
        config_data['mesh']['y'] = mesh_y
    if mesh_z is not None:
        config_data['mesh']['z'] = mesh_z

    # Validate required fields
    workload_data = config_data['workload']
    mesh_data = config_data['mesh']

    required_workload = ['batch_size', 'model_dim', 'hidden_dim']
    required_mesh = ['x', 'y', 'z']

    missing_workload = [f for f in required_workload if f not in workload_data]
    missing_mesh = [f for f in required_mesh if f not in mesh_data]

    if missing_workload:
        raise ConfigurationError(
            f"Missing required workload parameters: {', '.join(missing_workload)}"
        )

    if missing_mesh:
        raise ConfigurationError(
            f"Missing required mesh parameters: {', '.join(missing_mesh)}"
        )

    # Set default precision if not provided
    if 'precision_bytes' not in workload_data:
        workload_data['precision_bytes'] = 2

    # Create config objects
    try:
        workload_config = WorkloadConfig(**workload_data)
        mesh_config = MeshConfig(**mesh_data)
    except Exception as e:
        raise ConfigurationError(f"Invalid configuration: {e}")

    return workload_config, mesh_config


def validate_strategy_compatibility(
    workload: WorkloadConfig,
    mesh: MeshConfig,
    strategy_name: str
) -> None:
    """Validate that workload and mesh are compatible with a strategy.

    Args:
        workload: WorkloadConfig
        mesh: MeshConfig
        strategy_name: Name of the strategy to validate

    Raises:
        ConfigurationError: If configuration is incompatible
    """
    if strategy_name == "megatron_1d":
        N = mesh.total_devices
        F = workload.hidden_dim
        if F % N != 0:
            raise ConfigurationError(
                f"For Megatron 1D: Hidden dimension F={F} must be divisible by "
                f"total devices N={N}"
            )

    elif strategy_name == "weight_stationary_2d":
        D = workload.model_dim
        F = workload.hidden_dim
        X = mesh.x
        YZ = mesh.y * mesh.z

        if D % X != 0:
            raise ConfigurationError(
                f"For 2D Weight Stationary: Model dimension D={D} must be divisible by "
                f"mesh X dimension X={X}"
            )

        if F % YZ != 0:
            raise ConfigurationError(
                f"For 2D Weight Stationary: Hidden dimension F={F} must be divisible by "
                f"Y×Z={YZ}"
            )
