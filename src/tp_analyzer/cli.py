"""CLI interface for the TP Analyzer."""

import argparse
import sys
from typing import Optional

from .config.parser import parse_config, validate_strategy_compatibility, ConfigurationError
from .strategies import Megatron1DStrategy, WeightStationary2DStrategy
from .analysis import StrategyComparator, Reporter


def create_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        prog="tp-analyzer",
        description="Transformer FFN Sharding Strategy Analyzer - Compare tensor parallelism strategies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using a config file
  tp-analyzer -c configs/examples/small_model.yaml

  # Using CLI arguments
  tp-analyzer -B 128 -D 1024 -F 4096 -X 4 -Y 2 -Z 1

  # Override config file with CLI arguments
  tp-analyzer -c config.yaml -B 256 -X 8

  # Analyze only one strategy
  tp-analyzer -c config.yaml --strategies megatron_1d
        """
    )

    # Configuration file
    parser.add_argument(
        "-c", "--config",
        type=str,
        help="Path to YAML/JSON configuration file"
    )

    # Workload parameters
    workload_group = parser.add_argument_group("workload parameters")
    workload_group.add_argument(
        "-B", "--batch-size",
        type=int,
        help="Batch size"
    )
    workload_group.add_argument(
        "-D", "--model-dim",
        type=int,
        help="Model dimension"
    )
    workload_group.add_argument(
        "-F", "--hidden-dim",
        type=int,
        help="Hidden dimension (FFN intermediate size)"
    )
    workload_group.add_argument(
        "--precision",
        type=int,
        help="Bytes per parameter (default: 2 for fp16/bf16)"
    )

    # Mesh parameters
    mesh_group = parser.add_argument_group("mesh parameters")
    mesh_group.add_argument(
        "-X",
        type=int,
        help="Mesh X dimension"
    )
    mesh_group.add_argument(
        "-Y",
        type=int,
        help="Mesh Y dimension"
    )
    mesh_group.add_argument(
        "-Z",
        type=int,
        help="Mesh Z dimension"
    )

    # Analysis options
    parser.add_argument(
        "--strategies",
        type=str,
        nargs="+",
        choices=["megatron_1d", "weight_stationary_2d", "both"],
        default=["both"],
        help="Which strategies to analyze (default: both)"
    )

    parser.add_argument(
        "--output",
        type=str,
        choices=["table", "detailed", "all"],
        default="all",
        help="Output format (default: all)"
    )

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point for the CLI.

    Args:
        argv: Optional command line arguments (for testing)

    Returns:
        Exit code (0 for success, 1 for error)
    """
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        # Parse configuration
        workload, mesh = parse_config(
            config_file=args.config,
            batch_size=args.batch_size,
            model_dim=args.model_dim,
            hidden_dim=args.hidden_dim,
            precision_bytes=args.precision,
            mesh_x=args.X,
            mesh_y=args.Y,
            mesh_z=args.Z,
        )

        # Determine which strategies to run
        strategy_names = args.strategies
        if "both" in strategy_names:
            strategy_names = ["megatron_1d", "weight_stationary_2d"]

        # Validate compatibility for each strategy
        for strategy_name in strategy_names:
            validate_strategy_compatibility(workload, mesh, strategy_name)

        # Create strategy instances
        strategies = []
        for strategy_name in strategy_names:
            if strategy_name == "megatron_1d":
                strategy = Megatron1DStrategy(workload, mesh)
            elif strategy_name == "weight_stationary_2d":
                strategy = WeightStationary2DStrategy(workload, mesh)
            else:
                print(f"Error: Unknown strategy: {strategy_name}", file=sys.stderr)
                return 1

            strategy.validate()
            strategies.append(strategy)

        # Run comparison
        comparator = StrategyComparator(strategies)
        result = comparator.generate_comparison()

        # Display results
        reporter = Reporter()

        if args.output in ["table", "all"]:
            reporter.generate_table(result)

        if args.output in ["detailed", "all"]:
            reporter.generate_detailed_breakdown(result)

        if args.output == "all":
            reporter.generate_insights_summary(result)

        return 0

    except ConfigurationError as e:
        print(f"Configuration Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
