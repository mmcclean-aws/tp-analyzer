# Transformer FFN Sharding Strategy Analyzer

A Python CLI tool to analytically compare Transformer Feed-Forward Network (FFN) sharding strategies for tensor parallelism. This tool models communication cost (data volume moved) and memory footprint per device, enabling engineers to predict which strategy performs better for their specific configuration before implementing or benchmarking.

## Features

- **Analytical Cost Modeling**: Calculate communication volume and memory usage without running actual workloads
- **Strategy Comparison**: Compare Megatron-LM 1D and 2D Weight Stationary sharding strategies
- **Flexible Configuration**: Configure via YAML/JSON files or CLI arguments
- **Detailed Reporting**: View summary tables, per-operation breakdowns, and actionable insights
- **Mesh Topology Analysis**: Automatic warnings for degenerate or unbalanced mesh configurations

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd tp-analyzer

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## Quick Start

### Using a Configuration File

```bash
tp-analyzer -c configs/examples/small_model.yaml
```

### Using CLI Arguments

```bash
tp-analyzer -B 128 -D 1024 -F 4096 -X 4 -Y 2 -Z 1
```

### Mixed Mode (File + CLI Override)

```bash
tp-analyzer -c config.yaml -B 256 -X 8
```

## Usage

### Command Line Interface

```
tp-analyzer [-h] [-c CONFIG] [-B BATCH_SIZE] [-D MODEL_DIM] [-F HIDDEN_DIM]
            [--precision PRECISION] [-X X] [-Y Y] [-Z Z]
            [--strategies {megatron_1d,weight_stationary_2d,both} [...]]
            [--output {table,detailed,all}]
```

### Parameters

**Workload Parameters:**
- `-B, --batch-size`: Batch size (B)
- `-D, --model-dim`: Model dimension (D)
- `-F, --hidden-dim`: Hidden dimension (F) in FFN
- `--precision`: Bytes per parameter (default: 2 for fp16/bf16)

**Mesh Parameters:**
- `-X`: Mesh X dimension (reduction axis for 2D strategy)
- `-Y`: Mesh Y dimension (hidden dimension sharding)
- `-Z`: Mesh Z dimension (hidden dimension sharding)

**Analysis Options:**
- `--strategies`: Which strategies to analyze (default: both)
- `--output`: Output format - table, detailed, or all (default: all)

### Configuration File Format

YAML example:

```yaml
workload:
  batch_size: 128
  model_dim: 1024
  hidden_dim: 4096
  precision_bytes: 2

mesh:
  x: 4
  y: 2
  z: 1
```

JSON format is also supported.

## Strategies

### 1. Megatron 1D (Weight Stationary)

Traditional tensor parallelism with flat mesh topology.

**Sharding:**
- Weights: W1 [D, F] → [D, F/N], W2 [F, D] → [F/N, D]
- Activations: Input [B, D] replicated, Hidden [B, F/N] sharded, Output [B, D] replicated
- Mesh: Flat N = X×Y×Z devices

**Communication Pattern:**
1. AllGather(xyz) on Input [B, D]
2. MatMul: [B, D] @ [D, F/N] → [B, F/N]
3. GeLU: [B, F/N]
4. MatMul: [B, F/N] @ [F/N, D] → [B, D]
5. ReduceScatter(xyz) on Output [B, D]

**Requirements:**
- F must be divisible by N

### 2. 2D Weight Stationary

Advanced sharding with 2D weight decomposition over mesh topology.

**Sharding:**
- Weights: W1 [D, F] → [D/X, F/(Y×Z)], W2 [F, D] → [F/(Y×Z), D/X]
- Activations: All tensors sharded
- Mesh: 3D topology with X for reduction dimension, Y×Z for hidden dimension

**Communication Pattern:**
1. AllGather(yz) on Input [B, D/X]
2. MatMul: [B, D/X] @ [D/X, F/(Y×Z)] → [B, F/(Y×Z)] (partial)
3. ReduceScatter(x) on intermediate result
4. GeLU: [B, F/(Y×Z)]
5. AllGather(x) for second matmul
6. MatMul: [B, F/(Y×Z)] @ [F/(Y×Z), D/X] → [B, D/X]
7. ReduceScatter(yz) on Output

**Requirements:**
- D must be divisible by X
- F must be divisible by Y×Z

## Examples

### Small Model Example

```bash
tp-analyzer -c configs/examples/small_model.yaml
```

Configuration:
- Batch size: 128
- Model dimension: 1024
- Hidden dimension: 4096
- Mesh: 4×2×1 (8 devices total)

Expected output shows both strategies with 2D providing reduced communication volume.

### Large Model Example

```bash
tp-analyzer -c configs/examples/large_model.yaml
```

Configuration:
- Batch size: 2048
- Model dimension: 12288
- Hidden dimension: 49152
- Mesh: 8×8×2 (128 devices total)

### Custom Analysis

Analyze only one strategy:

```bash
tp-analyzer -B 1024 -D 8192 -F 32768 -X 4 -Y 2 -Z 2 --strategies megatron_1d
```

Get only summary table:

```bash
tp-analyzer -c config.yaml --output table
```

Get detailed breakdown:

```bash
tp-analyzer -c config.yaml --output detailed
```

## Output

### Summary Table

Displays key metrics for each strategy:
- Weight Memory (GB)
- Activation Memory (GB)
- Total Memory (GB)
- Communication Volume (MB)
- Number of Collectives

Best values are highlighted in green.

### Detailed Breakdown

Shows per-operation communication costs for each strategy.

### Insights

Provides actionable insights:
- Percentage reduction in communication/memory between strategies
- Warnings for degenerate mesh configurations (X=1 or Y×Z=1)
- Warnings for unbalanced mesh topologies

## Development

### Running Tests

```bash
pip install pytest pytest-cov

# Run all tests
pytest

# Run with coverage
pytest --cov=tp_analyzer tests/

# Run specific test file
pytest tests/test_strategies/test_megatron_1d.py
```

### Project Structure

```
tp-analyzer/
├── src/tp_analyzer/          # Main package
│   ├── config/               # Configuration schema and parsing
│   ├── models/               # Operation abstractions
│   ├── strategies/           # Sharding strategy implementations
│   ├── cost/                 # Cost calculation engine
│   └── analysis/             # Comparison and reporting
├── configs/examples/         # Example configurations
└── tests/                    # Test suite
```

## Theory

### Communication Cost Model

Uses the ring-allreduce algorithm cost formula for both AllGather and ReduceScatter:

```
bytes_moved = (n-1)/n × data_size
```

Where:
- `n` = process group size
- `data_size` = tensor size in bytes

This represents the data volume moved per device for the collective operation.

### Memory Model

Calculates peak memory assuming all three activation tensors are live simultaneously:
- Input activation
- Hidden activation
- Output activation

Weight memory includes both up-projection (W1) and down-projection (W2) matrices.

### Trade-offs

**Megatron 1D:**
- ✓ Simple to implement
- ✓ Works with any N devices
- ✗ Higher communication volume for large N
- ✗ Full activation replication

**2D Weight Stationary:**
- ✓ Reduced communication for large N
- ✓ Better memory distribution
- ✗ Requires balanced mesh topology
- ✗ More complex implementation

## Validation

The plan includes a verification test case:

**Configuration:**
- B=1024, D=8192, F=32768, X=4, Y=2, Z=2 (N=16), precision=2 bytes

**Expected Results:**
- Megatron 1D total communication: ~31.5 MB
- 2D total communication: ~30.72 MB
- 2D reduces communication by ~2.5%

Run with:
```bash
tp-analyzer -B 1024 -D 8192 -F 32768 -X 4 -Y 2 -Z 2
```

## Contributing

Contributions are welcome! Please ensure:
- All tests pass
- Code follows existing style
- New features include tests
- Documentation is updated

## License

MIT License

## Acknowledgments

Based on tensor parallelism strategies from:
- Megatron-LM (NVIDIA)
- Research on 2D weight decomposition for efficient distributed training
