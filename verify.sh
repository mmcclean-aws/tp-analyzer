#!/bin/bash
# Verification script for tp-analyzer implementation

set -e

echo "======================================"
echo "TP Analyzer Verification Script"
echo "======================================"
echo ""

# Activate virtual environment
source venv/bin/activate

echo "1. Running tests..."
pytest tests/ -v
echo ""

echo "2. Testing small model example..."
python -m tp_analyzer -c configs/examples/small_model.yaml --output table
echo ""

echo "3. Testing large model example..."
python -m tp_analyzer -c configs/examples/large_model.yaml --output table
echo ""

echo "4. Testing verification case from plan (B=1024, D=8192, F=32768, X=4, Y=2, Z=2)..."
python -m tp_analyzer -B 1024 -D 8192 -F 32768 -X 4 -Y 2 -Z 2 --output table
echo ""

echo "5. Testing degenerate mesh warning (X=1)..."
python -m tp_analyzer -B 128 -D 1024 -F 4096 -X 1 -Y 4 -Z 2 --output table
echo ""

echo "======================================"
echo "All verification tests passed!"
echo "======================================"
