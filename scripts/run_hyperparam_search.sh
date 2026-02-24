#!/bin/bash

# Run hyperparameter search for all models
set -e

OUTPUT_DIR="./outputs/hyperparam_search"
mkdir -p $OUTPUT_DIR

echo "=== Hyperparameter Search for All Models ==="
echo ""
echo "This will run grid search to find optimal hyperparameters."
echo "Each model will be trained for 5 epochs per configuration."
echo "Full search: 96 combinations per model (will take several hours)"
echo ""

# Full search (no --quick flag)
# To use quick search (8 combinations), add --quick flag

# 1. Baseline Full ResNet18
echo "1. Searching hyperparameters for baseline_full (ResNet18)..."
python src/train/hyperparam_search.py \
    --model_type baseline_full \
    --base_config configs/baseline_full.yaml \
    --output_dir $OUTPUT_DIR \
    --num_epochs 5

echo ""

# 2. Baseline Full ResNet34
echo "2. Searching hyperparameters for baseline_resnet34..."
python src/train/hyperparam_search.py \
    --model_type baseline_resnet34 \
    --base_config configs/baseline_resnet34.yaml \
    --output_dir $OUTPUT_DIR \
    --num_epochs 5

echo ""

# 3. Baseline Crop
echo "3. Searching hyperparameters for baseline_crop..."
python src/train/hyperparam_search.py \
    --model_type baseline_crop \
    --base_config configs/baseline_crop.yaml \
    --output_dir $OUTPUT_DIR \
    --num_epochs 5

echo ""

# 4. Dual Stream
echo "4. Searching hyperparameters for dual_stream..."
python src/train/hyperparam_search.py \
    --model_type dual_stream \
    --base_config configs/dual_stream.yaml \
    --output_dir $OUTPUT_DIR \
    --num_epochs 5

echo ""
echo "=== Hyperparameter Search Complete ==="
echo ""
echo "Best configurations saved to:"
echo "  - $OUTPUT_DIR/baseline_full_best_config.yaml"
echo "  - $OUTPUT_DIR/baseline_resnet34_best_config.yaml"
echo "  - $OUTPUT_DIR/baseline_crop_best_config.yaml"
echo "  - $OUTPUT_DIR/dual_stream_best_config.yaml"
echo ""
echo "Next step: Run full training with best configs using scripts/train_best_models.sh"
