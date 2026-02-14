#!/bin/bash

# Run all experiments for the dual-stream pet classifier
set -e

OUTPUT_DIR="./outputs"

echo "=== Running All Experiments ==="
echo ""

# 1. Baseline Full ResNet18 (standard ResNet on full image, ~11M params)
echo "1. Training baseline_full (ResNet18)..."
python src/train/train.py \
    --config configs/baseline_full.yaml \
    --output_dir $OUTPUT_DIR \
    --exp_name baseline_full

# 2. Baseline Full ResNet34 (parameter-matched to dual-stream, ~21M params)
echo ""
echo "2. Training baseline_resnet34 (parameter-matched)..."
python src/train/train.py \
    --config configs/baseline_resnet34.yaml \
    --output_dir $OUTPUT_DIR \
    --exp_name baseline_resnet34

# 3. Baseline Crop (ResNet18 on foveal crop only, ~11M params)
echo ""
echo "3. Training baseline_crop..."
python src/train/train.py \
    --config configs/baseline_crop.yaml \
    --output_dir $OUTPUT_DIR \
    --exp_name baseline_crop

# 4. Dual Stream (fovea + periphery, ~22M params)
echo ""
echo "4. Training dual_stream..."
python src/train/train.py \
    --config configs/dual_stream.yaml \
    --output_dir $OUTPUT_DIR \
    --exp_name dual_stream

echo ""
echo "=== Training Complete ==="
echo ""

# Evaluation
echo "=== Running Evaluations ==="
echo ""

# Evaluate baseline_full (ResNet18)
echo "Evaluating baseline_full (clean)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/baseline_full/best.pt \
    --output $OUTPUT_DIR/baseline_full/eval_clean.json \
    --split test

echo "Evaluating baseline_full (with perturbations)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/baseline_full/best.pt \
    --output $OUTPUT_DIR/baseline_full/eval_perturbed.json \
    --split test \
    --perturbations

# Evaluate baseline_resnet34 (parameter-matched)
echo ""
echo "Evaluating baseline_resnet34 (clean)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/baseline_resnet34/best.pt \
    --output $OUTPUT_DIR/baseline_resnet34/eval_clean.json \
    --split test

echo "Evaluating baseline_resnet34 (with perturbations)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/baseline_resnet34/best.pt \
    --output $OUTPUT_DIR/baseline_resnet34/eval_perturbed.json \
    --split test \
    --perturbations

# Evaluate baseline_crop
echo ""
echo "Evaluating baseline_crop (clean)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/baseline_crop/best.pt \
    --output $OUTPUT_DIR/baseline_crop/eval_clean.json \
    --split test

echo "Evaluating baseline_crop (with perturbations)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/baseline_crop/best.pt \
    --output $OUTPUT_DIR/baseline_crop/eval_perturbed.json \
    --split test \
    --perturbations

# Evaluate dual_stream
echo ""
echo "Evaluating dual_stream (clean)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/dual_stream/best.pt \
    --output $OUTPUT_DIR/dual_stream/eval_clean.json \
    --split test

echo "Evaluating dual_stream (with perturbations)..."
python src/train/eval.py \
    --checkpoint $OUTPUT_DIR/dual_stream/best.pt \
    --output $OUTPUT_DIR/dual_stream/eval_perturbed.json \
    --split test \
    --perturbations

echo ""
echo "=== All Experiments Complete ==="
echo "Results saved to $OUTPUT_DIR/"
