#!/bin/bash
# Run test evaluation for all models

echo "Running test evaluation for all models..."
echo "=========================================="

models=(
    "baseline_resnet34_best"
    "baseline_crop_best"
    "baseline_full_best"
    "dual_stream_best"
    "cross_attention_vanilla"
    "cross_attention_molmo"
)

for model in "${models[@]}"; do
    echo ""
    echo "Evaluating: $model"
    echo "-------------------"
    
    checkpoint="outputs/best_models/$model/best.pt"
    output="outputs/best_models/$model/test_results.json"
    
    if [ -f "$checkpoint" ]; then
        python src/train/eval.py \
            --checkpoint "$checkpoint" \
            --split test \
            --output "$output"
        
        if [ $? -eq 0 ]; then
            echo "✓ Test results saved to $output"
        else
            echo "✗ Failed to evaluate $model"
        fi
    else
        echo "✗ Checkpoint not found: $checkpoint"
    fi
done

echo ""
echo "=========================================="
echo "Test evaluation complete!"
echo ""
echo "Now regenerate plots with test results:"
echo "  python src/viz/generate_poster_plots.py"
