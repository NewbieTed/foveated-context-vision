#!/bin/bash
# Train all models and evaluate on test set

set -e

SEARCH_DIR="./outputs/hyperparam_search"
TRAIN_DIR="./outputs/best_models"
EVAL_DIR="./outputs/final_results"

# Parse arguments
SKIP_SEARCH=false
SKIP_TRAIN=false
SKIP_EVAL=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-search) SKIP_SEARCH=true; shift ;;
        --skip-train) SKIP_TRAIN=true; shift ;;
        --skip-eval) SKIP_EVAL=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=========================================="
echo "  TRAIN AND EVALUATE ALL MODELS"
echo "=========================================="
echo ""

# ============================================
# STEP 1: Hyperparameter Search
# ============================================
if [ "$SKIP_SEARCH" = false ]; then
    if [ ! -d "$SEARCH_DIR" ] || [ -z "$(ls -A $SEARCH_DIR 2>/dev/null)" ]; then
        echo "STEP 1: Hyperparameter Search"
        echo "This will take several hours..."
        echo ""
        bash scripts/run_hyperparam_search.sh
    else
        echo "STEP 1: Hyperparameter Search (already done, skipping)"
        echo ""
    fi
else
    echo "STEP 1: Hyperparameter Search (skipped)"
    echo ""
fi

# ============================================
# STEP 2: Train Best Models
# ============================================
if [ "$SKIP_TRAIN" = false ]; then
    echo "STEP 2: Training Best Models (30 epochs each)"
    echo ""
    
    mkdir -p $TRAIN_DIR
    
    # Train each model
    for model in baseline_full baseline_resnet34 baseline_crop dual_stream; do
        if [ -f "$TRAIN_DIR/${model}_best/best.pt" ]; then
            echo "Skipping $model (already trained)"
        else
            echo "Training $model..."
            if [ -f "$SEARCH_DIR/${model}_best_config.yaml" ]; then
                python src/train/train.py \
                    --config $SEARCH_DIR/${model}_best_config.yaml \
                    --output_dir $TRAIN_DIR \
                    --exp_name ${model}_best
            else
                echo "Warning: Best config not found, using default"
                python src/train/train.py \
                    --config configs/${model}.yaml \
                    --output_dir $TRAIN_DIR \
                    --exp_name ${model}_best
            fi
        fi
        echo ""
    done
    
    # Cross-attention (uses dual_stream hyperparameters)
    if [ -f "$TRAIN_DIR/cross_attention_best/best.pt" ]; then
        echo "Skipping cross_attention (already trained)"
    else
        echo "Training cross_attention..."
        if [ -f "$SEARCH_DIR/dual_stream_best_config.yaml" ]; then
            python -c "
import yaml
with open('$SEARCH_DIR/dual_stream_best_config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['model_type'] = 'cross_attention'
config['num_attn_layers'] = 2
config['num_attn_heads'] = 8
config['attn_dropout'] = 0.1
config['classifier_dropout'] = config.get('dropout', 0.2)
with open('$SEARCH_DIR/cross_attention_best_config.yaml', 'w') as f:
    yaml.dump(config, f)
"
            python src/train/train.py \
                --config $SEARCH_DIR/cross_attention_best_config.yaml \
                --output_dir $TRAIN_DIR \
                --exp_name cross_attention_best
        else
            echo "Warning: Using default config"
            python src/train/train.py \
                --config configs/cross_attention.yaml \
                --output_dir $TRAIN_DIR \
                --exp_name cross_attention_best
        fi
    fi
    echo ""
else
    echo "STEP 2: Training (skipped)"
    echo ""
fi

# ============================================
# STEP 3: Evaluate on Test Set
# ============================================
if [ "$SKIP_EVAL" = false ]; then
    echo "STEP 3: Evaluation on Test Set"
    echo ""
    
    mkdir -p $EVAL_DIR
    
    for model in baseline_full baseline_resnet34 baseline_crop dual_stream cross_attention; do
        if [ -f "$TRAIN_DIR/${model}_best/best.pt" ]; then
            echo "Evaluating $model..."
            python src/train/eval.py \
                --checkpoint $TRAIN_DIR/${model}_best/best.pt \
                --output $EVAL_DIR/${model}_results.json \
                --split test \
                --perturbations
            echo ""
        else
            echo "Warning: $model checkpoint not found, skipping"
        fi
    done
else
    echo "STEP 3: Evaluation (skipped)"
    echo ""
fi

# ============================================
# Summary
# ============================================
echo "=========================================="
echo "  COMPLETE!"
echo "=========================================="
echo ""
echo "Results:"
echo "  Training: $TRAIN_DIR/"
echo "  Evaluation: $EVAL_DIR/"
echo ""

if [ "$SKIP_EVAL" = false ]; then
    echo "Test Accuracy:"
    for model in baseline_full baseline_resnet34 baseline_crop dual_stream cross_attention; do
        if [ -f "$EVAL_DIR/${model}_results.json" ]; then
            acc=$(python -c "import json; data=json.load(open('$EVAL_DIR/${model}_results.json')); print(f\"{data['clean']['accuracy']:.2f}\")" 2>/dev/null || echo "N/A")
            printf "  %-20s %s%%\n" "$model:" "$acc"
        fi
    done
    echo ""
    
    # Generate plots
    echo "Generating plots for poster..."
    python src/viz/plot_results.py --output_dir outputs --save_dir outputs/plots
    echo ""
    echo "Plots saved to outputs/plots/"
    echo ""
    echo "Run 'python src/viz/compare_models.py' for detailed comparison"
fi
