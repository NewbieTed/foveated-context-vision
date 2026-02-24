# Hyperparameter Search Methodology

This document describes the systematic approach used to find optimal hyperparameters for each model.

## Workflow

1. **Grid Search**: Test multiple hyperparameter combinations (5 epochs each)
2. **Best Config Selection**: Choose configuration with highest validation accuracy
3. **Full Training**: Train models with best hyperparameters (30 epochs)
4. **Final Evaluation**: Test on official test set

## Running Hyperparameter Search

### Step 1: Hyperparameter Search

Run grid search for all models (5 epochs per configuration):

```bash
bash scripts/run_hyperparam_search.sh
```

This searches over:
- **Learning rate**: [1e-4, 3e-4, 5e-4, 1e-3]
- **Weight decay**: [1e-5, 1e-4, 1e-3]
- **Dropout**: [0.1, 0.2, 0.3, 0.4]
- **Batch size**: [32, 64]

For quick testing (fewer combinations):
```bash
# Edit the script to use --quick flag
```

**Output**: Best configurations saved to `outputs/hyperparam_search/`

### Step 2: Train with Best Hyperparameters

Train all models for full 30 epochs with optimal hyperparameters:

```bash
bash scripts/train_best_models.sh
```

**Output**: Trained models saved to `outputs/best_models/`

### Step 3: Evaluate on Test Set

Evaluate all models on the official test set with perturbations:

```bash
bash scripts/evaluate_best_models.sh
```

**Output**: Final results saved to `outputs/final_results/`

## Manual Hyperparameter Search

For individual models:

```bash
# Search for specific model
python src/train/hyperparam_search.py \
    --model_type dual_stream \
    --base_config configs/dual_stream.yaml \
    --output_dir outputs/hyperparam_search \
    --num_epochs 5 \
    --quick  # Optional: faster search
```

## Hyperparameter Grid

### Fixed Hyperparameters (Not Searched)

The following are fixed across all experiments for consistency:
- **Optimizer**: AdamW (standard for fine-tuning pretrained models)
- **LR Scheduler**: Cosine annealing (smooth decay over training)
- **Epochs**: 30 (full training), 5 (hyperparameter search)
- **Augmentations**: Horizontal flip + color jitter

**Rationale**: 
- Cosine scheduler works well with AdamW and is standard for vision transformers/CNNs
- The LR range [1e-4, 3e-4] is tuned for cosine decay over 30 epochs
- Fixing these reduces search space and ensures fair comparison

### Searched Hyperparameters

### Default Grid (Full Search)
```python
{
    'lr': [1e-4, 3e-4, 5e-4, 1e-3],
    'weight_decay': [1e-5, 1e-4, 1e-3],
    'dropout': [0.1, 0.2, 0.3, 0.4],
    'batch_size': [32, 64]
}
```
Total combinations: 4 × 3 × 4 × 2 = 96 trials per model

**Note**: LR values are chosen for cosine annealing. With fixed LR, you'd need lower values.

### Quick Grid (Fast Search)
```python
{
    'lr': [1e-4, 3e-4],
    'weight_decay': [1e-4, 1e-3],
    'dropout': [0.2, 0.3]
}
```
Total combinations: 2 × 2 × 2 = 8 trials per model

## Results Format

### Search Results (`*_search_results.json`)
```json
[
  {
    "params": {
      "lr": 0.0003,
      "weight_decay": 0.0001,
      "dropout": 0.2,
      "batch_size": 64
    },
    "val_acc": 85.87
  },
  ...
]
```

### Best Config (`*_best_config.yaml`)
```yaml
model_type: dual_stream
lr: 0.0003
weight_decay: 0.0001
dropout: 0.2
batch_size: 64
# ... other parameters
```

## Comparison Workflow

After completing all steps, compare models:

```bash
# View all results
cat outputs/final_results/baseline_full_results.json
cat outputs/final_results/baseline_resnet34_results.json
cat outputs/final_results/baseline_crop_results.json
cat outputs/final_results/dual_stream_results.json
```

## Time Estimates

Assuming MPS/GPU:
- **Hyperparameter search**: ~2-4 hours per model (96 trials × 5 epochs)
- **Quick search**: ~20-30 minutes per model (8 trials × 5 epochs)
- **Full training**: ~1-2 hours per model (30 epochs)
- **Evaluation**: ~10-15 minutes per model

Total time (full search): ~12-20 hours for all 4 models

## Tips

1. **Start with quick search** to get rough estimates
2. **Run overnight** for full grid search
3. **Monitor validation accuracy** to ensure convergence
4. **Check for overfitting** (train vs val accuracy gap)
5. **Use tensorboard** (optional) for visualization

## Expected Results

After hyperparameter search, you should see:
- **Optimal learning rates** typically in [1e-4, 3e-4] range (for cosine annealing)
  - 3e-4 is often best for AdamW with cosine decay
  - Higher LRs (5e-4, 1e-3) may work early but can be unstable
- **Weight decay** around 1e-4 works well for regularization
- **Dropout** 0.2-0.3 prevents overfitting without hurting performance
- **Batch size** 64 usually optimal (memory permitting)

**Note**: These recommendations assume cosine annealing scheduler. With fixed LR or step decay, optimal values may differ.

## Fair Comparison

All models are:
- Searched over the same hyperparameter grid
- Trained with their optimal hyperparameters
- Evaluated on the same test set
- Using the same data splits and augmentations

This ensures fair comparison between architectures.
