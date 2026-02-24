# Dataset Split Information

## Oxford-IIIT Pet Dataset

The dataset comes with official splits:
- `trainval.txt`: 3,680 images for training/validation
- `test.txt`: 3,669 images for testing

## Our Split Strategy

We use the official dataset splits with a train/val subdivision:

### Split Breakdown
- **Train**: 3,312 images (45.1% of total, 90% of trainval)
- **Val**: 368 images (5.0% of total, 10% of trainval)
- **Test**: 3,669 images (49.9% of total, official test set)
- **Total**: 7,349 images

### Implementation Details

1. **Train/Val**: Split from `trainval.txt` (3,680 images)
   - 90% → train (3,312 images)
   - 10% → val (368 images)
   - Deterministic split with seed=42
   - Stratification not enforced (random split)

2. **Test**: Uses official `test.txt`
   - 3,669 images
   - Kept as-is for fair comparison with other papers

### Why This Split?

- **Official test set**: Already provided, so no need to hold out from trainval
- **90/10 train/val**: Maximizes training data while keeping sufficient validation samples
- **Validation set**: 368 samples is enough for reliable model selection and early stopping
- **Test set**: Official test set ensures reproducibility and fair comparison with published results

### Usage

```python
from src.data.oxford_pets import OxfordPetsDataset

# Load splits
train_dataset = OxfordPetsDataset(root='./data/oxford_pets', split='train')
val_dataset = OxfordPetsDataset(root='./data/oxford_pets', split='val')
test_dataset = OxfordPetsDataset(root='./data/oxford_pets', split='test')

print(f"Train: {len(train_dataset)} samples")
print(f"Val: {len(val_dataset)} samples")
print(f"Test: {len(test_dataset)} samples")
```

### Training Workflow

1. **Training**: Use train split with augmentations
2. **Validation**: Use val split (no augmentations) for:
   - Hyperparameter tuning
   - Early stopping
   - Model selection
3. **Testing**: Use test split (no augmentations) for:
   - Final evaluation
   - Reporting results
   - Comparing with baselines

### Important Notes

- The split is deterministic (seed=42) for reproducibility
- Validation set is used during training for model selection
- Test set should only be used for final evaluation
- Never train on validation or test sets
- Report all final results on the test set
