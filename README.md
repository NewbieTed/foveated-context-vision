# Foveated Vision for Fine-Grained Classification

A biologically-inspired dual-stream architecture with cross-attention fusion for fine-grained pet breed classification.

## Project Overview

This project implements a foveated vision system that mimics human visual processing:
- **Foveal stream**: High-resolution (224×224) processing of the region of interest (pet head)
- **Peripheral stream**: Low-resolution (112×112) processing of the full image for context
- **Cross-attention fusion**: Learned attention mechanism to combine both streams

## Key Results

| Model | Parameters | Val Accuracy | Notes |
|-------|-----------|--------------|-------|
| Baseline ResNet34 | 21M | 94.29% | Parameter-matched baseline |
| Baseline Crop (foveal only) | 11M | 93.21% | Single stream |
| Baseline Full Image | 11M | 92.39% | Single stream |
| Dual-Stream (concat) | 22M | 91.58% | Naive concatenation |
| **Cross-Attention (vanilla)** | **35M** | **87.23%** | **Learned attention fusion** |
| Cross-Attention + Molmo | 51M (28M trainable) | 84.78% | Molmo improvements hurt |

## Architecture Highlights

### Cross-Attention Fusion

Our main contribution is a cross-attention mechanism that allows foveal and peripheral streams to interact:

1. **Spatial feature preservation**: Extract 7×7 foveal tokens and 4×4 peripheral tokens
2. **Bidirectional attention**: Foveal→Peripheral and Peripheral→Foveal (2 layers, 8 heads)
3. **Learned fusion**: Model learns which peripheral context is relevant for each foveal feature

**Result**: Cross-attention (87.23%) underperforms crop-only baseline (93.21%), showing that for pet breed classification, the foveal region alone is more discriminative than learned fusion with peripheral context.

### Molmo-Inspired Improvements (Negative Result)

We tested improvements from Molmo (CVPR 2025):

1. **Multi-layer feature extraction**: Combines ResNet layer3 (textures) + layer4 (semantics) → 768-d features
2. **Spatial position embeddings**: Learned embeddings for 49 foveal + 16 peripheral spatial positions
3. **Frozen encoders**: Pretrained encoders frozen, only attention + classifier trained
4. **Component-wise learning rates**: Different LRs for encoders (1e-5), attention (5e-5), classifier (1e-4)
5. **Component-wise gradient clipping**: Separate clipping per component for stability

**Result**: Molmo improvements actually hurt performance (84.78% vs 87.23% vanilla), likely due to:
- Frozen encoders preventing feature adaptation
- Multi-layer features adding noise
- Over-regularization limiting model capacity

### Model Statistics

**Vanilla Cross-Attention**:
- Total parameters: 35M
- All parameters trainable
- Feature dimension: 512-d (layer4 only)

**Cross-Attention + Molmo**:
- Total parameters: 50.9M
- Trainable parameters: 28.5M (attention + classifier)
- Frozen parameters: 22.5M (pretrained encoders)
- Feature dimension: 768-d (layer3 + layer4)

## Repository Structure

```
├── configs/                    # Training configurations
│   ├── baseline_*.yaml        # Baseline model configs
│   ├── dual_stream.yaml       # Naive dual-stream
│   └── cross_attention_molmo*.yaml  # Our final models
├── docs/                      # Documentation
│   ├── poster_qa.md          # Q&A for poster presentation
│   ├── molmo_improvements.md # Molmo-inspired improvements
│   ├── architecture.md       # Architecture details
│   └── cross_attention_design.md  # Design rationale
├── src/
│   ├── data/                 # Data loading and transforms
│   ├── models/               # Model architectures
│   ├── train/                # Training scripts
│   └── viz/                  # Visualization tools
├── scripts/                  # Training scripts
│   ├── download_oxford_pets.sh
│   ├── run_hyperparam_search.sh
│   └── train_and_eval.sh
└── outputs/                  # Training outputs (gitignored)
    ├── best_models/          # Saved model checkpoints
    └── hyperparam_search/    # Search results
```

## Quick Start

### 1. Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download dataset
bash scripts/download_oxford_pets.sh
```

### 2. Train Models

```bash
# Train baseline models
python src/train/train.py --config configs/baseline_resnet34.yaml --output_dir outputs/best_models --exp_name baseline_resnet34
python src/train/train.py --config configs/baseline_crop.yaml --output_dir outputs/best_models --exp_name baseline_crop

# Train dual-stream baseline
python src/train/train.py --config configs/dual_stream.yaml --output_dir outputs/best_models --exp_name dual_stream

# Train cross-attention with Molmo improvements (our approach)
python src/train/train.py --config configs/cross_attention_molmo.yaml --output_dir outputs/best_models --exp_name cross_attention_molmo
```

### 3. Evaluate

```bash
python src/train/eval.py --model_path outputs/best_models/cross_attention_molmo/best_model.pt --config configs/cross_attention_molmo.yaml
```

### 4. Visualize Results

```bash
python src/viz/plot_results.py --output_dir outputs/best_models
```

## Dataset

**Oxford-IIIT Pets Dataset**
- 37 classes (25 dog breeds, 12 cat breeds)
- 7,390 images with bounding box annotations
- Train/val split: 90/10 (3,312 train, 368 val)
- Test set: Separate test.txt file

## Design Justifications

All design choices have one of four justifications:
1. Best option after empirical testing
2. Default/standard practice in deep learning
3. Theoretical backing
4. Reference to credible papers

See `docs/poster_qa.md` for comprehensive Q&A covering all design decisions.

## Key Papers Referenced

- **Molmo**: Deitke et al. "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models" CVPR 2025
- **Attention**: Vaswani et al. "Attention Is All You Need" NeurIPS 2017
- **ResNet**: He et al. "Deep Residual Learning for Image Recognition" CVPR 2016
- **Biological Vision**: Wandell "Foundations of Vision" 1995
- **Dual-Stream**: Recasens et al. "Where are they looking?" NIPS 2015

## Training Details

### Hyperparameters (Cross-Attention Molmo)

- Optimizer: AdamW
- Learning rates: Classifier (1e-4), Attention (5e-5), Encoders (1e-5, frozen)
- Weight decay: 1e-4
- Batch size: 32
- Epochs: 30
- Scheduler: Cosine annealing
- Dropout: 0.2 (attention), 0.2 (classifier)

### Data Augmentation

- Horizontal flip (50% probability)
- Color jitter (brightness, contrast, saturation, hue)
- ROI expansion: 1.15× around bounding box

## Observations

### Why Cross-Attention Underperforms Baselines

Our cross-attention model (87.23%) underperforms the crop-only baseline (93.21%). Key insights:

1. **Head region sufficiency**: For pet breed classification, the head contains most discriminative features
2. **Peripheral noise**: Without perfect attention, peripheral context adds noise rather than useful information
3. **Training complexity**: Training two encoders + attention is harder than single encoder
4. **Overfitting**: Still overfitting (100% train, 87.23% val) despite regularization

### Molmo Improvements: A Negative Result

We tested improvements from Molmo (CVPR 2025) and found they **hurt performance**:

| Approach | Best Val Acc | Train Acc | Gap |
|----------|--------------|-----------|-----|
| Vanilla Cross-Attention | **87.23%** | 100% | 12.77% |
| + Molmo Improvements | 84.78% | 99.4% | 14.62% |

**Why Molmo improvements failed**:
1. **Frozen encoders too aggressive**: Model couldn't adapt features to the task
2. **Multi-layer features added noise**: Layer3 features may not be useful for fine-grained classification
3. **Over-regularization**: Component-wise LR + stricter clipping limited learning
4. **Task mismatch**: Molmo is for VLMs (vision-language), not fine-grained classification

**Key lesson**: Techniques from one domain (VLMs) don't always transfer to another (classification). This is a valuable negative result showing the importance of task-specific design.

## Future Work

1. **Unfreeze encoders**: Allow feature adaptation while using other Molmo techniques
2. **Simpler architecture**: 1 attention layer instead of 2
3. **Better regularization**: Dropout, weight decay, data augmentation
4. **Attention visualization**: Understand what peripheral features are being attended to
5. **Different tasks**: Test on datasets where peripheral context is more important (e.g., scene classification)

## License

This project is for educational purposes (course project).

## Acknowledgments

- Oxford-IIIT Pets Dataset: Parkhi et al.
- Molmo paper for architectural insights
- Course staff for guidance and feedback
