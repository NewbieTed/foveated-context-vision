# Architecture Documentation

Complete documentation of all model architectures, design decisions, and implementation details.

## Table of Contents
1. [Overview](#overview)
2. [Baseline Models](#baseline-models)
3. [Dual-Stream Architecture](#dual-stream-architecture)
4. [Cross-Attention Fusion](#cross-attention-fusion)
5. [Molmo-Inspired Improvements](#molmo-inspired-improvements)
6. [Model Comparison](#model-comparison)
7. [Training Strategy](#training-strategy)

---

## Overview

This project implements a biologically-inspired foveated vision system for fine-grained pet breed classification. The architecture mimics human visual processing with high-resolution foveal vision and low-resolution peripheral context.

### Key Architectures

1. **Baseline Models**: Single-stream CNNs for comparison
2. **Dual-Stream (Concatenation)**: Two-stream with simple fusion
3. **Cross-Attention Dual-Stream**: Two-stream with learned attention fusion
4. **Cross-Attention + Molmo**: Enhanced with CVPR 2025 insights

---

## Baseline Models

### 1. Baseline Full (ResNet18)
```
Full Image (224×224) → ResNet18 → Global Pool → Dropout → Linear(512→37)
```
- **Parameters**: ~11.2M
- **Purpose**: Standard single-stream baseline

### 2. Baseline ResNet34 (Parameter-Matched)
```
Full Image (224×224) → ResNet34 → Global Pool → Dropout → Linear(512→37)
```
- **Parameters**: ~21.3M
- **Purpose**: Parameter-matched to dual-stream to isolate architecture vs capacity

### 3. Baseline Crop (Foveal Only)
```
Head Crop (224×224) → ResNet18 → Global Pool → Dropout → Linear(512→37)
```
- **Parameters**: ~11.2M
- **Purpose**: Test if foveal region alone is sufficient

---

## Dual-Stream Architecture

### Image Resolution Strategy

The dual-stream model processes images at two resolutions to mimic biological vision:

**Foveal Stream (High Resolution)**
- Input: Head region crop from original image
- Resolution: 224×224 pixels (50,176 pixels)
- Purpose: Capture fine-grained details (eyes, nose, fur patterns)
- Processing: Extract ROI → Resize to 224×224 → ResNet18

**Peripheral Stream (Low Resolution)**
- Input: Full image downsampled
- Resolution: 112×112 pixels (12,544 pixels)
- Purpose: Capture context (background, body, pose)
- Processing: Downsample entire image to 112×112 → ResNet18

**Biological Motivation**: Mimics human foveal vision where the fovea (2° field) gets 50% of visual cortex processing despite covering only a small area.

### Dual-Stream with Concatenation

```
Original Image (variable size)
    │
    ├─────────────────────────────────────┐
    │                                     │
    ↓                                     ↓
Extract Head ROI                    Downsample Full
    │                                     │
    ↓                                     ↓
Resize to 224×224                   Resize to 112×112
    │                                     │
    ↓                                     ↓
ResNet18 Encoder                    ResNet18 Encoder
    │                                     │
    ↓                                     ↓
Global Pool (512-d)                 Global Pool (512-d)
    │                                     │
    └──────────────┬──────────────────────┘
                   │
                   ↓
            Concatenate (1024-d)
                   │
                   ↓
         Dropout → Linear(1024→37)
                   │
                   ↓
          Class Predictions
```

**Parameters**: ~22.4M (ResNet18 × 2 + classifier)

**Limitation**: Streams don't interact until the classifier. No learned fusion mechanism.

---

## Cross-Attention Fusion

### Motivation

Simple concatenation treats streams independently. Cross-attention allows streams to interact and learn which peripheral context is relevant for each foveal feature.

**Example**: When classifying a "Persian cat", the model should attend to peripheral fur texture, not background. Cross-attention learns this automatically.

### Architecture

```
Original Image (variable size)
    │
    ├─────────────────────────────────────┐
    │                                     │
    ↓                                     ↓
Extract Head ROI                    Downsample Full
    │                                     │
    ↓                                     ↓
Resize to 224×224                   Resize to 112×112
    │                                     │
    ↓                                     ↓
Spatial Feature Extractor           Spatial Feature Extractor
(ResNet18 without pooling)          (ResNet18 without pooling)
    │                                     │
    ↓                                     ↓
Spatial Features (7×7×512)          Spatial Features (4×4×512)
    │                                     │
    ↓                                     ↓
Flatten to Tokens (49×512)          Flatten to Tokens (16×512)
    │                                     │
    └──────────────┬──────────────────────┘
                   │
                   ↓
        ┌──────────────────────┐
        │  Cross-Attention     │
        │  Fusion Module       │
        │  (Bidirectional)     │
        │  - Foveal→Peripheral │
        │  - Peripheral→Foveal │
        │  (2 layers, 8 heads) │
        └──────────────────────┘
                   │
                   ↓
         Mean Pool Each Stream
                   │
                   ↓
            Concatenate (1024-d)
                   │
                   ↓
         Dropout → Linear(1024→37)
                   │
                   ↓
          Class Predictions
```

**Parameters**: ~35M (ResNet18 × 2 + attention + classifier)

### Key Components

#### 1. Spatial Feature Extractor
```python
# ResNet18 without global average pooling
# Preserves spatial structure: (B, 512, H, W)
# Foveal: 224×224 → 7×7 spatial features → 49 tokens
# Peripheral: 112×112 → 4×4 spatial features → 16 tokens
```

#### 2. Cross-Attention Layer
```python
# Multi-head attention (8 heads)
# Query from one stream, Key/Value from another
# Residual connections + Layer normalization
# Feed-forward network (4× expansion)
# Dropout for regularization
```

#### 3. Cross-Attention Fusion Module
```python
# Multi-layer bidirectional attention (2 layers)
# Layer i:
#   - Foveal tokens attend to peripheral tokens
#   - Peripheral tokens attend to foveal tokens
# Alternating updates allow iterative refinement
```

#### 4. Token Aggregation
```python
# Mean pool foveal tokens: (B, 49, 512) → (B, 512)
# Mean pool peripheral tokens: (B, 16, 512) → (B, 512)
# Concatenate: (B, 1024)
# Dropout + Linear classifier
```

### Attention Mechanism

**Foveal → Peripheral Attention**:
- Query: Foveal tokens (49 spatial locations)
- Key/Value: Peripheral tokens (16 spatial locations)
- Output: Attention weights (49 × 16) showing which peripheral regions each foveal location attends to

**Peripheral → Foveal Attention**:
- Query: Peripheral tokens (16 spatial locations)
- Key/Value: Foveal tokens (49 spatial locations)
- Output: Attention weights (16 × 49) showing which foveal regions each peripheral location attends to

---

## Molmo-Inspired Improvements

Based on "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models" (CVPR 2025), we implemented five key improvements:

### 1. Multi-Layer Feature Extraction

**Molmo's approach**: Concatenate features from 3rd-to-last and 10th-from-last ViT layers.

**Our adaptation**: Extract from ResNet layer3 (256-d) + layer4 (512-d), upsample layer3, concatenate → 768-d features.

**Benefits**:
- Combines low-level (textures, edges) and high-level (semantic) features
- Cross-attention can learn which level to use per location
- Richer representations for attention

**Implementation**:
```python
class SpatialFeatureExtractor(nn.Module):
    def forward(self, x):
        x3 = self.layer3(x)  # (B, 256, 14, 14)
        x4 = self.layer4(x3)  # (B, 512, 7, 7)
        
        # Upsample layer3 to match layer4
        x3_up = F.interpolate(x3, size=x4.shape[2:])
        x3_up = self.layer3_proj(x3_up)
        
        # Concatenate: (B, 768, 7, 7)
        return torch.cat([x3_up, x4], dim=1)
```

### 2. Spatial Position Embeddings

**Molmo's approach**: Add learned embeddings based on patch position.

**Our adaptation**: Learned position embeddings for 49 foveal + 16 peripheral positions.

**Benefits**:
- Helps attention understand spatial relationships
- Standard in transformers (Vaswani et al., 2017)
- Enables spatially-aware attention patterns

**Implementation**:
```python
class CrossAttentionFusion(nn.Module):
    def __init__(self, ...):
        # Learned position embeddings
        self.foveal_pos_embed = nn.Parameter(
            torch.randn(1, 49, dim) * 0.02
        )
        self.peripheral_pos_embed = nn.Parameter(
            torch.randn(1, 16, dim) * 0.02
        )
    
    def forward(self, foveal_tokens, peripheral_tokens):
        # Add position embeddings
        foveal_tokens = foveal_tokens + self.foveal_pos_embed
        peripheral_tokens = peripheral_tokens + self.peripheral_pos_embed
        # ... rest of forward pass
```

### 3. Frozen Encoders

**Molmo's insight**: Different components need different learning rates.

**Our adaptation**: Freeze pretrained ResNet encoders, train only attention + classifier.

**Benefits**:
- Reduces overfitting (22.5M frozen, 28.5M trainable)
- Faster training
- Forces attention to learn from fixed, high-quality features

**Implementation**:
```python
if freeze_encoders:
    for param in model.foveal_encoder.parameters():
        param.requires_grad = False
    for param in model.peripheral_encoder.parameters():
        param.requires_grad = False
```

### 4. Component-Wise Learning Rates

**Molmo's approach**: Different LRs for connector (2e-4), ViT (6e-6), LLM (2e-5).

**Our adaptation**:
- Encoders: 1e-5 (10× lower, if not frozen)
- Attention: 5e-5 (50% of base)
- Classifier: 1e-4 (base)

**Benefits**:
- Prevents attention overfitting
- Allows encoders to adapt slowly
- Better training stability

**Implementation**:
```python
param_groups = [
    {'params': model.foveal_encoder.parameters(), 'lr': 1e-5},
    {'params': model.peripheral_encoder.parameters(), 'lr': 1e-5},
    {'params': model.fusion.parameters(), 'lr': 5e-5},
    {'params': model.classifier.parameters(), 'lr': 1e-4}
]
optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
```

### 5. Component-Wise Gradient Clipping

**Molmo's approach**: Clip gradients separately per component.

**Our adaptation**:
- Encoders: max_norm=1.0
- Attention: max_norm=0.5 (stricter)
- Classifier: max_norm=1.0

**Benefits**:
- Prevents one component's gradients from affecting others
- Stricter clipping for attention prevents instability

**Implementation**:
```python
torch.nn.utils.clip_grad_norm_(model.foveal_encoder.parameters(), 1.0)
torch.nn.utils.clip_grad_norm_(model.peripheral_encoder.parameters(), 1.0)
torch.nn.utils.clip_grad_norm_(model.fusion.parameters(), 0.5)
torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0)
```

---

## Model Comparison

### Architecture Comparison

| Model | Streams | Fusion | Spatial | Params | Trainable |
|-------|---------|--------|---------|--------|-----------|
| Baseline Full | 1 | - | No | 11.2M | 11.2M |
| Baseline ResNet34 | 1 | - | No | 21.3M | 21.3M |
| Baseline Crop | 1 | - | No | 11.2M | 11.2M |
| Dual-Stream | 2 | Concat | No | 22.4M | 22.4M |
| Cross-Attention | 2 | Attention | Yes | 35M | 35M |
| Cross-Attn + Molmo | 2 | Attention | Yes | 50.9M | 28.5M |

### Feature Comparison

| Feature | Concat | Cross-Attn | + Molmo |
|---------|--------|------------|---------|
| Stream interaction | ❌ | ✅ | ✅ |
| Spatial structure | ❌ | ✅ | ✅ |
| Multi-layer features | ❌ | ❌ | ✅ |
| Position embeddings | ❌ | ❌ | ✅ |
| Frozen encoders | ❌ | ❌ | ✅ |
| Component-wise LR | ❌ | ❌ | ✅ |
| Component-wise clipping | ❌ | ❌ | ✅ |

### Results Comparison

| Model | Train Acc | Val Acc | Gap | Notes |
|-------|-----------|---------|-----|-------|
| Baseline ResNet34 | ~100% | 94.29% | ~6% | Parameter-matched |
| Baseline Crop | ~100% | 93.21% | ~7% | Foveal only |
| Baseline Full | ~100% | 92.39% | ~8% | Full image |
| Dual-Stream (concat) | ~100% | 91.58% | ~8% | Naive fusion |
| **Cross-Attention (vanilla)** | **100%** | **87.23%** | **12.77%** | **Learned attention** |
| Cross-Attention + Molmo | 99.4% | 84.78% | 14.62% | Molmo hurt performance |

**Key Insights**:
1. Naive concatenation hurts performance (91.58% < 93.21%)
2. Cross-attention underperforms all baselines (87.23% < 93.21%)
3. **Molmo improvements made it worse** (84.78% < 87.23%)
4. For pet breeds, foveal region alone is most discriminative

---

## Training Strategy

### Hyperparameters (Cross-Attention + Molmo)

```yaml
# Model
backbone: resnet18
freeze_encoders: true
multi_layer_features: true
num_attn_layers: 2
num_attn_heads: 8
attn_dropout: 0.2
classifier_dropout: 0.2

# Optimizer
optimizer: adamw
lr: 0.0001  # Classifier
encoder_lr: 0.00001  # Encoders (if not frozen)
fusion_lr: 0.00005  # Attention
weight_decay: 0.0001

# Training
batch_size: 32
epochs: 30
scheduler: cosine

# Data
fovea_size: 224
periphery_size: 112
roi_expand_scale: 1.15
train_val_split: 0.9

# Augmentation
hflip_prob: 0.5
color_jitter: true
```

### Training Pipeline

1. **Data Loading**: Extract foveal crop + peripheral view
2. **Forward Pass**: 
   - Spatial feature extraction (with multi-layer)
   - Add position embeddings
   - Cross-attention fusion (2 layers, bidirectional)
   - Token aggregation (mean pool)
   - Classification
3. **Backward Pass**:
   - Compute loss (cross-entropy)
   - Backward through trainable components only
   - Component-wise gradient clipping
   - Optimizer step with component-wise LRs
4. **Validation**: Same forward pass, no gradients

### Training Time

- Baseline models: ~30-40 min for 30 epochs (MPS)
- Dual-stream: ~50-60 min for 30 epochs (MPS)
- Cross-attention + Molmo: ~60-70 min for 30 epochs (MPS)

---

## Design Justifications

All design choices have one of four justifications:

### 1. Empirical Testing
- Learning rate 1e-4: Best from hyperparameter search
- 2 attention layers: Balance between capacity and overfitting
- Frozen encoders: Reduces overfitting (tested)

### 2. Standard Practice
- 8 attention heads: Standard for 512-d embeddings
- Position embeddings: Standard in transformers
- AdamW optimizer: Standard for fine-tuning

### 3. Theoretical Backing
- Dual-stream: Mimics biological foveal vision
- Cross-attention: Allows learned context selection
- Multi-layer features: Combines low and high-level features

### 4. Paper References
- Multi-layer features: Molmo (CVPR 2025)
- Component-wise LR: Molmo (CVPR 2025)
- Component-wise clipping: Molmo (CVPR 2025)
- Attention mechanism: Vaswani et al. (NeurIPS 2017)
- ResNet: He et al. (CVPR 2016)

---

## References

1. **Molmo**: Deitke et al. "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models" CVPR 2025
2. **Attention**: Vaswani et al. "Attention Is All You Need" NeurIPS 2017
3. **ResNet**: He et al. "Deep Residual Learning for Image Recognition" CVPR 2016
4. **Biological Vision**: Wandell "Foundations of Vision" 1995
5. **Dual-Stream**: Recasens et al. "Where are they looking?" NIPS 2015
6. **CLIP**: Radford et al. "Learning Transferable Visual Models from Natural Language Supervision" ICML 2021

---

## Summary

This architecture implements a biologically-inspired foveated vision system with learned attention fusion. Key findings:

1. **Dual-stream processing**: High-res foveal + low-res peripheral
2. **Cross-attention fusion**: Learned interaction between streams
3. **Molmo improvements tested**: Multi-layer features, position embeddings, frozen encoders, component-wise training

### Main Results

- **Cross-attention underperforms baselines** (87.23% vs 93.21% crop-only)
- **Molmo improvements hurt performance** (84.78% vs 87.23% vanilla)
- **Negative results are valuable**: Shows techniques don't always transfer across domains

### Key Lessons Learned

1. **Task matters**: VLM techniques (Molmo) don't transfer to fine-grained classification
2. **Simpler is better**: For pet breeds, crop-only baseline wins
3. **Frozen encoders can hurt**: Model needs to adapt features to the task
4. **Peripheral context adds noise**: Without perfect attention, context hurts more than helps
5. **Negative results are research**: Systematic testing of hypotheses, even when they fail

### Why This Matters

This project demonstrates:
- Rigorous experimental design (parameter-matched baselines)
- Systematic testing of architectural choices
- Honest reporting of negative results
- Understanding when and why techniques fail
- Real research: not all ideas work, and that's okay!
