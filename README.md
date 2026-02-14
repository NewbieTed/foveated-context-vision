# Foveal-Peripheral Dual-Input Pet Classifier

A dual-stream vision model for pet classification using the Oxford-IIIT Pet Dataset. The model processes both high-resolution foveal (head region) and low-resolution peripheral (full image) views to improve classification accuracy and robustness.

## Overview

This project implements a biologically-inspired dual-stream architecture that mimics human visual attention:
- **Foveal stream**: Processes high-resolution crops of the pet's head region (224x224)
- **Peripheral stream**: Processes low-resolution full image context (112x112)
- **Fusion**: Concatenates features from both streams for final classification

## Project Structure

```
.
├── configs/                 # Configuration files
│   ├── base.yaml
│   ├── dual_stream.yaml
│   ├── baseline_full.yaml
│   └── baseline_crop.yaml
├── data/                    # Dataset (gitignored)
├── src/
│   ├── data/               # Data loading and transforms
│   │   ├── oxford_pets.py
│   │   ├── transforms.py
│   │   └── perturbations.py
│   ├── models/             # Model architectures
│   │   ├── backbones.py
│   │   └── dual_stream.py
│   ├── train/              # Training and evaluation
│   │   ├── train.py
│   │   ├── eval.py
│   │   ├── metrics.py
│   │   └── utils.py
│   └── viz/                # Visualization tools
│       ├── error_analysis.py
│       └── confusion.py
├── scripts/                # Utility scripts
│   ├── download_oxford_pets.sh
│   └── run_all_experiments.sh
├── outputs/                # Training outputs (gitignored)
└── requirements.txt
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
bash scripts/download_oxford_pets.sh
```

This downloads the Oxford-IIIT Pet Dataset (~800MB) with images and head ROI annotations.

## Usage

### Training

Train individual models:

```bash
# Baseline: Full image
python src/train/train.py --config configs/baseline_full.yaml --exp_name baseline_full

# Baseline: Crop only
python src/train/train.py --config configs/baseline_crop.yaml --exp_name baseline_crop

# Dual-stream model
python src/train/train.py --config configs/dual_stream.yaml --exp_name dual_stream
```

Or run all experiments:

```bash
bash scripts/run_all_experiments.sh
```

### Evaluation

Evaluate a trained model:

```bash
# Clean evaluation
python src/train/eval.py \
    --checkpoint outputs/dual_stream/best.pt \
    --output outputs/dual_stream/eval_clean.json \
    --split test

# With perturbations (robustness test)
python src/train/eval.py \
    --checkpoint outputs/dual_stream/best.pt \
    --output outputs/dual_stream/eval_perturbed.json \
    --split test \
    --perturbations
```

## Model Architectures

### Dual-Stream Model
- Two ResNet18 encoders (pretrained on ImageNet)
- Foveal encoder: processes 224x224 head crops
- Peripheral encoder: processes 112x112 full images
- Feature fusion via concatenation (1024-d)
- Dropout (p=0.2) + Linear classifier
- **Parameters**: ~22.4M

### Baselines
1. **baseline_full (ResNet18)**: Single ResNet18 on full 224x224 image (~11.2M params)
2. **baseline_resnet34**: Single ResNet34 on full 224x224 image (~21.3M params) - **Parameter-matched to dual-stream**
3. **baseline_crop**: Single ResNet18 on 224x224 head crop only (~11.2M params)

The ResNet34 baseline is critical for isolating whether improvements come from the foveal-peripheral architecture or simply having more parameters.

## Configuration

Key hyperparameters in config files:

```yaml
# Model
model_type: dual_stream  # or baseline_full, baseline_crop
backbone: resnet18
pretrained: true
dropout: 0.2

# Data
fovea_size: 224
periphery_size: 112
roi_expand_scale: 1.15  # Expand head bbox by 15%

# Training
batch_size: 64
epochs: 30
lr: 0.0003
optimizer: adamw
weight_decay: 0.0001
scheduler: cosine

# Augmentation
hflip_prob: 0.5
color_jitter: true
```

## Perturbations (Robustness Testing)

The evaluation script supports several perturbation types:

- **Occlusion**: Random square patches masked out
- **Background noise**: Gaussian noise added to background
- **Blur**: Gaussian blur applied to image

Example perturbation configs:
```python
{'type': 'occlusion', 'kwargs': {'size': 50, 'num_patches': 1}}
{'type': 'background_noise', 'kwargs': {'noise_std': 0.2}}
{'type': 'blur', 'kwargs': {'kernel_size': 9, 'sigma': 2.0}}
```

## Expected Results

The dual-stream model should show:
- Improved accuracy over single-view baselines
- Better robustness to background perturbations
- Maintained performance when foveal region is occluded (thanks to peripheral stream)

## Ablations

To run ablations, modify config files:

1. **Fovea size**: Change `roi_expand_scale` (0.45, 0.60, 0.75)
2. **Periphery resolution**: Change `periphery_size` (64, 96, 112)
3. **Fusion method**: Change `fusion_method` (concat, sum)

## Citation

Dataset:
```
@InProceedings{parkhi12a,
  author       = "Parkhi, O. M. and Vedaldi, A. and Zisserman, A. and Jawahar, C.~V.",
  title        = "Cats and Dogs",
  booktitle    = "IEEE Conference on Computer Vision and Pattern Recognition",
  year         = "2012",
}
```

## License

This project is for research and educational purposes.
