import os
import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.oxford_pets import OxfordPetsDataset
from src.data.transforms import create_transforms
from src.data.perturbations import create_perturbation
from src.models.dual_stream import create_model
from src.train.utils import set_seed, load_config


def collate_fn_with_bbox(batch):
    """Custom collate function to handle dual-stream data."""
    fovea_crops = torch.stack([item[0] for item in batch])  # 224x224
    periphery_views = torch.stack([item[1] for item in batch])  # 112x112
    bboxes = [item[2] for item in batch]  # Keep as list of tuples
    targets = torch.tensor([item[3] for item in batch])
    return fovea_crops, periphery_views, bboxes, targets


def collate_fn_no_bbox(batch):
    """Standard collate for baseline_full."""
    images = torch.stack([item[0] for item in batch])
    targets = torch.tensor([item[1] for item in batch])
    return images, targets


def evaluate(model, loader, device, config, perturbation=None):
    """Evaluate model with optional perturbation."""
    model.eval()
    
    all_preds = []
    all_targets = []
    correct = 0
    total = 0
    
    model_type = config.get('model_type', 'dual_stream')
    
    # Cross-attention models are also dual-stream
    if model_type in ['cross_attention', 'cross_attention_vanilla', 'cross_attention_molmo']:
        model_type = 'dual_stream'
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Evaluating')
        for batch in pbar:
            if model_type == 'dual_stream':
                fovea_crops, periphery_views, bboxes, targets = batch
                fovea_crops = fovea_crops.to(device)
                periphery_views = periphery_views.to(device)
                targets = targets.to(device)
                
                # Apply perturbation if specified (to periphery view)
                if perturbation:
                    batch_size = periphery_views.shape[0]
                    perturbed_periphery = []
                    for i in range(batch_size):
                        perturbed = perturbation(periphery_views[i])
                        perturbed_periphery.append(perturbed)
                    periphery_views = torch.stack(perturbed_periphery)
                
                outputs = model(fovea_crops, periphery_views)
            
            elif model_type == 'baseline_crop':
                fovea_crops, periphery_views, bboxes, targets = batch
                fovea_crops = fovea_crops.to(device)
                targets = targets.to(device)
                
                if perturbation:
                    batch_size = fovea_crops.shape[0]
                    perturbed_crops = []
                    for i in range(batch_size):
                        perturbed = perturbation(fovea_crops[i])
                        perturbed_crops.append(perturbed)
                    fovea_crops = torch.stack(perturbed_crops)
                
                outputs = model(fovea_crops)
            
            else:  # baseline_full
                images, targets = batch
                images = images.to(device)
                targets = targets.to(device)
                
                if perturbation:
                    batch_size = images.shape[0]
                    perturbed_images = []
                    for i in range(batch_size):
                        perturbed = perturbation(images[i])
                        perturbed_images.append(perturbed)
                    images = torch.stack(perturbed_images)
                
                outputs = model(images)
            
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
            
            acc = 100. * correct / total
            pbar.set_postfix({'acc': f'{acc:.2f}%'})
    
    accuracy = 100. * correct / total
    
    return {
        'accuracy': accuracy,
        'predictions': all_preds,
        'targets': all_targets
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--config', type=str, help='Path to config (optional, will use from checkpoint)')
    parser.add_argument('--output', type=str, default='eval_results.json', help='Output file')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--perturbations', action='store_true', help='Run perturbation tests')
    args = parser.parse_args()
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    config = checkpoint.get('config')
    
    if args.config:
        config = load_config(args.config)
    
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    model_type = config.get('model_type', 'dual_stream')
    # Cross-attention models are also dual-stream
    return_bbox = model_type in ['dual_stream', 'baseline_crop', 'cross_attention', 'cross_attention_vanilla', 'cross_attention_molmo']
    
    transform = create_transforms(config, is_train=False)
    
    dataset = OxfordPetsDataset(
        root=config['data_root'],
        split=args.split,
        transform=transform,
        roi_expand_scale=config.get('roi_expand_scale', 1.15),
        return_bbox=return_bbox
    )
    
    collate_fn = collate_fn_with_bbox if return_bbox else collate_fn_no_bbox
    
    loader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config.get('num_workers', 4),
        pin_memory=False,  # MPS doesn't support pin_memory
        collate_fn=collate_fn
    )
    
    print(f"Evaluating on {args.split} split: {len(dataset)} samples")
    
    # Create model
    model = create_model(config, dataset.num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    results = {}
    
    # Clean evaluation
    print("\n=== Clean Evaluation ===")
    clean_results = evaluate(model, loader, device, config)
    results['clean'] = clean_results
    print(f"Clean Accuracy: {clean_results['accuracy']:.2f}%")
    
    # Perturbation evaluation
    if args.perturbations:
        print("\n=== Perturbation Evaluation ===")
        
        perturbation_configs = [
            {'type': 'occlusion', 'kwargs': {'size': 30, 'num_patches': 1}},
            {'type': 'occlusion', 'kwargs': {'size': 50, 'num_patches': 1}},
            {'type': 'background_noise', 'kwargs': {'noise_std': 0.1}},
            {'type': 'background_noise', 'kwargs': {'noise_std': 0.2}},
            {'type': 'blur', 'kwargs': {'kernel_size': 5, 'sigma': 1.0}},
            {'type': 'blur', 'kwargs': {'kernel_size': 9, 'sigma': 2.0}},
        ]
        
        results['perturbations'] = {}
        
        for perturb_config in perturbation_configs:
            perturb_type = perturb_config['type']
            kwargs = perturb_config['kwargs']
            
            perturb_name = f"{perturb_type}_" + "_".join([f"{k}={v}" for k, v in kwargs.items()])
            print(f"\nTesting: {perturb_name}")
            
            perturbation = create_perturbation(perturb_type, **kwargs)
            perturb_results = evaluate(model, loader, device, config, perturbation)
            
            results['perturbations'][perturb_name] = perturb_results
            
            acc_drop = clean_results['accuracy'] - perturb_results['accuracy']
            print(f"Accuracy: {perturb_results['accuracy']:.2f}% (drop: {acc_drop:.2f}%)")
    
    # Compute confusion matrix
    cm = confusion_matrix(results['clean']['targets'], results['clean']['predictions'])
    results['confusion_matrix'] = cm.tolist()
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    results['per_class_accuracy'] = per_class_acc.tolist()
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    results_serializable = {
        'clean': {
            'accuracy': results['clean']['accuracy'],
        },
        'confusion_matrix': results['confusion_matrix'],
        'per_class_accuracy': results['per_class_accuracy']
    }
    
    if 'perturbations' in results:
        results_serializable['perturbations'] = {
            k: {'accuracy': v['accuracy']} 
            for k, v in results['perturbations'].items()
        }
    
    with open(output_path, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
