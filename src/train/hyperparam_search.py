"""
Hyperparameter search for all models.
Performs grid search over key hyperparameters and saves best configs.
"""
import os
import sys
import argparse
import itertools
from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import copy

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.oxford_pets import OxfordPetsDataset
from src.data.transforms import create_transforms
from src.models.dual_stream import create_model
from src.train.utils import (
    set_seed, load_config, save_config,
    count_parameters, AverageMeter, accuracy
)


def collate_fn_with_bbox(batch):
    """Custom collate function to handle dual-stream data."""
    fovea_crops = torch.stack([item[0] for item in batch])
    periphery_views = torch.stack([item[1] for item in batch])
    bboxes = [item[2] for item in batch]
    targets = torch.tensor([item[3] for item in batch])
    return fovea_crops, periphery_views, bboxes, targets


def collate_fn_no_bbox(batch):
    """Standard collate for baseline_full."""
    images = torch.stack([item[0] for item in batch])
    targets = torch.tensor([item[1] for item in batch])
    return images, targets


def train_epoch_fast(model, loader, criterion, optimizer, device, config):
    """Fast training for one epoch (for hyperparameter search)."""
    model.train()
    losses = AverageMeter()
    top1 = AverageMeter()
    
    model_type = config.get('model_type', 'dual_stream')
    
    for batch in loader:
        if model_type == 'dual_stream':
            fovea_crops, periphery_views, bboxes, targets = batch
            fovea_crops = fovea_crops.to(device)
            periphery_views = periphery_views.to(device)
            targets = targets.to(device)
            outputs = model(fovea_crops, periphery_views)
        elif model_type == 'baseline_crop':
            fovea_crops, periphery_views, bboxes, targets = batch
            fovea_crops = fovea_crops.to(device)
            targets = targets.to(device)
            outputs = model(fovea_crops)
        else:  # baseline_full or baseline_resnet34
            images, targets = batch
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
        
        loss = criterion(outputs, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        acc1 = accuracy(outputs, targets, topk=(1,))[0]
        losses.update(loss.item(), targets.size(0))
        top1.update(acc1.item(), targets.size(0))
    
    return losses.avg, top1.avg


def validate_fast(model, loader, criterion, device, config):
    """Fast validation (for hyperparameter search)."""
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    
    model_type = config.get('model_type', 'dual_stream')
    
    with torch.no_grad():
        for batch in loader:
            if model_type == 'dual_stream':
                fovea_crops, periphery_views, bboxes, targets = batch
                fovea_crops = fovea_crops.to(device)
                periphery_views = periphery_views.to(device)
                targets = targets.to(device)
                outputs = model(fovea_crops, periphery_views)
            elif model_type == 'baseline_crop':
                fovea_crops, periphery_views, bboxes, targets = batch
                fovea_crops = fovea_crops.to(device)
                targets = targets.to(device)
                outputs = model(fovea_crops)
            else:  # baseline_full or baseline_resnet34
                images, targets = batch
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images)
            
            loss = criterion(outputs, targets)
            acc1 = accuracy(outputs, targets, topk=(1,))[0]
            losses.update(loss.item(), targets.size(0))
            top1.update(acc1.item(), targets.size(0))
    
    return losses.avg, top1.avg


def run_single_trial(config, train_loader, val_loader, device, num_epochs=5):
    """Run a single hyperparameter trial."""
    set_seed(config.get('seed', 42))
    
    # Create model
    num_classes = 37
    model = create_model(config, num_classes)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    if config.get('optimizer', 'adamw') == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config.get('weight_decay', 1e-4)
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config.get('weight_decay', 1e-4)
        )
    
    # Scheduler
    if config.get('scheduler', 'cosine') == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, num_epochs // 3), gamma=0.1
        )
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch_fast(
            model, train_loader, criterion, optimizer, device, config
        )
        val_loss, val_acc = validate_fast(
            model, val_loader, criterion, device, config
        )
        scheduler.step()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
    
    return best_val_acc


def grid_search(base_config, param_grid, train_loader, val_loader, device, num_epochs=5):
    """Perform grid search over hyperparameters."""
    
    # Generate all combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))
    
    print(f"Testing {len(combinations)} hyperparameter combinations...")
    print(f"Parameters: {keys}")
    print()
    
    results = []
    
    for i, combo in enumerate(combinations):
        # Create config for this combination
        trial_config = copy.deepcopy(base_config)
        for key, value in zip(keys, combo):
            trial_config[key] = value
        
        print(f"Trial {i+1}/{len(combinations)}: {dict(zip(keys, combo))}")
        
        try:
            val_acc = run_single_trial(
                trial_config, train_loader, val_loader, device, num_epochs
            )
            
            result = {
                'params': dict(zip(keys, combo)),
                'val_acc': val_acc
            }
            results.append(result)
            
            print(f"  Val Acc: {val_acc:.2f}%")
            print()
            
        except Exception as e:
            print(f"  Error: {e}")
            print()
            continue
    
    # Sort by validation accuracy
    results.sort(key=lambda x: x['val_acc'], reverse=True)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['dual_stream', 'baseline_full', 'baseline_crop', 'baseline_resnet34'])
    parser.add_argument('--base_config', type=str, required=True, help='Base config file')
    parser.add_argument('--output_dir', type=str, default='./outputs/hyperparam_search')
    parser.add_argument('--num_epochs', type=int, default=5, help='Epochs per trial')
    parser.add_argument('--quick', action='store_true', help='Quick search with fewer combinations')
    parser.add_argument('--force', action='store_true', help='Force re-run even if results exist')
    args = parser.parse_args()
    
    # Check if results already exist
    output_dir = Path(args.output_dir)
    output_file = output_dir / f'{args.model_type}_search_results.json'
    best_config_file = output_dir / f'{args.model_type}_best_config.yaml'
    
    if output_file.exists() and not args.force:
        print(f"Results already exist at {output_file}")
        print("Skipping search. Use --force to re-run.")
        print()
        
        # Load and display existing results
        with open(output_file, 'r') as f:
            results = json.load(f)
        
        print("=" * 80)
        print(f"Existing Results for {args.model_type}")
        print("=" * 80)
        print(f"Total trials: {len(results)}")
        print()
        print("Top 5 configurations:")
        for i, result in enumerate(results[:5]):
            print(f"{i+1}. Val Acc: {result['val_acc']:.2f}% - Params: {result['params']}")
        print()
        print(f"Best config: {best_config_file}")
        return
    
    # Load base config
    base_config = load_config(args.base_config)
    base_config['model_type'] = args.model_type
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Define hyperparameter grid
    if args.quick:
        param_grid = {
            'lr': [1e-4, 3e-4],
            'weight_decay': [1e-4, 1e-3],
            'dropout': [0.2, 0.3]
        }
    else:
        param_grid = {
            'lr': [1e-4, 3e-4, 5e-4, 1e-3],
            'weight_decay': [1e-5, 1e-4, 1e-3],
            'dropout': [0.1, 0.2, 0.3, 0.4],
            'batch_size': [32, 64]
        }
    
    print(f"Hyperparameter search for {args.model_type}")
    print("=" * 80)
    print()
    
    # Create datasets (use smaller subset for faster search)
    model_type = args.model_type
    return_bbox = model_type in ['dual_stream', 'baseline_crop']
    
    train_transform = create_transforms(base_config, is_train=True)
    val_transform = create_transforms(base_config, is_train=False)
    
    train_dataset = OxfordPetsDataset(
        root=base_config['data_root'],
        split='train',
        transform=train_transform,
        roi_expand_scale=base_config.get('roi_expand_scale', 1.15),
        return_bbox=return_bbox
    )
    
    val_dataset = OxfordPetsDataset(
        root=base_config['data_root'],
        split='val',
        transform=val_transform,
        roi_expand_scale=base_config.get('roi_expand_scale', 1.15),
        return_bbox=return_bbox
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print()
    
    # Create dataloaders (will be recreated for each trial if batch_size changes)
    collate_fn = collate_fn_with_bbox if return_bbox else collate_fn_no_bbox
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=base_config.get('batch_size', 64),
        shuffle=True,
        num_workers=2,
        pin_memory=False,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=base_config.get('batch_size', 64),
        shuffle=False,
        num_workers=2,
        pin_memory=False,
        collate_fn=collate_fn
    )
    
    # Run grid search
    results = grid_search(
        base_config, param_grid, train_loader, val_loader, device, args.num_epochs
    )
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f'{args.model_type}_search_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("=" * 80)
    print("Grid Search Complete!")
    print("=" * 80)
    print()
    print("Top 5 configurations:")
    for i, result in enumerate(results[:5]):
        print(f"{i+1}. Val Acc: {result['val_acc']:.2f}% - Params: {result['params']}")
    
    # Save best config
    best_config = copy.deepcopy(base_config)
    best_config.update(results[0]['params'])
    
    best_config_file = output_dir / f'{args.model_type}_best_config.yaml'
    save_config(best_config, best_config_file)
    
    print()
    print(f"Results saved to {output_file}")
    print(f"Best config saved to {best_config_file}")


if __name__ == '__main__':
    main()
