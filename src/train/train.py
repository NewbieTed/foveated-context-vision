import os
import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.oxford_pets import OxfordPetsDataset
from src.data.transforms import create_transforms
from src.models.dual_stream import create_model
from src.train.utils import (
    set_seed, load_config, save_config, save_metrics,
    count_parameters, AverageMeter, accuracy
)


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


def train_epoch(model, loader, criterion, optimizer, device, config):
    """Train for one epoch."""
    model.train()
    losses = AverageMeter()
    top1 = AverageMeter()
    
    model_type = config.get('model_type', 'dual_stream')
    
    pbar = tqdm(loader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        if model_type in ['dual_stream', 'cross_attention']:
            fovea_crops, periphery_views, bboxes, targets = batch
            fovea_crops = fovea_crops.to(device)
            periphery_views = periphery_views.to(device)
            targets = targets.to(device)
            
            # Forward with pre-extracted views
            outputs = model(fovea_crops, periphery_views)
        
        elif model_type == 'baseline_crop':
            fovea_crops, periphery_views, bboxes, targets = batch
            fovea_crops = fovea_crops.to(device)
            targets = targets.to(device)
            
            outputs = model(fovea_crops)
        
        else:  # baseline_full
            images, targets = batch
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
        
        loss = criterion(outputs, targets)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Metrics
        acc1 = accuracy(outputs, targets, topk=(1,))[0]
        losses.update(loss.item(), targets.size(0))
        top1.update(acc1.item(), targets.size(0))
        
        pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'acc': f'{top1.avg:.2f}'})
    
    return losses.avg, top1.avg


def validate(model, loader, criterion, device, config):
    """Validate model."""
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    
    model_type = config.get('model_type', 'dual_stream')
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation')
        for batch in pbar:
            if model_type in ['dual_stream', 'cross_attention']:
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
            
            else:  # baseline_full
                images, targets = batch
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images)
            
            loss = criterion(outputs, targets)
            
            acc1 = accuracy(outputs, targets, topk=(1,))[0]
            losses.update(loss.item(), targets.size(0))
            top1.update(acc1.item(), targets.size(0))
            
            pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'acc': f'{top1.avg:.2f}'})
    
    return losses.avg, top1.avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Setup output directory
    output_dir = Path(args.output_dir) / args.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    save_config(config, output_dir / 'config.yaml')
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    model_type = config.get('model_type', 'dual_stream')
    return_bbox = model_type in ['dual_stream', 'cross_attention', 'baseline_crop']
    
    train_transform = create_transforms(config, is_train=True)
    val_transform = create_transforms(config, is_train=False)
    
    train_dataset = OxfordPetsDataset(
        root=config['data_root'],
        split='train',
        transform=train_transform,
        roi_expand_scale=config.get('roi_expand_scale', 1.15),
        return_bbox=return_bbox
    )
    
    val_dataset = OxfordPetsDataset(
        root=config['data_root'],
        split='val',
        transform=val_transform,
        roi_expand_scale=config.get('roi_expand_scale', 1.15),
        return_bbox=return_bbox
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Num classes: {train_dataset.num_classes}")
    
    # Create dataloaders
    collate_fn = collate_fn_with_bbox if return_bbox else collate_fn_no_bbox
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config.get('num_workers', 4),
        pin_memory=False,  # MPS doesn't support pin_memory
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config.get('num_workers', 4),
        pin_memory=False,  # MPS doesn't support pin_memory
        collate_fn=collate_fn
    )
    
    # Create model
    model = create_model(config, train_dataset.num_classes)
    model = model.to(device)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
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
            optimizer, T_max=config['epochs']
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.1
        )
    
    # Training loop
    best_acc = 0.0
    
    for epoch in range(config['epochs']):
        print(f"\nEpoch {epoch+1}/{config['epochs']}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, config
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, config
        )
        
        # Step scheduler
        scheduler.step()
        
        # Log metrics
        metrics = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr']
        }
        save_metrics(metrics, output_dir / 'metrics.jsonl')
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, output_dir / 'best.pt')
            print(f"Saved best model with val_acc: {val_acc:.2f}%")
    
    print(f"\nTraining complete! Best val acc: {best_acc:.2f}%")


if __name__ == '__main__':
    main()
