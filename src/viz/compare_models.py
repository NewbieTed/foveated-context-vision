#!/usr/bin/env python3
"""
Compare results from different models.
"""
import json
import argparse
from pathlib import Path
from tabulate import tabulate


def load_metrics(metrics_file):
    """Load metrics from JSONL file."""
    metrics = []
    with open(metrics_file, 'r') as f:
        for line in f:
            metrics.append(json.loads(line))
    return metrics


def get_best_val_acc(metrics):
    """Get best validation accuracy from metrics."""
    if not metrics:
        return None
    return max(m['val_acc'] for m in metrics)


def get_final_val_acc(metrics):
    """Get final validation accuracy from metrics."""
    if not metrics:
        return None
    return metrics[-1]['val_acc']


def count_parameters(checkpoint_file):
    """Count parameters from checkpoint."""
    import torch
    checkpoint = torch.load(checkpoint_file, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    total_params = sum(p.numel() for p in state_dict.values())
    return total_params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    # Models to compare
    models = [
        'best_models/baseline_full_best',
        'best_models/baseline_resnet34_best',
        'best_models/baseline_crop_best',
        'best_models/dual_stream_best',
        'best_models/cross_attention_best',
    ]
    
    results = []
    
    for model in models:
        model_dir = output_dir / model
        metrics_file = model_dir / 'metrics.jsonl'
        checkpoint_file = model_dir / 'best.pt'
        
        if not metrics_file.exists():
            print(f"⚠️  Metrics not found for {model}")
            continue
        
        metrics = load_metrics(metrics_file)
        best_val_acc = get_best_val_acc(metrics)
        final_val_acc = get_final_val_acc(metrics)
        
        # Count parameters if checkpoint exists
        params = None
        if checkpoint_file.exists():
            try:
                params = count_parameters(checkpoint_file)
            except:
                pass
        
        results.append({
            'Model': model,
            'Parameters': f"{params/1e6:.1f}M" if params else "N/A",
            'Best Val Acc': f"{best_val_acc:.2f}%" if best_val_acc else "N/A",
            'Final Val Acc': f"{final_val_acc:.2f}%" if final_val_acc else "N/A",
            'Epochs': len(metrics)
        })
    
    if not results:
        print("No results found!")
        return
    
    # Print table
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80 + "\n")
    
    table = tabulate(results, headers='keys', tablefmt='grid')
    print(table)
    
    # Find best model
    best_model = max(results, key=lambda x: float(x['Best Val Acc'].rstrip('%')) if x['Best Val Acc'] != 'N/A' else 0)
    print(f"\n🏆 Best Model: {best_model['Model']} ({best_model['Best Val Acc']})")
    
    # Save to file
    output_file = output_dir / 'model_comparison.txt'
    with open(output_file, 'w') as f:
        f.write("MODEL COMPARISON\n")
        f.write("="*80 + "\n\n")
        f.write(table)
        f.write(f"\n\nBest Model: {best_model['Model']} ({best_model['Best Val Acc']})\n")
    
    print(f"\n✓ Comparison saved to {output_file}")


if __name__ == '__main__':
    main()
