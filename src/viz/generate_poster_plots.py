#!/usr/bin/env python3
"""Generate plots specifically for poster presentation."""
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np

# Set style for poster-quality plots
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11


def load_metrics(metrics_file):
    """Load metrics from JSONL file."""
    metrics = []
    if not Path(metrics_file).exists():
        return None
    with open(metrics_file, 'r') as f:
        for line in f:
            metrics.append(json.loads(line))
    return metrics


def plot_final_comparison(output_dir, save_dir):
    """Plot final validation accuracy comparison - KEY PLOT FOR POSTER."""
    models = [
        ('Baseline\nResNet34', 'baseline_resnet34_best', 21, '#1f77b4'),
        ('Baseline\nCrop', 'baseline_crop_best', 11, '#2ca02c'),
        ('Baseline\nFull', 'baseline_full_best', 11, '#ff7f0e'),
        ('Dual-Stream\n(Concat)', 'dual_stream_best', 22, '#d62728'),
        ('Cross-Attn\n(Vanilla)', 'cross_attention_vanilla', 35, '#9467bd'),
        ('Cross-Attn\n+ Molmo', 'cross_attention_molmo', 51, '#8c564b'),
    ]
    
    names = []
    accuracies = []
    params = []
    colors_list = []
    
    for name, path, param, color in models:
        metrics_file = Path(output_dir) / 'best_models' / path / 'metrics.jsonl'
        metrics = load_metrics(metrics_file)
        if metrics:
            # Get best validation accuracy
            best_val_acc = max(m['val_acc'] for m in metrics)
            names.append(name)
            accuracies.append(best_val_acc)
            params.append(param)
            colors_list.append(color)
    
    if not names:
        print("No results found for comparison plot")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(names))
    bars = ax.bar(x, accuracies, color=colors_list, edgecolor='black', linewidth=1.5, alpha=0.8)
    
    # Add value labels on bars
    for bar, acc, param in zip(bars, accuracies, params):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.8,
                f'{acc:.2f}%\n({param}M params)',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Validation Accuracy (%)', fontweight='bold')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.axhline(y=93.21, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Crop Baseline (93.21%)')
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=11)
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'final_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_training_curves(output_dir, save_dir):
    """Plot training curves for all models - generates 2 separate images."""
    models = [
        ('Baseline ResNet34', 'baseline_resnet34_best', '#1f77b4'),
        ('Baseline Crop', 'baseline_crop_best', '#2ca02c'),
        ('Baseline Full', 'baseline_full_best', '#ff7f0e'),
        ('Dual-Stream (Concat)', 'dual_stream_best', '#d62728'),
        ('Cross-Attn (Vanilla)', 'cross_attention_vanilla', '#9467bd'),
        ('Cross-Attn + Molmo', 'cross_attention_molmo', '#8c564b'),
    ]
    
    # Plot 1: Validation accuracy
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for name, path, color in models:
        metrics_file = Path(output_dir) / 'best_models' / path / 'metrics.jsonl'
        metrics = load_metrics(metrics_file)
        if metrics:
            epochs = [m['epoch'] for m in metrics]
            val_acc = [m['val_acc'] for m in metrics]
            ax.plot(epochs, val_acc, label=name, linewidth=2.5, color=color, alpha=0.8)
    
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Validation Accuracy (%)', fontweight='bold')
    ax.set_title('Validation Accuracy Over Training', fontweight='bold', fontsize=16)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([80, 96])
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'training_curves_accuracy.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()
    
    # Plot 2: Training loss
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for name, path, color in models:
        metrics_file = Path(output_dir) / 'best_models' / path / 'metrics.jsonl'
        metrics = load_metrics(metrics_file)
        if metrics:
            epochs = [m['epoch'] for m in metrics]
            train_loss = [m['train_loss'] for m in metrics]
            ax.plot(epochs, train_loss, label=name, linewidth=2.5, color=color, alpha=0.8)
    
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Training Loss', fontweight='bold')
    ax.set_title('Training Loss Over Training', fontweight='bold', fontsize=16)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_yscale('log')
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'training_curves_loss.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_overfitting_analysis(output_dir, save_dir):
    """Plot train-val gap to show overfitting."""
    models = [
        ('Baseline\nResNet34', 'baseline_resnet34_best', '#1f77b4'),
        ('Baseline\nCrop', 'baseline_crop_best', '#2ca02c'),
        ('Baseline\nFull', 'baseline_full_best', '#ff7f0e'),
        ('Dual-Stream\n(Concat)', 'dual_stream_best', '#d62728'),
        ('Cross-Attn\n(Vanilla)', 'cross_attention_vanilla', '#9467bd'),
        ('Cross-Attn\n+ Molmo', 'cross_attention_molmo', '#8c564b'),
    ]
    
    names = []
    train_accs = []
    val_accs = []
    gaps = []
    colors_list = []
    
    for name, path, color in models:
        metrics_file = Path(output_dir) / 'best_models' / path / 'metrics.jsonl'
        metrics = load_metrics(metrics_file)
        if metrics:
            # Get final epoch metrics
            final = metrics[-1]
            train_acc = final['train_acc']
            val_acc = final['val_acc']
            gap = train_acc - val_acc
            
            names.append(name)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            gaps.append(gap)
            colors_list.append(color)
    
    if not names:
        print("No results found for overfitting plot")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, train_accs, width, label='Train Acc', 
                   color='lightblue', edgecolor='black', linewidth=1.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, val_accs, width, label='Val Acc',
                   color=colors_list, edgecolor='black', linewidth=1.5, alpha=0.8)
    
    # Add gap annotations
    for i, (train, val, gap) in enumerate(zip(train_accs, val_accs, gaps)):
        ax.plot([i - width/2, i + width/2], [train, val], 'k--', linewidth=1, alpha=0.5)
        mid_y = (train + val) / 2
        ax.text(i, mid_y, f'Gap:\n{gap:.1f}%', ha='center', va='center',
                fontsize=9, fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_title('Train-Validation Gap (Overfitting Analysis)', fontweight='bold', fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight='bold')
    ax.set_ylim([80, 105])
    ax.legend(loc='lower left', fontsize=11)
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'overfitting_analysis.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_params_vs_accuracy(output_dir, save_dir):
    """Plot parameter count vs accuracy."""
    models = [
        ('Baseline ResNet34', 'baseline_resnet34_best', 21, '#1f77b4'),
        ('Baseline Crop', 'baseline_crop_best', 11, '#2ca02c'),
        ('Baseline Full', 'baseline_full_best', 11, '#ff7f0e'),
        ('Dual-Stream (Concat)', 'dual_stream_best', 22, '#d62728'),
        ('Cross-Attn (Vanilla)', 'cross_attention_vanilla', 35, '#9467bd'),
        ('Cross-Attn + Molmo', 'cross_attention_molmo', 51, '#8c564b'),
    ]
    
    params = []
    accuracies = []
    names = []
    colors_list = []
    
    for name, path, param, color in models:
        metrics_file = Path(output_dir) / 'best_models' / path / 'metrics.jsonl'
        metrics = load_metrics(metrics_file)
        if metrics:
            best_val_acc = max(m['val_acc'] for m in metrics)
            params.append(param)
            accuracies.append(best_val_acc)
            names.append(name)
            colors_list.append(color)
    
    if not names:
        print("No results found for params plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for i, (p, a, n, c) in enumerate(zip(params, accuracies, names, colors_list)):
        ax.scatter(p, a, s=400, color=c, alpha=0.7, edgecolors='black', linewidth=2, zorder=3)
        # Offset annotations to avoid overlap
        offset_x = 2 if i % 2 == 0 else -2
        offset_y = 1 if i % 3 == 0 else -1
        ax.annotate(n, (p, a), xytext=(offset_x, offset_y), textcoords='offset points',
                   fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=c, linewidth=2, alpha=0.9))
    
    ax.set_xlabel('Parameters (Millions)', fontweight='bold')
    ax.set_ylabel('Validation Accuracy (%)', fontweight='bold')
    ax.set_title('Model Size vs Performance', fontweight='bold', fontsize=16)
    ax.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax.set_ylim([83, 96])
    
    # Add annotation about parameter efficiency
    ax.text(0.98, 0.02, 'More parameters ≠ Better performance',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'params_vs_accuracy.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_params_vs_test_accuracy(output_dir, save_dir):
    """Plot parameter count vs test accuracy (if test results available)."""
    models = [
        ('Baseline ResNet34', 'baseline_resnet34_best', 21, '#1f77b4'),
        ('Baseline Crop', 'baseline_crop_best', 11, '#2ca02c'),
        ('Baseline Full', 'baseline_full_best', 11, '#ff7f0e'),
        ('Dual-Stream (Concat)', 'dual_stream_best', 22, '#d62728'),
        ('Cross-Attn (Vanilla)', 'cross_attention_vanilla', 35, '#9467bd'),
        ('Cross-Attn + Molmo', 'cross_attention_molmo', 51, '#8c564b'),
    ]
    
    params = []
    test_accuracies = []
    names = []
    colors_list = []
    
    for name, path, param, color in models:
        # Check for test results file
        test_results_file = Path(output_dir) / 'best_models' / path / 'test_results.json'
        print(f"Checking: {test_results_file}")
        if test_results_file.exists():
            print(f"  Found: {test_results_file}")
            with open(test_results_file, 'r') as f:
                test_results = json.load(f)
                test_acc = test_results.get('clean', {}).get('accuracy')
                print(f"  Accuracy: {test_acc}")
                if test_acc:
                    params.append(param)
                    test_accuracies.append(test_acc)
                    names.append(name)
                    colors_list.append(color)
        else:
            print(f"  Not found: {test_results_file}")
    
    if not names:
        print("⚠ No test results found. Run evaluation first:")
        print("  python src/train/eval.py --checkpoint outputs/best_models/<model>/best.pt --split test --output outputs/best_models/<model>/test_results.json")
        return
    
    print(f"\nPlotting {len(names)} models")
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for i, (p, a, n, c) in enumerate(zip(params, test_accuracies, names, colors_list)):
        ax.scatter(p, a, s=400, color=c, alpha=0.7, edgecolors='black', linewidth=2, zorder=3)
        # Offset annotations to avoid overlap
        offset_x = 2 if i % 2 == 0 else -2
        offset_y = 1 if i % 3 == 0 else -1
        ax.annotate(n, (p, a), xytext=(offset_x, offset_y), textcoords='offset points',
                   fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=c, linewidth=2, alpha=0.9))
    
    ax.set_xlabel('Parameters (Millions)', fontweight='bold')
    ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
    ax.set_title('Model Size vs Test Performance', fontweight='bold', fontsize=16)
    ax.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax.set_ylim([75, 92])
    
    # Add annotation about parameter efficiency
    ax.text(0.98, 0.02, 'More parameters ≠ Better performance',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'params_vs_test_accuracy.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_molmo_comparison(output_dir, save_dir):
    """Detailed comparison of vanilla vs Molmo improvements."""
    models = [
        ('Cross-Attention\n(Vanilla)', 'cross_attention_vanilla', '#9467bd'),
        ('Cross-Attention\n+ Molmo', 'cross_attention_molmo', '#8c564b'),
    ]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Validation accuracy over epochs
    ax = axes[0]
    for name, path, color in models:
        metrics_file = Path(output_dir) / 'best_models' / path / 'metrics.jsonl'
        metrics = load_metrics(metrics_file)
        if metrics:
            epochs = [m['epoch'] for m in metrics]
            val_acc = [m['val_acc'] for m in metrics]
            ax.plot(epochs, val_acc, label=name, linewidth=3, color=color, alpha=0.8, marker='o', markersize=3)
    
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Validation Accuracy (%)', fontweight='bold')
    ax.set_title('Molmo Improvements: Negative Result', fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axhline(y=87.23, color='#9467bd', linestyle='--', linewidth=2, alpha=0.5, label='Vanilla Best')
    ax.axhline(y=84.78, color='#8c564b', linestyle='--', linewidth=2, alpha=0.5, label='Molmo Best')
    
    # Plot 2: Final metrics comparison
    ax = axes[1]
    
    vanilla_metrics = load_metrics(Path(output_dir) / 'best_models' / 'cross_attention_vanilla' / 'metrics.jsonl')
    molmo_metrics = load_metrics(Path(output_dir) / 'best_models' / 'cross_attention_molmo' / 'metrics.jsonl')
    
    if vanilla_metrics and molmo_metrics:
        vanilla_final = vanilla_metrics[-1]
        molmo_final = molmo_metrics[-1]
        
        categories = ['Val Acc', 'Train Acc', 'Train-Val\nGap']
        vanilla_vals = [vanilla_final['val_acc'], vanilla_final['train_acc'], 
                       vanilla_final['train_acc'] - vanilla_final['val_acc']]
        molmo_vals = [molmo_final['val_acc'], molmo_final['train_acc'],
                     molmo_final['train_acc'] - molmo_final['val_acc']]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, vanilla_vals, width, label='Vanilla', 
                      color='#9467bd', edgecolor='black', linewidth=1.5, alpha=0.8)
        bars2 = ax.bar(x + width/2, molmo_vals, width, label='+ Molmo',
                      color='#8c564b', edgecolor='black', linewidth=1.5, alpha=0.8)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel('Percentage (%)', fontweight='bold')
        ax.set_title('Final Metrics Comparison', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontweight='bold')
        ax.legend(loc='upper left', fontsize=11)
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim([0, 110])
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'molmo_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate poster plots')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--save_dir', type=str, default='outputs/poster_plots', help='Save directory')
    args = parser.parse_args()
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("GENERATING POSTER PLOTS")
    print("="*60 + "\n")
    
    plot_final_comparison(args.output_dir, save_dir)
    plot_training_curves(args.output_dir, save_dir)
    plot_overfitting_analysis(args.output_dir, save_dir)
    plot_params_vs_accuracy(args.output_dir, save_dir)
    plot_params_vs_test_accuracy(args.output_dir, save_dir)
    plot_molmo_comparison(args.output_dir, save_dir)
    
    print("\n" + "="*60)
    print(f"ALL PLOTS SAVED TO: {save_dir}/")
    print("="*60)
    print("\nGenerated plots:")
    print("  1. final_comparison.png - Bar chart of all model accuracies")
    print("  2. training_curves_accuracy.png - Validation accuracy over epochs")
    print("  3. training_curves_loss.png - Training loss over epochs")
    print("  4. overfitting_analysis.png - Train-val gap visualization")
    print("  5. params_vs_accuracy.png - Model size vs validation performance")
    print("  6. params_vs_test_accuracy.png - Model size vs test performance (if available)")
    print("  7. molmo_comparison.png - Vanilla vs Molmo detailed comparison")
    print("\nThese plots are ready for your poster!\n")


if __name__ == '__main__':
    main()
