#!/usr/bin/env python3
"""Generate plots for poster presentation."""
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import numpy as np

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9


def load_metrics(metrics_file):
    """Load metrics from JSONL file."""
    metrics = []
    with open(metrics_file, 'r') as f:
        for line in f:
            metrics.append(json.loads(line))
    return metrics


def plot_training_curves(output_dir, save_dir):
    """Plot training and validation curves for all models."""
    models = {
        'Baseline (ResNet18)': 'best_models/baseline_full_best',
        'Baseline (ResNet34)': 'best_models/baseline_resnet34_best',
        'Baseline (Crop)': 'best_models/baseline_crop_best',
        'Dual-Stream (Concat)': 'best_models/dual_stream_best',
        'Dual-Stream (Cross-Attn)': 'best_models/cross_attention_best',
    }
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot validation accuracy
    ax = axes[0]
    for (name, path), color in zip(models.items(), colors):
        metrics_file = Path(output_dir) / path / 'metrics.jsonl'
        if not metrics_file.exists():
            continue
        
        metrics = load_metrics(metrics_file)
        epochs = [m['epoch'] for m in metrics]
        val_acc = [m['val_acc'] for m in metrics]
        
        ax.plot(epochs, val_acc, label=name, linewidth=2, color=color)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_title('Validation Accuracy During Training')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Plot training loss
    ax = axes[1]
    for (name, path), color in zip(models.items(), colors):
        metrics_file = Path(output_dir) / path / 'metrics.jsonl'
        if not metrics_file.exists():
            continue
        
        metrics = load_metrics(metrics_file)
        epochs = [m['epoch'] for m in metrics]
        train_loss = [m['train_loss'] for m in metrics]
        
        ax.plot(epochs, train_loss, label=name, linewidth=2, color=color)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss During Training')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'training_curves.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_final_comparison(output_dir, save_dir):
    """Plot final test accuracy comparison."""
    results_dir = Path(output_dir) / 'final_results'
    
    models = [
        ('Baseline\n(ResNet18)', 'baseline_full_results.json', 11.2),
        ('Baseline\n(ResNet34)', 'baseline_resnet34_results.json', 21.3),
        ('Baseline\n(Crop)', 'baseline_crop_results.json', 11.2),
        ('Dual-Stream\n(Concat)', 'dual_stream_results.json', 22.4),
        ('Dual-Stream\n(Cross-Attn)', 'cross_attention_results.json', 35.0),
    ]
    
    names = []
    accuracies = []
    params = []
    
    for name, filename, param in models:
        result_file = results_dir / filename
        if result_file.exists():
            with open(result_file, 'r') as f:
                data = json.load(f)
                names.append(name)
                accuracies.append(data['clean']['accuracy'])
                params.append(param)
    
    if not names:
        print("No results found for comparison plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(len(names))
    bars = ax.bar(x, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(names)])
    
    # Add value labels on bars
    for bar, acc, param in zip(bars, accuracies, params):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{acc:.1f}%\n({param}M)',
                ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Final Test Accuracy Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim([0, 100])
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'final_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_robustness(output_dir, save_dir):
    """Plot robustness to perturbations."""
    results_dir = Path(output_dir) / 'final_results'
    
    models = [
        ('Baseline\n(ResNet18)', 'baseline_full_results.json'),
        ('Baseline\n(ResNet34)', 'baseline_resnet34_results.json'),
        ('Baseline\n(Crop)', 'baseline_crop_results.json'),
        ('Dual-Stream\n(Concat)', 'dual_stream_results.json'),
        ('Dual-Stream\n(Cross-Attn)', 'cross_attention_results.json'),
    ]
    
    perturbations = ['clean', 'occlusion', 'background_noise', 'blur']
    pert_labels = ['Clean', 'Occlusion', 'Background\nNoise', 'Blur']
    
    data = {pert: [] for pert in perturbations}
    names = []
    
    for name, filename in models:
        result_file = results_dir / filename
        if result_file.exists():
            with open(result_file, 'r') as f:
                results = json.load(f)
                names.append(name)
                for pert in perturbations:
                    if pert in results:
                        data[pert].append(results[pert]['accuracy'])
                    else:
                        data[pert].append(0)
    
    if not names:
        print("No results found for robustness plot")
        return
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    x = np.arange(len(names))
    width = 0.2
    
    colors = ['#2ca02c', '#ff7f0e', '#d62728', '#9467bd']
    for i, (pert, label) in enumerate(zip(perturbations, pert_labels)):
        offset = (i - 1.5) * width
        ax.bar(x + offset, data[pert], width, label=label, color=colors[i])
    
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Robustness to Perturbations')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend(loc='lower left')
    ax.set_ylim([0, 100])
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'robustness.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_accuracy_vs_params(output_dir, save_dir):
    """Plot accuracy vs parameter count."""
    results_dir = Path(output_dir) / 'final_results'
    
    models = [
        ('Baseline (ResNet18)', 'baseline_full_results.json', 11.2),
        ('Baseline (ResNet34)', 'baseline_resnet34_results.json', 21.3),
        ('Baseline (Crop)', 'baseline_crop_results.json', 11.2),
        ('Dual-Stream (Concat)', 'dual_stream_results.json', 22.4),
        ('Dual-Stream (Cross-Attn)', 'cross_attention_results.json', 35.0),
    ]
    
    params = []
    accuracies = []
    names = []
    
    for name, filename, param in models:
        result_file = results_dir / filename
        if result_file.exists():
            with open(result_file, 'r') as f:
                data = json.load(f)
                params.append(param)
                accuracies.append(data['clean']['accuracy'])
                names.append(name)
    
    if not names:
        print("No results found for params plot")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, (p, a, n) in enumerate(zip(params, accuracies, names)):
        ax.scatter(p, a, s=200, color=colors[i], alpha=0.7, edgecolors='black', linewidth=1.5)
        ax.annotate(n, (p, a), xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax.set_xlabel('Parameters (Millions)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Accuracy vs Model Size')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'accuracy_vs_params.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--save_dir', type=str, default='outputs/plots', help='Save directory for plots')
    args = parser.parse_args()
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating plots for poster...")
    print()
    
    plot_training_curves(args.output_dir, save_dir)
    plot_final_comparison(args.output_dir, save_dir)
    plot_robustness(args.output_dir, save_dir)
    plot_accuracy_vs_params(args.output_dir, save_dir)
    
    print()
    print(f"All plots saved to {save_dir}/")
    print()
    print("Generated plots:")
    print("  - training_curves.png: Training/validation curves over epochs")
    print("  - final_comparison.png: Final test accuracy comparison")
    print("  - robustness.png: Robustness to perturbations")
    print("  - accuracy_vs_params.png: Accuracy vs model size")


if __name__ == '__main__':
    main()
