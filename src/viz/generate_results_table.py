#!/usr/bin/env python3
"""Generate a LaTeX-style results table as an image."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Set style for publication-quality table
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 11


def load_test_results(output_dir, model_path):
    """Load test results from JSON file."""
    test_file = Path(output_dir) / 'best_models' / model_path / 'test_results.json'
    if test_file.exists():
        with open(test_file, 'r') as f:
            results = json.load(f)
            return results.get('clean', {}).get('accuracy')
    return None


def load_val_results(output_dir, model_path):
    """Load best validation accuracy from metrics."""
    metrics_file = Path(output_dir) / 'best_models' / model_path / 'metrics.jsonl'
    if metrics_file.exists():
        best_val = 0
        with open(metrics_file, 'r') as f:
            for line in f:
                metrics = json.loads(line)
                best_val = max(best_val, metrics.get('val_acc', 0))
        return best_val
    return None


def create_results_table(output_dir, save_path):
    """Create a LaTeX-style results table."""
    
    # Model configurations
    models = [
        ('Baseline (ResNet34)', 'baseline_resnet34_best', 21.3, 'Single-stream, full image'),
        ('Baseline (ResNet18, Full)', 'baseline_full_best', 11.2, 'Single-stream, full image'),
        ('Baseline (ResNet18, Crop)', 'baseline_crop_best', 11.2, 'Single-stream, head crop'),
        ('Dual-Stream (Concat)', 'dual_stream_best', 22.4, 'Foveal + peripheral, concat'),
        ('Cross-Attention (Vanilla)', 'cross_attention_vanilla', 35.0, 'Foveal + peripheral, attention'),
        ('Cross-Attention + Molmo', 'cross_attention_molmo', 51.0, 'Frozen encoders, multi-layer'),
    ]
    
    # Collect data
    data = []
    for name, path, params, description in models:
        val_acc = load_val_results(output_dir, path)
        test_acc = load_test_results(output_dir, path)
        if val_acc and test_acc:
            data.append([name, params, val_acc, test_acc, description])
    
    if not data:
        print("No results found!")
        return
    
    # Sort by test accuracy (descending)
    data.sort(key=lambda x: x[3], reverse=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')
    
    # Table headers
    headers = ['Model', 'Params (M)', 'Val Acc (%)', 'Test Acc (%)', 'Description']
    
    # Prepare table data
    table_data = []
    for row in data:
        name, params, val_acc, test_acc, desc = row
        table_data.append([
            name,
            f'{params:.1f}',
            f'{val_acc:.2f}',
            f'{test_acc:.2f}',
            desc
        ])
    
    # Create table
    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc='left',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white', ha='center')
        cell.set_edgecolor('white')
        cell.set_linewidth(1.5)
    
    # Data cell styling
    for i in range(len(table_data)):
        row_idx = i + 1
        
        # Alternate row colors
        if i % 2 == 0:
            row_color = '#F2F2F2'
        else:
            row_color = 'white'
        
        # Highlight best result
        if i == 0:
            row_color = '#E7F4E4'  # Light green for best
        
        for j in range(len(headers)):
            cell = table[(row_idx, j)]
            cell.set_facecolor(row_color)
            cell.set_edgecolor('#CCCCCC')
            cell.set_linewidth(0.5)
            
            # Bold the best test accuracy
            if i == 0 and j == 3:
                cell.set_text_props(weight='bold', color='#2E7D32')
            
            # Center numeric columns
            if j in [1, 2, 3]:
                cell.set_text_props(ha='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.2)
    print(f"✓ Saved: {save_path}")
    plt.close()


def create_compact_table(output_dir, save_path):
    """Create a more compact LaTeX-style table (for poster)."""
    
    # Model configurations
    models = [
        ('ResNet34 (Baseline)', 'baseline_resnet34_best', 21.3),
        ('ResNet18 Full', 'baseline_full_best', 11.2),
        ('ResNet18 Crop', 'baseline_crop_best', 11.2),
        ('Dual-Stream', 'dual_stream_best', 22.4),
        ('Cross-Attn', 'cross_attention_vanilla', 35.0),
        ('Cross-Attn + Molmo', 'cross_attention_molmo', 51.0),
    ]
    
    # Collect data
    data = []
    for name, path, params in models:
        val_acc = load_val_results(output_dir, path)
        test_acc = load_test_results(output_dir, path)
        if val_acc and test_acc:
            data.append([name, params, val_acc, test_acc])
    
    if not data:
        print("No results found!")
        return
    
    # Sort by test accuracy (descending)
    data.sort(key=lambda x: x[3], reverse=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis('off')
    
    # Table headers
    headers = ['Model', 'Params (M)', 'Val Acc (%)', 'Test Acc (%)']
    
    # Prepare table data
    table_data = []
    for row in data:
        name, params, val_acc, test_acc = row
        table_data.append([
            name,
            f'{params:.1f}',
            f'{val_acc:.2f}',
            f'{test_acc:.2f}'
        ])
    
    # Create table
    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 2.5)
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(weight='bold', color='white', ha='center', fontsize=14)
        cell.set_edgecolor('white')
        cell.set_linewidth(2)
    
    # Data cell styling
    for i in range(len(table_data)):
        row_idx = i + 1
        
        # Alternate row colors
        if i % 2 == 0:
            row_color = '#ECF0F1'
        else:
            row_color = 'white'
        
        # Highlight best result
        if i == 0:
            row_color = '#D5F4E6'  # Light green for best
        
        # Highlight worst result
        if i == len(table_data) - 1:
            row_color = '#FADBD8'  # Light red for worst
        
        for j in range(len(headers)):
            cell = table[(row_idx, j)]
            cell.set_facecolor(row_color)
            cell.set_edgecolor('#95A5A6')
            cell.set_linewidth(1)
            
            # Bold and color the best test accuracy
            if i == 0 and j == 3:
                cell.set_text_props(weight='bold', color='#27AE60', fontsize=14)
            
            # Color the worst test accuracy
            if i == len(table_data) - 1 and j == 3:
                cell.set_text_props(weight='bold', color='#C0392B', fontsize=14)
            
            # Left-align model names
            if j == 0:
                cell.set_text_props(ha='left')
    
    # Add title
    title_text = 'Test Set Results (Oxford-IIIT Pets)'
    fig.text(0.5, 0.95, title_text, ha='center', fontsize=16, weight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.15)
    print(f"✓ Saved: {save_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Generate results table')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--save_dir', type=str, default='outputs/poster_plots', help='Save directory')
    args = parser.parse_args()
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("GENERATING RESULTS TABLES")
    print("="*60 + "\n")
    
    # Generate detailed table
    detailed_path = save_dir / 'results_table_detailed.png'
    create_results_table(args.output_dir, detailed_path)
    
    # Generate compact table (for poster)
    compact_path = save_dir / 'results_table_compact.png'
    create_compact_table(args.output_dir, compact_path)
    
    print("\n" + "="*60)
    print(f"TABLES SAVED TO: {save_dir}/")
    print("="*60)
    print("\nGenerated tables:")
    print("  1. results_table_detailed.png - Full table with descriptions")
    print("  2. results_table_compact.png - Compact table for poster")
    print("\nThese tables are ready for your poster/paper!\n")


if __name__ == '__main__':
    main()
