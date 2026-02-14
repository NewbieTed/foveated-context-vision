import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def plot_confusion_matrix(cm, class_names=None, save_path=None, normalize=False, title='Confusion Matrix'):
    """
    Plot confusion matrix with optional normalization.
    
    Args:
        cm: Confusion matrix (numpy array)
        class_names: List of class names (optional)
        save_path: Path to save figure
        normalize: Whether to normalize by row (true labels)
        title: Plot title
    """
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # For large number of classes, don't show annotations
    show_annot = len(cm) <= 20
    
    sns.heatmap(cm, annot=show_annot, fmt=fmt, cmap='Blues', 
                square=True, ax=ax, cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
    
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title(title, fontsize=14)
    
    if class_names and len(class_names) <= 20:
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names, rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_per_class_accuracy(per_class_acc, class_names=None, save_path=None):
    """Plot per-class accuracy as bar chart."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(per_class_acc))
    ax.bar(x, per_class_acc * 100)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Per-Class Accuracy')
    ax.set_ylim([0, 105])
    ax.grid(True, alpha=0.3, axis='y')
    
    if class_names and len(class_names) <= 37:
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=90, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def compare_confusion_matrices(cm1, cm2, class_names=None, save_path=None, 
                               title1='Model 1', title2='Model 2'):
    """Plot two confusion matrices side by side for comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    
    # Normalize both
    cm1_norm = cm1.astype('float') / (cm1.sum(axis=1)[:, np.newaxis] + 1e-10)
    cm2_norm = cm2.astype('float') / (cm2.sum(axis=1)[:, np.newaxis] + 1e-10)
    
    show_annot = len(cm1) <= 20
    
    # Plot first matrix
    sns.heatmap(cm1_norm, annot=show_annot, fmt='.2f', cmap='Blues', 
                square=True, ax=axes[0], cbar_kws={'label': 'Proportion'})
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_title(title1)
    
    # Plot second matrix
    sns.heatmap(cm2_norm, annot=show_annot, fmt='.2f', cmap='Blues', 
                square=True, ax=axes[1], cbar_kws={'label': 'Proportion'})
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_title(title2)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
