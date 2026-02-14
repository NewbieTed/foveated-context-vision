import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


def compute_confusion_matrix(predictions, targets, num_classes):
    """Compute confusion matrix."""
    cm = confusion_matrix(targets, predictions, labels=list(range(num_classes)))
    return cm


def plot_confusion_matrix(cm, class_names, save_path=None, normalize=False):
    """Plot confusion matrix."""
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, fmt='.2f' if normalize else 'd', 
                cmap='Blues', square=True)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def compute_per_class_accuracy(cm):
    """Compute per-class accuracy from confusion matrix."""
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    return per_class_acc


def compute_top_k_accuracy(predictions, targets, k=5):
    """Compute top-k accuracy."""
    correct = 0
    total = len(targets)
    
    for pred, target in zip(predictions, targets):
        if target in pred[:k]:
            correct += 1
    
    return 100.0 * correct / total
