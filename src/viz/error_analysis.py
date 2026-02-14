import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json


def find_error_cases(predictions, targets, image_paths=None):
    """Find cases where model made errors."""
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    error_indices = np.where(predictions != targets)[0]
    correct_indices = np.where(predictions == targets)[0]
    
    return {
        'error_indices': error_indices.tolist(),
        'correct_indices': correct_indices.tolist(),
        'num_errors': len(error_indices),
        'num_correct': len(correct_indices)
    }


def compare_model_errors(results_a, results_b):
    """
    Compare errors between two models.
    Find cases where:
    - Model A correct, Model B wrong
    - Model A wrong, Model B correct
    - Both wrong
    - Both correct
    """
    preds_a = np.array(results_a['predictions'])
    preds_b = np.array(results_b['predictions'])
    targets = np.array(results_a['targets'])
    
    correct_a = (preds_a == targets)
    correct_b = (preds_b == targets)
    
    a_correct_b_wrong = np.where(correct_a & ~correct_b)[0]
    a_wrong_b_correct = np.where(~correct_a & correct_b)[0]
    both_wrong = np.where(~correct_a & ~correct_b)[0]
    both_correct = np.where(correct_a & correct_b)[0]
    
    return {
        'a_correct_b_wrong': a_correct_b_wrong.tolist(),
        'a_wrong_b_correct': a_wrong_b_correct.tolist(),
        'both_wrong': both_wrong.tolist(),
        'both_correct': both_correct.tolist(),
        'num_a_correct_b_wrong': len(a_correct_b_wrong),
        'num_a_wrong_b_correct': len(a_wrong_b_correct),
        'num_both_wrong': len(both_wrong),
        'num_both_correct': len(both_correct)
    }


def plot_robustness_curves(results_dict, save_path=None):
    """
    Plot accuracy vs perturbation severity.
    results_dict: {model_name: {perturb_name: accuracy}}
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    perturbation_types = ['occlusion', 'background_noise', 'blur']
    
    for idx, perturb_type in enumerate(perturbation_types):
        ax = axes[idx]
        
        for model_name, results in results_dict.items():
            # Filter perturbations of this type
            perturb_results = {k: v for k, v in results.items() if k.startswith(perturb_type)}
            
            if perturb_results:
                severities = []
                accuracies = []
                
                for perturb_name, acc in sorted(perturb_results.items()):
                    # Extract severity from name (hacky but works)
                    severities.append(len(severities))
                    accuracies.append(acc)
                
                ax.plot(severities, accuracies, marker='o', label=model_name)
        
        ax.set_xlabel('Severity')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title(f'{perturb_type.replace("_", " ").title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def save_error_analysis(comparison_results, output_path):
    """Save error analysis results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(comparison_results, f, indent=2)
