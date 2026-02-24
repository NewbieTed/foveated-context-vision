"""
Model analysis: parameters, FLOPs, and inference time.
"""
import sys
import time
from pathlib import Path
import torch
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.dual_stream import DualStreamModel, BaselineFullModel, BaselineCropModel

try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    print("Warning: thop not installed. Install with: pip install thop")

try:
    from fvcore.nn import FlopCountAnalysis, parameter_count
    FVCORE_AVAILABLE = True
except ImportError:
    FVCORE_AVAILABLE = False
    print("Warning: fvcore not installed. Install with: pip install fvcore")


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_inference_time(model, input_data, device='cpu', num_runs=100, warmup=10):
    """Measure average inference time."""
    model.eval()
    
    # For MPS, keep model on CPU initially to avoid float64 issues
    if device != 'mps':
        model.to(device)
    
    # Move inputs to device
    if isinstance(input_data, tuple):
        input_data = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in input_data)
    else:
        input_data = input_data.to(device)
    
    # For MPS, move model after inputs are ready
    if device == 'mps':
        model.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            if isinstance(input_data, tuple):
                _ = model(*input_data)
            else:
                _ = model(input_data)
    
    # Measure
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == 'cuda':
                torch.cuda.synchronize()
            elif device == 'mps':
                torch.mps.synchronize()
            
            start = time.time()
            if isinstance(input_data, tuple):
                _ = model(*input_data)
            else:
                _ = model(input_data)
            
            if device == 'cuda':
                torch.cuda.synchronize()
            elif device == 'mps':
                torch.mps.synchronize()
            
            end = time.time()
            times.append(end - start)
    
    return {
        'mean': np.mean(times) * 1000,  # ms
        'std': np.std(times) * 1000,
        'min': np.min(times) * 1000,
        'max': np.max(times) * 1000
    }


def analyze_model_thop(model, input_data):
    """Analyze model using thop."""
    if not THOP_AVAILABLE:
        return None
    
    model.eval()
    
    # Clone inputs for profiling
    if isinstance(input_data, tuple):
        inputs = tuple(x.clone() for x in input_data)
    else:
        inputs = input_data.clone()
    
    try:
        if isinstance(inputs, tuple):
            flops, params = profile(model, inputs=inputs, verbose=False)
        else:
            flops, params = profile(model, inputs=(inputs,), verbose=False)
        
        flops_str, params_str = clever_format([flops, params], "%.3f")
        
        return {
            'flops': flops,
            'flops_str': flops_str,
            'params': params,
            'params_str': params_str
        }
    except Exception as e:
        print(f"Error with thop: {e}")
        return None


def analyze_model_fvcore(model, input_data):
    """Analyze model using fvcore."""
    if not FVCORE_AVAILABLE:
        return None
    
    model.eval()
    
    try:
        if isinstance(input_data, tuple):
            flops = FlopCountAnalysis(model, input_data)
        else:
            flops = FlopCountAnalysis(model, (input_data,))
        
        total_flops = flops.total()
        params = parameter_count(model)['']
        
        return {
            'flops': total_flops,
            'flops_str': f"{total_flops / 1e9:.3f}G",
            'params': params,
            'params_str': f"{params / 1e6:.3f}M"
        }
    except Exception as e:
        print(f"Error with fvcore: {e}")
        return None


def analyze_all_models(num_classes=37, device='cpu'):
    """Analyze all model architectures."""
    
    results = {}
    
    # Define models
    models_config = {
        'baseline_full_resnet18': {
            'model': BaselineFullModel(num_classes, backbone='resnet18', pretrained=False),
            'input': torch.randn(1, 3, 224, 224)
        },
        'baseline_full_resnet34': {
            'model': BaselineFullModel(num_classes, backbone='resnet34', pretrained=False),
            'input': torch.randn(1, 3, 224, 224)
        },
        'baseline_crop_resnet18': {
            'model': BaselineCropModel(num_classes, backbone='resnet18', pretrained=False),
            'input': torch.randn(1, 3, 224, 224)
        },
        'dual_stream_resnet18': {
            'model': DualStreamModel(num_classes, backbone='resnet18', pretrained=False),
            'input': (torch.randn(1, 3, 224, 224), torch.randn(1, 3, 112, 112))  # fovea, periphery
        }
    }
    
    print("=" * 80)
    print("Model Analysis: Parameters, FLOPs, and Inference Time")
    print("=" * 80)
    print()
    
    for model_name, config in models_config.items():
        print(f"\n{model_name}")
        print("-" * 80)
        
        model = config['model']
        input_data = config['input']
        
        result = {}
        
        # Count parameters
        params = count_parameters(model)
        result['params'] = params
        result['params_str'] = f"{params / 1e6:.3f}M"
        print(f"Parameters: {result['params_str']} ({params:,})")
        
        # FLOPs analysis
        if THOP_AVAILABLE:
            thop_result = analyze_model_thop(model, input_data)
            if thop_result:
                result['flops_thop'] = thop_result['flops']
                result['flops_thop_str'] = thop_result['flops_str']
                print(f"FLOPs (thop): {result['flops_thop_str']} ({result['flops_thop']:,})")
        
        if FVCORE_AVAILABLE:
            fvcore_result = analyze_model_fvcore(model, input_data)
            if fvcore_result:
                result['flops_fvcore'] = fvcore_result['flops']
                result['flops_fvcore_str'] = fvcore_result['flops_str']
                print(f"FLOPs (fvcore): {result['flops_fvcore_str']} ({result['flops_fvcore']:,})")
        
        # Inference time
        timing = measure_inference_time(model, input_data, device=device, num_runs=100)
        result['inference_time'] = timing
        print(f"Inference time ({device}): {timing['mean']:.2f} ± {timing['std']:.2f} ms")
        print(f"  Min: {timing['min']:.2f} ms, Max: {timing['max']:.2f} ms")
        
        results[model_name] = result
    
    # Summary table
    print("\n" + "=" * 80)
    print("Summary Table")
    print("=" * 80)
    print(f"{'Model':<30} {'Params':<15} {'FLOPs':<15} {'Time (ms)':<15}")
    print("-" * 80)
    
    for model_name, result in results.items():
        params_str = result['params_str']
        flops_str = result.get('flops_thop_str', result.get('flops_fvcore_str', 'N/A'))
        time_str = f"{result['inference_time']['mean']:.2f}"
        print(f"{model_name:<30} {params_str:<15} {flops_str:<15} {time_str:<15}")
    
    print("=" * 80)
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze model parameters, FLOPs, and inference time')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'],
                       help='Device for inference time measurement')
    parser.add_argument('--num_classes', type=int, default=37, help='Number of classes')
    args = parser.parse_args()
    
    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    elif args.device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, using CPU")
        args.device = 'cpu'
    
    # Note: Use CPU for analysis to avoid MPS float64 issues
    # Inference time will still be representative
    print(f"Running analysis on {args.device}")
    if args.device == 'mps':
        print("Note: Using CPU for model initialization due to MPS float64 limitations")
        print("      Inference timing will be measured on MPS")
    
    results = analyze_all_models(num_classes=args.num_classes, device=args.device)
    
    # Save results
    import json
    output_file = project_root / 'outputs' / 'model_analysis.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to serializable format
    serializable_results = {}
    for model_name, result in results.items():
        serializable_results[model_name] = {
            'params': result['params'],
            'params_str': result['params_str'],
            'inference_time_ms': result['inference_time']['mean'],
            'inference_time_std': result['inference_time']['std']
        }
        if 'flops_thop' in result:
            serializable_results[model_name]['flops'] = result['flops_thop']
            serializable_results[model_name]['flops_str'] = result['flops_thop_str']
        elif 'flops_fvcore' in result:
            serializable_results[model_name]['flops'] = result['flops_fvcore']
            serializable_results[model_name]['flops_str'] = result['flops_fvcore_str']
    
    with open(output_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\nResults saved to {output_file}")


if __name__ == '__main__':
    main()
