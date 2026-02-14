import torch
import numpy as np
import cv2
from typing import Tuple, Optional


class Perturbation:
    """Base class for perturbations."""
    
    def __call__(self, image: torch.Tensor, mask: Optional[torch.Tensor] = None):
        raise NotImplementedError


class OcclusionPerturbation(Perturbation):
    """Add random occlusion (cutout) to image."""
    
    def __init__(self, size: int = 50, num_patches: int = 1):
        self.size = size
        self.num_patches = num_patches
    
    def __call__(self, image: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Apply occlusion. Image shape: (C, H, W)"""
        perturbed = image.clone()
        _, h, w = image.shape
        
        for _ in range(self.num_patches):
            # Random position
            y = np.random.randint(0, max(1, h - self.size))
            x = np.random.randint(0, max(1, w - self.size))
            
            # Zero out patch
            perturbed[:, y:y+self.size, x:x+self.size] = 0
        
        return perturbed


class BackgroundNoisePerturbation(Perturbation):
    """Add Gaussian noise to background pixels."""
    
    def __init__(self, noise_std: float = 0.1):
        self.noise_std = noise_std
    
    def __call__(self, image: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Apply noise to background. If mask is None, apply to entire image."""
        perturbed = image.clone()
        
        if mask is not None:
            # Apply noise only to background (mask == 0)
            noise = torch.randn_like(image) * self.noise_std
            background_mask = (mask == 0).float()
            perturbed = perturbed + noise * background_mask
        else:
            # Apply noise to entire image
            noise = torch.randn_like(image) * self.noise_std
            perturbed = perturbed + noise
        
        # Clamp to valid range
        perturbed = torch.clamp(perturbed, -3, 3)  # Assuming normalized images
        
        return perturbed


class BlurPerturbation(Perturbation):
    """Apply Gaussian blur."""
    
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        self.kernel_size = kernel_size
        self.sigma = sigma
    
    def __call__(self, image: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Apply blur. Image shape: (C, H, W)"""
        # Convert to numpy for cv2
        img_np = image.permute(1, 2, 0).cpu().numpy()
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(img_np, (self.kernel_size, self.kernel_size), self.sigma)
        
        # Convert back to tensor
        perturbed = torch.from_numpy(blurred).permute(2, 0, 1).to(image.device)
        
        return perturbed


class PeripheryBlurPerturbation(Perturbation):
    """Blur only the peripheral region (outside bbox)."""
    
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        self.kernel_size = kernel_size
        self.sigma = sigma
    
    def __call__(self, image: torch.Tensor, bbox: Optional[Tuple[int, int, int, int]] = None):
        """Apply blur outside bbox region."""
        if bbox is None:
            # If no bbox, blur entire image
            return BlurPerturbation(self.kernel_size, self.sigma)(image)
        
        perturbed = image.clone()
        
        # Convert to numpy
        img_np = image.permute(1, 2, 0).cpu().numpy()
        blurred = cv2.GaussianBlur(img_np, (self.kernel_size, self.kernel_size), self.sigma)
        blurred_tensor = torch.from_numpy(blurred).permute(2, 0, 1).to(image.device)
        
        # Create mask for bbox region
        x_min, y_min, x_max, y_max = bbox
        mask = torch.zeros_like(image[0:1])
        mask[:, y_min:y_max, x_min:x_max] = 1
        
        # Blend: keep original in bbox, use blurred outside
        perturbed = image * mask + blurred_tensor * (1 - mask)
        
        return perturbed


def create_perturbation(perturb_type: str, **kwargs):
    """Factory function to create perturbations."""
    if perturb_type == 'occlusion':
        return OcclusionPerturbation(**kwargs)
    elif perturb_type == 'background_noise':
        return BackgroundNoisePerturbation(**kwargs)
    elif perturb_type == 'blur':
        return BlurPerturbation(**kwargs)
    elif perturb_type == 'periphery_blur':
        return PeripheryBlurPerturbation(**kwargs)
    else:
        raise ValueError(f"Unknown perturbation type: {perturb_type}")
