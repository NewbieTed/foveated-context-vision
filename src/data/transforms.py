import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
import random
from typing import Tuple


# ImageNet normalization
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DualViewTransform:
    """Transform that creates both foveal and peripheral views."""
    
    def __init__(
        self,
        fovea_size: int = 224,
        periphery_size: int = 112,
        is_train: bool = True,
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
        jitter_params: dict = None
    ):
        self.fovea_size = fovea_size
        self.periphery_size = periphery_size
        self.is_train = is_train
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter
        
        # Color jitter parameters
        if jitter_params is None:
            jitter_params = {
                'brightness': 0.2,
                'contrast': 0.2,
                'saturation': 0.2,
                'hue': 0.1
            }
        
        self.color_jitter_transform = T.ColorJitter(**jitter_params) if color_jitter else None
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        
    def __call__(self, image: Image.Image, bbox: Tuple[int, int, int, int]):
        """
        Apply transforms to image and bbox.
        Returns: (fovea_tensor, periphery_tensor, bbox_tuple) - both views ready to use.
        """
        img_w, img_h = image.size
        x_min, y_min, x_max, y_max = bbox
        
        # Apply augmentations during training
        if self.is_train:
            # Horizontal flip
            if random.random() < self.hflip_prob:
                image = TF.hflip(image)
                # Update bbox coordinates
                x_min_new = img_w - x_max
                x_max_new = img_w - x_min
                x_min, x_max = x_min_new, x_max_new
            
            # Color jitter
            if self.color_jitter_transform:
                image = self.color_jitter_transform(image)
        
        # Convert to tensor
        image_tensor = TF.to_tensor(image)
        
        # Normalize
        image_tensor = self.normalize(image_tensor)
        
        return image_tensor, (x_min, y_min, x_max, y_max)


class BaselineTransform:
    """Transform for baseline models (single view)."""
    
    def __init__(
        self,
        image_size: int = 224,
        is_train: bool = True,
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
        jitter_params: dict = None
    ):
        self.image_size = image_size
        self.is_train = is_train
        self.hflip_prob = hflip_prob
        
        # Color jitter parameters
        if jitter_params is None:
            jitter_params = {
                'brightness': 0.2,
                'contrast': 0.2,
                'saturation': 0.2,
                'hue': 0.1
            }
        
        transforms = []
        
        if is_train:
            if hflip_prob > 0:
                transforms.append(T.RandomHorizontalFlip(p=hflip_prob))
            if color_jitter:
                transforms.append(T.ColorJitter(**jitter_params))
        
        transforms.extend([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        
        self.transform = T.Compose(transforms)
    
    def __call__(self, image: Image.Image, bbox: Tuple[int, int, int, int] = None):
        """Apply transforms. Bbox is ignored for baseline."""
        return self.transform(image), bbox if bbox else None


class CropOnlyTransform:
    """Transform for baseline_crop model (fovea only)."""
    
    def __init__(
        self,
        fovea_size: int = 224,
        is_train: bool = True,
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
        jitter_params: dict = None
    ):
        self.fovea_size = fovea_size
        self.is_train = is_train
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter
        
        if jitter_params is None:
            jitter_params = {
                'brightness': 0.2,
                'contrast': 0.2,
                'saturation': 0.2,
                'hue': 0.1
            }
        
        self.color_jitter_transform = T.ColorJitter(**jitter_params) if color_jitter else None
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    
    def __call__(self, image: Image.Image, bbox: Tuple[int, int, int, int]):
        """Apply transforms and return cropped region."""
        img_w, img_h = image.size
        x_min, y_min, x_max, y_max = bbox
        
        # Apply augmentations during training
        if self.is_train:
            # Horizontal flip
            if random.random() < self.hflip_prob:
                image = TF.hflip(image)
                x_min_new = img_w - x_max
                x_max_new = img_w - x_min
                x_min, x_max = x_min_new, x_max_new
            
            # Color jitter
            if self.color_jitter_transform:
                image = self.color_jitter_transform(image)
        
        # Convert to tensor and normalize
        image_tensor = TF.to_tensor(image)
        image_tensor = self.normalize(image_tensor)
        
        return image_tensor, (x_min, y_min, x_max, y_max)


def create_transforms(config: dict, is_train: bool = True):
    """Factory function to create transforms based on config."""
    model_type = config.get('model_type', 'dual_stream')
    
    jitter_params = {
        'brightness': config.get('jitter_brightness', 0.2),
        'contrast': config.get('jitter_contrast', 0.2),
        'saturation': config.get('jitter_saturation', 0.2),
        'hue': config.get('jitter_hue', 0.1)
    }
    
    if model_type == 'dual_stream':
        return DualViewTransform(
            fovea_size=config.get('fovea_size', 224),
            periphery_size=config.get('periphery_size', 112),
            is_train=is_train,
            hflip_prob=config.get('hflip_prob', 0.5) if is_train else 0.0,
            color_jitter=config.get('color_jitter', True) and is_train,
            jitter_params=jitter_params
        )
    elif model_type == 'baseline_crop':
        return CropOnlyTransform(
            fovea_size=config.get('fovea_size', 224),
            is_train=is_train,
            hflip_prob=config.get('hflip_prob', 0.5) if is_train else 0.0,
            color_jitter=config.get('color_jitter', True) and is_train,
            jitter_params=jitter_params
        )
    else:  # baseline_full
        return BaselineTransform(
            image_size=config.get('image_size', 224),
            is_train=is_train,
            hflip_prob=config.get('hflip_prob', 0.5) if is_train else 0.0,
            color_jitter=config.get('color_jitter', True) and is_train,
            jitter_params=jitter_params
        )
