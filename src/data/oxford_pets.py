import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


def expand_bbox(bbox: Tuple[int, int, int, int], img_w: int, img_h: int, scale: float = 1.15) -> Tuple[int, int, int, int]:
    """Expand bounding box by scale factor while keeping it within image bounds."""
    x_min, y_min, x_max, y_max = bbox
    
    # Compute center and dimensions
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    w = x_max - x_min
    h = y_max - y_min
    
    # Scale dimensions
    new_w = w * scale
    new_h = h * scale
    
    # Reconstruct box
    new_x_min = int(cx - new_w / 2)
    new_y_min = int(cy - new_h / 2)
    new_x_max = int(cx + new_w / 2)
    new_y_max = int(cy + new_h / 2)
    
    # Clamp to image bounds
    new_x_min = max(0, new_x_min)
    new_y_min = max(0, new_y_min)
    new_x_max = min(img_w, new_x_max)
    new_y_max = min(img_h, new_y_max)
    
    return (new_x_min, new_y_min, new_x_max, new_y_max)


def get_center_crop_bbox(img_w: int, img_h: int, coverage: float = 0.6) -> Tuple[int, int, int, int]:
    """Get center crop covering specified fraction of image."""
    crop_w = int(img_w * coverage)
    crop_h = int(img_h * coverage)
    
    x_min = (img_w - crop_w) // 2
    y_min = (img_h - crop_h) // 2
    x_max = x_min + crop_w
    y_max = y_min + crop_h
    
    return (x_min, y_min, x_max, y_max)


class OxfordPetsDataset(Dataset):
    """Oxford-IIIT Pet Dataset with head ROI annotations."""
    
    def __init__(
        self,
        root: str,
        split: str = 'train',
        transform=None,
        roi_expand_scale: float = 1.15,
        return_bbox: bool = True
    ):
        """
        Args:
            root: Path to oxford_pets directory
            split: 'train', 'val', or 'test'
            transform: Transform to apply
            roi_expand_scale: Factor to expand head ROI
            return_bbox: Whether to return bbox (needed for dual-stream)
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.roi_expand_scale = roi_expand_scale
        self.return_bbox = return_bbox
        
        self.images_dir = self.root / 'images'
        self.annotations_dir = self.root / 'annotations' / 'xmls'
        
        # Load samples
        self.samples = self._load_samples()
        
        # Build class mapping
        self.classes = sorted(set(s['class_name'] for s in self.samples))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.num_classes = len(self.classes)
        
    def _load_samples(self):
        """Load dataset samples from annotation files."""
        # Read official splits
        if self.split == 'test':
            split_file = self.root / 'annotations' / 'test.txt'
        else:
            split_file = self.root / 'annotations' / 'trainval.txt'
        
        samples = []
        with open(split_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                    
                img_name = parts[0]
                class_id = int(parts[1]) - 1  # Convert to 0-indexed
                
                # Extract class name from image name
                class_name = '_'.join(img_name.split('_')[:-1])
                
                img_path = self.images_dir / f'{img_name}.jpg'
                xml_path = self.annotations_dir / f'{img_name}.xml'
                
                if img_path.exists():
                    samples.append({
                        'image_path': str(img_path),
                        'xml_path': str(xml_path) if xml_path.exists() else None,
                        'class_name': class_name,
                        'class_id': class_id
                    })
        
        # For train/val split from trainval.txt
        # Split: 90% train, 10% val (use all of trainval since we have official test set)
        if self.split in ['train', 'val']:
            np.random.seed(42)
            indices = np.random.permutation(len(samples))
            
            # 90/10 split for train/val from trainval
            split_idx = int(len(samples) * 0.9)
            
            if self.split == 'train':
                samples = [samples[i] for i in indices[:split_idx]]
            else:  # val
                samples = [samples[i] for i in indices[split_idx:]]
        
        # test split uses official test.txt as-is
        
        return samples
    
    def _parse_head_bbox(self, xml_path: str) -> Optional[Tuple[int, int, int, int]]:
        """Parse head bounding box from XML annotation."""
        if not xml_path or not os.path.exists(xml_path):
            return None
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Find head bounding box
            for obj in root.findall('object'):
                name = obj.find('name')
                if name is not None and name.text == 'head':
                    bndbox = obj.find('bndbox')
                    if bndbox is not None:
                        xmin = int(bndbox.find('xmin').text)
                        ymin = int(bndbox.find('ymin').text)
                        xmax = int(bndbox.find('xmax').text)
                        ymax = int(bndbox.find('ymax').text)
                        return (xmin, ymin, xmax, ymax)
        except Exception as e:
            return None
        
        return None
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        img_w, img_h = image.size
        
        # Get head bbox
        head_bbox = self._parse_head_bbox(sample['xml_path'])
        
        # Expand bbox or use fallback
        if head_bbox is not None:
            bbox = expand_bbox(head_bbox, img_w, img_h, self.roi_expand_scale)
            # Validate bbox
            if bbox[2] - bbox[0] < 10 or bbox[3] - bbox[1] < 10:
                bbox = get_center_crop_bbox(img_w, img_h)
        else:
            bbox = get_center_crop_bbox(img_w, img_h)
        
        class_id = sample['class_id']
        
        # Apply transforms if provided (augmentations + normalization)
        if self.transform:
            image, bbox = self.transform(image, bbox)
        
        # Validate bbox after transforms (transforms might have changed image size)
        _, img_h, img_w = image.shape
        x_min, y_min, x_max, y_max = bbox
        
        # Ensure bbox is within image bounds
        x_min = max(0, min(x_min, img_w - 1))
        y_min = max(0, min(y_min, img_h - 1))
        x_max = max(x_min + 1, min(x_max, img_w))
        y_max = max(y_min + 1, min(y_max, img_h))
        
        # Ensure minimum size
        if x_max - x_min < 10 or y_max - y_min < 10:
            # Fall back to center crop
            crop_size = min(img_w, img_h) // 2
            x_min = (img_w - crop_size) // 2
            y_min = (img_h - crop_size) // 2
            x_max = x_min + crop_size
            y_max = y_min + crop_size
        
        bbox = (x_min, y_min, x_max, y_max)
        
        # Now image is a normalized tensor with original resolution
        # For dual-stream and crop models, extract views at appropriate resolutions
        if self.return_bbox:
            # Extract fovea crop from original resolution, then resize to 224x224 (high-res)
            x_min, y_min, x_max, y_max = bbox
            fovea = image[:, y_min:y_max, x_min:x_max]
            fovea = TF.resize(fovea, [224, 224], antialias=True)
            
            # Downsample full image to 112x112 for periphery (low-res)
            periphery = TF.resize(image, [112, 112], antialias=True)
            
            # Return fovea (224x224) and periphery (112x112)
            return fovea, periphery, bbox, class_id
        else:
            # For baseline_full, resize full image to 224x224
            image = TF.resize(image, [224, 224], antialias=True)
            return image, class_id


def create_data_splits(root: str, train_val_split: float = 0.9, seed: int = 42):
    """Create train/val/test splits."""
    # This is handled in the dataset class itself
    pass
