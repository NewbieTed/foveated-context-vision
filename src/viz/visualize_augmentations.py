#!/usr/bin/env python3
"""Visualize dataset samples with ROI and augmentations."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.oxford_pets import OxfordPetsDataset


def draw_bbox_on_image(image, bbox, color='red', width=3):
    """Draw bounding box on PIL image."""
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    x_min, y_min, x_max, y_max = bbox
    draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=width)
    return img_copy


def apply_color_jitter(image):
    """Apply color jitter augmentation."""
    jitter = T.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    )
    return jitter(image)


def apply_horizontal_flip(image):
    """Apply horizontal flip."""
    return TF.hflip(image)


def parse_bbox_from_xml(xml_path):
    """Parse bounding box from XML (handles both 'head' and 'cat'/'dog' labels)."""
    import xml.etree.ElementTree as ET
    if not xml_path or not Path(xml_path).exists():
        return None
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Find any bounding box (head, cat, or dog)
        for obj in root.findall('object'):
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


def visualize_sample_with_augmentations(dataset, sample_idx, save_dir):
    """Visualize a sample with ROI and augmentations."""
    # Get raw sample (no transforms)
    sample = dataset.samples[sample_idx]
    
    # Load image
    image = Image.open(sample['image_path']).convert('RGB')
    img_w, img_h = image.size
    
    # Get head bbox
    head_bbox = parse_bbox_from_xml(sample['xml_path'])
    
    if head_bbox is None:
        print(f"No bbox found for sample {sample_idx}, skipping...")
        return
    
    # Expand bbox
    from src.data.oxford_pets import expand_bbox
    bbox = expand_bbox(head_bbox, img_w, img_h, scale=1.15)
    
    # Get class name
    class_name = sample['class_name']
    
    # Create figure with 4 subplots - FORCE SQUARE ASPECT RATIO
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    fig.suptitle(f'Data Augmentation: {class_name.replace("_", " ").title()}', 
                 fontsize=28, fontweight='bold', y=0.985)
    
    # VERY TIGHT spacing
    plt.subplots_adjust(wspace=0.05, hspace=0.05, top=0.96, bottom=0.01)
    
    # 1. Original with ROI box
    ax = axes[0, 0]
    img_with_box = draw_bbox_on_image(image, bbox, color='red', width=6)
    ax.imshow(img_with_box)
    ax.set_title('Original Image with Head ROI', fontweight='bold', fontsize=22, pad=5)
    ax.axis('off')
    ax.set_aspect('equal')  # Force square aspect
    
    # Add ROI dimensions as text - LARGER
    roi_w = bbox[2] - bbox[0]
    roi_h = bbox[3] - bbox[1]
    ax.text(0.03, 0.97, f'Image: {img_w}×{img_h}\nROI: {roi_w}×{roi_h}',
            transform=ax.transAxes, fontsize=18, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=2))
    
    # 2. Color jittered (no box)
    ax = axes[0, 1]
    jittered_image = apply_color_jitter(image)
    ax.imshow(jittered_image)
    ax.set_title('Color Jitter', fontweight='bold', fontsize=22, pad=5)
    ax.axis('off')
    ax.set_aspect('equal')  # Force square aspect
    ax.text(0.03, 0.97, 'Brightness: ±20%\nContrast: ±20%\nSaturation: ±20%\nHue: ±10%',
            transform=ax.transAxes, fontsize=18, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.85, edgecolor='black', linewidth=2))
    
    # 3. Horizontal flip (no box)
    ax = axes[1, 0]
    flipped_image = apply_horizontal_flip(image)
    ax.imshow(flipped_image)
    ax.set_title('Horizontal Flip', fontweight='bold', fontsize=22, pad=5)
    ax.axis('off')
    ax.set_aspect('equal')  # Force square aspect
    ax.text(0.03, 0.97, 'Probability: 50%',
            transform=ax.transAxes, fontsize=18, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.85, edgecolor='black', linewidth=2))
    
    # 4. Both augmentations combined (no box)
    ax = axes[1, 1]
    combined_image = apply_horizontal_flip(apply_color_jitter(image))
    ax.imshow(combined_image)
    ax.set_title('Combined Augmentations', fontweight='bold', fontsize=22, pad=5)
    ax.axis('off')
    ax.set_aspect('equal')  # Force square aspect
    ax.text(0.03, 0.97, 'Flip + Color Jitter\napplied together',
            transform=ax.transAxes, fontsize=18, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85, edgecolor='black', linewidth=2))
    
    # Save
    save_path = Path(save_dir) / f'augmentation_sample_{sample_idx}_{class_name}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    print(f"✓ Saved: {save_path}")
    plt.close()


def visualize_foveal_peripheral_views(dataset, sample_idx, save_dir):
    """Visualize foveal and peripheral views side by side."""
    # Get raw sample
    sample = dataset.samples[sample_idx]
    
    # Load image
    image = Image.open(sample['image_path']).convert('RGB')
    img_w, img_h = image.size
    
    # Get head bbox
    head_bbox = parse_bbox_from_xml(sample['xml_path'])
    
    if head_bbox is None:
        print(f"No bbox found for sample {sample_idx}, skipping...")
        return
    
    # Expand bbox
    from src.data.oxford_pets import expand_bbox
    bbox = expand_bbox(head_bbox, img_w, img_h, scale=1.15)
    
    # Get class name
    class_name = sample['class_name']
    
    # Extract foveal crop
    x_min, y_min, x_max, y_max = bbox
    foveal_crop = image.crop((x_min, y_min, x_max, y_max))
    foveal_resized = foveal_crop.resize((224, 224), Image.BILINEAR)
    
    # Create peripheral view (downsampled full image)
    peripheral_view = image.resize((112, 112), Image.BILINEAR)
    
    # Create figure - LARGER TEXT, TIGHTER SPACING
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle(f'Dual-Stream Architecture: {class_name.replace("_", " ").title()}', 
                 fontsize=28, fontweight='bold', y=0.98)
    
    # Reduce spacing between subplots, add more top margin for title
    plt.subplots_adjust(wspace=0.08, top=0.85)
    
    # 1. Original with ROI
    ax = axes[0]
    img_with_box = draw_bbox_on_image(image, bbox, color='red', width=6)
    ax.imshow(img_with_box)
    ax.set_title('Original Image\nwith Head ROI', fontweight='bold', fontsize=22, pad=20)
    ax.axis('off')
    ax.text(0.03, 0.97, f'{img_w}×{img_h}',
            transform=ax.transAxes, fontsize=20, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=2))
    
    # 2. Foveal view (high-res)
    ax = axes[1]
    ax.imshow(foveal_resized)
    ax.set_title('Foveal Stream\n(High Resolution)', fontweight='bold', fontsize=22, pad=20)
    ax.axis('off')
    ax.text(0.03, 0.97, '224×224\n50,176 pixels',
            transform=ax.transAxes, fontsize=20, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9, edgecolor='black', linewidth=2))
    
    # 3. Peripheral view (low-res)
    ax = axes[2]
    ax.imshow(peripheral_view)
    ax.set_title('Peripheral Stream\n(Low Resolution)', fontweight='bold', fontsize=22, pad=20)
    ax.axis('off')
    ax.text(0.03, 0.97, '112×112\n12,544 pixels',
            transform=ax.transAxes, fontsize=20, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9, edgecolor='black', linewidth=2))
    
    # Save
    save_path = Path(save_dir) / f'dual_stream_views_{sample_idx}_{class_name}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    print(f"✓ Saved: {save_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Visualize dataset samples and augmentations')
    parser.add_argument('--data_root', type=str, default='./data/oxford_pets',
                        help='Path to dataset')
    parser.add_argument('--save_dir', type=str, default='outputs/poster_plots',
                        help='Directory to save visualizations')
    parser.add_argument('--num_samples', type=int, default=3,
                        help='Number of samples to visualize')
    parser.add_argument('--sample_indices', type=int, nargs='+', default=None,
                        help='Specific sample indices to visualize')
    args = parser.parse_args()
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("VISUALIZING DATASET SAMPLES AND AUGMENTATIONS")
    print("="*60 + "\n")
    
    # Create dataset (no transforms, we'll apply manually)
    dataset = OxfordPetsDataset(
        root=args.data_root,
        split='train',
        transform=None,
        roi_expand_scale=1.15,
        return_bbox=True
    )
    
    print(f"Dataset: {len(dataset)} samples")
    print(f"Classes: {dataset.num_classes}")
    print()
    
    # Determine which samples to visualize
    if args.sample_indices:
        sample_indices = args.sample_indices
    else:
        # Pick diverse samples (different classes)
        np.random.seed(42)
        sample_indices = np.random.choice(len(dataset), args.num_samples, replace=False)
    
    print(f"Visualizing {len(sample_indices)} samples: {sample_indices}")
    print()
    
    # Generate visualizations
    for idx in sample_indices:
        print(f"Processing sample {idx}...")
        
        # Augmentation visualization
        visualize_sample_with_augmentations(dataset, idx, save_dir)
        
        # Dual-stream views
        visualize_foveal_peripheral_views(dataset, idx, save_dir)
        
        print()
    
    print("="*60)
    print(f"ALL VISUALIZATIONS SAVED TO: {save_dir}/")
    print("="*60)
    print("\nGenerated files:")
    print("  - augmentation_sample_*.png - Shows ROI and augmentations")
    print("  - dual_stream_views_*.png - Shows foveal and peripheral views")
    print("\nThese are ready for your poster!\n")


if __name__ == '__main__':
    main()
