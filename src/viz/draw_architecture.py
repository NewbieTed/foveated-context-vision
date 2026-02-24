#!/usr/bin/env python3
"""Draw architecture diagrams for poster."""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import matplotlib.lines as mlines
from pathlib import Path

# Set style
plt.rcParams['font.size'] = 14
plt.rcParams['font.weight'] = 'bold'


def draw_vanilla_architecture(save_dir):
    """Draw vanilla cross-attention architecture - COMPACT VERSION."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')
    
    # Title
    ax.text(6, 6.7, 'Cross-Attention Architecture (Vanilla)', 
            fontsize=22, fontweight='bold', ha='center')
    
    # Colors
    color_input = '#E8F4F8'
    color_encoder = '#B3D9FF'
    color_spatial = '#80BFFF'
    color_attention = '#FFB366'
    color_classifier = '#66CC99'
    
    # Input images - COMPACT
    # Foveal
    foveal_box = FancyBboxPatch((0.5, 5.5), 1.8, 1, boxstyle="round,pad=0.08",
                                edgecolor='black', facecolor=color_input, linewidth=2)
    ax.add_patch(foveal_box)
    ax.text(1.4, 6, 'Foveal\n224×224', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Peripheral
    periph_box = FancyBboxPatch((9.7, 5.5), 1.8, 1, boxstyle="round,pad=0.08",
                               edgecolor='black', facecolor=color_input, linewidth=2)
    ax.add_patch(periph_box)
    ax.text(10.6, 6, 'Peripheral\n112×112', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Encoders - COMPACT
    # Foveal encoder
    foveal_enc = FancyBboxPatch((0.5, 4.2), 1.8, 1, boxstyle="round,pad=0.08",
                                edgecolor='black', facecolor=color_encoder, linewidth=2)
    ax.add_patch(foveal_enc)
    ax.text(1.4, 4.7, 'ResNet18\nEncoder', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Peripheral encoder
    periph_enc = FancyBboxPatch((9.7, 4.2), 1.8, 1, boxstyle="round,pad=0.08",
                               edgecolor='black', facecolor=color_encoder, linewidth=2)
    ax.add_patch(periph_enc)
    ax.text(10.6, 4.7, 'ResNet18\nEncoder', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Spatial features - COMPACT
    # Foveal spatial
    foveal_spatial = FancyBboxPatch((0.5, 2.9), 1.8, 1, boxstyle="round,pad=0.08",
                                    edgecolor='black', facecolor=color_spatial, linewidth=2)
    ax.add_patch(foveal_spatial)
    ax.text(1.4, 3.4, 'Spatial\n7×7×512\n(49 tokens)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Peripheral spatial
    periph_spatial = FancyBboxPatch((9.7, 2.9), 1.8, 1, boxstyle="round,pad=0.08",
                                   edgecolor='black', facecolor=color_spatial, linewidth=2)
    ax.add_patch(periph_spatial)
    ax.text(10.6, 3.4, 'Spatial\n4×4×512\n(16 tokens)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Cross-attention module - MOVED UP, MORE COMPACT
    attention_box = FancyBboxPatch((3.5, 3.2), 5, 1.8, boxstyle="round,pad=0.12",
                                  edgecolor='black', facecolor=color_attention, linewidth=3)
    ax.add_patch(attention_box)
    ax.text(6, 4.7, 'Cross-Attention Fusion', ha='center', va='top', fontsize=13, fontweight='bold')
    ax.text(6, 4.35, '2 Layers, 8 Heads', ha='center', va='top', fontsize=10)
    ax.text(6, 4.05, 'Bidirectional: Foveal ↔ Peripheral', ha='center', va='top', fontsize=10)
    ax.text(6, 3.7, 'Dropout: 0.2', ha='center', va='top', fontsize=9, style='italic')
    
    # Classifier - COMPACT
    classifier_box = FancyBboxPatch((4.5, 1.5), 3, 1, boxstyle="round,pad=0.08",
                                   edgecolor='black', facecolor=color_classifier, linewidth=2)
    ax.add_patch(classifier_box)
    ax.text(6, 2, 'Classifier\n(1024 → 37)', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Arrows - FIXED POSITIONING
    arrow_props = dict(arrowstyle='->', lw=2.5, color='black')
    
    # Input to encoder - SHORT arrows, centered
    ax.annotate('', xy=(1.4, 5.2), xytext=(1.4, 5.5), arrowprops=arrow_props)
    ax.annotate('', xy=(10.6, 5.2), xytext=(10.6, 5.5), arrowprops=arrow_props)
    
    # Encoder to spatial - SHORT arrows, centered
    ax.annotate('', xy=(1.4, 3.9), xytext=(1.4, 4.2), arrowprops=arrow_props)
    ax.annotate('', xy=(10.6, 3.9), xytext=(10.6, 4.2), arrowprops=arrow_props)
    
    # Spatial to attention - DIAGONAL arrows pointing UP
    ax.annotate('', xy=(3.5, 4.1), xytext=(2.3, 3.4), arrowprops=arrow_props)
    ax.annotate('', xy=(8.5, 4.1), xytext=(9.7, 3.4), arrowprops=arrow_props)
    
    # Attention to classifier - SHORT arrow, centered
    ax.annotate('', xy=(6, 2.5), xytext=(6, 3.2), arrowprops=arrow_props)
    
    # Add parameter info - COMPACT
    info_box = FancyBboxPatch((0.3, 0.3), 2.5, 0.8, boxstyle="round,pad=0.05",
                             edgecolor='gray', facecolor='lightyellow', linewidth=1.5)
    ax.add_patch(info_box)
    ax.text(1.55, 0.7, 'Total: 35M params\nAll trainable', 
            ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Add feature dimension info - COMPACT
    feat_box = FancyBboxPatch((9.2, 0.3), 2.5, 0.8, boxstyle="round,pad=0.05",
                             edgecolor='gray', facecolor='lightcyan', linewidth=1.5)
    ax.add_patch(feat_box)
    ax.text(10.45, 0.7, 'Features: 512-d\n(Layer4 only)', 
            ha='center', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'architecture_vanilla.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.1)
    print(f"✓ Saved: {save_path}")
    plt.close()


def draw_molmo_architecture(save_dir):
    """Draw Molmo-improved cross-attention architecture - COMPACT VERSION."""
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.5)
    ax.axis('off')
    
    # Title
    ax.text(6, 8.2, 'Cross-Attention + Molmo Improvements', 
            fontsize=22, fontweight='bold', ha='center')
    
    # Colors
    color_input = '#E8F4F8'
    color_encoder = '#B3D9FF'
    color_multilayer = '#9370DB'
    color_posembed = '#FFD700'
    color_spatial = '#80BFFF'
    color_attention = '#FFB366'
    color_classifier = '#66CC99'
    color_frozen = '#D3D3D3'
    
    # Input images - COMPACT with spacing
    # Foveal
    foveal_box = FancyBboxPatch((0.5, 7.1), 1.8, 0.9, boxstyle="round,pad=0.08",
                                edgecolor='black', facecolor=color_input, linewidth=2)
    ax.add_patch(foveal_box)
    ax.text(1.4, 7.55, 'Foveal\n224×224', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Peripheral
    periph_box = FancyBboxPatch((9.7, 7.1), 1.8, 0.9, boxstyle="round,pad=0.08",
                               edgecolor='black', facecolor=color_input, linewidth=2)
    ax.add_patch(periph_box)
    ax.text(10.6, 7.55, 'Peripheral\n112×112', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Encoders (FROZEN) - COMPACT with spacing
    # Foveal encoder
    foveal_enc = FancyBboxPatch((0.5, 5.8), 1.8, 0.9, boxstyle="round,pad=0.08",
                                edgecolor='red', facecolor=color_frozen, linewidth=3, linestyle='--')
    ax.add_patch(foveal_enc)
    ax.text(1.4, 6.35, 'ResNet18', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(1.4, 6.0, '❄ FROZEN', ha='center', va='center', fontsize=9, color='red', fontweight='bold')
    
    # Peripheral encoder
    periph_enc = FancyBboxPatch((9.7, 5.8), 1.8, 0.9, boxstyle="round,pad=0.08",
                               edgecolor='red', facecolor=color_frozen, linewidth=3, linestyle='--')
    ax.add_patch(periph_enc)
    ax.text(10.6, 6.35, 'ResNet18', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(10.6, 6.0, '❄ FROZEN', ha='center', va='center', fontsize=9, color='red', fontweight='bold')
    
    # Multi-layer features (NEW!) - COMPACT with spacing
    # Foveal multi-layer
    foveal_multi = FancyBboxPatch((0.5, 4.7), 1.8, 0.8, boxstyle="round,pad=0.08",
                                  edgecolor='purple', facecolor=color_multilayer, linewidth=2)
    ax.add_patch(foveal_multi)
    ax.text(1.4, 5.1, 'Multi-Layer\nL3+L4→768d', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Peripheral multi-layer
    periph_multi = FancyBboxPatch((9.7, 4.7), 1.8, 0.8, boxstyle="round,pad=0.08",
                                 edgecolor='purple', facecolor=color_multilayer, linewidth=2)
    ax.add_patch(periph_multi)
    ax.text(10.6, 5.1, 'Multi-Layer\nL3+L4→768d', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Spatial features + Position embeddings - COMPACT with spacing
    # Foveal spatial
    foveal_spatial = FancyBboxPatch((0.5, 3.3), 1.8, 1, boxstyle="round,pad=0.08",
                                    edgecolor='black', facecolor=color_spatial, linewidth=2)
    ax.add_patch(foveal_spatial)
    ax.text(1.4, 3.95, 'Spatial\n7×7×768', ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(1.4, 3.5, '+ Pos Embed', ha='center', va='center', fontsize=8, 
            bbox=dict(boxstyle='round,pad=0.2', facecolor=color_posembed, alpha=0.8))
    
    # Peripheral spatial
    periph_spatial = FancyBboxPatch((9.7, 3.3), 1.8, 1, boxstyle="round,pad=0.08",
                                   edgecolor='black', facecolor=color_spatial, linewidth=2)
    ax.add_patch(periph_spatial)
    ax.text(10.6, 3.95, 'Spatial\n4×4×768', ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(10.6, 3.5, '+ Pos Embed', ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.2', facecolor=color_posembed, alpha=0.8))
    
    # Cross-attention module (TRAINABLE) - MOVED UP, MORE COMPACT
    attention_box = FancyBboxPatch((3.5, 3.5), 5, 2, boxstyle="round,pad=0.12",
                                  edgecolor='green', facecolor=color_attention, linewidth=3)
    ax.add_patch(attention_box)
    ax.text(6, 5.2, 'Cross-Attention Fusion', ha='center', va='top', fontsize=13, fontweight='bold')
    ax.text(6, 4.85, '✓ TRAINABLE', ha='center', va='top', fontsize=9, color='green', fontweight='bold')
    ax.text(6, 4.55, '2 Layers, 8 Heads, Bidirectional', ha='center', va='top', fontsize=10)
    ax.text(6, 4.2, 'LR: 5e-5 | Grad Clip: 0.5', ha='center', va='top', fontsize=8, style='italic')
    
    # Classifier (TRAINABLE) - COMPACT
    classifier_box = FancyBboxPatch((4.5, 1.6), 3, 1.2, boxstyle="round,pad=0.08",
                                   edgecolor='green', facecolor=color_classifier, linewidth=3)
    ax.add_patch(classifier_box)
    ax.text(6, 2.4, 'Classifier', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(6, 2.0, '(1536 → 37)', ha='center', va='center', fontsize=10)
    ax.text(6, 1.7, 'LR: 1e-4', ha='center', va='center', fontsize=8, style='italic')
    
    # Arrows - FIXED POSITIONING with better spacing
    arrow_props = dict(arrowstyle='->', lw=2.5, color='black')
    
    # Input to encoder - SHORT arrows, centered
    ax.annotate('', xy=(1.4, 6.7), xytext=(1.4, 7.1), arrowprops=arrow_props)
    ax.annotate('', xy=(10.6, 6.7), xytext=(10.6, 7.1), arrowprops=arrow_props)
    
    # Encoder to multi-layer - SHORT arrows, centered
    ax.annotate('', xy=(1.4, 5.5), xytext=(1.4, 5.8), arrowprops=arrow_props)
    ax.annotate('', xy=(10.6, 5.5), xytext=(10.6, 5.8), arrowprops=arrow_props)
    
    # Multi-layer to spatial - SHORT arrows, centered
    ax.annotate('', xy=(1.4, 4.3), xytext=(1.4, 4.7), arrowprops=arrow_props)
    ax.annotate('', xy=(10.6, 4.3), xytext=(10.6, 4.7), arrowprops=arrow_props)
    
    # Spatial to attention - DIAGONAL arrows pointing UP
    ax.annotate('', xy=(3.5, 4.5), xytext=(2.3, 3.8), arrowprops=arrow_props)
    ax.annotate('', xy=(8.5, 4.5), xytext=(9.7, 3.8), arrowprops=arrow_props)
    
    # Attention to classifier - SHORT arrow, centered
    ax.annotate('', xy=(6, 2.8), xytext=(6, 3.5), arrowprops=arrow_props)
    
    # Add parameter info - COMPACT
    info_box = FancyBboxPatch((0.2, 0.3), 3, 0.9, boxstyle="round,pad=0.05",
                             edgecolor='gray', facecolor='lightyellow', linewidth=1.5)
    ax.add_patch(info_box)
    ax.text(1.7, 0.75, 'Total: 51M params\nTrainable: 28.5M\nFrozen: 22.5M', 
            ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Add Molmo improvements legend - COMPACT
    legend_box = FancyBboxPatch((8.8, 0.3), 3, 0.9, boxstyle="round,pad=0.05",
                               edgecolor='purple', facecolor='lavender', linewidth=1.5)
    ax.add_patch(legend_box)
    ax.text(10.3, 0.75, 'Molmo Improvements:\n✓ Multi-layer ✓ Pos Embed\n✓ Frozen ✓ Component LR', 
            ha='center', va='center', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'architecture_molmo.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.1)
    print(f"✓ Saved: {save_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Draw architecture diagrams')
    parser.add_argument('--save_dir', type=str, default='outputs/poster_plots',
                        help='Directory to save diagrams')
    args = parser.parse_args()
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("GENERATING ARCHITECTURE DIAGRAMS")
    print("="*60 + "\n")
    
    draw_vanilla_architecture(save_dir)
    draw_molmo_architecture(save_dir)
    
    print("\n" + "="*60)
    print(f"DIAGRAMS SAVED TO: {save_dir}/")
    print("="*60)
    print("\nGenerated diagrams:")
    print("  - architecture_vanilla.png - Vanilla cross-attention")
    print("  - architecture_molmo.png - Molmo-improved version")
    print("\nThese are ready for your poster!\n")


if __name__ == '__main__':
    main()
